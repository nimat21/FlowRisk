import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def timestep_embedding(t: torch.Tensor, dim: int):
    half = dim // 2

    freqs = torch.exp(
        -math.log(10000)
        * torch.arange(half, device=t.device).float()
        / half
    )

    emb = t[:, None] * freqs[None]

    return torch.cat(
        [torch.sin(emb), torch.cos(emb)],
        dim=-1
    )


def compute_var_weights(train_dataset, n_vars, device=None):
    delta_sum = torch.zeros(n_vars)
    count = 0

    for item in train_dataset:
        mask = torch.tensor(item["mask"]).float()
        delta_sum += mask.mean(dim=0)
        count += 1

    obs_rate = delta_sum / max(count, 1)

    w = 1.0 / (obs_rate + 0.1)
    w = w / w.mean()

    if device is not None:
        w = w.to(device)

    return w


class FlowNetwork(nn.Module):
    """
    Predict velocity field:

        v_theta(x_t,t,Zc,z_i)

    where

        x_t = (1-t) eps + t ZT
    """

    def __init__(
        self,
        N,
        d,
        d_miss,
        d_hidden=128,
        n_heads=4,
        dropout=0.1,
    ):
        super().__init__()

        self.fc_in = spectral_norm(nn.Linear(d, d_hidden))

        self.t_proj = nn.Sequential(
            spectral_norm(nn.Linear(d_hidden, d_hidden)),
            nn.GELU(),
            spectral_norm(nn.Linear(d_hidden, d_hidden)),
        )

        self.film_proj = nn.Sequential(
            spectral_norm(nn.Linear(d_miss, d_hidden * 2)),
            nn.GELU(),
            spectral_norm(nn.Linear(d_hidden * 2, d_hidden * 2)),
        )

        self.cond_proj = spectral_norm(nn.Linear(d, d_hidden))

        self.cond_attn = nn.MultiheadAttention(
            d_hidden,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_cond = nn.LayerNorm(d_hidden)

        self.cross_attn = nn.MultiheadAttention(
            d_hidden,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_attn = nn.LayerNorm(d_hidden)
        self.norm_out = nn.LayerNorm(d_hidden)

        self.fc_out = spectral_norm(nn.Linear(d_hidden, d))
        self.var_embed = nn.Embedding(N, d_hidden)

    def forward(self, x_t, t, zc, z_i):
        B, N, _ = x_t.shape
        device = x_t.device

        v_emb = self.var_embed(torch.arange(N, device=device))

        h = self.fc_in(x_t)
        h = h + v_emb[None]

        t_emb = timestep_embedding(t, h.shape[-1])
        t_emb = self.t_proj(t_emb)
        h = h + t_emb[:, None]

        film = self.film_proj(z_i)
        gamma, beta = film.chunk(2, dim=-1)

        h = h * (1 + gamma[:, None]) + beta[:, None]

        zc_proj = F.gelu(self.cond_proj(zc))

        h_cond, _ = self.cond_attn(
            h,
            zc_proj,
            zc_proj,
        )

        h = self.norm_cond(h + h_cond)
        h = F.gelu(h)

        h_attn, _ = self.cross_attn(
            h,
            h,
            h,
        )

        h = self.norm_attn(h + h_attn)

        return self.fc_out(self.norm_out(h))


def compute_flow_loss(ZT, Zc, z_i, flow_net, var_weights):
    """
    Rectified Flow objective.

    x0 ~ N(0,I)
    x1 = ZT

    xt = (1-t)x0 + t x1

    target velocity:

        v* = x1 - x0
    """

    B, N, d = ZT.shape
    device = ZT.device

    t = torch.rand(B, device=device)
    x0 = torch.randn_like(ZT)

    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * ZT

    v_target = ZT - x0

    v_pred = flow_net(xt, t, Zc, z_i,)

    w = var_weights.to(device).view(1, N, 1)

    loss = ((v_pred - v_target) ** 2 * w).mean()

    return loss