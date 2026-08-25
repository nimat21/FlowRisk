import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import length_to_mask
from models.smart import (
    MLPEmbedder, BasicBlock, PositionalEncoding
)


class MissEncoder(nn.Module):
    """
    Structured missingness encoder + decoder.

    Input:
        mask: [B, T, N]

    Output:
        z_i:       [B, d_miss]
        mask_hat:  [B, T, N]
    """

    def __init__(
        self,
        n_vars: int,
        max_len: int,
        d_miss: int,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_vars = n_vars
        self.max_len = max_len
        self.d_miss = d_miss

        # ---- embed (time × variable factorization) ----
        self.var_embed = nn.Parameter(torch.randn(n_vars, d_miss) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(max_len, d_miss) * 0.02)

        self.input_proj = nn.Linear(d_miss, d_miss)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_miss,
            nhead=n_heads,
            dim_feedforward=d_miss * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # ---- pooling to latent ----
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_miss) * 0.02)

        self.pool_attn = nn.MultiheadAttention(
            embed_dim=d_miss,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # latent → sequence tokens
        self.temporal_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=d_miss,
                nhead=n_heads,
                dim_feedforward=d_miss * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_layers,
        )

        # fixed learnable query tokens for reconstruction
        self.recon_queries = nn.Parameter(
            torch.randn(1, max_len, d_miss) * 0.02
        )

        self.out = nn.Linear(d_miss, n_vars)

    def forward(self, mask):
        """
        mask: [B, T, N]
        """

        B, T, N = mask.shape
        device = mask.device

        # variable embedding
        v = mask.unsqueeze(-1) * self.var_embed[None, None, :, :]  # [B,T,N,d]
        v = v.sum(dim=2)  # [B,T,d]

        # time embedding
        t_emb = self.time_embed[:T][None, :, :]  # [1,T,d]
        h = v + t_emb

        h = self.input_proj(h)
        h = self.temporal_encoder(h)  # [B,T,d]

        query = self.pool_query.expand(B, -1, -1)
        z_i, _ = self.pool_attn(query, h, h)
        z_i = z_i.squeeze(1)  # [B,d]

        dec_in = self.recon_queries[:, :T].expand(B, T, self.d_miss)
        h_dec = self.temporal_decoder(tgt=dec_in, memory=h)  # [B,T,d]
        mask_hat = self.out(h_dec)  # [B,T,N]

        return z_i, mask_hat


class MNARGatedEncoder(nn.Module):
    """
    SMART encoder with MNAR gating.
    Input:  x [B,T,N], mask [B,T,N], lens [B]
    Output: h [B,N,T+1,d_model], z_i [B,d_miss]
    """

    def __init__(self, args):
        super().__init__()
        d = args.d_model
        N = args.input_dim

        self.embedder = MLPEmbedder(d)
        self.query    = nn.Parameter(torch.zeros(N, 1, d))
        self.query.data.normal_(mean=0.0, std=0.02)
        self.pos_enc  = PositionalEncoding(d, n_position=args.max_len + 1)
        self.blocks   = nn.ModuleList([
            BasicBlock(dim=d, num_heads=args.n_heads,
                       mlp_ratio=4., proj_drop=args.dropout)
            for _ in range(args.e_layers)
        ])

        self.d_miss   = d  # use same dim as d_model by default
        self.miss_enc = MissEncoder(
            n_vars=N,
            max_len=args.max_len,
            d_miss=d,
            n_heads=args.n_heads,
            n_layers=args.e_layers,
            dropout=args.dropout,
        )
        # Per-variable scalar gate: z_i [B, d] → gate [B, N]
        self.gate_proj = nn.Linear(d, N)

    def forward(self, x, mask, lens, **kwargs):
        B, T, N = x.shape
        device  = x.device

        z_i, delta_hat = self.miss_enc(mask)
        self._delta_hat = delta_hat
        self._delta     = mask

        h = self.embedder(x, mask)
        h = torch.cat((self.query.repeat(B, 1, 1, 1), h), dim=2)
        h = self.pos_enc(h)

        gate = torch.sigmoid(self.gate_proj(z_i))
        h    = h * gate[:, :, None, None]

        lens_mask = length_to_mask(lens + 1, max_len=h.shape[2])
        mask_with_cls = torch.cat(
            (torch.ones(B, 1, N, device=device, dtype=mask.dtype), mask), dim=1
        ).transpose(1, 2).float()

        for block in self.blocks:
            h = block(h, mask_with_cls, lens, lens_mask)

        return h, z_i


class MNARClassifier(nn.Module):
    def __init__(self, args, d_miss):
        super().__init__()

        d = args.d_model
        N = args.input_dim

        self.z_proj = nn.Linear(d_miss, d)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(N * d, args.num_class)
        self.drop = nn.Dropout(args.dropout)

    def forward(self, h, z_i, **kwargs):
        B, N, T1, d = h.shape

        cls = h[:, :, 0, :]
        cls = cls + self.z_proj(z_i)[:, None]
        cls = self.norm(cls)

        return self.out(self.drop(cls.reshape(B, -1)))