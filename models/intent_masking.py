import torch
import torch.nn.functional as F


class IntentMasker:
    """
    Computes class-conditional missingness trajectory prototypes.

    Prototype:
        delta_proto: [C,T,N]

    where:

        delta_proto[c,t,n]

    is the probability variable n is observed at time t
    for class c.
    """

    def __init__(self, mask_proto: torch.Tensor, intent_weight: float = 0.5, temporal_decay: float = 0.5):
        self.register_proto(mask_proto)

        self.intent_weight = intent_weight
        self.temporal_decay = temporal_decay

    def register_proto(self, mask_proto):
        """
        mask_proto:
            [C,T,N]

        CPU tensor stored here.
        """

        self.mask_proto = mask_proto

    @classmethod
    def from_dataset(
        cls,
        dataset,
        num_classes=2,
        intent_weight=0.5,
        temporal_decay=0.5,
        smooth=True,
    ):
        all_masks = []
        all_labels = []

        max_T = max(len(item["mask"]) for item in dataset)
        N = len(dataset[0]["mask"][0])

        for item in dataset:
            mask = torch.tensor(item["mask"]).float()
            T = mask.shape[0]

            if T < max_T:
                pad = torch.zeros(max_T - T, N)
                mask = torch.cat([mask, pad], dim=0)

            all_masks.append(mask)

            label = item["labels"]
            if isinstance(label, (list, tuple)):
                lbl = int(max(label)) if any(l > 0 for l in label) else 0
            else:
                lbl = int(label)

            all_labels.append(lbl)

        all_masks = torch.stack(all_masks)  # [M,T,N]
        all_labels = torch.tensor(all_labels)

        mask_proto = torch.zeros(num_classes, max_T, N)

        global_mean = all_masks.mean(dim=0)

        for c in range(num_classes):
            idx = all_labels == c
            mask_proto[c] = all_masks[idx].mean(dim=0) if idx.sum() > 0 else global_mean

        if smooth:
            kernel = torch.tensor([0.25, 0.5, 0.25]).view(1, 1, 3)

            x = mask_proto.permute(0, 2, 1).reshape(num_classes * N, 1, max_T)
            x = F.pad(x, (1, 1), mode="replicate")
            x = F.conv1d(x, kernel)
            mask_proto = x.reshape(num_classes, N, max_T).permute(0, 2, 1)

        return cls(
            mask_proto,
            intent_weight=intent_weight,
            temporal_decay=temporal_decay,
        )

    @torch.no_grad()
    def mask(self, x, mask, labels, min_mask_ratio, max_mask_ratio):
        """
        Intent-biased masking.

        Inputs:

            x:
                [B,T,N]

            mask:
                [B,T,N]

            labels:
                [B]

        Returns:

            x_masked
            mask_masked
            pretrain_mask
        """

        B, T, N = x.shape
        device = x.device

        proto = self.mask_proto.to(device)

        labels = labels.long()

        proto_idx = labels.clamp(0, proto.shape[0] - 1)

        expected = proto[proto_idx]

        actual = mask.float()

        intent_diff = (actual - expected).abs()

        intent_norm = intent_diff / (
            intent_diff.amax(dim=(1, 2), keepdim=True) + 1e-6
        )

        time_weight = torch.linspace(1.0, self.temporal_decay, T, device=device)[None, :, None]

        intent_score = intent_norm * time_weight

        scores = (
            torch.rand(B, T, N, device=device)
            + self.intent_weight * intent_score
        )

        scores = scores * mask.float()

        aug_mask = torch.zeros(
            B,
            T,
            N,
            dtype=torch.bool,
            device=device,
        )

        for b in range(B):
            n_obs = int(mask[b].sum().item())

            if n_obs == 0:
                continue

            k_low = max(1, int(min_mask_ratio * n_obs))
            k_high = max(1, int(max_mask_ratio * n_obs))

            k = torch.randint(k_low, k_high + 1, (1,)).item()

            flat_scores = scores[b].reshape(-1)

            _, idx = flat_scores.topk(k)

            flat_mask = torch.zeros(
                T * N,
                dtype=torch.bool,
                device=device,
            )

            flat_mask[idx] = True

            aug_mask[b] = flat_mask.reshape(T, N)

        x_masked = x * (~aug_mask)

        mask_masked = mask * (~aug_mask).float()

        pretrain_mask = mask * aug_mask.float()

        return x_masked, mask_masked, pretrain_mask
    
def compute_mask_pos_weight(train_ds, n_vars):
    total_pos = torch.zeros(n_vars)
    total_neg = torch.zeros(n_vars)

    for item in train_ds:
        mask = torch.tensor(item["mask"]).float()  # [T,N]

        total_pos += mask.sum(dim=0)
        total_neg += (1.0 - mask).sum(dim=0)

    pos_weight = total_neg / (total_pos + 1e-6)
    pos_weight = pos_weight.clamp(0.1, 10.0)  # prevent explosions

    return pos_weight