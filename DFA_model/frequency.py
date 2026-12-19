import torch
import torch.nn as nn
import torch.nn.functional as F


def build_low_frequency_mask(height, width, ratio, device, dtype):
    ratio = max(0.0, min(float(ratio), 1.0))
    keep_h = max(1, int(round(height * ratio)))
    keep_w = max(1, int(round(width * ratio)))
    freq_h = torch.arange(height, device=device) - height // 2
    freq_w = torch.arange(width, device=device) - width // 2
    keep_rows = freq_h.abs() <= keep_h // 2
    keep_cols = freq_w.abs() <= keep_w // 2
    mask = keep_rows[:, None] & keep_cols[None, :]
    return mask.to(dtype=dtype).unsqueeze(0).unsqueeze(0)


def split_decoder_frequency(feature, low_ratio=0.25):
    feature_float = feature.float()
    _, _, height, width = feature_float.shape
    low_mask = build_low_frequency_mask(
        height, width, low_ratio, feature.device, feature_float.dtype
    )
    feature_freq = torch.fft.fft2(feature_float, dim=(-2, -1), norm="ortho")
    feature_freq = torch.fft.fftshift(feature_freq, dim=(-2, -1))
    low_freq = feature_freq * low_mask
    low_freq = torch.fft.ifftshift(low_freq, dim=(-2, -1))
    low_feature = torch.fft.ifft2(low_freq, dim=(-2, -1), norm="ortho").real
    high_feature = feature_float - low_feature
    return (low_feature.to(feature.dtype), high_feature.to(feature.dtype))


class AffinityMLP(nn.Module):
    def __init__(self, num_layers, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or num_layers * 2
        self.mlp = nn.Sequential(
            nn.Linear(num_layers, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, affinity):
        affinity = affinity.float()
        x = affinity.permute(0, 2, 3, 1)
        base = x.clamp(0.0001, 1 - 0.0001)
        x = torch.sigmoid(torch.logit(base) + self.mlp(x))
        x = x.permute(0, 3, 1, 2)
        return (x + x.transpose(-1, -2)) * 0.5


def get_feature_relation(feature):
    b, c, _, _ = feature.shape
    feature = feature.flatten(2)
    relation = torch.bmm(feature.transpose(1, 2), feature) / c**0.5
    return torch.sigmoid(relation)


def get_high_freq_rectification_loss(
    high_affinity, decoder_high_fts, pseudo_label, ignore_index=255
):
    high_affinity = high_affinity.mean(dim=1)
    high_relation = get_feature_relation(decoder_high_fts.detach())
    _, _, f_h, f_w = decoder_high_fts.shape
    label = F.interpolate(
        pseudo_label.unsqueeze(1).float(), size=(f_h, f_w), mode="nearest"
    )
    label = label.squeeze(1).long().flatten(1)
    valid = label != ignore_index
    valid_pair = valid.unsqueeze(1) & valid.unsqueeze(2)
    same_label = label.unsqueeze(1) == label.unsqueeze(2)
    valid_pair_float = valid_pair.float()
    relation_mean = (high_relation * valid_pair_float).sum(dim=(1, 2), keepdim=True)
    relation_mean = relation_mean / valid_pair_float.sum(
        dim=(1, 2), keepdim=True
    ).clamp_min(1.0)
    pos_mask = valid_pair & same_label & (high_relation > relation_mean)
    neg_mask = valid_pair & ~same_label & (high_relation <= relation_mean)
    pos_mask = pos_mask.float()
    neg_mask = neg_mask.float()
    pos_loss = ((1 - high_affinity) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
    neg_loss = (high_affinity * neg_mask).sum() / neg_mask.sum().clamp_min(1.0)
    return pos_loss + neg_loss
