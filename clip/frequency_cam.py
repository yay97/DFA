import torch
import torch.nn.functional as F


def get_patch_text_similarity(image_features, text_features, clip_model):
    with torch.no_grad():
        x = image_features.detach()
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x, _ = clip_model.visual.transformer.resblocks[
            clip_model.visual.transformer.layers - 1
        ](x)
        x = x.permute(1, 0, 2)
        x = clip_model.visual.ln_post(x)
        x = x[:, 1:, :]
        if clip_model.visual.proj is not None:
            x = x @ clip_model.visual.proj
        patch_features = x.squeeze(0).float()
        text_features = text_features.detach().float()
        patch_features = F.normalize(patch_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        similarity = patch_features @ text_features.t()
        return (similarity + 1) * 0.5


def sinkhorn_transport(score, col_marginal, eps=1e-06, reg=0.1, num_iters=30):
    n_token, _ = score.shape
    row_marginal = torch.full(
        (n_token,), 1.0 / n_token, device=score.device, dtype=score.dtype
    )
    col_marginal = col_marginal / col_marginal.sum().clamp_min(eps)
    log_kernel = score / reg
    log_kernel = log_kernel - log_kernel.max()
    kernel = torch.exp(log_kernel).clamp_min(eps)
    row_scale = torch.ones_like(row_marginal)
    col_scale = torch.ones_like(col_marginal)
    for _ in range(num_iters):
        row_scale = row_marginal / (kernel @ col_scale).clamp_min(eps)
        col_scale = col_marginal / (kernel.t() @ row_scale).clamp_min(eps)
    return row_scale.unsqueeze(1) * kernel * col_scale.unsqueeze(0)


def collapse_affinity(affinity):
    affinity = affinity.detach().float()
    if affinity.dim() == 4:
        affinity = affinity.mean(dim=1)[0]
    elif affinity.dim() == 3:
        affinity = affinity.mean(dim=0)
    return affinity


def generate_frequency_guided_ot_cam(
    image_features,
    text_features,
    low_affinity,
    high_affinity,
    patch_h,
    patch_w,
    clip_model,
    lambda_l=1.0,
    lambda_h=0.1,
):
    if low_affinity is None or high_affinity is None or text_features.numel() == 0:
        return None
    if text_features.shape[0] == 1:
        return None
    with torch.no_grad():
        similarity = get_patch_text_similarity(
            image_features, text_features, clip_model
        )
        n_token = patch_h * patch_w

        low_affinity = low_affinity.clamp_min(0)
        low_affinity = low_affinity / low_affinity.sum(dim=-1, keepdim=True).clamp_min(
            1e-06
        )
        low_score = low_affinity @ similarity
        high_token_score = high_affinity.clamp_min(0).max(dim=-1)[0]

        return ot_cam.t().reshape(text_features.shape[0], patch_h, patch_w)
