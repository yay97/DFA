import torch
import torch.nn as nn
from torch.autograd import Function
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
import sys

sys.path.append("./wrapper/bilateralfilter/build/lib.linux-x86_64-3.6")
from bilateralfilter import bilateralfilter_batch


def get_aff_loss(inputs, targets):
    pos_label = (targets == 1).type(torch.int16)
    pos_count = pos_label.sum() + 1
    neg_label = (targets == 0).type(torch.int16)
    neg_count = neg_label.sum() + 1
    pos_loss = torch.sum(pos_label * (1 - inputs)) / pos_count
    neg_loss = torch.sum(neg_label * inputs) / neg_count
    return (0.5 * pos_loss + 0.5 * neg_loss, pos_count, neg_count)


def get_energy_loss(
    img,
    logit,
    label,
    img_box,
    loss_layer,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
):
    pred_prob = F.softmax(logit, dim=1)
    if img_box is not None:
        crop_mask = torch.zeros_like(pred_prob[:, 0, ...])
        for idx, coord in enumerate(img_box):
            crop_mask[idx, coord[0] : coord[1], coord[2] : coord[3]] = 1
    else:
        crop_mask = torch.ones_like(pred_prob[:, 0, ...])
    _img = torch.zeros_like(img)
    _img[:, 0, :, :] = img[:, 0, :, :] * std[0] + mean[0]
    _img[:, 1, :, :] = img[:, 1, :, :] * std[1] + mean[1]
    _img[:, 2, :, :] = img[:, 2, :, :] * std[2] + mean[2]
    loss = loss_layer(_img, pred_prob, crop_mask, label.type(torch.uint8).unsqueeze(1))
    return loss.cuda()


class DenseEnergyLossFunction(Function):
    @staticmethod
    def forward(ctx, images, segmentations, sigma_rgb, sigma_xy, ROIs, unlabel_region):
        ctx.save_for_backward(segmentations)
        ctx.N, ctx.K, ctx.H, ctx.W = segmentations.shape
        Gate = ROIs.clone().to(ROIs.device)
        ROIs = ROIs.unsqueeze_(1).repeat(1, ctx.K, 1, 1)
        seg_max = torch.max(segmentations, dim=1)[0]
        Gate = Gate - seg_max
        Gate[unlabel_region] = 1
        Gate[Gate < 0] = 0
        Gate = Gate.unsqueeze_(1).repeat(1, ctx.K, 1, 1)
        segmentations = torch.mul(segmentations.cuda(), ROIs.cuda())
        ctx.ROIs = ROIs
        densecrf_loss = 0.0
        images = images.cpu().numpy().flatten()
        segmentations = segmentations.cpu().numpy().flatten()
        AS = np.zeros(segmentations.shape, dtype=np.float32)
        bilateralfilter_batch(
            images, segmentations, AS, ctx.N, ctx.K, ctx.H, ctx.W, sigma_rgb, sigma_xy
        )
        Gate = Gate.cpu().numpy().flatten()
        AS = np.multiply(AS, Gate)
        densecrf_loss -= np.dot(segmentations, AS)
        densecrf_loss /= ctx.N
        ctx.AS = np.reshape(AS, (ctx.N, ctx.K, ctx.H, ctx.W))
        return Variable(torch.tensor([densecrf_loss]), requires_grad=True)

    @staticmethod
    def backward(ctx, grad_output):
        grad_segmentation = -2 * grad_output * torch.from_numpy(ctx.AS) / ctx.N
        grad_segmentation = grad_segmentation.cuda()
        grad_segmentation = torch.mul(grad_segmentation, ctx.ROIs.cuda())
        return (None, grad_segmentation, None, None, None, None)


class DenseEnergyLoss(nn.Module):
    def __init__(self, weight, sigma_rgb, sigma_xy, scale_factor):
        super(DenseEnergyLoss, self).__init__()
        self.weight = weight
        self.sigma_rgb = sigma_rgb
        self.sigma_xy = sigma_xy
        self.scale_factor = scale_factor

    def forward(self, images, segmentations, ROIs, seg_label):
        scaled_images = F.interpolate(images, scale_factor=self.scale_factor)
        scaled_segs = F.interpolate(
            segmentations,
            scale_factor=self.scale_factor,
            mode="bilinear",
            align_corners=False,
        )
        scaled_ROIs = F.interpolate(
            ROIs.unsqueeze(1), scale_factor=self.scale_factor
        ).squeeze(1)
        scaled_seg_label = F.interpolate(
            seg_label, scale_factor=self.scale_factor, mode="nearest"
        )
        unlabel_region = (scaled_seg_label.long() == 255).squeeze(1)
        return self.weight * DenseEnergyLossFunction.apply(
            scaled_images,
            scaled_segs,
            self.sigma_rgb,
            self.sigma_xy * self.scale_factor,
            scaled_ROIs,
            unlabel_region,
        )

    def extra_repr(self):
        return "sigma_rgb={}, sigma_xy={}, weight={}, scale_factor={}".format(
            self.sigma_rgb, self.sigma_xy, self.weight, self.scale_factor
        )


class CRELoss_neg(nn.Module):
    def __init__(self, temp=1.0):
        super().__init__()
        self.temp = temp

    def forward(self, fg_fat_, bg_fat_, patch_tokens_, masks, cls_labels):
        b = masks.shape[0]
        fg_fat = F.normalize(fg_fat_, p=2, dim=1, eps=1e-08)
        bg_fat = F.normalize(bg_fat_, p=2, dim=1, eps=1e-08)
        patch_tokens = patch_tokens_.detach().clone()
        total_loss = 0
        for i in range(b):
            cer_loss = 0
            logits1 = torch.matmul(
                fg_fat, patch_tokens[i].reshape(patch_tokens.shape[2], -1)
            )
            logits1 = torch.exp(logits1 / self.temp)
            logits2 = torch.matmul(
                bg_fat, patch_tokens[i].reshape(patch_tokens.shape[2], -1)
            )
            logits2 = torch.exp(logits2 / self.temp)
            pos_rows = torch.where(cls_labels[i] == 1)[0].tolist()
            for idx in pos_rows:
                logit1 = logits1[idx, :]
                logit2 = logits2[idx, :]
                if logit1.sum() != 0:
                    loss = -torch.log(logit1 / (logit1.sum() + 0.0001))
                else:
                    loss = -torch.log(1 / (1 + logit1.sum() + 0.0001))
                flag_cer, _ = self.mask2flag(masks[i], idx + 1)
                cer_loss += (flag_cer * loss).sum() / (flag_cer.sum() + 0.0001)
            total_loss = total_loss + cer_loss
        total_loss = total_loss / b
        return total_loss

    def mask2flag(self, mask, cls_idx):
        mask_un = mask.clone()
        mask_un = mask_un == 255
        mask_cer = mask.clone()
        mask_cer = mask_cer == cls_idx
        flags_cer = mask_cer.flatten()
        flags_un = mask_un.flatten()
        return (flags_cer, flags_un)
