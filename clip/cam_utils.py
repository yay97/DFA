import torch
from .frequency_cam import generate_frequency_guided_ot_cam
from clip.utils import scoremap2bbox
from clip.clip_text import new_class_names
from PIL import Image
import torch.nn.functional as F

try:
    from torchvision.transforms import InterpolationMode

    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
from pytorch_grad_cam.utils.image import scale_cam_image
import cv2
import numpy as np


class ClipOutputTarget:
    def __init__(self, category):
        self.category = category

    def __call__(self, model_output):
        if len(model_output.shape) == 1:
            return model_output[self.category]
        return model_output[:, self.category]


def generate_clip_fts(image, model, require_all_fts=True, return_high_aff=False):
    model = model.cuda()
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
    h, w = (image.shape[-2], image.shape[-1])
    image = image.cuda()
    if return_high_aff:
        image_features_all, attn_weight_list, ft_last, high_attn_weight_list = (
            model.encode_image(
                image, h, w, require_all_fts=require_all_fts, return_high_aff=True
            )
        )
        return (image_features_all, attn_weight_list, high_attn_weight_list, ft_last)
    image_features_all, attn_weight_list, ft_last = model.encode_image(
        image, h, w, require_all_fts=require_all_fts
    )
    return (image_features_all, attn_weight_list, ft_last)


def generate_clip_fts_2(image, model):
    model = model.cuda()
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
    h, w = (image.shape[-2], image.shape[-1])
    image = image.cuda()
    _, attn_weight_better, clip_attn_heads = model.encode_image(image, h, w)
    return (attn_weight_better, clip_attn_heads)


def compute_trans_mat(attn_weight):
    aff_mat = attn_weight
    trans_mat = aff_mat / torch.sum(aff_mat, dim=0, keepdim=True)
    trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    for _ in range(2):
        trans_mat = trans_mat / torch.sum(trans_mat, dim=0, keepdim=True)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    trans_mat = (trans_mat + trans_mat.transpose(1, 0)) / 2
    for _ in range(1):
        trans_mat = torch.matmul(trans_mat, trans_mat)
    trans_mat = trans_mat
    return trans_mat


def min_max_normalize(tensor_data):
    min_vals = torch.min(tensor_data, dim=0)[0].unsqueeze(0)
    max_vals = torch.max(tensor_data, dim=0)[0].unsqueeze(0)
    return (tensor_data - min_vals) / (max_vals - min_vals)


def perform_single_voc_cam(
    img_path,
    image,
    image_features,
    attn_weight_list,
    clip_attn_last,
    clip_heads_attn,
    dino_ft_heads,
    dino_last_aff,
    seg_attn,
    seg,
    bg_text_features,
    fg_text_features,
    cam,
    mode="train",
    require_seg_trans=False,
    low_frequency_affinity=None,
    high_frequency_affinity=None,
    ot_cam_weight=0.1,
):
    bg_text_features = bg_text_features.cuda()
    fg_text_features = fg_text_features.cuda()
    ori_image = Image.open(img_path)
    ori_height, ori_width = np.asarray(ori_image).shape[:2]
    label_id_list = np.unique(ori_image)
    label_id_list = (label_id_list - 1).tolist()
    if 255 in label_id_list:
        label_id_list.remove(255)
    if 254 in label_id_list:
        label_id_list.remove(254)
    label_list = []
    for lid in label_id_list:
        label_list.append(new_class_names[int(lid)])
    label_id_list = [int(lid) for lid in label_id_list]
    image = image.unsqueeze(0)
    h, w = (image.shape[-2], image.shape[-1])
    highres_cam_to_save = []
    keys = []
    cam_refined_list = []
    cam_refined_list_dino = []
    bg_features_temp = bg_text_features.cuda()
    fg_features_temp = fg_text_features[label_id_list].cuda()
    text_features_temp = torch.cat([fg_features_temp, bg_features_temp], dim=0)
    input_tensor = [image_features, text_features_temp.cuda(), h, w]
    ot_cams = generate_frequency_guided_ot_cam(
        image_features,
        fg_features_temp,
        low_frequency_affinity,
        high_frequency_affinity,
        h // 16,
        w // 16,
        cam.model,
    )
    clip_heads_attn = clip_heads_attn.detach()
    clip_attn_last = clip_attn_last.detach()
    clip_heads_attn = clip_heads_attn[:, 1:, 1:]
    clip_attn_last_tmp = clip_attn_last.clone()
    clip_attn_last = clip_attn_last[1:, 1:]
    for idx, label in enumerate(label_list):
        label_index = new_class_names.index(label)
        keys.append(label_index)
        targets = [ClipOutputTarget(label_list.index(label))]
        grayscale_cam, logits_per_image, attn_weight_last = cam(
            input_tensor=input_tensor, targets=targets, target_size=None
        )
        grayscale_cam = grayscale_cam[0, :]
        if ot_cams is not None and idx < ot_cams.shape[0]:
            ot_cam = ot_cams[idx].detach().cpu().numpy()
            if ot_cam.shape != grayscale_cam.shape:
                ot_cam = cv2.resize(
                    ot_cam, (grayscale_cam.shape[1], grayscale_cam.shape[0])
                )
            grayscale_cam = grayscale_cam + ot_cam_weight * ot_cam
        seg_temp = seg[label_index + 1].clone()
        seg_temp = seg_temp.detach().cpu().numpy()
        if require_seg_trans == True:
            grayscale_cam = grayscale_cam * seg_temp
        else:
            grayscale_cam = grayscale_cam
        grayscale_cam_highres = cv2.resize(grayscale_cam, (w, h))
        box, cnt = scoremap2bbox(
            scoremap=grayscale_cam, threshold=0.4, multi_contour_eval=True
        )
        aff_mask = torch.zeros((grayscale_cam.shape[0], grayscale_cam.shape[1])).cuda()
        aff_mask_ver = torch.zeros(
            (grayscale_cam.shape[0], grayscale_cam.shape[1])
        ).cuda()
        for i_ in range(cnt):
            x0_, y0_, x1_, y1_ = box[i_]
            box_area = abs(x1_ - x0_) * abs(y1_ - y0_)
            if box_area > 2:
                aff_mask_ver[y0_:y1_, x0_:x1_] = 1
            aff_mask[y0_:y1_, x0_:x1_] = 1
        aff_mask = aff_mask.view(1, grayscale_cam.shape[0] * grayscale_cam.shape[1])
        aff_mask_ver = aff_mask_ver.view(
            1, grayscale_cam.shape[0] * grayscale_cam.shape[1]
        )
        seg_attn_mask = seg_attn * aff_mask_ver
        dino_ft_heads_mask = dino_ft_heads * aff_mask_ver
        clip_heads_attn_mask = clip_heads_attn * aff_mask_ver
        dino_heads_diff = abs(seg_attn_mask - dino_ft_heads_mask)
        clip_heads_diff = abs(seg_attn_mask - clip_heads_attn_mask)
        attn_diff_dino = torch.sum(dino_heads_diff.flatten(1), dim=1)
        dino_head_select_idx = torch.argmin(attn_diff_dino)
        dino_head_select = dino_ft_heads[dino_head_select_idx]
        attn_diff_clip = torch.sum(clip_heads_diff.flatten(1), dim=1)
        clip_head_select_idx = torch.argmin(attn_diff_clip)
        clip_head_select = clip_heads_attn[clip_head_select_idx]
        clip_head_select_nor = min_max_normalize(clip_head_select)
        clip_attn_last_nor = min_max_normalize(clip_attn_last)
        dino_head_select_nor = min_max_normalize(dino_head_select)
        dino_last_aff_nor = min_max_normalize(dino_last_aff)
        dino_all_use = torch.cat(
            [dino_head_select.unsqueeze(0), dino_last_aff.unsqueeze(0)], dim=0
        )
        clip_all_use = torch.cat(
            [clip_head_select.unsqueeze(0), clip_attn_last.unsqueeze(0)], dim=0
        )
        clip_all_use_nor = torch.cat(
            [clip_head_select_nor.unsqueeze(0), clip_attn_last_nor.unsqueeze(0)], dim=0
        )
        dino_all_use_nor = torch.cat(
            [dino_head_select_nor.unsqueeze(0), dino_last_aff_nor.unsqueeze(0)], dim=0
        )
        highres_cam_to_save.append(torch.tensor(grayscale_cam_highres))
        if require_seg_trans == True:
            attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
            attn_weight = attn_weight[:, 1:, 1:][-6:]
            attn_diff = seg_attn - attn_weight
            attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
            diff_th = torch.mean(attn_diff)
            attn_mask = torch.zeros_like(attn_diff)
            attn_mask[attn_diff <= diff_th] = 1
            attn_mask = attn_mask.reshape(-1, 1, 1)
            attn_mask = attn_mask.expand_as(attn_weight)
            attn_weight = torch.sum(attn_mask * attn_weight, dim=0) / (
                torch.sum(attn_mask, dim=0) + 1e-05
            )
            attn_weight = attn_weight.detach()
            attn_weight_nor = min_max_normalize(attn_weight)
            clip_all_use_tmp = torch.cat(
                [clip_all_use, attn_weight.unsqueeze(0)], dim=0
            )
            clip_all_use_tmp_nor = torch.cat(
                [clip_all_use_nor, attn_weight_nor.unsqueeze(0)], dim=0
            )
            attn_clip_diff_2 = seg_attn - clip_all_use_tmp_nor
            attn_clip_diff_2 = torch.sum(attn_clip_diff_2.flatten(1), dim=1)
            clip_aff_select = torch.argmin(attn_clip_diff_2)
            attn_clip_final = clip_all_use_tmp[clip_aff_select]
            attn_weight = attn_clip_final * seg_attn.squeeze(0).detach()
            attn_dino_diff = seg_attn - dino_all_use_nor
            attn_dino_diff = torch.sum(attn_dino_diff.flatten(1), dim=1)
            dino_aff_select = torch.argmin(attn_dino_diff)
            attn_dino_final = dino_all_use[1]
        else:
            attn_weight = attn_weight_list[:, 1:, 1:][-8:-2]
            attn_weight = torch.mean(attn_weight, dim=0)
            attn_weight = 0.5 * attn_weight + 0.5 * clip_attn_last_tmp[1:, 1:]
            attn_weight = attn_weight.detach()
        _trans_mat = compute_trans_mat(attn_weight)
        _trans_mat = _trans_mat.float()
        trans_mat = _trans_mat * aff_mask
        cam_to_refine = torch.FloatTensor(grayscale_cam).cuda()
        cam_to_refine = cam_to_refine.view(-1, 1)
        cam_refined = torch.matmul(trans_mat, cam_to_refine).reshape(h // 16, w // 16)
        cam_refined_list.append(cam_refined)
        _trans_mat_dino = compute_trans_mat(dino_all_use[1])
        _trans_mat_dino = _trans_mat_dino.float()
        trans_mat_dino = _trans_mat_dino * aff_mask
        cam_refined_dino = torch.matmul(trans_mat_dino, cam_to_refine).reshape(
            h // 16, w // 16
        )
        cam_refined_list_dino.append(cam_refined_dino)
    if mode == "train":
        return (cam_refined_list, cam_refined_list_dino, keys, w, h)
    else:
        return (cam_refined_list, cam_refined_list_dino, keys, ori_width, ori_height)


def generate_cam_label(cam_refined_list, keys, w, h):
    refined_cam_to_save = []
    refined_cam_all_scales = []
    for cam_refined in cam_refined_list:
        cam_refined = cam_refined.cpu().numpy().astype(np.float32)
        cam_refined_highres = scale_cam_image([cam_refined], (w, h))[0]
        refined_cam_to_save.append(torch.tensor(cam_refined_highres))
    keys = torch.tensor(keys)
    refined_cam_all_scales.append(torch.stack(refined_cam_to_save, dim=0))
    refined_cam_all_scales = refined_cam_all_scales[0]
    return {"keys": keys.numpy(), "refined_cam": refined_cam_all_scales}


def multi_scale_cam(_cam):
    b, c, h, w = _cam.shape
    cam_list = [F.relu(_cam)]
    for s in [0.5, 2]:
        if s != 1.0:
            _cam = F.interpolate(
                _cam,
                size=(int(s * h), int(s * w)),
                mode="bilinear",
                align_corners=False,
            )
            _cam = _cam + F.adaptive_max_pool2d(-_cam, (1, 1))
            _cam = _cam / (F.adaptive_max_pool2d(_cam, (1, 1)) + 1e-05)
            _cam = F.interpolate(
                _cam, size=(h, w), mode="bilinear", align_corners=False
            )
            cam_list.append(F.relu(_cam))
    cam = torch.sum(torch.stack(cam_list, dim=0), dim=0)
    cam = cam + F.adaptive_max_pool2d(-cam, (1, 1))
    cam = cam / (F.adaptive_max_pool2d(cam, (1, 1)) + 1e-05)
    return cam
