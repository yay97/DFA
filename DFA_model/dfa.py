import torch
import torch.nn as nn
import torch.nn.functional as F
from .projection import MLP_Conv
import numpy as np
import clip.clip as clip
import clip.clip_attention as clip2
from clip.clip_text import new_class_names, BACKGROUND_CATEGORY
from pytorch_grad_cam import GradCAM
from clip.cam_utils import (
    generate_cam_label,
    generate_clip_fts,
    perform_single_voc_cam,
    generate_clip_fts_2,
)
from clip.cam_utils import multi_scale_cam
from .frequency import AffinityMLP, split_decoder_frequency
import os
from .decoder import DecoderTransformer
from DFA_model.par import PAR


def reshape_transform(tensor, height=28, width=28):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result


def zeroshot_classifier(classnames, templates, model):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates]
            texts = clip.tokenize(texts).cuda()
            class_embeddings = model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights.t()


def _refine_cams(ref_mod, images, cams, valid_key):
    images = images.unsqueeze(0)
    cams = cams.unsqueeze(0)
    refined_cams = ref_mod(images.float(), cams.float())
    refined_label = refined_cams.argmax(dim=1)
    refined_label = valid_key[refined_label]
    return refined_label.squeeze(0)


def dino_ft_process(input_ft, bs):
    q_k = F.normalize(input_ft.flatten(2, 3), dim=1)
    similarity = torch.einsum("b c m, b c n -> b m n", q_k, q_k)
    similarity = (similarity - torch.mean(similarity) * 1.2) * 3.0
    similarity = similarity - torch.mean(similarity)
    similarity[similarity < 0.0] = float("-inf")
    mask = similarity.to(q_k.dtype).unsqueeze(1).repeat(1, 16, 1, 1)
    mask = mask.reshape(bs * 16, mask.shape[2], mask.shape[3])
    dino_aff_b = F.softmax(mask, dim=-1)
    dino_aff_b = dino_aff_b.reshape(bs, 16, dino_aff_b.size(1), dino_aff_b.size(2))
    dino_aff_b = torch.mean(dino_aff_b, dim=1)
    return dino_aff_b


class DFA(nn.Module):
    def __init__(
        self,
        num_classes=None,
        clip_model=None,
        embedding_dim=512,
        in_channels=512,
        dataset_root_path=None,
        device="cuda",
        freq_mask_ratio=0.25,
        ot_cam_weight=0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.encoder, _ = clip.load(clip_model, device=device)
        self.encoder2, _ = clip2.load(clip_model, device=device)
        for name, param in self.encoder.named_parameters():
            if "11" not in name:
                param.requires_grad = False
        for _, param_clip2 in self.encoder2.named_parameters():
            param_clip2.requires_grad = False
        self.in_channels = in_channels
        self.dino = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14_reg")
        self.dino.blocks[-1].attn.qkv.register_forward_hook(self.get_self_attention)
        for _, param_dino in self.dino.named_parameters():
            param_dino.requires_grad = False
        self.dino_proj = MLP_Conv(
            input_dim=self.in_channels[0], embed_dim=self.embedding_dim
        )
        self.clip_proj = MLP_Conv(
            input_dim=self.in_channels[0], embed_dim=self.embedding_dim
        )
        self.layer = nn.Linear(512, 768)
        self.decoder = DecoderTransformer(
            width=self.embedding_dim, layers=3, heads=8, output_dim=self.num_classes
        )
        affinity_layers = self.encoder.visual.transformer.layers - 1
        self.low_affinity_mlp = AffinityMLP(affinity_layers)
        self.high_affinity_mlp = AffinityMLP(affinity_layers)
        self.freq_mask_ratio = freq_mask_ratio
        self.ot_cam_weight = ot_cam_weight
        self.bg_text_features = zeroshot_classifier(
            BACKGROUND_CATEGORY, ["a clean origami {}."], self.encoder
        )
        self.fg_text_features = zeroshot_classifier(
            new_class_names, ["a clean origami {}."], self.encoder
        )
        self.target_layers = [self.encoder.visual.transformer.resblocks[-1].ln_1]
        self.grad_cam = GradCAM(
            model=self.encoder,
            target_layers=self.target_layers,
            reshape_transform=reshape_transform,
        )
        self.root_path = os.path.join(dataset_root_path, "SegmentationClassAug")
        self.cam_bg_thres = 1
        self.encoder.eval()
        self.dino.eval()
        self.par = PAR(num_iter=20, dilations=[1, 2, 4, 8, 12, 24]).cuda()
        self.iter_num = 0
        self.require_all_fts = True
        self.scale = 48 ** (-0.5)
        self.feats = {}

    def get_self_attention(self, module, input, output):
        self.feats["self_attn"] = output

    def get_param_groups(self):
        param_groups = [[], [], [], []]
        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.dino_proj.parameters()):
            param_groups[3].append(param)
        for param in list(self.clip_proj.parameters()):
            param_groups[3].append(param)
        param_groups[3].extend(self.low_affinity_mlp.parameters())
        param_groups[3].extend(self.high_affinity_mlp.parameters())
        return param_groups

    def forward(
        self,
        img,
        img_dino,
        img_names="2007_000032",
        mode="train",
        return_frequency=False,
    ):
        cam_list = []
        cam_list_dino = []
        b, c, h, w = img.shape
        self.encoder.eval()
        self.dino.eval()
        self.encoder2.eval()
        self.iter_num += 1
        with torch.no_grad():
            fts_all, attn_weight_list, high_attn_weight_list, ft_last = (
                generate_clip_fts(
                    img, self.encoder, require_all_fts=True, return_high_aff=True
                )
            )
            attn_weight_last, clip_heads_attn = generate_clip_fts_2(img, self.encoder2)
        with torch.no_grad():
            h2, w2 = (h // 14 * 14, w // 14 * 14)
            dino_img = F.interpolate(
                img, size=(h2, w2), mode="bilinear", align_corners=False
            )
            dino_tokens = self.dino.forward_features(dino_img)["x_norm_patchtokens"]
            ex_feats = dino_tokens.clone()
            ex_feats = ex_feats.transpose(1, 2).reshape(b, 768, h2 // 14, w2 // 14)
            ex_feats = F.interpolate(
                ex_feats, size=(h // 16, w // 16), mode="bilinear", align_corners=False
            )
            dino_last_fts_similarity = dino_ft_process(ex_feats, b)
            dino_qkv = (
                self.feats["self_attn"]
                .reshape(b, h2 // 14 * (w2 // 14) + 5, 3, 16, 768 // 16)
                .permute(2, 0, 3, 1, 4)
            )
            dino_q, dino_k, dino_v = (
                dino_qkv[0][:, :, 5:] * self.scale,
                dino_qkv[1][:, :, 5:],
                dino_qkv[2][:, :, 5:],
            )
            dino_qk_attn = dino_q @ dino_k.transpose(-2, -1)
            dino_heads_fts = dino_qk_attn @ dino_v
            dino_heads_fts = dino_heads_fts.view(b, 16, h2 // 14, w2 // 14, 48)
            dino_heads_fts = F.interpolate(
                dino_heads_fts.view(b * 16, h2 // 14, w2 // 14, 48).permute(0, 3, 1, 2),
                size=(h // 16, w // 16),
                mode="bilinear",
                align_corners=False,
            )
            dino_heads_fts = (
                dino_heads_fts.permute(0, 2, 3, 1)
                .view(b * 16, h // 16, w // 16, 48)
                .permute(0, 3, 1, 2)
            )
            q_k = F.normalize(dino_heads_fts.flatten(2, 3), dim=1)
            heads_fts_similarity = torch.einsum("b c m, b c n -> b m n", q_k, q_k)
            dino_heads_fts_similarity = (
                heads_fts_similarity
                - heads_fts_similarity.mean(dim=(1, 2), keepdim=True)
            )
            dino_heads_fts_similarity[dino_heads_fts_similarity < 0.0] = 0
            dino_heads_fts_similarity = dino_heads_fts_similarity.reshape(
                b,
                16,
                dino_heads_fts_similarity.size(1),
                dino_heads_fts_similarity.size(2),
            )
            dino_token_channel = dino_tokens.size(-1)
            dino_tokens = dino_tokens.permute(0, 2, 1)
            dino_tokens = dino_tokens.reshape(b, dino_token_channel, h2 // 14, w2 // 14)
            fts_all_stack = torch.stack(fts_all, dim=0)
            attn_weight_stack = torch.stack(attn_weight_list, dim=0).permute(1, 0, 2, 3)
        low_patch_affinity = self.low_affinity_mlp(attn_weight_stack[:, :, 1:, 1:])
        high_attn_weight_stack = torch.stack(high_attn_weight_list, dim=0).permute(
            1, 0, 2, 3
        )
        high_patch_affinity = self.high_affinity_mlp(
            high_attn_weight_stack[:, :, 1:, 1:]
        )
        if self.require_all_fts == True:
            cam_fts_all = fts_all_stack[-1].unsqueeze(0).permute(2, 1, 0, 3)
        else:
            cam_fts_all = fts_all_stack.permute(2, 1, 0, 3)
        cam_fts_all1 = cam_fts_all[:, 1:, ...].squeeze(2)
        ft_last = ft_last[:, 1:, ...]
        img_tokens_channel = ft_last.size(-1)
        ft_last = ft_last.permute(0, 2, 1).reshape(
            b, img_tokens_channel, h // 16, w // 16
        )
        fg_fat = self.layer(self.fg_text_features)
        bg_fat = self.layer(self.bg_text_features)
        dino_fts = self.dino_proj(dino_tokens)
        dino_fts = F.interpolate(
            dino_fts, size=(h // 16, w // 16), mode="bilinear", align_corners=False
        )
        fts = self.clip_proj(ft_last)
        attn_fts = fts.clone()
        attn_fts_dino = dino_fts.clone()
        _, _, fts_h, fts_w = fts.shape
        fts_dino_clip = torch.cat((attn_fts, attn_fts_dino), dim=1)
        attn_fts = fts_dino_clip
        decoder_low_fts, decoder_high_fts = split_decoder_frequency(
            attn_fts.detach(), self.freq_mask_ratio
        )
        seg, _ = self.decoder(fts)
        seg_dino, _ = self.decoder(dino_fts)
        seg_all = (seg_dino + seg) / 2
        seg_cam = seg_all.clone()
        seg_cam = seg_cam[:, 1:, :, :]
        seg_cam1 = multi_scale_cam(seg_cam)
        f_b, f_c, f_h, f_w = attn_fts.shape
        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h * f_w)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = torch.sigmoid(attn_pred)
        for i, img_name in enumerate(img_names):
            img_path = os.path.join(self.root_path, str(img_name) + ".png")
            img_i = img[i]
            cam_fts = cam_fts_all[i]
            cam_attn = attn_weight_stack[i]
            clip_attn_last = attn_weight_last[i]
            heads_attn_clip = clip_heads_attn[i]
            seg_attn = attn_pred.unsqueeze(0)[:, i, :, :]
            dino_aff = dino_last_fts_similarity[i]
            dino_heads = dino_heads_fts_similarity[i]
            if self.iter_num > 15000 or mode == "val":
                require_seg_trans = True
            else:
                require_seg_trans = False
            cam_refined_list, cam_refined_list_dino, keys, w, h = (
                perform_single_voc_cam(
                    img_path,
                    img_i,
                    cam_fts,
                    cam_attn,
                    clip_attn_last,
                    heads_attn_clip,
                    dino_heads,
                    dino_aff,
                    seg_attn,
                    seg_all[i],
                    self.bg_text_features,
                    self.fg_text_features,
                    self.grad_cam,
                    mode=mode,
                    require_seg_trans=require_seg_trans,
                    low_frequency_affinity=low_patch_affinity[i],
                    high_frequency_affinity=high_patch_affinity[i],
                    ot_cam_weight=self.ot_cam_weight,
                )
            )
            cam_dict = generate_cam_label(cam_refined_list, keys, w, h)
            cams = cam_dict["refined_cam"].cuda()
            bg_score = torch.pow(
                1 - torch.max(cams, dim=0, keepdims=True)[0], self.cam_bg_thres
            ).cuda()
            cams = torch.cat([bg_score, cams], dim=0).cuda()
            valid_key = np.pad(cam_dict["keys"] + 1, (1, 0), mode="constant")
            valid_key = torch.from_numpy(valid_key).cuda()
            cam_dict_dino = generate_cam_label(cam_refined_list_dino, keys, w, h)
            cams_dino = cam_dict_dino["refined_cam"].cuda()
            bg_score_dino = torch.pow(
                1 - torch.max(cams_dino, dim=0, keepdims=True)[0], self.cam_bg_thres
            ).cuda()
            cams_dino = torch.cat([bg_score_dino, cams_dino], dim=0).cuda()
            with torch.no_grad():
                cam_labels = _refine_cams(self.par, img[i], cams, valid_key)
                cam_labels_dino = _refine_cams(self.par, img[i], cams_dino, valid_key)
            cam_list.append(cam_labels)
            cam_list_dino.append(cam_labels_dino)
        all_cam_labels = torch.stack(cam_list, dim=0)
        all_cams_labels_dino = torch.stack(cam_list_dino, dim=0)
        outputs = (
            seg,
            seg_dino,
            seg_all,
            all_cam_labels,
            attn_pred,
            all_cams_labels_dino,
            seg_cam1,
            fg_fat,
            bg_fat,
            cam_fts_all1,
        )
        if return_frequency:
            return outputs + (
                low_patch_affinity,
                high_patch_affinity,
                decoder_low_fts,
                decoder_high_fts,
            )
        return outputs
