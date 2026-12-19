import os
import argparse
import datetime
import logging
import random
import sys

sys.path.append(".")
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datasets import voc
from utils.losses import get_aff_loss, CRELoss_neg, DenseEnergyLoss, get_energy_loss
from utils import evaluate
from utils.meter import AverageMeter
from utils.camutils import cams_to_affinity_label, cam_to_label
from utils.optimizer import PolyWarmupAdamW
from DFA_model.dfa import DFA
from DFA_model.frequency import (
    get_low_freq_alignment_loss,
    get_high_freq_rectification_loss,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--config", default="configs/voc_attn_reg.yaml", type=str, help="config"
)
parser.add_argument("--seg_detach", action="store_true", help="detach seg")
parser.add_argument("--work_dir", default=None, type=str, help="work_dir")
parser.add_argument("--radius", default=8, type=int, help="radius")
parser.add_argument("--crop_size", default=320, type=int, help="crop_size")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_logger(filename="test.log"):
    logFormatter = logging.Formatter(
        "%(asctime)s - %(filename)s - %(levelname)s: %(message)s"
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fHandler = logging.FileHandler(filename, mode="w")
    fHandler.setFormatter(logFormatter)
    logger.addHandler(fHandler)
    cHandler = logging.StreamHandler()
    cHandler.setFormatter(logFormatter)
    logger.addHandler(cHandler)


def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now()
    time_now = time_now.replace(microsecond=0)
    scale = (total_iter - cur_iter) / float(cur_iter)
    delta = time_now - time0
    eta = delta * scale
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return (str(delta), str(eta))


def validate(model=None, data_loader=None, cfg=None):
    model.eval()
    preds, gts, cams, aff_gts = ([], [], [], [])
    num = 1
    seg_hist = np.zeros((21, 21))
    cam_hist = np.zeros((21, 21))
    for _, data in tqdm(
        enumerate(data_loader), total=len(data_loader), ncols=100, ascii=" >="
    ):
        name, inputs, labels, cls_label, inputs_dino = data
        inputs = inputs.cuda()
        inputs_dino = inputs_dino.cuda()
        labels = labels.cuda()
        (
            segs,
            segs_dino,
            segs_all,
            cam,
            attn_loss,
            _,
            seg_cam1,
            fg_fat,
            bg_fat,
            cam_fts_all1,
        ) = model(inputs, inputs_dino, name, "val")
        resized_clip_segs = F.interpolate(
            segs, size=labels.shape[1:], mode="bilinear", align_corners=False
        )
        resized_dino_segs = F.interpolate(
            segs_dino, size=labels.shape[1:], mode="bilinear", align_corners=False
        )
        resized_segs = (resized_dino_segs + resized_clip_segs) / 2
        preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
        cams += list(cam.cpu().numpy().astype(np.int16))
        gts += list(labels.cpu().numpy().astype(np.int16))
        num += 1
        if num % 1000 == 0:
            seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist)
            cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist)
            preds, gts, cams, aff_gts = ([], [], [], [])
    seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist)
    cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist)
    model.train()
    return (seg_score, cam_score)


def get_seg_loss(pred, label, ignore_index=255):
    bg_label = label.clone()
    bg_label[label != 0] = ignore_index
    bg_loss = F.cross_entropy(
        pred, bg_label.type(torch.long), ignore_index=ignore_index
    )
    fg_label = label.clone()
    fg_label[label == 0] = ignore_index
    fg_loss = F.cross_entropy(
        pred, fg_label.type(torch.long), ignore_index=ignore_index
    )
    return (bg_loss + fg_loss) * 0.5


def dice_loss(pred, target, smooth=1e-06):
    pred_probs = F.softmax(pred, dim=1)
    num_classes = pred_probs.shape[1]
    target_one_hot = (
        F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    )
    intersection = torch.sum(pred_probs * target_one_hot, dim=(2, 3))
    union = torch.sum(pred_probs, dim=(2, 3)) + torch.sum(target_one_hot, dim=(2, 3))
    dice_score = (2.0 * intersection + smooth) / (union + smooth)
    dice_loss = 1.0 - dice_score.mean()
    return dice_loss


def get_mask_by_radius(h=20, w=20, radius=8):
    hw = h * w
    mask = np.zeros((hw, hw))
    for i in range(hw):
        _h = i // w
        _w = i % w
        _h0 = max(0, _h - radius)
        _h1 = min(h, _h + radius + 1)
        _w0 = max(0, _w - radius)
        _w1 = min(w, _w + radius + 1)
        for i1 in range(_h0, _h1):
            for i2 in range(_w0, _w1):
                _i2 = i1 * w + i2
                mask[i, _i2] = 1
                mask[_i2, i] = 1
    return mask


def train(cfg):
    num_workers = 10
    time0 = datetime.datetime.now()
    time0 = time0.replace(microsecond=0)
    train_dataset = voc.VOC12ClsDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split=cfg.train.split,
        stage="train",
        aug=True,
        resize_range=cfg.dataset.resize_range,
        rescale_range=cfg.dataset.rescale_range,
        crop_size_clip=cfg.dataset.crop_size,
        img_fliplr=True,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )
    val_dataset = voc.VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split=cfg.val.split,
        stage="train",
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.samples_per_gpu,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    dfa_model = DFA(
        num_classes=cfg.dataset.num_classes,
        clip_model=cfg.clip_init.clip_pretrain_path,
        embedding_dim=cfg.clip_init.embedding_dim,
        in_channels=cfg.clip_init.in_channels,
        dataset_root_path=cfg.dataset.root_dir,
        device="cuda",
        freq_mask_ratio=cfg.frequency.mask_ratio,
        ot_cam_weight=cfg.frequency.ot_cam_weight,
    )
    logging.info("\nNetwork config: \n%s" % dfa_model)
    param_groups = dfa_model.get_param_groups()
    dfa_model.cuda()
    mask_size = int(cfg.dataset.crop_size // 16)
    attn_mask = get_mask_by_radius(h=mask_size, w=mask_size, radius=args.radius)
    writer = SummaryWriter(cfg.work_dir.tb_logger_dir)
    optimizer = PolyWarmupAdamW(
        params=[
            {
                "params": param_groups[0],
                "lr": cfg.optimizer.learning_rate,
                "weight_decay": cfg.optimizer.weight_decay,
            },
            {"params": param_groups[1], "lr": 0.0, "weight_decay": 0.0},
            {
                "params": param_groups[2],
                "lr": cfg.optimizer.learning_rate * 10,
                "weight_decay": cfg.optimizer.weight_decay,
            },
            {
                "params": param_groups[3],
                "lr": cfg.optimizer.learning_rate * 10,
                "weight_decay": cfg.optimizer.weight_decay,
            },
        ],
        lr=cfg.optimizer.learning_rate,
        weight_decay=cfg.optimizer.weight_decay,
        betas=cfg.optimizer.betas,
        warmup_iter=cfg.scheduler.warmup_iter,
        max_iter=cfg.train.max_iters,
        warmup_ratio=cfg.scheduler.warmup_ratio,
        power=cfg.scheduler.power,
    )
    logging.info("\nOptimizer: \n%s" % optimizer)
    train_loader_iter = iter(train_loader)
    avg_meter = AverageMeter()
    for n_iter in range(cfg.train.max_iters):
        try:
            img_name, inputs, cls_labels, img_box, inputs_dino, img_box_dino = next(
                train_loader_iter
            )
        except:
            train_loader_iter = iter(train_loader)
            img_name, inputs, cls_labels, img_box, inputs_dino, img_box_dino = next(
                train_loader_iter
            )
        cls_labels = cls_labels.cuda()
        (
            segs,
            segs_dino,
            segs_all,
            cam,
            attn_pred,
            cam_dino,
            seg_cam1,
            fg_fat,
            bg_fat,
            cam_fts_all1,
            low_affinity,
            high_affinity,
            decoder_low_fts,
            decoder_high_fts,
        ) = dfa_model(
            inputs.cuda(), inputs_dino.cuda(), img_name, return_frequency=True
        )
        pseudo_label = cam
        pseudo_label_dino = cam_dino
        _, pseudo_label_cle = cam_to_label(
            seg_cam1.detach(),
            cls_label=cls_labels,
            img_box=img_box,
            ignore_mid=True,
            bkg_thre=0.5,
            high_thre=0.7,
            low_thre=0.25,
            ignore_index=255,
        )
        mask_cle = pseudo_label_cle
        CLE_loss = CRELoss_neg(temp=0.5).cuda()
        cle_loss = CLE_loss(fg_fat, bg_fat, cam_fts_all1, mask_cle, cls_labels)
        loss_layer = DenseEnergyLoss(
            weight=1e-07, sigma_rgb=15, sigma_xy=100, scale_factor=0.5
        )
        segs = F.interpolate(
            segs, size=pseudo_label.shape[1:], mode="bilinear", align_corners=False
        )
        segs_dino = F.interpolate(
            segs_dino, size=pseudo_label.shape[1:], mode="bilinear", align_corners=False
        )
        segs_all = (segs + segs_dino) / 2
        reg_loss = get_energy_loss(
            img=inputs,
            logit=segs_all,
            label=pseudo_label,
            img_box=None,
            loss_layer=loss_layer,
        )
        fts_cam = cam.clone()
        aff_label = cams_to_affinity_label(
            fts_cam, mask=attn_mask, ignore_index=cfg.dataset.ignore_index
        )
        attn_loss, pos_count, neg_count = get_aff_loss(attn_pred, aff_label)
        seg_loss = get_seg_loss(
            segs_all,
            pseudo_label.type(torch.long),
            ignore_index=cfg.dataset.ignore_index,
        )
        clip_pseudo_label = segs.argmax(dim=1)
        dino_pseudo_label = segs_dino.argmax(dim=1)
        ce_dino_to_clip = get_seg_loss(
            segs,
            dino_pseudo_label.type(torch.long),
            ignore_index=cfg.dataset.ignore_index,
        )
        ce_clip_to_dino = get_seg_loss(
            segs_dino,
            clip_pseudo_label.type(torch.long),
            ignore_index=cfg.dataset.ignore_index,
        )
        dino_sup_loss = get_seg_loss(
            segs_dino,
            pseudo_label_dino.type(torch.long),
            ignore_index=cfg.dataset.ignore_index,
        )
        seg_loss_dice = dice_loss(segs_all, pseudo_label)
        low_freq_loss = get_low_freq_alignment_loss(low_affinity, decoder_low_fts)
        high_freq_loss = get_high_freq_rectification_loss(
            high_affinity,
            decoder_high_fts,
            pseudo_label,
            ignore_index=cfg.dataset.ignore_index,
        )
        loss = (
            1 * seg_loss
            + 0.1 * attn_loss
            + 0.1 * (ce_dino_to_clip + ce_clip_to_dino)
            + seg_loss_dice
            + dino_sup_loss * 0.1
            + cle_loss * 1
        )
        loss = (
            loss
            + cfg.frequency.alignment_weight * low_freq_loss
            + cfg.frequency.rectification_weight * high_freq_loss
        )
        avg_meter.add({"seg_loss": seg_loss.item(), "attn_loss": attn_loss.item()})
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (n_iter + 1) % cfg.train.log_iters == 0:
            delta, eta = cal_eta(time0, n_iter + 1, cfg.train.max_iters)
            cur_lr = optimizer.param_groups[0]["lr"]
            preds = torch.argmax(segs, dim=1).cpu().numpy().astype(np.int16)
            gts = pseudo_label.cpu().numpy().astype(np.int16)
            seg_mAcc = (preds == gts).sum() / preds.size
            logging.info(
                "Iter: %d; Elasped: %s; ETA: %s; LR: %.3e;, pseudo_seg_loss: %.4f, attn_loss: %.4f, pseudo_seg_mAcc: %.4f"
                % (
                    n_iter + 1,
                    delta,
                    eta,
                    cur_lr,
                    avg_meter.pop("seg_loss"),
                    avg_meter.pop("attn_loss"),
                    seg_mAcc,
                )
            )
            logging.info(
                "low_freq_loss: %.6f; high_freq_loss: %.6f",
                low_freq_loss.item(),
                high_freq_loss.item(),
            )
            writer.add_scalars(
                "train/loss",
                {
                    "seg_loss": seg_loss.item(),
                    "attn_loss": attn_loss.item(),
                    "low_freq_loss": low_freq_loss.item(),
                    "high_freq_loss": high_freq_loss.item(),
                },
                global_step=n_iter,
            )
        if (n_iter + 1) % cfg.train.eval_iters == 0:
            ckpt_name = os.path.join(
                cfg.work_dir.ckpt_dir, "DFA_model_iter_%d.pth" % (n_iter + 1)
            )
            logging.info("Validating...")
            if n_iter + 1 > 26000:
                torch.save(dfa_model.state_dict(), ckpt_name)
            seg_score, cam_score = validate(
                model=dfa_model, data_loader=val_loader, cfg=cfg
            )
            logging.info("cams score:")
            logging.info(cam_score)
            logging.info("segs score:")
            logging.info(seg_score)
    return True


if __name__ == "__main__":
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.dataset.crop_size = args.crop_size
    if args.work_dir is not None:
        cfg.work_dir.dir = args.work_dir
    timestamp = "{0:%Y-%m-%d-%H-%M}".format(datetime.datetime.now())
    cfg.work_dir.ckpt_dir = os.path.join(
        cfg.work_dir.dir, cfg.work_dir.ckpt_dir, timestamp
    )
    cfg.work_dir.pred_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.pred_dir)
    cfg.work_dir.tb_logger_dir = os.path.join(
        cfg.work_dir.dir, cfg.work_dir.tb_logger_dir, timestamp
    )
    os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.tb_logger_dir, exist_ok=True)
    setup_logger(filename=os.path.join(cfg.work_dir.dir, timestamp + ".log"))
    logging.info("\nargs: %s" % args)
    logging.info("\nconfigs: %s" % cfg)
    setup_seed(1)
    train(cfg=cfg)
