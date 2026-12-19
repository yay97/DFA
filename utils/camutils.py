import torch
import torch.nn.functional as F


def cam_to_label(
    cam,
    cls_label,
    img_box=None,
    bkg_thre=None,
    high_thre=None,
    low_thre=None,
    ignore_mid=False,
    ignore_index=None,
):
    b, c, h, w = cam.shape
    cls_label_rep = cls_label.unsqueeze(-1).unsqueeze(-1).repeat([1, 1, h, w])
    valid_cam = cls_label_rep * cam
    cam_value, _pseudo_label = valid_cam.max(dim=1, keepdim=False)
    _pseudo_label += 1
    if ignore_mid:
        _pseudo_label[cam_value <= high_thre] = ignore_index
        _pseudo_label[cam_value <= low_thre] = 0
    else:
        _pseudo_label[cam_value <= bkg_thre] = 0
    if img_box is not None:
        pseudo_label = torch.ones_like(_pseudo_label) * ignore_index
        for idx, coord in enumerate(img_box):
            pseudo_label[idx, coord[0] : coord[1], coord[2] : coord[3]] = _pseudo_label[
                idx, coord[0] : coord[1], coord[2] : coord[3]
            ]
    else:
        pseudo_label = _pseudo_label
    return (valid_cam, pseudo_label)


def cams_to_affinity_label(cam_label, mask=None, ignore_index=255):
    b, h, w = cam_label.shape
    cam_label_resized = F.interpolate(
        cam_label.unsqueeze(1).type(torch.float32),
        size=[h // 16, w // 16],
        mode="nearest",
    )
    _cam_label = cam_label_resized.reshape(b, 1, -1)
    _cam_label_rep = _cam_label.repeat([1, _cam_label.shape[-1], 1])
    _cam_label_rep_t = _cam_label_rep.permute(0, 2, 1)
    aff_label = (_cam_label_rep == _cam_label_rep_t).type(torch.long)
    for i in range(b):
        if mask is not None:
            aff_label[i, mask == 0] = ignore_index
        aff_label[i, :, _cam_label_rep[i, 0, :] == ignore_index] = ignore_index
        aff_label[i, _cam_label_rep[i, 0, :] == ignore_index, :] = ignore_index
    return aff_label
