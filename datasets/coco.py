import numpy as np
from torch.utils.data import Dataset
import os
import imageio.v2 as imageio
from . import transforms
from PIL import Image


def load_img_name_list(img_name_list_path):
    img_name_list = np.loadtxt(img_name_list_path, dtype=str)
    return img_name_list


def load_cls_label_list(name_list_dir):
    return np.load(
        os.path.join(name_list_dir, "cls_labels_onehot.npy"), allow_pickle=True
    ).item()


def robust_read_image(image_name):
    image = np.asarray(imageio.imread(image_name))
    if len(image.shape) < 3:
        image = np.stack((image, image, image), axis=-1)
    return image


class CocoDataset(Dataset):
    def __init__(self, root_dir=None, name_list_dir=None, split="train", stage="train"):
        super().__init__()
        self.root_dir = root_dir
        self.stage = stage
        self.img_dir = os.path.join(root_dir, "JPEGImages")
        self.label_dir = os.path.join(root_dir, "SegmentationClass")
        self.name_list_dir = os.path.join(name_list_dir, split + ".txt")
        self.name_list = load_img_name_list(self.name_list_dir)
        if "train" in split:
            self.label_dir = os.path.join(self.label_dir, "train")
            self.img_dir = os.path.join(self.img_dir, "train")
        elif "val" in split:
            self.label_dir = os.path.join(self.label_dir, "val")
            self.img_dir = os.path.join(self.img_dir, "val")

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        _img_name = self.name_list[idx]
        img_full_name = _img_name
        img_name = os.path.join(self.img_dir, _img_name + ".jpg")
        image = robust_read_image(img_name)
        if self.stage == "train":
            _img_name = _img_name[15:]
            label_dir = os.path.join(self.label_dir, _img_name + ".png")
            label = np.asarray(Image.open(label_dir))
        elif self.stage == "val":
            _img_name = _img_name[13:]
            label_dir = os.path.join(self.label_dir, _img_name + ".png")
            label = np.asarray(Image.open(label_dir))
        elif self.stage == "test":
            label = image[:, :, 0]
        return (img_full_name, _img_name, image, label)


class CocoClsDataset(CocoDataset):
    def __init__(
        self,
        root_dir=None,
        name_list_dir=None,
        split="train",
        stage="train",
        resize_range=[512, 640],
        rescale_range=[0.5, 2.0],
        crop_size_clip=320,
        crop_size_dino=308,
        img_fliplr=True,
        ignore_index=255,
        num_classes=81,
        aug=False,
        **kwargs,
    ):
        super().__init__(root_dir, name_list_dir, split, stage)
        self.aug = aug
        self.ignore_index = ignore_index
        self.resize_range = resize_range
        self.rescale_range = rescale_range
        self.crop_size_clip = crop_size_clip
        self.crop_size_dino = crop_size_dino
        self.img_fliplr = img_fliplr
        self.num_classes = num_classes
        self.color_jittor = transforms.PhotoMetricDistortion()
        self.label_list = load_cls_label_list(name_list_dir=name_list_dir)

    def __len__(self):
        return len(self.name_list)

    def __transforms(self, image):
        img_box = None
        if self.aug:
            if self.rescale_range:
                image = transforms.random_scaling(image, scale_range=self.rescale_range)
            if self.img_fliplr:
                image = transforms.random_fliplr(image)
            if self.crop_size_clip:
                image_clip, img_box_clip, image_dino, img_box_dino = (
                    transforms.random_crop_2(
                        image,
                        crop_size_1=self.crop_size_clip,
                        crop_size_2=self.crop_size_dino,
                        mean_rgb=[0, 0, 0],
                        ignore_index=self.ignore_index,
                    )
                )
        image_clip = transforms.normalize_img(image_clip)
        image_dino = transforms.normalize_img(image_dino)
        image_clip = np.transpose(image_clip, (2, 0, 1))
        image_dino = np.transpose(image_dino, (2, 0, 1))
        return (image_clip, img_box_clip, image_dino, img_box_dino)

    @staticmethod
    def _to_onehot(label_mask, num_classes, ignore_index):
        _label = np.unique(label_mask).astype(np.int16)
        _label = _label[_label != ignore_index]
        _label = _label[_label != 0]
        label_onehot = np.zeros(shape=num_classes, dtype=np.uint8)
        label_onehot[_label] = 1
        return label_onehot

    def __getitem__(self, idx):
        img_full_name, img_name, image, _ = super().__getitem__(idx)
        image_clip, img_box_clip, image_dino, img_box_dino = self.__transforms(
            image=image
        )
        cls_label = self.label_list[img_full_name]
        if self.aug:
            return (
                img_name,
                image_clip,
                cls_label,
                img_box_clip,
                image_dino,
                img_box_dino,
            )
        else:
            return (img_name, image_clip, image_dino, cls_label)


class CocoSegDataset(CocoDataset):
    def __init__(
        self,
        root_dir=None,
        name_list_dir=None,
        split="train",
        stage="train",
        resize_range=[512, 640],
        rescale_range=[0.5, 2.0],
        crop_size_clip=512,
        crop_size_dino=504,
        img_fliplr=True,
        ignore_index=255,
        aug=False,
        **kwargs,
    ):
        super().__init__(root_dir, name_list_dir, split, stage)
        self.aug = aug
        self.ignore_index = ignore_index
        self.resize_range = resize_range
        self.rescale_range = rescale_range
        self.crop_size_clip = crop_size_clip
        self.crop_size_dino = crop_size_dino
        self.img_fliplr = img_fliplr
        self.color_jittor = transforms.PhotoMetricDistortion()
        self.label_list = load_cls_label_list(name_list_dir=name_list_dir)

    def __len__(self):
        return len(self.name_list)

    def __transforms(self, image, label):
        if self.aug:
            if self.img_fliplr:
                image, label = transforms.random_fliplr(image, label)
            image = self.color_jittor(image)
            if self.crop_size:
                image, label, img_box = transforms.random_crop(
                    image,
                    label,
                    crop_size=self.crop_size,
                    ignore_index=self.ignore_index,
                )
        image = transforms.normalize_img(image)
        image = np.transpose(image, (2, 0, 1))
        return (image, label)

    def __getitem__(self, idx):
        img_full_name, img_name, image, label = super().__getitem__(idx)
        image_dino = transforms.resize_to_multiple_of_14(image)
        image_dino, _ = self.__transforms(image=image_dino, label=label)
        image_clip, label = self.__transforms(image=image, label=label)
        cls_label = self.label_list[img_full_name]
        return (img_name, image_clip, label, cls_label, image_dino)
