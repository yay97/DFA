# Frequency-Aware Affinity for Weakly Supervised Semantic Segmentation

Code for **Frequency-Aware Affinity for Weakly Supervised Semantic Segmentation (CVPR 2026)**.

**Ziqian Yang, Xianglin Qiu, Xinqiao Zhao, Xiaolei Wang, Quan Zhang, and Jimin Xiao**

Our **Dual Frequency-Aware (DFA)** framework combines low-frequency alignment, high-frequency rectification, and frequency-guided CAM generation for weakly supervised semantic segmentation.

[![Overview of the DFA framework](assets/dfa_framework.png)](method.pdf)

*Overview of the DFA framework. Click the figure to view the PDF.*

## Preparation

### Environment

```bash
conda create -n dfa python=3.8
conda activate dfa
```

Install PyTorch and torchvision for your CUDA environment, then run:

```bash
python -m pip install "pip<24.1"
python -m pip install -r requirements.txt
```

### Data and pretrained weights

- Prepare PASCAL VOC 2012 with `SegmentationClassAug`. Image lists are provided in `datasets/voc/`.
- Download [CLIP ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) and place it at `pretrained/ViT-B-16.pt`.
- Set `dataset.root_dir`, `dataset.name_list_dir`, and `clip_init.clip_pretrain_path` in `configs/voc_attn_reg.yaml`.

The DINOv2 ViT-B/14 register backbone is loaded through PyTorch Hub on first use.

For standard VOC validation, set `val.split` to `val` in `configs/voc_attn_reg.yaml`.

## Training (PASCAL VOC 2012)

The DFA training entry is `train_voc.py`. Run from the repository root:

```bash
python train_voc.py --config configs/voc_attn_reg.yaml
```

Checkpoints are saved as `DFA_model_iter_<iteration>.pth` under the configured work directory.

## Inference

```bash
python eval_voc.py --config configs/voc_attn_reg.yaml --model_path path/to/DFA_model_iter_40000.pth --eval_set val
```

## Citation

```bibtex
@inproceedings{yang2026frequency,
  title     = {Frequency-Aware Affinity for Weakly Supervised Semantic Segmentation},
  author    = {Yang, Ziqian and Qiu, Xianglin and Zhao, Xinqiao and Wang, Xiaolei and Zhang, Quan and Xiao, Jimin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026},
  pages     = {20468--20477}
}
```

## Acknowledgments

Our code builds on [WeCLIP](https://github.com/zbf1991/WeCLIP), [CLIP-ES](https://github.com/linyq2117/CLIP-ES), [AFA](https://github.com/rulixiang/afa), and [FDAM](https://github.com/Linwei-Chen/FDAM). We thank the authors for sharing their work.
