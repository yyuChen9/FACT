<h2 align="center">
  FACT: Fuzzy Alignment with Comorbidity Topology for<br/>Reliable Multi-Label Medical Image Diagnosis
</h2>

<h3 align="center">ICML 2026</h3>

<div align="center">
  Yingyu Chen,&nbsp;
  Yongqiang Huang,&nbsp;
  Yang Qin,&nbsp;
  Ziyuan Yang,&nbsp;
  Lang Yuan,&nbsp;
  Maosong Ran,&nbsp;
  Yi Zhang
</div>

&nbsp;

<div align="center">
  <a href="paper/ICML2026_FACT_CR.pdf">
    <img src="https://img.shields.io/badge/Paper-PDF-deepgreen" alt="Paper PDF">
  </a>
  <a href="https://icml.cc/virtual/2026/poster/63862">
    <img src="https://img.shields.io/badge/Page-ICML%202026-9cf" alt="ICML page">
  </a>
  <a href="data/data_process.ipynb">
    <img src="https://img.shields.io/badge/Data-ODIR%20Example-blue" alt="ODIR preprocessing">
  </a>
  <img src="https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c" alt="PyTorch">
</div>

&nbsp;

This repository provides the official PyTorch implementation of **FACT**, a multi-label medical image diagnosis framework that aligns visual evidence with fuzzy label semantics while explicitly modeling comorbidity topology. FACT combines a visual primitive space, label-relation reasoning, sigmoid attention, and fuzzy-set supervision for reliable diagnosis under label ambiguity and co-occurrence.


## Get Started

### 1. Clone the repository

Clone this repository and enter its root directory.

### 2. Set up the environment

Python 3.8+ and a CUDA-enabled PyTorch installation are recommended.

```bash
pip install torch torchvision
pip install numpy pillow scikit-learn tqdm pandas openpyxl
```

Optional dependencies:

```bash
# Experiment tracking
pip install wandb

# Disease-name encoding
pip install git+https://github.com/openai/CLIP.git
```

## Data

Raw medical images are not distributed with this repository. Fixed train/validation splits and medical priors are provided under `data/`.

We use the lightweight, publicly available ODIR-5K dataset as an easy-to-follow preprocessing example. See [data/README.md](data/README.md) and run [data/data_process.ipynb](data/data_process.ipynb) to:

1. crop black borders from fundus images;
2. clean and validate the official annotations;
3. generate patient-level multi-label targets;
4. construct the label correlation matrix; and
5. generate L2-normalized CLIP disease embeddings.

The ODIR class order is `N, D, G, C, A, H, M, O`, corresponding to normal, diabetes, glaucoma, cataract, AMD, hypertension, myopia, and other diseases/abnormalities.

The ODIR loader supports both directory conventions:

```text
ODIR/image/ + ODIR/label/
ODIR/images/ + ODIR/labels/
```

## Training

Run the ICML paper model:

```bash
python train_FACT.py \
  --dataset ODIR \
  --data-root /path/to/datasets \
  --metadata-root ./data \
  --backbone resnet50 \
  --alpha 1.0 \
  --gamma 1.0 \
  --output-dir ./checkpoints
```

The paths have distinct responsibilities:

- `--data-root` points to the user-managed datasets directory containing raw images and generated labels. In the example above, ODIR samples are read from `/path/to/datasets/ODIR/`.
- `--metadata-root` points to repository metadata containing `train.list`, `val.list`, the label correlation matrix, and normalized text embeddings. ODIR metadata is read from `./data/ODIR/`.
- `--output-dir` stores checkpoints, predictions, loss curves, and logs.

Useful options:

| Option | Description | Default |
| :--- | :--- | :---: |
| `--data-root` | Parent directory of user-managed datasets | `./datasets` |
| `--metadata-root` | Parent directory of splits and medical priors | `./data` |
| `--output-dir` | Checkpoint and log directory | `./checkpoints` |
| `--alpha` | Weight of set loss in fuzzy loss | `1.0` |
| `--gamma` | Weight of commitment loss | `1.0` |
| `--tau` | Temperature of Gaussian membership | `0.5` |
| `--num_vps_bases` | Number of visual primitive bases | `128` |
| `--dim_feedforward` | Shared feature dimension | `512` |
| `--wandb` | Enable Weights & Biases logging | disabled |

Run `python train_FACT.py --help` for all options.

## Repository Structure

```text
FACT/
├── data/                   # Fixed splits, priors, and ODIR example
├── dataloaders/            # Dataset adapters and transforms
├── networks/FACTNet.py     # FACT model
├── paper/                  # Camera-ready ICML paper
├── utils/                  # Fuzzy losses and evaluation metrics
└── train_FACT.py           # Unified training entry point
```

## BibTeX

```bibtex
@inproceedings{chen2026fact,
  title     = {{FACT}: Fuzzy Alignment with Comorbidity Topology for Reliable Multi-Label Medical Image Diagnosis},
  author    = {Chen, Yingyu and Huang, Yongqiang and Qin, Yang and Yang, Ziyuan and Yuan, Lang and Ran, Maosong and Zhang, Yi},
  booktitle = {Proceedings of the Forty-third International Conference on Machine Learning},
  year      = {2026}
}
```
