# Data preparation

This directory contains the fixed train/validation splits and medical priors used by FACT. Raw medical images are not distributed with the code.

We provide ODIR-5K as a lightweight, publicly available example of the complete preprocessing workflow. It is intended as an easy-to-follow reference for adapting other multi-label medical datasets to FACT. The example annotation file is included at:

```text
data/ODIR/ODIR-5K_Training_Annotations(Updated)_V2.xlsx
```

To follow the example:

1. Download the official ODIR-5K training images.
2. Place the unmodified fundus images in `data/ODIR/raw_images/`.
3. Run `data/data_process.ipynb`. It crops black image borders into `data/ODIR/images/`, cleans and validates annotations, generates `data/ODIR/labels/{ID}.npz`, builds the class correlation matrix, and encodes the disease names with CLIP.

The notebook uses the official eight-label order: `N, D, G, C, A, H, M, O`. The corresponding disease names are normal, diabetes, glaucoma, cataract, AMD, hypertension, myopia, and other diseases/abnormalities. CLIP embeddings are L2-normalized and saved to `ODIR_Text_norm.npz`.

The notebook requires `numpy`, `pandas`, `Pillow`, `openpyxl`, `torch`, and [OpenAI CLIP](https://github.com/openai/CLIP).
