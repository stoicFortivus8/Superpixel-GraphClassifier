# Superpixel-GraphClassifier

**Goal:** Convert images into superpixel adjacency graphs (via SLIC), extract region-level features
(Lab color, LBP texture, geometry), and train a GNN (GCN/GIN) for image classification.

**Pipeline:** SLIC superpixels → region features → adjacency graph → GCN/GIN → global pooling → classification.

**Datasets:** Intel Image Classification, EuroSAT, OpenImages subset, UCMerced Land Use.
Includes a toy 2-class blobs dataset for smoke tests.

**Expected:** Macro-F1 ≈ 0.80–0.88 on small datasets, ~2× faster CPU inference vs ResNet18, robust under 10% label noise.

## Quickstart
```bash
# (1) Create & activate a venv (recommended)
python -m venv .venv && . .venv/bin/activate  # on Windows: .venv\Scripts\activate

# (2) Install deps
pip install -r requirements.txt

# (3) Run TOY config
python run.py --config configs/toy.yaml

# (4) Run REAL config (edit paths in configs/real.yaml)
python run.py --config configs/real.yaml
```

## Repo Layout
```
.
├── README.md
├── .gitignore
├── requirements.txt
├── configs
│   ├── toy.yaml
│   └── real.yaml
├── src
│   ├── features.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
└── run.py
```

## Notes
- Uses `scikit-image` for SLIC + LBP and `torch_geometric` for GNNs (GCN/GIN).
- `toy.yaml` runs a tiny procedural dataset; safe for quick verification.
- Replace dataset paths in `real.yaml` to point to Intel/EuroSAT/OpenImages/UCMerced.
