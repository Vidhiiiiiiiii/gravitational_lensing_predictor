# 🔭 GravLens — Gravitational Lens Detection & Parameter Estimation

An end-to-end deep learning pipeline for detecting gravitational lenses in astronomical images and estimating their physical parameters. Since real labeled data is scarce, a physics-based synthetic image generator produces all training data from scratch — no real observations needed.

> Inspired by: [arXiv:2603.06339v2](https://arxiv.org/abs/2603.06339) — *"Enhancing Gravitational Lens Study with Deep Learning"* (Ancona-Flores, Hernández-Almada, Motta 2026)

---

## What is Gravitational Lensing?

Gravitational lensing occurs when a massive foreground galaxy bends the light from a background source, producing distorted arcs, rings, or multiple images. Detecting these is scientifically valuable but visually subtle — making it a strong ML problem.

---

## Project Structure

├── lens_simulator.py     # Synthetic image generator (SIE + Sérsic physics)

├── lens_model.py         # LensNet CNN — training + inference

├── dataset/

│   ├── lensed/           # Generated lensed images       (label = 1)

│   ├── unlensed/         # Generated non-lensed images   (label = 0)

│   └── labels.csv        # SIE parameters per image

├── lens_model.pth        # Saved model weights (after training)

└── training_stats.json   # Accuracy, ROC-AUC, loss history
---

## Physics Model (`lens_simulator.py`)

All images are ray-traced from scratch using real astrophysics:

| Component | Model |
|---|---|
| Lens mass | Singular Isothermal Ellipsoid (SIE) |
| Source galaxy | Sérsic profile (n = 0.5–4) |
| Lens galaxy light | de Vaucouleurs (Sérsic n = 4) |
| Point source (quasar) | Moffat PSF |
| Telescope optics | Gaussian PSF convolution |
| Display stretch | Log-stretch (reveals faint arcs) |

**Lensed morphologies generated:**
- `ring` — Einstein ring (near-perfect source-lens alignment)
- `arc` — partial arc (moderate offset)
- `double` — two-image SIE system
- `quad` — four-image / Einstein cross
- `quasar` — point-source double/quad

**Non-lensed morphologies generated:**
- `single` — elliptical galaxy
- `pair` — galaxy pair / interacting system
- `disc_bulge` — disc + bulge (spiral-like)

---

## Model — LensNet (`lens_model.py`)

A custom AlexNet-inspired CNN with a **shared feature extractor** and **two output heads**:
Input (64×64 grayscale)

           ↓

5× Conv Blocks (BatchNorm + ReLU + MaxPool)

           ↓

Shared FC Trunk (1024 → 512, Dropout)

          ↙ ↘

Class Head    Param Head

(lensed?)     (θ_E, μ)

**Classifier head** — binary lensed / not lensed (BCEWithLogitsLoss)

**Regression head** — predicts Einstein radius θ_E (pixels) and magnification μ (SmoothL1Loss, trained on lensed images only)

**MC-Dropout inference** — 20 stochastic forward passes give uncertainty estimates (±) on all outputs, following the paper's finding that dropout significantly improves parameter accuracy.

---

## Results (smoke test — 5 epochs, 1200 images)

| Metric | Value |
|---|---|
| Test Accuracy | **98.3%** |
| ROC-AUC | **0.999** |
| θ_E MAE | 7.4 px |
| μ MAE | 1.6× |

> Full training (30 epochs, 10 000 images) substantially improves θ_E and μ regression accuracy.

---

## Quickstart

### 1. Install dependencies
```bash
pip install torch torchvision numpy scipy Pillow scikit-learn tqdm
```

### 2. Generate synthetic dataset
```bash
python lens_simulator.py \
    --n_lensed 5000 \
    --n_unlensed 5000 \
    --img_size 64 \
    --seed 42 \
    --outdir ./dataset
```

### 3. Train the model
```bash
python lens_model.py \
    --mode train \
    --data ./dataset \
    --epochs 30 \
    --batch_size 64
```

### 4. Predict on a single image
```bash
python lens_model.py --mode predict --image ./myimage.png
```

**Example output:**
╔══════════════════════════════════════════════════════╗

║        GRAVITATIONAL LENS CLASSIFIER RESULT         ║

╠══════════════════════════════════════════════════════╣

║  Image           : myimage.png                      ║

║  Classification  : LENSED ✓                         ║

║  Confidence      :  97.4%  (±1.2%)                 ║

╠══════════════════════════════════════════════════════╣

║  Einstein Radius :  11.34 px  (±0.87 px)           ║

║  Magnification μ :   6.21×   (±0.43×)              ║

╠══════════════════════════════════════════════════════╣

║  (MC-Dropout estimate over 20 forward passes)        ║

╚══════════════════════════════════════════════════════╝

### 5. Plot training curves
```bash
python lens_model.py --mode plot
```

---

## CLI Reference

**lens_simulator.py**

| Argument | Default | Description |
|---|---|---|
| `--n_lensed` | 5000 | Number of lensed images |
| `--n_unlensed` | 5000 | Number of non-lensed images |
| `--img_size` | 64 | Image width & height (pixels) |
| `--seed` | 42 | Random seed |
| `--outdir` | `dataset` | Output directory |

**lens_model.py**

| Argument | Default | Description |
|---|---|---|
| `--mode` | — | `train` / `predict` / `plot` |
| `--data` | `dataset` | Dataset directory |
| `--epochs` | 30 | Training epochs |
| `--batch_size` | 64 | Batch size |
| `--lr` | 3e-4 | Learning rate |
| `--dropout` | 0.5 | Dropout probability |
| `--image` | — | Image path (predict mode) |
| `--model` | `lens_model.pth` | Model weights path |

---

## Tech Stack

- **Python** · **PyTorch** · **NumPy** · **SciPy** · **Pillow** · **scikit-learn**

---

## Reference

Ancona-Flores, Hernández-Almada, Motta (2026). *Enhancing Gravitational Lens Study with Deep Learning: A Study on Effects of Dropout Regularization.* [arXiv:2603.06339v2](https://arxiv.org/abs/2603.06339)

