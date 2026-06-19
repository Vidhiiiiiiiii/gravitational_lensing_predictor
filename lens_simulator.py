"""
=======================================================================
 Gravitational Lensing Synthetic Image Generator
 Based on: arXiv:2603.06339v2  (Ancona-Flores, Hernández-Almada,
           Motta 2026) — "Enhancing Gravitational Lens Study with
           Deep Learning: A Study on Effects of Dropout Regularization"

 Physics model
 ─────────────
  • Lens mass  : Singular Isothermal Ellipsoid (SIE)
                 — θ_E (Einstein radius), f (axis ratio q),
                   φ (position angle), (ε_x, ε_y) complex ellipticity
  • Source     : Sérsic profile  (extended galaxy)
  • Lens light : de Vaucouleurs n=4 Sérsic (foreground elliptical)
  • Point src  : Moffat PSF  (quasar / compact source)
  • Optics     : Gaussian PSF convolution (telescope seeing)
  • Stretch    : log-stretch to bring out faint arcs (noise-free)

 Lensed morphologies
 ────────────────────
  ring    — near-perfect alignment  → Einstein ring
  arc     — moderate offset         → arcs / partial rings
  double  — large offset + SIE      → two-image system
  quad    — elliptical lens + close src → 4-image / cross
  quasar  — point source lensed     → point doubles / quads

 Non-lensed morphologies
 ────────────────────────
  single      — single elliptical galaxy
  pair        — galaxy pair / merger
  disc_bulge  — disc + bulge (spiral-like)

 Output
 ───────
  <outdir>/lensed/lens_XXXXXX.png      label=1
  <outdir>/unlensed/nolens_XXXXXX.png  label=0
  <outdir>/labels.csv                  SIE params + mode per image

 Usage
 ──────
  python lens_simulator.py \
      --n_lensed 5000 --n_unlensed 5000 \
      --img_size 64  --seed 42 --outdir ./dataset

 Requirements: numpy, scipy, Pillow, tqdm
   pip install numpy scipy Pillow tqdm
=======================================================================
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════════
# MATH / PROFILE UTILITIES
# ═══════════════════════════════════════════════════════════════════════

def sersic(r, Re, n, I0=1.0):
    """Sérsic surface-brightness  I(r) = I0 · exp(−b_n [(r/Re)^(1/n)−1])."""
    r  = np.maximum(r, 1e-6)
    bn = 2*n - 1/3 + 4/(405*n)          # Ciotti & Bertin 1999 approximation
    return I0 * np.exp(-bn * ((r / Re) ** (1.0 / n) - 1.0))


def elliptical_r(dx, dy, q, pa):
    """
    Elliptical isophote radius.
    q  : axis ratio b/a  ∈ (0, 1]
    pa : position angle of major axis (radians, from +x towards +y)
    """
    c, s = np.cos(pa), np.sin(pa)
    xp   =  c * dx + s * dy
    yp   = -s * dx + c * dy
    return np.sqrt(xp**2 + (yp / q)**2)


def moffat_psf(r, fwhm=1.5, beta=3.0):
    """Moffat profile — realistic PSF for point sources."""
    alpha = fwhm / (2.0 * np.sqrt(2.0**(1.0/beta) - 1.0))
    return (1.0 + (r / alpha)**2) ** (-beta)


def make_grid(W, H):
    """Pixel coordinate grids centred at (0,0). Returns X,Y each (H,W)."""
    xs = np.arange(W, dtype=np.float64) - W / 2.0
    ys = np.arange(H, dtype=np.float64) - H / 2.0
    return np.meshgrid(xs, ys)


def normalise(img):
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-12:
        return np.zeros_like(img)
    return (img - mn) / (mx - mn)


def log_stretch(img, a=50.0):
    """Asinh-like log stretch — reveals faint arcs, mimics real displays."""
    return np.log1p(a * img) / np.log1p(a)


def apply_psf(img, sigma):
    return gaussian_filter(img, sigma=sigma)


def save_png(arr_f32, path):
    Image.fromarray((np.clip(arr_f32, 0, 1) * 255).astype(np.uint8),
                    mode='L').save(path)


# ═══════════════════════════════════════════════════════════════════════
# SIE DEFLECTION  (Kormann et al. 1994; Keeton & Kochanek 1998)
# ═══════════════════════════════════════════════════════════════════════

def sie_deflection(X, Y, theta_E, f, phi, cx=0.0, cy=0.0):
    """
    Analytic SIE deflection angles on a pixel grid.

    Parameters
    ──────────
    X, Y    : image-plane pixel grids (centred at 0)
    theta_E : Einstein radius [pixels]
    f       : axis ratio (b/a), 0 < f ≤ 1
    phi     : PA of major axis [rad]
    cx, cy  : lens centre offset from image centre [pixels]

    Returns
    ───────
    ax, ay  : deflection vector components [pixels]
    """
    dx = X - cx
    dy = Y - cy

    # Rotate into lens-aligned frame
    c, s = np.cos(phi), np.sin(phi)
    xi   =  c * dx + s * dy
    eta  = -s * dx + c * dy

    f = np.clip(f, 0.02, 0.9999)
    sqf   = np.sqrt(f)
    denom = np.sqrt(1.0 - f**2)
    denom = np.maximum(denom, 1e-6)
    pref  = theta_E * sqf / denom

    r = np.sqrt(np.maximum((f * xi)**2 + eta**2, 1e-14))

    a_xi  = pref * np.arctan2(denom * xi,  r)
    a_eta = pref * np.arctanh(np.clip(denom * eta / r, -0.9999, 0.9999))

    # Rotate back to sky frame
    ax = c * a_xi - s * a_eta
    ay = s * a_xi + c * a_eta
    return ax, ay


def ray_trace(X, Y, theta_E, f, phi, cx=0.0, cy=0.0):
    """Map image-plane grid to source plane: β = θ − α(θ)."""
    ax, ay = sie_deflection(X, Y, theta_E, f, phi, cx, cy)
    return X - ax, Y - ay   # BX, BY in source-plane pixel coords


# ═══════════════════════════════════════════════════════════════════════
# LENSED IMAGE GENERATOR
# ═══════════════════════════════════════════════════════════════════════

def make_lensed_image(rng, W, H):
    """
    Randomly generate one physically-correct lensed image.

    Modes (sampled with realistic probabilities):
      ring   — Einstein ring (near-perfect alignment)
      arc    — arc / partial ring (offset source)
      double — two-image SIE system
      quad   — four-image / Einstein cross
      quasar — point-source double/quad

    Returns: (float32 array [H,W] in [0,1],  param_dict)
    """
    X, Y = make_grid(W, H)
    sc   = W / 64.0                            # length scale factor

    # ── SIE parameters ──────────────────────────────────────────────────────
    theta_E = rng.uniform(5, 16) * sc
    f       = rng.uniform(0.35, 0.97)
    phi     = rng.uniform(0, np.pi)
    cx_off  = rng.uniform(-1.5, 1.5) * sc
    cy_off  = rng.uniform(-1.5, 1.5) * sc

    # Complex ellipticity components (as in the paper)
    eps_mod = (1 - f) / (1 + f)
    eps_x   = eps_mod * np.cos(2 * phi)
    eps_y   = eps_mod * np.sin(2 * phi)

    # ── Morphology mode ──────────────────────────────────────────────────────
    mode = rng.choice(
        ['ring', 'arc', 'double', 'quad', 'quasar'],
        p=[0.22, 0.33, 0.20, 0.10, 0.15]
    )

    if mode == 'ring':
        src_off = rng.uniform(0.0, 1.0) * sc
    elif mode == 'arc':
        src_off = rng.uniform(1.0, 3.5) * sc
    elif mode == 'double':
        src_off = rng.uniform(3.5, 6.0) * sc
    elif mode == 'quad':
        src_off = rng.uniform(0.3, 2.0) * sc
        f       = rng.uniform(0.35, 0.70)        # quads favour more elliptical lenses
    else:                                         # quasar
        src_off = rng.uniform(0.5, 4.5) * sc

    src_angle = rng.uniform(0, 2 * np.pi)
    xs = cx_off + src_off * np.cos(src_angle)
    ys = cy_off + src_off * np.sin(src_angle)

    # ── Source galaxy ────────────────────────────────────────────────────────
    Re_src   = rng.uniform(0.6, 2.5) * sc
    n_src    = rng.uniform(0.5, 4.0)
    q_src    = rng.uniform(0.3, 1.0)
    pa_src   = rng.uniform(0, np.pi)
    I0_src   = rng.uniform(0.7, 1.0)

    # ── Foreground lens galaxy (de Vaucouleurs) ──────────────────────────────
    Re_lens  = rng.uniform(2.0, 6.0) * sc
    q_lens   = rng.uniform(0.45, 1.0)
    pa_lens  = phi + rng.uniform(-0.25, 0.25)
    I0_lens  = rng.uniform(0.20, 0.55)

    # ── Ray-trace to source plane ────────────────────────────────────────────
    BX, BY = ray_trace(X, Y, theta_E, f, phi, cx_off, cy_off)

    # ── Source brightness on source plane ────────────────────────────────────
    if mode == 'quasar':
        psf_src = rng.uniform(0.6, 1.2) * sc
        r_src   = np.sqrt((BX - xs)**2 + (BY - ys)**2)
        src_img = I0_src * moffat_psf(r_src, fwhm=psf_src)
    else:
        r_src   = elliptical_r(BX - xs, BY - ys, q_src, pa_src)
        src_img = sersic(r_src, Re_src, n_src, I0_src)

    # ── Foreground lens galaxy light (image plane) ───────────────────────────
    r_lens  = elliptical_r(X - cx_off, Y - cy_off, q_lens, pa_lens)
    lens_img = sersic(r_lens, Re_lens, 4.0, I0_lens)

    # ── Compose + PSF ────────────────────────────────────────────────────────
    raw = src_img + lens_img
    psf_sigma = rng.uniform(0.4, 0.9) * sc
    raw = apply_psf(raw, psf_sigma)
    raw = log_stretch(raw, a=60.0)
    img = normalise(raw).astype(np.float32)

    params = dict(
        mode    = mode,
        theta_E = round(float(theta_E), 4),
        f       = round(float(f),       4),
        phi     = round(float(phi),     4),
        eps_x   = round(float(eps_x),   4),
        eps_y   = round(float(eps_y),   4),
        src_x   = round(float(xs),      4),
        src_y   = round(float(ys),      4),
        Re_src  = round(float(Re_src),  4),
        n_src   = round(float(n_src),   4),
        q_src   = round(float(q_src),   4),
    )
    return img, params


# ═══════════════════════════════════════════════════════════════════════
# NON-LENSED IMAGE GENERATOR
# ═══════════════════════════════════════════════════════════════════════

def make_unlensed_image(rng, W, H):
    """
    Generate one non-lensed galaxy image.

    Modes:
      single     — single elliptical galaxy
      pair       — galaxy pair / interacting system
      disc_bulge — disc + bulge (spiral-like)

    Returns: (float32 array [H,W] in [0,1],  param_dict)
    """
    X, Y = make_grid(W, H)
    sc   = W / 64.0

    mode = rng.choice(['single', 'pair', 'disc_bulge'], p=[0.50, 0.30, 0.20])

    cx = rng.uniform(-6, 6) * sc
    cy = rng.uniform(-6, 6) * sc
    Re = rng.uniform(2.0, 8.0) * sc
    n  = rng.uniform(0.5, 4.0)
    q  = rng.uniform(0.3, 1.0)
    pa = rng.uniform(0, np.pi)
    I0 = rng.uniform(0.8, 1.0)

    r   = elliptical_r(X - cx, Y - cy, q, pa)
    img = sersic(r, Re, n, I0)

    if mode == 'pair':
        sep = rng.uniform(6, 16) * sc
        ang = rng.uniform(0, 2 * np.pi)
        cx2 = cx + sep * np.cos(ang)
        cy2 = cy + sep * np.sin(ang)
        Re2 = rng.uniform(1.5, 5.0) * sc
        n2  = rng.uniform(0.5, 4.0)
        q2  = rng.uniform(0.3, 1.0)
        pa2 = rng.uniform(0, np.pi)
        I02 = rng.uniform(0.3, 0.8)
        r2  = elliptical_r(X - cx2, Y - cy2, q2, pa2)
        img += sersic(r2, Re2, n2, I02)

    elif mode == 'disc_bulge':
        # Exponential disc
        Re_d  = rng.uniform(5, 13) * sc
        q_d   = rng.uniform(0.15, 0.55)           # flatter disc
        I0_d  = rng.uniform(0.2, 0.5)
        r_d   = elliptical_r(X - cx, Y - cy, q_d, pa)
        img   = sersic(r_d, Re_d, 1.0, I0_d)      # n=1 → exponential

        # Central bulge (de Vaucouleurs)
        Re_b  = rng.uniform(0.8, 3.0) * sc
        q_b   = rng.uniform(0.6, 1.0)
        r_b   = elliptical_r(X - cx, Y - cy, q_b, pa)
        img  += sersic(r_b, Re_b, 4.0, I0)

    psf_sigma = rng.uniform(0.4, 0.9) * sc
    img = apply_psf(img, psf_sigma)
    img = log_stretch(img, a=60.0)
    img = normalise(img).astype(np.float32)

    params = dict(mode=mode, Re=round(float(Re),4),
                  n=round(float(n),4), q=round(float(q),4))
    return img, params


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Gravitational Lensing Synthetic Image Generator '
                    '(SIE + Sérsic, based on arXiv:2603.06339v2)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--n_lensed',   type=int, default=5000,
                        help='Number of lensed images to generate')
    parser.add_argument('--n_unlensed', type=int, default=5000,
                        help='Number of non-lensed images to generate')
    parser.add_argument('--img_size',   type=int, default=64,
                        help='Image width and height in pixels')
    parser.add_argument('--seed',       type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--outdir',     type=str, default='dataset',
                        help='Root output directory')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    W = H = args.img_size
    out = Path(args.outdir)
    (out / 'lensed').mkdir(parents=True, exist_ok=True)
    (out / 'unlensed').mkdir(parents=True, exist_ok=True)

    fieldnames = [
        'filename', 'label', 'mode',
        'theta_E', 'f', 'phi', 'eps_x', 'eps_y',
        'src_x', 'src_y', 'Re_src', 'n_src', 'q_src',
        'Re', 'n', 'q'
    ]

    print()
    print('=' * 62)
    print('  Gravitational Lensing Synthetic Image Generator')
    print(f'  arXiv:2603.06339v2  —  SIE + Sérsic physics model')
    print('=' * 62)
    print(f'  Lensed images   : {args.n_lensed}')
    print(f'  Unlensed images : {args.n_unlensed}')
    print(f'  Image size      : {W} × {H} px')
    print(f'  Seed            : {args.seed}')
    print(f'  Output dir      : {out.resolve()}')
    print('=' * 62)
    print()

    t0   = time.time()
    rows = []

    # ── LENSED ───────────────────────────────────────────────────────────────
    print('⚡  Generating LENSED images  (ring | arc | double | quad | quasar)')
    for i in tqdm(range(args.n_lensed), ncols=72, unit='img'):
        img, p = make_lensed_image(rng, W, H)
        fname  = f'lensed/lens_{i:06d}.png'
        save_png(img, out / fname)
        row = {'filename': fname, 'label': 1}
        row.update({k: p.get(k, '') for k in fieldnames[2:]})
        rows.append(row)

    # ── UNLENSED ─────────────────────────────────────────────────────────────
    print('\n⚡  Generating UNLENSED images  (single | pair | disc_bulge)')
    for i in tqdm(range(args.n_unlensed), ncols=72, unit='img'):
        img, p = make_unlensed_image(rng, W, H)
        fname  = f'unlensed/nolens_{i:06d}.png'
        save_png(img, out / fname)
        row = {'filename': fname, 'label': 0}
        row.update({k: p.get(k, '') for k in fieldnames[2:]})
        rows.append(row)

    # ── CSV ───────────────────────────────────────────────────────────────────
    with open(out / 'labels.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    total   = args.n_lensed + args.n_unlensed
    elapsed = time.time() - t0
    print()
    print(f'✅  Done!  {total} images in {elapsed:.1f}s  ({total/elapsed:.0f} img/s)')
    print(f'   {out}/lensed/      → {args.n_lensed} PNG  (label=1)')
    print(f'   {out}/unlensed/    → {args.n_unlensed} PNG  (label=0)')
    print(f'   {out}/labels.csv   → SIE params + mode per image')
    print()


if __name__ == '__main__':
    main()

print("Written.")