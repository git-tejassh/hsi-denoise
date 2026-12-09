"""Score every method on the fixed noisy test set, time inference, and draw failure cases.

python evaluate.py --data data/CAVE

Metrics (all on [0, 1] data, outputs clipped to [0, 1]):
  MPSNR  PSNR of each band (peak 1), averaged over the 31 bands
  MSSIM  skimage SSIM of each band (data_range=1, gaussian_weights, sigma=1.5,
         use_sample_covariance=False, i.e. Wang et al. 2004), averaged over bands
  SAM    angle in degrees between clean and denoised spectra at each pixel, averaged over pixels
"""
import argparse
import copy
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity

from data import SETTINGS, WAVELENGTHS, add_noise, load_split, setting_seed
from models import MODELS

FIG_BAND = 15  # 550 nm; psnr_per_band.png covers the other bands


# ---------------------------------------------------------------- metrics

def mpsnr(clean, out):
    mse = ((clean - out) ** 2).reshape(clean.shape[0], -1).mean(1)
    return float(np.mean(10 * np.log10(1 / np.maximum(mse, 1e-12))))


def mssim(clean, out):
    return float(np.mean([structural_similarity(c, o, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                                use_sample_covariance=False) for c, o in zip(clean, out)]))


def sam_map(clean, out, eps=1e-8):
    clean, out = clean.astype(np.float64), out.astype(np.float64)  # float32 arccos near 1 adds ~0.005 deg
    dot = (clean * out).sum(0)
    norm = np.linalg.norm(clean, axis=0) * np.linalg.norm(out, axis=0)
    ang = np.degrees(np.arccos(np.clip(dot / np.maximum(norm, eps), -1, 1)))
    return np.where(norm > eps, ang, np.nan)


def sam(clean, out):
    return float(np.nanmean(sam_map(clean, out)))


# ---------------------------------------------------------------- methods

def load_models(runs, dev):
    models = {}
    for name, cls in MODELS.items():
        ckpt = Path(runs) / name / 'best.pt'
        if ckpt.exists():
            m = cls().to(dev).eval()
            m.load_state_dict(torch.load(ckpt, map_location=dev))
            models[name] = m
        else:
            print(f'skip {name}: {ckpt} not found')
    return models


@torch.no_grad()
def run_model(m, noisy, dev):
    # fp32 on purpose: on full 512x512 cubes DnCNN's deep activations reach ~1.4e5, past fp16's 65504,
    # and fp16 inference returned NaN for 30 of 90 test cases. Training still uses fp16 autocast.
    return m(torch.from_numpy(noisy)[None].to(dev))[0].clamp(0, 1).cpu().numpy()


def gauss_reference(noisy):
    # ponytail: fixed sigma=1 per band, not tuned per noise level; it is only the "obvious filter" yardstick
    return np.clip(gaussian_filter(noisy, sigma=(0, 1, 1)), 0, 1)


def band_psnr(clean, out):
    mse = ((clean - out) ** 2).reshape(clean.shape[0], -1).mean(1)
    return 10 * np.log10(1 / np.maximum(mse, 1e-12))


def time_model(m, dev, shape, runs, warmup=3):
    x = torch.rand(1, *shape, device=dev)
    ts = []
    with torch.no_grad():  # fp32, same as run_model
        for i in range(runs + warmup):
            if dev == 'cuda':
                torch.cuda.synchronize()
            t = time.perf_counter()
            m(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
            if i >= warmup:
                ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


# ---------------------------------------------------------------- test set

def noisy_cube(cache, scene_idx, name, clean, cond, level):
    """Generated once with a fixed CPU seed, then read from disk so every run scores the same input."""
    f = Path(cache) / f'{name}_{cond}_{level}.npy'
    if f.exists():
        return np.load(f)
    g = torch.Generator().manual_seed(setting_seed(scene_idx, cond, level))
    n = add_noise(torch.from_numpy(clean), cond, level, g).numpy().astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, n)
    return n


# ---------------------------------------------------------------- figures

def failure_figure(path, title, clean, noisy, outs):
    """Band images, |error| maps and spectra at the pixel where the first method's SAM is worst."""
    names = list(outs)
    # SAM is unstable on near-black pixels (CAVE has dark backgrounds), so pick among the brighter 80 %
    s = sam_map(clean, outs[names[0]])
    bright = np.linalg.norm(clean, axis=0)
    s[bright < np.percentile(bright, 20)] = np.nan
    worst = tuple(int(v) for v in np.unravel_index(np.nanargmax(s), clean.shape[1:]))
    b = FIG_BAND
    imgs = {'clean': clean, 'noisy': np.clip(noisy, 0, 1), **outs}
    cols = len(imgs)
    fig = plt.figure(figsize=(2.5 * cols, 7.4))
    gs = fig.add_gridspec(3, cols, height_ratios=[1, 1, 0.9], hspace=0.28, wspace=0.06)
    for c, (k, im) in enumerate(imgs.items()):
        a = fig.add_subplot(gs[0, c])
        a.imshow(im[b], cmap='gray', vmin=0, vmax=clean[b].max())
        a.set_title(k + ('' if k == 'clean' else f'\ncube {mpsnr(clean, im):.1f} dB, SAM {sam(clean, im):.1f}°'), fontsize=8)
        a.plot(worst[1], worst[0], 'c+', ms=9); a.axis('off')
        if k != 'clean':
            e = fig.add_subplot(gs[1, c])
            e.imshow(np.abs(im[b] - clean[b]), cmap='magma', vmin=0, vmax=0.1)
            e.set_title(f'|error| {k} at {WAVELENGTHS[b]} nm', fontsize=8)
            e.plot(worst[1], worst[0], 'c+', ms=9); e.axis('off')
    sp = fig.add_subplot(gs[2, :])
    for k, im in imgs.items():
        sp.plot(WAVELENGTHS, im[:, worst[0], worst[1]], label=k, lw=2 if k == 'clean' else 1.1,
                color=COLORS.get(k, '#1f3b73' if k == 'clean' else None))
    sp.set_xlabel('wavelength (nm)'); sp.set_ylabel('reflectance'); sp.legend(fontsize=7, ncol=len(imgs)); sp.grid(alpha=0.3)
    sp.set_title(f'spectra at the cyan cross, pixel {worst} (worst SAM for {names[0]})', fontsize=8)
    fig.suptitle(f'{title}   (images: {WAVELENGTHS[b]} nm band)', fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


LEVELS = ['low', 'mid', 'high']
COLORS = {'noisy': '#9e9e9e', 'gauss_filter': '#e08a2c', 'dncnn': '#2c7be0', 'nafnet': '#2ca05a'}


def summary_plots(df, bdf, out):
    """MPSNR / SAM against noise level, and PSNR per band, one panel per noise condition."""
    conds = list(dict.fromkeys(df.cond))
    methods = list(dict.fromkeys(df.method))
    fig, ax = plt.subplots(2, len(conds), figsize=(4.2 * len(conds), 6.4), sharex=True)
    for j, cond in enumerate(conds):
        for k in methods:
            s = df[(df.cond == cond) & (df.method == k)].groupby('level')[['mpsnr', 'sam']].mean().reindex(LEVELS)
            ax[0, j].plot(LEVELS, s.mpsnr, 'o-', label=k, color=COLORS.get(k))
            ax[1, j].plot(LEVELS, s.sam, 'o-', label=k, color=COLORS.get(k))
        ax[0, j].set_title(f'{cond} noise'); ax[0, j].set_ylabel('MPSNR (dB)'); ax[1, j].set_ylabel('SAM (deg)')
        ax[1, j].set_xlabel('noise level')
        for a in ax[:, j]:
            a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'metrics_by_level.png', dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.4), sharey=True)
    for j, cond in enumerate(conds):
        for k in methods:
            s = bdf[(bdf.cond == cond) & (bdf.method == k)].groupby('nm').psnr.mean()
            ax[j].plot(s.index, s.values, label=k, color=COLORS.get(k))
        ax[j].set_title(f'{cond} noise (mean of 3 levels)'); ax[j].set_xlabel('wavelength (nm)'); ax[j].grid(alpha=0.3)
    ax[0].set_ylabel('PSNR (dB)'); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'psnr_per_band.png', dpi=130); plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/CAVE')
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--cache', default='testset')
    ap.add_argument('--out', default='results')
    ap.add_argument('--time-runs', type=int, default=20)
    ap.add_argument('--figures-only', action='store_true', help='redraw figures from an existing per_cube.csv')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    names, cubes = load_split(a.data, 'test')
    models = load_models(a.runs, dev)
    print('test scenes:', names)
    if a.figures_only:
        df = pd.read_csv(out / 'per_cube.csv')
        summary_plots(df, pd.read_csv(out / 'per_band.csv'), out)
        failure_cases(df, models, names, cubes, a.cache, out, dev)
        return

    rows, bands = [], []
    for i, (name, clean) in enumerate(zip(names, cubes)):
        for cond, level in SETTINGS:
            noisy = noisy_cube(a.cache, i, name, clean, cond, level)
            outs = {'noisy': np.clip(noisy, 0, 1), 'gauss_filter': gauss_reference(noisy)}
            outs.update({k: run_model(m, noisy, dev) for k, m in models.items()})
            for method, o in outs.items():
                rows.append(dict(method=method, scene=name, cond=cond, level=level,
                                 mpsnr=mpsnr(clean, o), mssim=mssim(clean, o), sam=sam(clean, o)))
                bands += [dict(method=method, scene=name, cond=cond, level=level, nm=nm, psnr=p)
                          for nm, p in zip(WAVELENGTHS, band_psnr(clean, o))]
        print(f'{name} done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_cube.csv', index=False)
    bad = df[df[['mpsnr', 'mssim', 'sam']].isna().any(axis=1)]
    assert bad.empty, f'NaN metrics (pandas would silently skip them in means):\n{bad}'
    bdf = pd.DataFrame(bands)
    bdf.to_csv(out / 'per_band.csv', index=False)
    summary_plots(df, bdf, out)

    summary = df.groupby(['cond', 'level', 'method'])[['mpsnr', 'mssim', 'sam']].mean().round(3)
    summary.to_csv(out / 'summary.csv')
    lines = ['## Mean over test scenes', '', '```', summary.to_string(), '```', '']

    shape = cubes[0].shape
    lines += ['## Inference time per cube ' + str(shape), '', '| model | params (M) | GPU fp32 ms | CPU fp32 ms |',
              '|---|---|---|---|']
    gpu = torch.cuda.get_device_name() if dev == 'cuda' else 'none'
    for k, m in models.items():
        g = time_model(m, dev, shape, a.time_runs) if dev == 'cuda' else float('nan')
        c = time_model(copy.deepcopy(m).cpu(), 'cpu', shape, 2, warmup=1)
        lines.append(f'| {k} | {sum(p.numel() for p in m.parameters()) / 1e6:.2f} | {g:.0f} | {c:.0f} |')
    lines += ['', f'GPU: {gpu}', '', '## Failure cases', '']
    lines += failure_cases(df, models, names, cubes, a.cache, out, dev)
    (out / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


def failure_cases(df, models, names, cubes, cache, out, dev):
    """Each model's single worst (scene, setting) by MPSNR, and where the two models disagree most."""
    cases = []
    for k in models:
        w = df[df.method == k].nsmallest(1, 'mpsnr').iloc[0]
        cases.append((f'worst_{k}', w.scene, w.cond, w.level, [k] + [o for o in models if o != k]))
    if len(models) == 2:
        k1, k2 = list(models)
        p = df.pivot_table(index=['scene', 'cond', 'level'], columns='method', values='mpsnr')
        gap = (p[k1] - p[k2]).abs().idxmax()
        cases.append(('max_disagreement', *gap, [k1, k2]))
    lines = []
    for tag, scene, cond, level, order in cases:
        i = names.index(scene)
        clean = cubes[i]
        noisy = noisy_cube(cache, i, scene, clean, cond, level)
        outs = {k: run_model(models[k], noisy, dev) for k in order}
        f = out / f'{tag}_{scene}_{cond}_{level}.png'
        failure_figure(f, f'{tag}: {scene}, {cond} noise, {level}', clean, noisy, outs)
        lines.append(f'- {tag}: {scene} / {cond} / {level} -> {f.name}')
    return lines


if __name__ == '__main__':
    main()
