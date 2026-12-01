"""CAVE loading, scene-level split, random patches and the synthetic noise model."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BANDS = 31
WAVELENGTHS = list(range(400, 701, 10))  # nm, band i -> WAVELENGTHS[i]


# ---------------------------------------------------------------- loading

def list_scenes(root):
    """Scene name -> folder holding its 31 band PNGs (handles CAVE's nested <scene>_ms/<scene>_ms layout)."""
    scenes = {}
    for p in Path(root).rglob('*_ms_01.png'):
        scenes[p.name[:-len('_ms_01.png')]] = p.parent
    if not scenes:
        raise FileNotFoundError(f'no *_ms_01.png under {root}; see README for the download step')
    return dict(sorted(scenes.items()))


def load_cube(folder, name):
    """Return float32 array (31, H, W) in [0, 1]."""
    bands = []
    for i in range(1, BANDS + 1):
        a = np.array(Image.open(folder / f'{name}_ms_{i:02d}.png'))
        if a.ndim == 3:  # a few CAVE PNGs carry extra channels; keep the first
            a = a[..., 0]
        scale = 65535.0 if a.dtype == np.uint16 else 255.0
        bands.append(a.astype(np.float32) / scale)
    cube = np.stack(bands)
    assert cube.shape[0] == BANDS, (name, cube.shape)
    return cube


def split_scenes(names, seed=0, n_val=2, n_test=10):
    """Fixed scene-level split (no patch from a test scene is ever seen in training)."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    return {'test': sorted(names[:n_test]),
            'val': sorted(names[n_test:n_test + n_val]),
            'train': sorted(names[n_test + n_val:])}


def load_split(root, which):
    scenes = list_scenes(root)
    names = split_scenes(scenes)[which]
    return names, [load_cube(scenes[n], n) for n in names]


# ---------------------------------------------------------------- patches

def random_batch(cubes, bs, patch, gen):
    """Random crops with the 8 flip/rotation augmentations. cubes: tensor (N, C, H, W); gen: CPU generator."""
    n, _, h, w = cubes.shape
    out = []
    for _ in range(bs):
        i = torch.randint(n, (1,), generator=gen).item()
        y = torch.randint(h - patch + 1, (1,), generator=gen).item()
        x = torch.randint(w - patch + 1, (1,), generator=gen).item()
        p = cubes[i, :, y:y + patch, x:x + patch]
        k = torch.randint(8, (1,), generator=gen).item()
        p = torch.rot90(p, k % 4, (1, 2))
        if k >= 4:
            p = p.flip(2)
        out.append(p)
    return torch.stack(out)


# ---------------------------------------------------------------- noise
# Calibration knobs. Values are on the [0, 1] scale. Change them here only; the
# report quotes this table. If SpectraGaze shares read noise / full-well numbers,
# replace the 'poisson' row with their values.
NOISE = {
    # signal-dependent: x -> Poisson(x * peak) / peak + N(0, read^2)
    'poisson': {'low': dict(peak=1000, read=0.005),
                'mid': dict(peak=300, read=0.01),
                'high': dict(peak=100, read=0.02)},
    # band-varying Gaussian: each band gets sigma ~ U(lo, hi)
    'gauss': {'low': dict(lo=5 / 255, hi=15 / 255),
              'mid': dict(lo=15 / 255, hi=35 / 255),
              'high': dict(lo=35 / 255, hi=55 / 255)},
    # Gaussian + column stripes (one detector per column in a pushbroom sensor)
    # on a third of the bands; in each, every column is striped with probability 5-15 %, offset U(-amp, amp)
    'stripe': {'low': dict(sigma=10 / 255, amp=0.05),
               'mid': dict(sigma=20 / 255, amp=0.10),
               'high': dict(sigma=30 / 255, amp=0.20)},
}
SETTINGS = [(c, l) for c in NOISE for l in ('low', 'mid', 'high')]


def add_noise(x, cond, level, gen):
    """x: tensor (C, H, W) in [0, 1]. gen: torch.Generator on x.device. Returns noisy copy (not clipped)."""
    p = NOISE[cond][level]
    c, h, w = x.shape
    rnd = lambda *s: torch.randn(*s, generator=gen, device=x.device)
    uni = lambda *s: torch.rand(*s, generator=gen, device=x.device)
    if cond == 'poisson':
        return torch.poisson(x.clamp(min=0) * p['peak'], generator=gen) / p['peak'] + p['read'] * rnd(c, h, w)
    if cond == 'gauss':
        sigma = p['lo'] + (p['hi'] - p['lo']) * uni(c, 1, 1)
        return x + sigma * rnd(c, h, w)
    if cond == 'stripe':
        band_on = torch.zeros(c, device=x.device)
        band_on[torch.randperm(c, generator=gen, device=x.device)[:c // 3]] = 1
        frac = 0.05 + 0.10 * uni(c, 1)                       # per band: each column striped with prob 5-15 %
        col_on = (uni(c, w) < frac).float() * band_on[:, None]
        offset = (2 * uni(c, w) - 1) * p['amp'] * col_on     # constant along each column (along-track)
        return x + p['sigma'] * rnd(c, h, w) + offset[:, None, :]
    raise ValueError(cond)


def add_random_noise(batch, gen):
    """Blind training: every patch gets a random (condition, level)."""
    picks = torch.randint(len(SETTINGS), (batch.shape[0],), generator=gen, device=gen.device).tolist()  # one sync
    return torch.stack([add_noise(b, *SETTINGS[k], gen) for b, k in zip(batch, picks)])


def setting_seed(scene_idx, cond, level):
    """Deterministic seed per (test cube, setting) so the noisy test set never changes."""
    return 1000 * scene_idx + 10 * list(NOISE).index(cond) + ['low', 'mid', 'high'].index(level)
