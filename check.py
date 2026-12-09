"""End-to-end self-check on a tiny fake CAVE folder (no download needed). Run: python check.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import NOISE, SETTINGS, add_noise, list_scenes, load_cube, split_scenes
from evaluate import mpsnr, sam, mssim

tmp = Path(tempfile.mkdtemp())
data = tmp / 'CAVE'
rng = np.random.default_rng(0)
for s in range(32):
    d = data / f'scene{s:02d}_ms' / f'scene{s:02d}_ms'  # same nesting as the real zip
    d.mkdir(parents=True)
    base = rng.random((8, 8))
    for b in range(1, 32):
        img = np.kron(base * (0.3 + 0.02 * b), np.ones((8, 8)))  # smooth 64x64 band
        Image.fromarray((img * 65535).astype(np.uint16)).save(d / f'scene{s:02d}_ms_{b:02d}.png')

scenes = list_scenes(data)
assert len(scenes) == 32
cube = load_cube(scenes['scene00'], 'scene00')
assert cube.shape == (31, 64, 64) and 0 <= cube.min() and cube.max() <= 1
sp = split_scenes(scenes)
assert [len(sp[k]) for k in ('train', 'val', 'test')] == [20, 2, 10]
assert not set(sp['train']) & set(sp['test']) and not set(sp['val']) & set(sp['test'])
assert sp == split_scenes(list(reversed(list(scenes))))  # split independent of listing order

assert mpsnr(cube, cube) > 100 and sam(cube, cube) < 1e-3 and abs(mssim(cube, cube) - 1) < 1e-6
x = torch.from_numpy(cube)
for cond, level in SETTINGS:  # same seed -> same noise; higher level -> lower PSNR
    a = add_noise(x, cond, level, torch.Generator().manual_seed(1))
    b = add_noise(x, cond, level, torch.Generator().manual_seed(1))
    assert torch.equal(a, b), (cond, level)
for cond in NOISE:
    p = [mpsnr(cube, add_noise(x, cond, l, torch.Generator().manual_seed(1)).numpy()) for l in ('low', 'mid', 'high')]
    assert p[0] > p[1] > p[2], (cond, p)

runs, py = tmp / 'runs', sys.executable
for m in ('dncnn', 'nafnet'):
    subprocess.run([py, 'train.py', '--model', m, '--data', str(data), '--out', str(runs),
                    '--epochs', '2', '--iters', '5', '--patch', '32'], check=True)
subprocess.run([py, 'train.py', '--model', 'dncnn', '--data', str(data), '--out', str(runs),  # resume path
                '--epochs', '3', '--iters', '5', '--patch', '32'], check=True)
subprocess.run([py, 'evaluate.py', '--data', str(data), '--runs', str(runs), '--cache', str(tmp / 'testset'),
                '--out', str(tmp / 'results'), '--time-runs', '3'], check=True)
assert len(list((tmp / 'results').glob('*.png'))) == 5  # 3 failure cases + 2 summary plots
assert (tmp / 'results' / 'per_band.csv').exists() and (tmp / 'results' / 'summary.csv').exists()
print(f'\nALL CHECKS PASSED  (scratch output in {tmp})')
