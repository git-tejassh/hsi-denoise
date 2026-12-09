# Hyperspectral denoising baseline: DnCNN vs NAFNet on CAVE

Two networks, each trained once on mixed synthetic noise and tested at fixed noise levels on held-out CAVE scenes:
DnCNN applied band by band (a standard per-band baseline) and a compact NAFNet that takes all 31 bands as input channels,
so the comparison also shows what using spectral correlation is worth.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/git-tejassh/hsi-denoise/blob/main/rerun.ipynb)

**Report:** [report/report.pdf](report/report.pdf). **Rerun on a free GPU:** open [rerun.ipynb](rerun.ipynb) in Colab with the
badge above and choose *Runtime → Run all* (about 20 min on a T4; it downloads CAVE, evaluates the shipped weights and
compares with `results/`). The file can also be uploaded to Colab or Kaggle as is. Set `TRAIN = True` to retrain first.

**Scope.** The noise is synthetic and CAVE contains indoor, visible-range (400–700 nm) lab scenes. The results
compare the models with each other. They do not predict performance on any particular sensor.

## Results

Mean over 10 held-out test scenes × 9 noise settings (90 cubes). PSNR in dB, SAM in degrees.

| method | MPSNR | MSSIM | SAM | GPU ms / cube | CPU ms / cube |
|---|---|---|---|---|---|
| noisy input | 27.43 | 0.459 | 33.64 | | |
| Gaussian filter (σ = 1 px) | 34.06 | 0.791 | 20.03 | | |
| DnCNN, band-wise (0.56 M params) | 37.40 | 0.925 | 10.99 | 1542 | 61927 |
| NAFNet, 31-channel (4.51 M params) | **43.94** | **0.981** | **4.95** | **40** | **842** |

- NAFNet beats DnCNN on all 90 test cubes. Per condition and level, see `results/summary.md` and `results/metrics_by_level.png`.
- DnCNN's spectral error grows with noise (up to 21° at high Gaussian noise); NAFNet stays at 3–7°.
- Band-wise DnCNN turns near-saturated specular highlights black (balloons, chart_and_stuffed_toy), which caps it at about 30 dB on those scenes.
- Timing: fp32, one 512×512×31 cube, RTX 3060 Laptop GPU / Ryzen 7 6800HS.

Trained weights are in `runs/<model>/best.pt`, training logs in `runs/<model>/log.json`.

## Setup

```
pip install -r requirements.txt   # plus a CUDA build of torch from pytorch.org
python check.py                   # ~1 min end-to-end self-check on fake data
```

Data: download the CAVE multispectral database (about 387 MB, single zip) from
https://www.cs.columbia.edu/CAVE/databases/multispectral and unzip it into `data/CAVE/`. Any nesting works;
the loader finds `*_ms_01.png` files. The data is not redistributed here. Cite:
F. Yasuma, T. Mitsunaga, D. Iso, S. K. Nayar, "Generalized Assorted Pixel Camera", Tech. Rep. CUCS-061-08, Columbia University, 2008.

## Run

```
python train.py --model dncnn
python train.py --model nafnet
python evaluate.py
```

Training resumes from `runs/<model>/last.pt` if interrupted. `bash run_all.sh` trains both and restarts automatically
after a crash (e.g. GPU out-of-memory on a laptop GPU that also drives the display). `evaluate.py` writes `results/per_cube.csv`,
`results/summary.md` and the figures; `--figures-only` redraws the figures from an existing `per_cube.csv`.
`python report/build_report.py` rebuilds `report/report.html` and prints it to PDF with Microsoft Edge (headless).

## Protocol

| | |
|---|---|
| Split | 32 scenes, fixed seeded shuffle at scene level: 20 train / 2 val / 10 test (`data.split_scenes`) |
| Training | random 64×64×31 crops plus 8 flips/rotations, 250 iterations × batch 16 per epoch, AdamW 1e-3 with cosine decay, L1 loss, mixed precision, early stopping on val MPSNR (NAFNet: patience 25, max 150 epochs; DnCNN: patience 15, max 60 epochs, 4 random bands per crop) |
| Noise (blind) | every training patch gets a random condition and level from the table in `data.NOISE` |
| Test set | each test cube × 3 conditions × 3 levels, generated once from a fixed seed and cached in `testset/` |
| Reference | per-band Gaussian filter (σ = 1 px), the "obvious filter" yardstick |

Noise conditions (values on the [0, 1] scale):

- **poisson**: shot noise plus read noise, `Poisson(x·peak)/peak + N(0, read²)`. Low/mid/high levels: peak 1000/300/100, read 0.005/0.01/0.02.
- **gauss**: band-varying Gaussian, with each band's σ drawn from U(5,15), U(15,35) or U(35,55) /255.
- **stripe**: Gaussian (σ 10/20/30 /255) plus column stripes on a third of the bands (in each, every column is striped with probability 5–15 %), with offsets U(−a, a) for a = 0.05/0.10/0.20. Columns stand in for pushbroom detector elements. Stripes are tested separately because they come from detector non-uniformity, not random noise.

Metrics: all data in [0, 1], outputs clipped to [0, 1].

- **MPSNR**: PSNR of each band, averaged over the bands.
- **MSSIM**: skimage SSIM of each band (`data_range=1`, Gaussian window σ = 1.5, `use_sample_covariance=False`), averaged over the bands.
- **SAM**: per-pixel spectral angle in degrees, averaged over pixels.
- **Inference time**: median of 20 runs on one full 512×512×31 cube after warm-up (fp32, GPU and CPU).

Failure cases: each model's lowest-MPSNR (scene, condition, level), plus the case where the two models' MPSNR differ most.
Each figure shows the 550 nm band, |error| maps, and spectra at the worst-SAM pixel among the brighter 80 %.

## Known limits

- The CAVE reference cubes are estimated reflectance and are not perfectly clean, especially at the band edges.
- One scene, `watercolors` (in the training split), ships as 8-bit RGBA PNGs with R = G = B rather than 16-bit grey. The loader reads the first channel and scales by 255, so this scene has coarser quantisation (step 1/255).
- **Why band-wise DnCNN:** a DnCNN with the 31 bands as input channels collapsed to the identity map in training (0 dB gain over 11 epochs, across losses, learning rates, inits, with/without BatchNorm). The same network on single bands trains normally. The cause was not pinned down.
- **Inference runs in fp32.** DnCNN's activations reach ~1.4e5 on bright highlights, beyond fp16's range (65504), which produced NaN in 30 of 90 test cases under fp16. `evaluate.py` asserts no NaN.
- Each model was trained once (one seed); noise levels are chosen, not calibrated to any detector.
- A 2D CNN with bands as channels does not model spectral structure explicitly. 3D or spectral models (QRNN3D, SST, SERT) are the natural next step.
- 20 training scenes is small, especially for the 4.5 M-parameter NAFNet. Augmentation and early stopping limit overfitting.
