# Hyperspectral denoising baseline: DnCNN vs NAFNet on CAVE

Two networks, each trained once on mixed synthetic noise and tested at fixed noise levels on held-out CAVE scenes.
The 31 bands are fed in as input channels.

**Scope.** The noise is synthetic and CAVE contains indoor, visible-range (400–700 nm) lab scenes. The results
compare the models with each other. They do not predict performance on any particular sensor.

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
`results/summary.md` and the failure-case figures.

## Protocol

| | |
|---|---|
| Split | 32 scenes, fixed seeded shuffle at scene level: 20 train / 2 val / 10 test (`data.split_scenes`) |
| Training | random 64×64×31 crops plus 8 flips/rotations, 250 iterations × batch 16 per epoch, AdamW 1e-3 with cosine decay, L1 loss, fp16, early stopping on val MPSNR (patience 25, max 150 epochs) |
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
- **Inference time**: median of 20 runs on one full 512×512×31 cube after warm-up (GPU fp16, plus CPU).

Failure cases: each model's lowest-MPSNR (scene, condition, level), plus the case where the two models' MPSNR differ most.
Each figure shows the 450/550/650 nm bands, |error| maps, and spectra at the worst-SAM pixel among the brighter 80 %.

## Known limits

- The CAVE reference cubes are estimated reflectance and are not perfectly clean, especially at the band edges.
- One scene, `watercolors` (in the training split), ships as 8-bit RGBA PNGs with R = G = B rather than 16-bit grey. The loader reads the first channel and scales by 255, so this scene has coarser quantisation (step 1/255).
- A 2D CNN with bands as channels does not model spectral structure explicitly. 3D or spectral models (QRNN3D, SST, SERT) are the natural next step.
- 20 training scenes is small, especially for the 4.5 M-parameter NAFNet. Augmentation and early stopping limit overfitting.
