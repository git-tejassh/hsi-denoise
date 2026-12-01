"""Train one model once on randomly mixed noise (blind). Resumes from runs/<model>/last.pt after a disconnect.

python train.py --model dncnn --data data/CAVE
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import SETTINGS, add_noise, add_random_noise, load_split, random_batch, setting_seed
from models import MODELS


def mpsnr(x, y):
    mse = ((x - y) ** 2).flatten(1).mean(1).clamp(min=1e-12)
    return (10 * torch.log10(1 / mse)).mean().item()


@torch.no_grad()
def validate(model, val_clean, val_noisy, dev):
    model.eval()
    scores = []
    for clean, noisy in zip(val_clean, val_noisy):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            out = model(noisy[None].to(dev))[0].float().clamp(0, 1)
        scores.append(mpsnr(out, clean.to(dev)))
    model.train()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--data', default='data/CAVE')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--iters', type=int, default=250, help='iterations per epoch (250 x 16 = 4000 patches)')
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--patch', type=int, default=64)
    ap.add_argument('--bands-per-crop', type=int, default=4, help='band-wise models only (8 ran out of memory on a 6 GB laptop GPU)')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=25, help='early stop after this many epochs without val gain')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)

    names, cubes = load_split(a.data, 'train')
    # 20 x 31 x 512 x 512 in fp16 = 325 MB on the GPU (fp16 step ~5e-5 at reflectance 0.1, far below any noise level)
    train = torch.from_numpy(np.stack(cubes)).to(dev, torch.float16)
    val_names, val = load_split(a.data, 'val')
    val_clean = [torch.from_numpy(c) for c in val]
    # fixed val noise: every validation cube under every setting, CPU generator for repeatability
    val_pairs = []
    for i, c in enumerate(val_clean):
        for cond, level in SETTINGS:
            g = torch.Generator().manual_seed(10_000 + setting_seed(i, cond, level))
            val_pairs.append((c, add_noise(c, cond, level, g)))
    print(f'{a.model}: train {names}\nval {val_names}\n{dev}')

    model = MODELS[a.model]().to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    total = a.epochs * a.iters
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda')
    crop_gen = torch.Generator().manual_seed(a.seed)
    noise_gen = torch.Generator(device=dev).manual_seed(a.seed)
    start, best, since_best, log = 0, -1.0, 0, []

    ckpt = out / 'last.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler'])
        crop_gen.set_state(s['crop_gen'].cpu()); noise_gen.set_state(s['noise_gen'].cpu())  # RNG states must be CPU tensors
        start, best, since_best, log = s['epoch'] + 1, s['best'], s['since_best'], s['log']
        print(f'resumed at epoch {start}, best val {best:.2f} dB')

    for epoch in range(start, a.epochs):
        t, losses = time.time(), []
        for _ in range(a.iters):
            clean = random_batch(train, a.bs, a.patch, crop_gen).float()
            noisy = add_random_noise(clean, noise_gen)  # noise is drawn on the full cube (stripes pick bands)
            if getattr(model, 'bandwise', False):  # keep a few random bands per crop: 16 x 4 = 64 grayscale patches
                idx = torch.randint(clean.shape[1], (a.bs, a.bands_per_crop), generator=crop_gen).to(dev)
                rows = torch.arange(a.bs, device=dev)[:, None]
                clean, noisy = clean[rows, idx], noisy[rows, idx]
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
                loss = F.l1_loss(model(noisy), clean)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        v = validate(model, [c for c, _ in val_pairs], [n for _, n in val_pairs], dev)
        improved = v > best
        best, since_best = (v, 0) if improved else (best, since_best + 1)
        log.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_mpsnr=v, sec=time.time() - t))
        print(f'epoch {epoch:3d}  loss {log[-1]["loss"]:.4f}  val {v:.2f} dB {"*" if improved else ""}  {log[-1]["sec"]:.0f}s')
        if improved:
            torch.save(model.state_dict(), out / 'best.pt')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), crop_gen=crop_gen.get_state(), noise_gen=noise_gen.get_state(),
                        epoch=epoch, best=best, since_best=since_best, log=log), ckpt)
        (out / 'log.json').write_text(json.dumps(log, indent=1))
        if since_best >= a.patience:
            print(f'early stop: no val gain for {a.patience} epochs')
            break
    print(f'done. best val MPSNR {best:.2f} dB -> {out / "best.pt"}')


if __name__ == '__main__':
    main()
