"""Build report/report.html and report/report.pdf from results/ and runs/ (no hand-typed numbers).

python report/build_report.py            # needs Microsoft Edge or Chrome for the PDF step
"""
import base64
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, RUNS, OUT = ROOT / 'results', ROOT / 'runs', ROOT / 'report'
NAMES = {'noisy': 'Noisy input', 'gauss_filter': 'Gaussian filter', 'dncnn': 'DnCNN (band-wise)', 'nafnet': 'NAFNet'}
ORDER = ['noisy', 'gauss_filter', 'dncnn', 'nafnet']
NOISY_VAL = 27.36  # mean val MPSNR of the noisy input, printed by the val baseline check


def img(path, width='100%'):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="width:{width}">'


def training_curves():
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for m, c in (('nafnet', '#2ca05a'), ('dncnn', '#2c7be0')):
        log = json.loads((RUNS / m / 'log.json').read_text())
        ax.plot([r['epoch'] for r in log], [r['val_mpsnr'] for r in log], color=c, label=NAMES[m])
    ax.axhline(NOISY_VAL, color='#9e9e9e', ls='--', label='noisy input')
    ax.set_xlabel('epoch'); ax.set_ylabel('val MPSNR (dB)'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'training_curves.png', dpi=140); plt.close(fig)


def results_table(summary):
    rows = []
    for (cond, level), g in summary.groupby(['cond', 'level'], sort=False):
        g = g.set_index('method')
        best = g.loc[['dncnn', 'nafnet', 'gauss_filter']].mpsnr.idxmax()
        cells = ''.join(
            f'<td class="{"best" if k == best else ""}">{g.loc[k, "mpsnr"]:.2f}</td>'
            f'<td>{g.loc[k, "mssim"]:.3f}</td><td>{g.loc[k, "sam"]:.2f}</td>' for k in ORDER)
        rows.append(f'<tr><td>{cond}</td><td>{level}</td>{cells}</tr>')
    head = ''.join(f'<th colspan="3">{NAMES[k]}</th>' for k in ORDER)
    sub = '<th>PSNR</th><th>SSIM</th><th>SAM</th>' * len(ORDER)
    return (f'<table class="res"><tr><th rowspan="2">noise</th><th rowspan="2">level</th>{head}</tr>'
            f'<tr>{sub}</tr>{"".join(rows)}</table>')


def timing_table():
    lines = (RES / 'summary.md').read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith('| model'))
    rows = [l.strip('|').split('|') for l in lines[i + 2:] if l.startswith('|')]
    gpu = next(l for l in lines if l.startswith('GPU:'))[4:].strip()
    body = ''.join(f'<tr><td>{NAMES.get(r[0].strip(), r[0])}</td>' + ''.join(f'<td>{c.strip()}</td>' for c in r[1:]) + '</tr>'
                   for r in rows)
    return (f'<table class="small"><tr><th>model</th><th>params (M)</th><th>GPU fp32 (ms)</th><th>CPU fp32 (ms)</th></tr>'
            f'{body}</table><p class="note">One 512×512×31 cube, median of timed runs after warm-up. GPU: {gpu}. '
            f'CPU: AMD Ryzen 7 6800HS.</p>')


def main():
    summary = pd.read_csv(RES / 'summary.csv')
    per_cube = pd.read_csv(RES / 'per_cube.csv')
    training_curves()
    text = (OUT / 'report_text.html').read_text(encoding='utf-8')
    overall = per_cube.groupby('method')[['mpsnr', 'mssim', 'sam']].mean()
    fills = {
        'RESULTS_TABLE': results_table(summary),
        'TIMING_TABLE': timing_table(),
        'FIG_LEVELS': img(RES / 'metrics_by_level.png'),
        'FIG_BANDS': img(RES / 'psnr_per_band.png'),
        'FIG_CURVES': img(OUT / 'training_curves.png', '66%'),
    }
    for k in ORDER:
        for metric, fmt in (('mpsnr', '.2f'), ('mssim', '.3f'), ('sam', '.2f')):
            fills[f'{k}_{metric}'] = format(overall.loc[k, metric], fmt)
    for f in sorted(RES.glob('worst_*.png')) + sorted(RES.glob('max_disagreement_*.png')):
        fills[f'FIG_{f.stem.split("_")[0].upper()}_{f.stem.split("_")[1].upper()}'] = img(f)
        fills[f'CAP_{f.stem.split("_")[0].upper()}_{f.stem.split("_")[1].upper()}'] = f.stem
    for k, v in fills.items():
        text = text.replace('{{' + k + '}}', v)
    assert '{{' not in text, text[text.index('{{'):text.index('{{') + 60]
    html = OUT / 'report.html'
    html.write_text(text, encoding='utf-8')

    browser = next((p for p in (shutil.which('msedge'), r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                                shutil.which('google-chrome'), shutil.which('chromium')) if p and Path(p).exists()), None)
    if browser:
        subprocess.run([browser, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={OUT / "report.pdf"}', html.as_uri()], check=True, timeout=120)
        print('wrote', OUT / 'report.pdf')
    else:
        print('no Edge/Chrome found; open report.html and print to PDF')


if __name__ == '__main__':
    main()
