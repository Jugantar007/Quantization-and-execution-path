# usage: python scripts/analysis/fig5_calibration.py outputs/quant/calib10/calib10_fer_xnnpack.json outputs/quant/quant_calibration_sensitivity_fer.json fig5.png
"""Redraw Fig. 5 in the paper's existing style.
usage: fig5.py <fer_xnnpack.json> <fer_reference.json> <out.png>
(a) per-configuration mean +/- SD on the XNNPACK path; (b) pooled range, reference vs XNNPACK."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

xj, rj, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 15})
K = '#2b2b2b'

fig = plt.figure(figsize=(10.2, 4.68), dpi=200)
gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.25], wspace=0.14)
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

runs = xj['runs']
nseed = len({r['seed'] for r in runs})
labels, means, sds = [], [], []
for n in xj['counts']:
    for bal in (True, False):
        acc = np.array([r['accuracy'] for r in runs if r['n_samples'] == n and r['balanced'] == bal]) * 100
        labels.append(f"n={n}\n{'bal.' if bal else 'nat.'}"); means.append(acc.mean()); sds.append(acc.std(ddof=0))
x = np.arange(len(labels))
a.errorbar(x, means, yerr=sds, fmt='o', color=K, capsize=5, ms=6, lw=1.6, capthick=1.6)
fp = xj['fp32_baseline_accuracy'] * 100
a.axhline(fp, ls='--', color=K, lw=1.3)
a.text(x[-1] + 0.3, fp + 0.6, f'FP32 {fp:.2f}', ha='right', va='bottom', fontsize=13)
a.set_xticks(x); a.set_xticklabels(labels, fontsize=13)
a.set_ylabel('Full-INT8 test accuracy (%)', fontsize=14)
a.set_title(f'(a) XNNPACK delegate, mean ± SD over {nseed} seeds', fontsize=14)

ys = [55, 60, 65, 70, 75, 80, 85]
for ax in (a, b):
    ax.set_ylim(53.5, 88); ax.set_yticks(ys)
    ax.spines[['top', 'right']].set_visible(False)

for i, (j, name) in enumerate(((rj, 'Reference\nkernels'), (xj, 'XNNPACK\ndelegate'))):
    acc = np.array([r['accuracy'] for r in j['runs']]) * 100
    m, s, lo, hi = acc.mean(), acc.std(ddof=0), acc.min(), acc.max()
    b.bar(i, hi - lo, bottom=lo, width=0.18, color='#b5b5b5', zorder=1)
    b.errorbar(i, m, yerr=s, fmt='o', color=K, capsize=9, ms=8, lw=1.6, capthick=1.6, zorder=2)
    b.text(i + 0.14, hi, f'{hi:.1f}', va='center', fontsize=13)
    b.text(i + 0.14, lo, f'{lo:.1f}', va='center', fontsize=13)
    b.text(i - 0.13, m, f'{m:.1f}', va='center', ha='right', fontsize=13)
nx = len(xj['runs']); nr = len(rj['runs'])
sr = len({r['seed'] for r in rj['runs']})
b.set_xticks([0, 1]); b.set_xticklabels([f"Reference\n({len({r['seed'] for r in rj['runs']})} seeds)", f"XNNPACK\n({nseed} seeds)"], fontsize=13)
b.set_xlim(-0.6, 1.75)
b.set_title('(b) Pooled over all draws', fontsize=14)
fig.savefig(out, bbox_inches='tight', pad_inches=0.04, facecolor='white')
from PIL import Image
print(out, Image.open(out).size)
