"""Summarise a quant_04 calibration-sensitivity JSON for Table 7 and Section 5.5.
usage: python scripts/analysis/calib_stats.py <fer.json> <ser.json> [label]
SD is the population SD (ddof=0), matching the summary block the quant_04 script writes."""
import json, sys
import numpy as np


def load(p):
    j = json.load(open(p))
    return j, j['runs']


def block(runs, key='accuracy'):
    a = np.array([r[key] for r in runs]) * 100
    return dict(n=len(a), mean=a.mean(), sd=a.std(ddof=0), mn=a.min(), mx=a.max(), spread=a.max() - a.min())


def report(path, tag, key='accuracy'):
    j, runs = load(path)
    seeds = sorted({r['seed'] for r in runs})
    print(f'== {tag} ({path.split("/")[-1]}): {len(runs)} runs, seeds {seeds}, FP32 baseline {j["fp32_baseline_accuracy"]*100:.2f}%  [{key}]')
    rows = {}
    for n in j['counts']:
        for bal in (True, False):
            sel = [r for r in runs if r['n_samples'] == n and r['balanced'] == bal]
            b = block(sel, key)
            rows[(n, bal)] = b
            print(f"  n={n:3d} {'balanced' if bal else 'natural ':8s}  mean {b['mean']:6.2f}  SD {b['sd']:5.2f}  min {b['mn']:6.2f}  max {b['mx']:6.2f}  spread {b['spread']:6.2f}  (runs {b['n']})")
    P = block(runs, key)
    print(f"  pooled            mean {P['mean']:6.2f}  SD {P['sd']:5.2f}  min {P['mn']:6.2f}  max {P['mx']:6.2f}  spread {P['spread']:6.2f}  (runs {P['n']})")
    for n in j['counts']:
        b = block([r for r in runs if r['n_samples'] == n], key)
        print(f"  size n={n:3d}: mean {b['mean']:6.2f}  SD {b['sd']:5.2f}")
    for bal in (True, False):
        b = block([r for r in runs if r['balanced'] == bal], key)
        print(f"  {'balanced' if bal else 'natural '}: mean {b['mean']:6.2f}  SD {b['sd']:5.2f}")
    worst = max(rows.items(), key=lambda kv: kv[1]['spread'])
    print(f"  largest within-configuration seed spread: {worst[1]['spread']:.2f} at n={worst[0][0]} {'balanced' if worst[0][1] else 'natural'}")
    best = min(rows.items(), key=lambda kv: kv[1]['spread'])
    print(f"  smallest within-configuration seed spread: {best[1]['spread']:.2f} at n={best[0][0]} {'balanced' if best[0][1] else 'natural'}")
    # does seeds 0-2 reproduce the old run? (printed for the caller to compare)
    return j, runs, rows, P


if __name__ == '__main__':
    report(sys.argv[1], 'FER')
    report(sys.argv[2], 'SER', 'accuracy')
    j, runs = load(sys.argv[2])
    if 'accuracy_4class' in runs[0]:
        report(sys.argv[2], 'SER 4-class', 'accuracy_4class')
