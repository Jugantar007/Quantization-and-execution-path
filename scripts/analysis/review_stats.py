"""
review_stats.py  Paired accuracy statistics and latency ratio intervals.

1) accuracy : paired-bootstrap CI on an accuracy difference, gained/lost/
              disagreement counts, and an equivalence (TOST) check at several
              margins.

   python review_stats.py accuracy --labels y_true.npy --a fp32_preds.npy --b dynrange_preds.npy

   - labels : the true class of every test sample (1948 facial / 240 speech), in a fixed order
   - a, b   : the predicted class of every sample for build A and build B, in the same order
   - the difference is reported as A minus B (same convention as the McNemar table)

2) latency  : ratio of medians with a moving-block bootstrap CI

   python review_stats.py latency --a dynrange_pi_4t.csv --b int8_pi_4t.csv --block 50

   - a, b   : the per-repetition invoke() timings (ms) for each build, in the order
              they were recorded (order matters for the block bootstrap)
   - ratio is median(A) / median(B); > 1 means A is slower

Accepted file types: .npy, or .csv/.txt with one number per line (a header line is skipped).
"""
import argparse
import numpy as np


def load(path):
    if path.endswith(".npy"):
        return np.load(path).ravel()
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip().split(",")[-1]
            try:
                vals.append(float(line))
            except ValueError:
                continue  # skip header / blank lines
    return np.asarray(vals)


def accuracy_cmd(args):
    y = load(args.labels).astype(int)
    a = load(args.a).astype(int)
    b = load(args.b).astype(int)
    assert len(y) == len(a) == len(b), "labels and predictions must be the same length and order"
    n = len(y)
    ca, cb = (a == y), (b == y)

    acc_a, acc_b = ca.mean() * 100, cb.mean() * 100
    diff = acc_a - acc_b

    # comment #12: counts
    gained = int(np.sum(~ca & cb))      # B right, A wrong
    lost = int(np.sum(ca & ~cb))        # A right, B wrong
    disagree_pred = int(np.sum(a != b))  # different predicted label (top-1 disagreement)

    # comments #2/#10/#30: paired bootstrap - resample SAMPLE INDICES, same index for A and B
    rng = np.random.default_rng(args.seed)
    d = ca.astype(float) - cb.astype(float)
    idx = rng.integers(0, n, size=(args.resamples, n))
    boot = d[idx].mean(axis=1) * 100
    lo95, hi95 = np.percentile(boot, [2.5, 97.5])
    lo90, hi90 = np.percentile(boot, [5, 95])

    print(f"n = {n}")
    print(f"Accuracy A = {acc_a:.2f}%  ({int(ca.sum())}/{n})")
    print(f"Accuracy B = {acc_b:.2f}%  ({int(cb.sum())}/{n})")
    print(f"Delta (A - B) = {diff:+.2f} pts")
    print(f"95% paired-bootstrap CI = [{lo95:+.2f}, {hi95:+.2f}]  ({args.resamples} resamples)")
    print()
    print("Counts (comment #12):")
    print(f"  B right, A wrong (gained by B) = {gained}")
    print(f"  A right, B wrong (lost by B)   = {lost}")
    print(f"  net = {gained - lost:+d} images  -> should equal {-(diff) * n / 100:+.0f}")
    print(f"  top-1 predictions differ       = {disagree_pred} ({disagree_pred / n * 100:.1f}%), "
          f"agreement = {1 - disagree_pred / n:.3f}")
    print(f"  correctness differs (McNemar discordant pairs) = {gained + lost}")
    print()
    print("Equivalence (TOST convention: 90% CI must sit inside +/- margin):")
    print(f"  90% CI = [{lo90:+.2f}, {hi90:+.2f}]")
    for m in args.margins:
        ok = (lo90 > -m) and (hi90 < m)
        print(f"  +/- {m:.1f} pts : {'EQUIVALENT' if ok else 'not shown'}")


def block_bootstrap_medians(x, block, rng):
    """Moving-block bootstrap of one timing series: keeps runs of `block` consecutive reps together."""
    n = len(x)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=k)
    return np.concatenate([x[s:s + block] for s in starts])[:n]


def latency_cmd(args):
    a, b = load(args.a), load(args.b)
    rng = np.random.default_rng(args.seed)
    ratio = np.median(a) / np.median(b)
    boots = np.empty(args.resamples)
    for i in range(args.resamples):
        boots[i] = (np.median(block_bootstrap_medians(a, args.block, rng)) /
                    np.median(block_bootstrap_medians(b, args.block, rng)))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # lag-1 autocorrelation: shows why repetitions are not independent
    def ac1(x):
        x = x - x.mean()
        return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))

    print(f"A: n={len(a)}, median={np.median(a):.2f} ms, lag-1 autocorrelation={ac1(a):.2f}")
    print(f"B: n={len(b)}, median={np.median(b):.2f} ms, lag-1 autocorrelation={ac1(b):.2f}")
    print(f"Ratio of medians A/B = {ratio:.2f}x")
    print(f"95% moving-block bootstrap CI = [{lo:.2f}, {hi:.2f}]x  "
          f"(block = {args.block} reps, {args.resamples} resamples)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("accuracy")
    pa.add_argument("--labels", required=True)
    pa.add_argument("--a", required=True)
    pa.add_argument("--b", required=True)
    pa.add_argument("--resamples", type=int, default=10000)
    pa.add_argument("--margins", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    pa.add_argument("--seed", type=int, default=0)

    pl = sub.add_parser("latency")
    pl.add_argument("--a", required=True)
    pl.add_argument("--b", required=True)
    pl.add_argument("--block", type=int, default=50)
    pl.add_argument("--resamples", type=int, default=2000)
    pl.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    accuracy_cmd(args) if args.cmd == "accuracy" else latency_cmd(args)
