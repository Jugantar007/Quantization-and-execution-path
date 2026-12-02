"""Latency ratios with 95% moving-block bootstrap intervals (Tab. 9 and Tab. 10).
usage: python scripts/analysis/latency_bb.py outputs/pi
Reads pi_01_sweep.json, pi_01_threads.json and pi_01_threads_r022_x86.json from that folder."""
import json, sys, numpy as np
P = sys.argv[1]
def runs(f):
    return {(r['model'].replace('.tflite',''), r['threads']): np.asarray(r['invoke_ms_raw'], float)
            for r in json.load(open(f'{P}/{f}'))['runs'] if r['ok']}
def mbb(x, b, rng):
    n=len(x); k=-(-n//b); s=rng.integers(0,n-b+1,k)
    return np.concatenate([x[i:i+b] for i in s])[:n]
def ratio_ci(a, b, block=50, R=4000, seed=0):
    rng=np.random.default_rng(seed)
    bs=[np.median(mbb(a,block,rng))/np.median(mbb(b,block,rng)) for _ in range(R)]
    return np.median(a)/np.median(b), *np.percentile(bs,[2.5,97.5])
def ac1(x):
    x=x-x.mean(); return np.sum(x[1:]*x[:-1])/np.sum(x*x)

sw = runs('pi_01_sweep.json'); th = runs('pi_01_threads.json'); x86 = runs('pi_01_threads_r022_x86.json')

print("=== Table 10: Pi, 4 threads, speed-up vs FP32 = median(FP32)/median(build), 95% moving-block bootstrap CI (block 50) ===")
for (m,t),x in sorted(sw.items(), key=lambda kv: np.median(kv[1])):
    fp = sw[(m.split('_')[0]+'_fp32',4)]
    r,lo,hi = ratio_ci(fp,x)
    print(f"{m:32s} median {np.median(x):7.2f} ms  speed-up {r:5.2f}x  [{lo:.2f}, {hi:.2f}]  lag1-AC {ac1(x):+.2f}")

print("\n=== Table 11: ratio median(dynrange)/median(INT8 per-channel) for SER; >1 => INT8 faster ===")
for name,d in [('x86',x86),('Pi',th)]:
    for t in (1,2,4,8):
        if ('ser_dynrange',t) in d:
            a,b=d[('ser_dynrange',t)],d[('ser_int8_full_perchannel',t)]
            r,lo,hi=ratio_ci(a,b)
            win = f"INT8 {r:.2f}x" if r>1 else f"dynamic range {1/r:.2f}x"
            print(f"{name:3s} {t} thr: dyn {np.median(a):7.2f}  int8 {np.median(b):7.2f}  ratio {r:.3f} [{lo:.3f}, {hi:.3f}]  winner {win}  AC1 dyn {ac1(a):+.2f} int8 {ac1(b):+.2f}")

print("\n=== block-size sensitivity (SER Pi 4 thr, FER int8 vs fp32 4 thr) ===")
for blk in (10,25,50,100):
    r,lo,hi=ratio_ci(th[('ser_dynrange',4)],th[('ser_int8_full_perchannel',4)],block=blk)
    r2,lo2,hi2=ratio_ci(sw[('fer_fp32',4)],sw[('fer_int8_full_perchannel',4)],block=blk)
    print(f"block {blk:3d}: SER dyn/int8 [{lo:.3f},{hi:.3f}]   FER fp32/int8 [{lo2:.2f},{hi2:.2f}]")
