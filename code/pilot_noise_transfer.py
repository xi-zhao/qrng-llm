"""预实验：未经提取的 QZ03 原始比特会不会扭曲首 token 的采样分布，逐比特偏置模型能否预测这种扭曲。

只读分析，不需要模型权重：用 qsample.py 存下的首 token 目标分布（5 个候选，CDF 按 token 编号排列）。
在 data/ 目录下运行：
    python ../code/pilot_noise_transfer.py qz03_qrng_raw.json extracted_bits.npy qsample_results.json
结果见 PLAN.md 第 3 节。"""
import json, math, sys
import numpy as np

raw_path, ext_path, samp_path = sys.argv[1:4]
S = json.load(open(samp_path))
Ps = np.array(S["experiment_A_meta"]["target_probs"], float)       # in ascending token-id order, as sample_from() sees it
toks = S["experiment_A_meta"]["support_tokens"]
cdf = np.cumsum(Ps)
print("support:", [repr(t) for t in toks], "P =", np.round(Ps, 4))

d = json.load(open(raw_path))
B = np.array([[int(c) for c in s] for t in d["tasks"] for s in t["memory"]], dtype=np.int8)   # [shots, 35]
raw = B.reshape(-1)
ext = np.load(ext_path).astype(np.int8).reshape(-1)

def uniforms(bits):
    n = bits.size // 16
    v = bits[:n * 16].reshape(n, 16) @ (1 << np.arange(15, -1, -1))
    return (v + 0.5) / 65536.0

def tv_and_chi2(u):
    k = np.searchsorted(cdf, u, side="right")
    k = np.minimum(k, Ps.size - 1)
    cnt = np.bincount(k, minlength=Ps.size).astype(float)
    n = cnt.sum(); emp = cnt / n
    tv = 0.5 * np.abs(emp - Ps).sum()
    chi = ((cnt - n * Ps) ** 2 / (n * Ps)).sum()
    p = math.exp(-chi / 2) * (1 + chi / 2)          # chi-square survival function, 4 dof (5 categories)
    return n, emp, tv, chi, p

rng = np.random.default_rng(0)
def floor_tv(n, reps=4000):
    c = rng.multinomial(n, Ps / Ps.sum(), size=reps) / n
    t = 0.5 * np.abs(c - Ps).sum(1)
    return t.mean(), np.percentile(t, 97.5)

for name, bits in (("raw (unextracted)", raw), ("extracted", ext)):
    u = uniforms(bits)
    for n in (15000, u.size):
        m, emp, tv, chi, p = tv_and_chi2(u[:n])
        fm, f975 = floor_tv(int(m))
        print(f"{name:18s} N={int(m):6d} TV={tv:.4f} (ideal floor mean {fm:.4f}, 97.5% {f975:.4f})  chi2={chi:8.1f} p={p:.2e}  u_mean={u[:n].mean():.4f}")
    print("   empirical:", np.round(emp, 4))

# theory: token probabilities induced by per-position biases (independent bits, 35 window phases)
p1 = B.mean(0)
def p_less(T, probs1):                    # P(16-bit value < T) for independent bits with P(bit=1)=probs1[j], MSB first
    tot, pref = 0.0, 1.0
    for j in range(16):
        tj = (T >> (15 - j)) & 1
        if tj: tot += pref * (1 - probs1[j])
        pref *= probs1[j] if tj else (1 - probs1[j])
    return tot
Tk = np.minimum(np.ceil(cdf * 65536 - 0.5).astype(int), 65536)          # v < T  <=>  (v+0.5)/65536 < cdf
pred = np.zeros(Ps.size)
for ph in range(35):
    probs = np.array([p1[(ph + j) % 35] for j in range(16)])
    cum = np.array([1.0 if T >= 65536 else p_less(int(T), probs) for T in Tk])
    pred += np.diff(np.concatenate([[0.0], cum])) / 35
print("theory (raw, independent-bit model):", np.round(pred, 4), " TV to P =", round(0.5 * np.abs(pred - Ps).sum(), 4))
u = uniforms(raw); _, emp, *_ = tv_and_chi2(u)
print("TV(empirical raw, theory) =", round(0.5 * np.abs(emp - pred).sum(), 4))
