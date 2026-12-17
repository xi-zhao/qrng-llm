"""预实验的样本外版本：用一半任务估计逐比特偏置，预测另一半任务的原始比特驱动采样时的首 token 频率。

只读分析，不需要模型权重。在 data/ 目录下运行：
    python ../code/pilot_noise_transfer_oos.py
结果见 ANALYSIS_PLAN.md 第 2 节。"""
import json, math
import numpy as np

S = json.load(open("qsample_results.json"))
Ps = np.array(S["experiment_A_meta"]["target_probs"], float)      # 5 个候选 token，按 token 编号排列
cdf = np.cumsum(Ps)
d = json.load(open("qz03_qrng_raw.json"))
T = [np.array([[int(c) for c in s] for s in t["memory"]], dtype=np.int8) for t in d["tasks"]]


def uniforms(bits, w):
    n = bits.size // w
    v = bits[:n * w].reshape(n, w).astype(np.int64) @ (1 << np.arange(w - 1, -1, -1, dtype=np.int64))
    return (v + 0.5) / float(1 << w)


def empirical(u):
    k = np.minimum(np.searchsorted(cdf, u, side="right"), Ps.size - 1)
    c = np.bincount(k, minlength=Ps.size).astype(float)
    return c, c / c.sum()


def predict(p1, w):
    """独立偏置比特模型下的 token 概率；w 与 35 互素，所以 35 种窗口相位各占 1/35。"""
    M = 1 << w
    Tk = np.minimum(np.ceil(cdf * M - 0.5).astype(np.int64), M)

    def p_less(Tv, pr):          # P(w 位整数 < Tv)，各位独立，pr[j] = P(第 j 位为 1)，高位在前
        tot, pref = 0.0, 1.0
        for j in range(w):
            tj = (int(Tv) >> (w - 1 - j)) & 1
            if tj:
                tot += pref * (1 - pr[j])
            pref *= pr[j] if tj else (1 - pr[j])
        return tot

    out = np.zeros(Ps.size)
    for ph in range(35):
        pr = [p1[(ph + j) % 35] for j in range(w)]
        cum = np.array([1.0 if Tv >= M else p_less(Tv, pr) for Tv in Tk])
        out += np.diff(np.concatenate([[0.0], cum])) / 35
    return out


def chi2_sf4(x):                 # 自由度 4 的卡方生存函数（5 个类别）
    return math.exp(-x / 2) * (1 + x / 2)


rng = np.random.default_rng(1)
for w in (16, 32):
    for name, tr, te in (("估计 1-10 / 检验 11-20", T[:10], T[10:]), ("估计 11-20 / 检验 1-10", T[10:], T[:10])):
        p1 = np.concatenate(tr).mean(0)
        cnt, emp = empirical(uniforms(np.concatenate(te).reshape(-1), w))
        n = int(cnt.sum())
        q = predict(p1, w)
        chi_q = ((cnt - n * q) ** 2 / (n * q)).sum()
        chi_p = ((cnt - n * Ps) ** 2 / (n * Ps)).sum()
        floor = 0.5 * np.abs(rng.multinomial(n, Ps / Ps.sum(), size=4000) / n - Ps).sum(1)
        print(f"w={w:2d} {name}: N={n} TV(实测,理想)={0.5 * np.abs(emp - Ps).sum():.4f} "
              f"(噪声底 97.5% 分位 {np.percentile(floor, 97.5):.4f}) TV(实测,预测)={0.5 * np.abs(emp - q).sum():.4f} "
              f"卡方对理想 p={chi2_sf4(chi_p):.1e} 卡方对预测 p={chi2_sf4(chi_q):.3f}")
