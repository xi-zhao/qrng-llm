"""阶段 1（C1）：噪声传递律的条件网格验证。

用未提取的原始比特拼成 w 位均匀数，按逆 CDF 采样首个新 token，比较实测频率与两种预测：
  M0     独立偏置比特模型的精确计算（35 位周期，逐相位加权）；
  M0-lin 一阶近似：CDF 畸变 ΔF(x) = 2·δ̄·T_w(x)，δ̄ = 1/2 − 平均 p₁，T_w 为截断到 w 位的 Takagi 函数。
偏置只用训练半（任务 1-10 或 11-20）估计，频率在另一半上测，两者不重叠。

条件网格（ANALYSIS_PLAN.md 第 2 节）：50 个提示 × 3 组采样参数 × 2 种 CDF 排列 × 2 个模型 × 2 种位宽，
两个拆分方向。主判据只用"任务 1-10 估计、任务 11-20 检验"的方向，反方向作为稳健性检查。

在项目根目录运行：  python code/phase1_transfer.py
输出：data/phase1/transfer_grid.json（逐条件结果）、data/phase1/transfer_summary.json（判据汇总）
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import chi2 as chi2dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RAW = "data/qz03_qrng_raw.json"
PROMPTS = "data/prompts_tinystories_valid50.json"
OUT_GRID = "data/phase1/transfer_grid.json"
OUT_SUM = "data/phase1/transfer_summary.json"
SAMPLING = {"S1": (1.0, 0.90), "S2": (0.7, 0.95), "S3": (1.3, 0.95)}   # (温度, top-p)；S1 为现稿参数
ORDERS = ("id", "desc")
WIDTHS = (16, 32)
ALPHA = 0.01
FLOOR_REPS = 500
RNG = np.random.default_rng(20261112)


# ---------------- 原始比特 ----------------
def load_tasks():
    d = json.load(open(RAW))
    return [np.array([[int(c) for c in s] for s in t["memory"]], dtype=np.int8) for t in d["tasks"]]


def uniforms_int(bits, w):
    n = bits.size // w
    return bits[:n * w].reshape(n, w).astype(np.int64) @ (np.int64(1) << np.arange(w - 1, -1, -1, dtype=np.int64))


# ---------------- 两种预测 ----------------
def thresholds(cdf, w):
    """token k 被选中 ⇔ v < T_k，T_k = ceil(c_k·2^w − 0.5)；与 qsample.py 的 u = (v+0.5)/2^w、side='right' 一致。"""
    M = np.int64(1) << w
    T = np.ceil(cdf * float(M) - 0.5).astype(np.int64)
    T[-1] = M
    return np.minimum(T, M)


def q_exact(T, p1, w, phase_w):
    """M0：P(V < T) 按 35 个相位加权平均；各位独立，第 j 位（高位在前）取 1 的概率为 p1[(相位 + j) mod 35]。"""
    M = np.int64(1) << w
    inner = T < M
    Ti = T[inner]
    bits = ((Ti[:, None] >> np.arange(w - 1, -1, -1, dtype=np.int64)[None, :]) & 1).astype(bool)
    F = np.zeros(T.size)
    Fi = np.zeros(Ti.size)
    for ph, wt in enumerate(phase_w):
        if wt == 0:
            continue
        pr = p1[(ph + np.arange(w)) % 35]
        match = np.where(bits, pr[None, :], 1 - pr[None, :])           # P(b_j = T_j)
        prefix = np.cumprod(np.concatenate([np.ones((Ti.size, 1)), match[:, :-1]], axis=1), axis=1)
        Fi += wt * (bits * prefix * (1 - pr)[None, :]).sum(1)
    F[inner] = Fi
    F[~inner] = 1.0
    return np.diff(np.concatenate([[0.0], F]))


def takagi_dyadic(T, w):
    """T_w(x) = Σ_{n<w} s(2^n x)/2^n 在 x = T/2^w 处的精确值，s 为到最近整数的距离。"""
    out = np.zeros(T.size)
    for n in range(w):
        m = np.int64(1) << (w - n)
        a = T % m
        out += np.minimum(a, m - a) / float(m) / float(1 << n)
    return out


def q_linear(T, p1, w):
    M = np.int64(1) << w
    delta = 0.5 - float(np.mean(p1))
    F = T / float(M) + 2 * delta * takagi_dyadic(T, w)
    F[-1] = 1.0
    return np.diff(np.concatenate([[0.0], F]))


# ---------------- 检验 ----------------
def chi2_p(counts, probs):
    n = counts.sum()
    exp = n * probs
    order = np.argsort(exp)[::-1]
    mc, me, ac, ae = [], [], 0.0, 0.0
    for c, e in zip(counts[order], exp[order]):
        ac += c
        ae += e
        if ae >= 5:
            mc.append(ac); me.append(ae); ac = ae = 0.0
    if ae > 0:
        if mc:
            mc[-1] += ac; me[-1] += ae
        else:
            mc.append(ac); me.append(ae)
    mc, me = np.array(mc), np.array(me)
    if mc.size < 2:
        return 1.0
    stat = float(((mc - me) ** 2 / me).sum())
    return float(chi2dist.sf(stat, mc.size - 1))


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


def floor975(P, n):
    sims = RNG.multinomial(n, P / P.sum(), size=FLOOR_REPS) / n
    return float(np.percentile(0.5 * np.abs(sims - P).sum(1), 97.5))


# ---------------- 模型 ----------------
def topp(logits, temp, top_p):
    z = logits.astype(np.float64) / temp
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    k = int(np.searchsorted(cum, top_p)) + 1
    keep = order[:k]
    q = p[keep] / p[keep].sum()
    return keep, q


def logits_stories15m(prompts):
    from model import load, Tokenizer, forward_fp
    cfg, W = load()
    tok = Tokenizer()
    return [forward_fp(cfg, W, tok.encode(p))[-1] for p in prompts]


def logits_qwen(prompts):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = os.path.join(HERE, "..", "model", "qwen2.5-0.5b-instruct")
    tk = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    m.eval()
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = tk(p, return_tensors="pt").input_ids
            out.append(m(ids).logits[0, -1].numpy().copy())
    return out


# ---------------- 主程序 ----------------
def main():
    t0 = time.time()
    prompts = json.load(open(PROMPTS))["prompts"]
    tasks = load_tasks()
    halves = {"A": np.concatenate(tasks[:10]), "B": np.concatenate(tasks[10:])}
    splits = {"fitA_testB": ("A", "B"), "fitB_testA": ("B", "A")}
    logits = {"stories15M": logits_stories15m(prompts), "qwen2.5-0.5b": logits_qwen(prompts)}
    print(f"logits ready ({time.time() - t0:.0f}s)")

    rows = []
    for split, (fit, test) in splits.items():
        p1 = halves[fit].mean(0).astype(float)
        test_bits = halves[test].reshape(-1)
        for w in WIDTHS:
            v = uniforms_int(test_bits, w)
            n = v.size
            phase_w = np.bincount((np.arange(n) * w) % 35, minlength=35) / n
            for mname, L in logits.items():
                for pi, lg in enumerate(L):
                    for sname, (temp, top_p) in SAMPLING.items():
                        keep, q = topp(lg, temp, top_p)
                        for order in ORDERS:
                            idx = np.argsort(keep) if order == "id" else np.argsort(-q, kind="stable")
                            P = q[idx]
                            cdf = np.cumsum(P)
                            cdf[-1] = 1.0
                            T = thresholds(cdf, w)
                            k = np.searchsorted(T, v, side="right")          # v < T_k 的最小 k
                            counts = np.bincount(np.minimum(k, P.size - 1), minlength=P.size).astype(float)
                            emp = counts / n
                            Q = q_exact(T, p1, w, phase_w)
                            Ql = q_linear(T, p1, w)
                            fl = floor975(P, n)
                            top = int(np.argmax(P))
                            rows.append(dict(
                                split=split, w=w, model=mname, prompt=pi, sampling=sname, order=order, n=int(n),
                                support=int(P.size), floor975=fl,
                                tv_emp_P=tv(emp, P), tv_Q_P=tv(Q, P), tv_emp_Q=tv(emp, Q),
                                tv_Qlin_P=tv(Ql, P), tv_emp_Qlin=tv(emp, Ql),
                                p_vs_P=chi2_p(counts, P), p_vs_Q=chi2_p(counts, Q), p_vs_Qlin=chi2_p(counts, Ql),
                                top_P=float(P[top]), top_emp=float(emp[top]), top_Q=float(Q[top]), top_Qlin=float(Ql[top])))
            print(f"{split} w={w} done ({time.time() - t0:.0f}s, rows={len(rows)})")

    json.dump(rows, open(OUT_GRID, "w"))
    summarize_grid(rows, list(logits))


def summarize_grid(all_rows, models):
    # 截断后只剩 1 个候选 token 的条件，采样结果确定，与随机数无关，不计入判据
    rows = [r for r in all_rows if r["support"] >= 2]
    n_degenerate = len(all_rows) - len(rows)
    splits = sorted({r["split"] for r in rows})

    def summarize(sel):
        big = [r for r in sel if r["tv_Q_P"] >= 2 * r["floor975"]]
        ratio = np.array([r["tv_emp_Q"] / r["floor975"] for r in sel])
        return dict(
            conditions=len(sel),
            large_shift_conditions=len(big),
            crit1_reject_P_in_large=float(np.mean([r["p_vs_P"] < ALPHA for r in big])) if big else None,
            crit2_not_reject_Q=float(np.mean([r["p_vs_Q"] >= ALPHA for r in sel])),
            not_reject_Qlin=float(np.mean([r["p_vs_Qlin"] >= ALPHA for r in sel])),
            ratio_tv_emp_Q_to_floor=dict(median=float(np.median(ratio)), p90=float(np.percentile(ratio, 90)),
                                         max=float(ratio.max())),
            median_tv_emp_P=float(np.median([r["tv_emp_P"] for r in sel])),
            median_tv_Q_P=float(np.median([r["tv_Q_P"] for r in sel])),
            median_floor975=float(np.median([r["floor975"] for r in sel])),
        )

    summary = {"excluded_single_token_conditions": n_degenerate, "conditions_total": len(all_rows)}
    for split in splits:
        for w in WIDTHS:
            sel = [r for r in rows if r["split"] == split and r["w"] == w]
            summary[f"{split}_w{w}"] = summarize(sel)
            for mname in models:
                summary[f"{split}_w{w}_{mname}"] = summarize([r for r in sel if r["model"] == mname])
            for order in ORDERS:
                summary[f"{split}_w{w}_{order}"] = summarize([r for r in sel if r["order"] == order])
    prim = [r for r in rows if r["split"] == "fitA_testB"]
    summary["primary_fitA_testB_all"] = summarize(prim)
    g1 = summary["primary_fitA_testB_all"]
    summary["gate_G1"] = dict(crit1_pass=bool(g1["crit1_reject_P_in_large"] is not None and g1["crit1_reject_P_in_large"] >= 0.9),
                              crit2_pass=bool(g1["crit2_not_reject_Q"] >= 0.9))
    json.dump(summary, open(OUT_SUM, "w"), ensure_ascii=False, indent=1)
    for k in ("primary_fitA_testB_all", "fitA_testB_w16", "fitA_testB_w32", "fitB_testA_w16", "fitB_testA_w32"):
        s = summary[k]
        print(f"{k}: n={s['conditions']} 大偏移条件 {s['large_shift_conditions']}，判据1 {s['crit1_reject_P_in_large']:.3f}，"
              f"判据2 {s['crit2_not_reject_Q']:.3f}，一阶近似不拒绝 {s['not_reject_Qlin']:.3f}，"
              f"TV(实测,预测)/噪声底 中位 {s['ratio_tv_emp_Q_to_floor']['median']:.2f} p90 {s['ratio_tv_emp_Q_to_floor']['p90']:.2f}")
    print("G1:", summary["gate_G1"], f"| 排除单 token 条件 {n_degenerate}/{len(all_rows)}")


if __name__ == "__main__":
    if "--summary-only" in sys.argv:
        g = json.load(open(OUT_GRID))
        summarize_grid(g, sorted({r["model"] for r in g}))
    else:
        main()
