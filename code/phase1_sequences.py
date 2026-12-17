"""阶段 1（C1 序列级）：原始比特驱动的生成与 M0 模型模拟的生成，在序列统计量上是否一致。

三组生成，提示按 50 条提示轮换，采样参数 S1（温度 1.0、top-p 0.9），每条 20 个 token：
  raw    用任务 11-20 的原始比特拼成的 w 位均匀数（不重叠地顺序取用）；
  M0     按任务 1-10 估计的逐比特偏置模拟独立比特流，保持 35 位周期，再拼成均匀数；
  ideal  CSPRNG（os.urandom）均匀数，作为参照。
统计量：每步选中当前分布中概率最高 token 的比例；所选 token 在采样分布下的平均对数概率。
判据（ANALYSIS_PLAN.md 第 2 节）：raw 与 M0 之差的 bootstrap 95% 置信区间包含 0。

在项目根目录运行：  python code/phase1_sequences.py
输出：data/phase1/sequences.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import load, Tokenizer, forward_fp      # noqa: E402
from phase1_transfer import load_tasks, uniforms_int, topp, thresholds   # noqa: E402

PROMPTS = "data/prompts_tinystories_valid50.json"
OUT = "data/phase1/sequences.json"
STEPS = 20
TEMP, TOP_P = 1.0, 0.90
CONFIGS = [(32, "id"), (32, "desc"), (16, "id")]
BOOT = 10000


def sim_m0_uniforms(p1, n_uniforms, w, rng):
    nbits = n_uniforms * w
    pos = np.arange(nbits) % 35
    bits = (rng.random(nbits) < p1[pos]).astype(np.int8)
    return uniforms_int(bits, w)


def ideal_uniforms(n_uniforms, w):
    raw = np.frombuffer(os.urandom(n_uniforms * 8), dtype=np.uint64)
    return (raw >> np.uint64(64 - w)).astype(np.int64)


def generate(cfg, W, tok, prompts, vs, w, order):
    """vs：整数均匀数序列；每条序列消耗 STEPS 个。返回每条序列的 (top 比例, 平均 log p)。"""
    nseq = vs.size // STEPS
    top_frac, mean_lp = np.zeros(nseq), np.zeros(nseq)
    for s in range(nseq):
        seq = tok.encode(prompts[s % len(prompts)])
        hits, lp = 0, 0.0
        for t in range(STEPS):
            keep, q = topp(forward_fp(cfg, W, seq)[-1], TEMP, TOP_P)
            idx = np.argsort(keep) if order == "id" else np.argsort(-q, kind="stable")
            ids, P = keep[idx], q[idx]
            cdf = np.cumsum(P)
            cdf[-1] = 1.0
            k = min(int(np.searchsorted(thresholds(cdf, w), vs[s * STEPS + t], side="right")), P.size - 1)
            hits += int(P[k] == P.max())
            lp += float(np.log(P[k]))
            seq.append(int(ids[k]))
        top_frac[s], mean_lp[s] = hits / STEPS, lp / STEPS
    return top_frac, mean_lp


def boot_ci(a, b, rng):
    da = rng.choice(a, size=(BOOT, a.size)).mean(1)
    db = rng.choice(b, size=(BOOT, b.size)).mean(1)
    d = da - db
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261112)
    prompts = json.load(open(PROMPTS))["prompts"]
    tasks = load_tasks()
    p1 = np.concatenate(tasks[:10]).mean(0).astype(float)
    test_bits = np.concatenate(tasks[10:]).reshape(-1)
    cfg, W = load()
    tok = Tokenizer()
    results = []
    for w, order in CONFIGS:
        v_raw = uniforms_int(test_bits, w)
        n_raw = (v_raw.size // STEPS) * STEPS
        arms = {"raw": v_raw[:n_raw],
                "M0": sim_m0_uniforms(p1, 2 * n_raw, w, rng),
                "ideal": ideal_uniforms(n_raw, w)}
        stats = {}
        for name, vs in arms.items():
            tf, lp = generate(cfg, W, tok, prompts, vs, w, order)
            stats[name] = dict(n_seq=int(tf.size), top_frac=tf, mean_lp=lp)
            print(f"w={w} {order} {name}: {tf.size} seq, top {tf.mean():.4f}, logp {lp.mean():.4f} ({time.time() - t0:.0f}s)")
        res = dict(w=w, order=order, temp=TEMP, top_p=TOP_P, steps=STEPS)
        for metric in ("top_frac", "mean_lp"):
            for a, b in (("raw", "M0"), ("raw", "ideal"), ("M0", "ideal")):
                diff, lo, hi = boot_ci(stats[a][metric], stats[b][metric], rng)
                res[f"{metric}_{a}_minus_{b}"] = dict(diff=diff, ci95=[lo, hi], contains_0=bool(lo <= 0 <= hi))
            for name in arms:
                res[f"{metric}_{name}_mean"] = float(stats[name][metric].mean())
        res["n_seq"] = {k: v["n_seq"] for k, v in stats.items()}
        res["criterion_pass"] = bool(res["top_frac_raw_minus_M0"]["contains_0"] and res["mean_lp_raw_minus_M0"]["contains_0"])
        results.append(res)
        json.dump(results, open(OUT, "w"), ensure_ascii=False, indent=1)
    for r in results:
        print(f"w={r['w']} {r['order']}: raw-M0 top {r['top_frac_raw_minus_M0']['diff']:+.4f} {r['top_frac_raw_minus_M0']['ci95']}, "
              f"logp {r['mean_lp_raw_minus_M0']['diff']:+.4f} {r['mean_lp_raw_minus_M0']['ci95']} → {'通过' if r['criterion_pass'] else '不通过'}；"
              f"raw-ideal top {r['top_frac_raw_minus_ideal']['diff']:+.4f} {r['top_frac_raw_minus_ideal']['ci95']}")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
