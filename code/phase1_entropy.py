"""阶段 1（C2）：用现有原始比特做统计路线的熵认证，并按 ANALYSIS_PLAN.md 第 3 节的取用规则定提取率。

三种方法：
  A. 逐比特最常见值估计（现稿做法，99% 置信上界）；
  B. NIST SP 800-90B 官方工具的非 IID 全套估计（读取 data/phase1/ea/ea_non_iid_raw.txt）；
  C. 考虑串扰和漂移的联合估计：相关显著的比特对（Benjamini-Hochberg，FDR 0.05）连成簇，
     簇内直接估计联合分布最大概率的 Clopper-Pearson 99% 上界；按 10^4 shots 的块分别估计，取最不利的一块。
认证熵率取三者的最小值；提取率 = (认证熵率 × 7000 − 200) × 0.95 / 7000，向下取到 8 的倍数。

在项目根目录运行：  python code/phase1_entropy.py
输出：data/phase1/entropy.json
"""
import json
import re
from math import log2

import numpy as np
from scipy.stats import beta, norm

RAW = "data/qz03_qrng_raw.json"
EA_OUT = "data/phase1/ea/ea_non_iid_raw.txt"
OUT = "data/phase1/entropy.json"
N_IN, EPS_LOSS, MARGIN = 7000, 200, 0.95
CONF = 0.99


def cp_upper(k, n, conf=CONF):
    """单侧 Clopper-Pearson 置信上界。"""
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def per_bit_mcv(B):
    """现稿做法：逐比特 p_max 加正态近似的 99% 置信上界。"""
    N = B.shape[0]
    p1 = B.mean(0)
    pmax = np.maximum(p1, 1 - p1)
    pu = np.minimum(1.0, pmax + norm.ppf(CONF) * np.sqrt(pmax * (1 - pmax) / N))
    return float((-np.log2(pu)).mean())


def significant_pairs(B, q=0.05):
    N, Q = B.shape
    r = np.corrcoef(B.T.astype(float))
    iu = np.triu_indices(Q, 1)
    rv = r[iu]
    pv = 2 * norm.sf(np.abs(rv) * np.sqrt(N))          # H0: 不相关，r·sqrt(N) 近似标准正态
    order = np.argsort(pv)
    m = pv.size
    passed = np.zeros(m, bool)
    kmax = 0
    for rank, idx in enumerate(order, start=1):        # Benjamini-Hochberg
        if pv[idx] <= q * rank / m:
            kmax = rank
    passed[order[:kmax]] = True
    pairs = [(int(iu[0][k]), int(iu[1][k]), float(rv[k]), float(pv[k])) for k in np.where(passed)[0]]
    return pairs


def clusters_from_pairs(pairs, Q):
    parent = list(range(Q))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, *_ in pairs:
        parent[find(a)] = find(b)
    groups = {}
    for q in range(Q):
        groups.setdefault(find(q), []).append(q)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g))


def joint_entropy(Bblk, clusters):
    """各簇联合最大概率的 CP 99% 上界 → 每个 35 比特字的最小熵下界。"""
    n = Bblk.shape[0]
    total, detail = 0.0, []
    for g in clusters:
        sub = Bblk[:, g]
        codes = sub @ (1 << np.arange(len(g)))
        kmax = int(np.bincount(codes).max())
        pu = cp_upper(kmax, n)
        h = -log2(pu)
        total += h
        detail.append(dict(bits=g, size=len(g), max_count=kmax, n=n, p_upper=pu, h_min=h,
                           h_indep_sum=float(sum(-log2(cp_upper(int(max(Bblk[:, q].sum(), n - Bblk[:, q].sum())), n)) for q in g))))
    return total, detail


def main():
    d = json.load(open(RAW))
    tasks = [np.array([[int(c) for c in s] for s in t["memory"]], dtype=np.int64) for t in d["tasks"]]
    B = np.concatenate(tasks)
    N, Q = B.shape
    blocks = {"tasks 1-10": np.concatenate(tasks[:10]), "tasks 11-20": np.concatenate(tasks[10:]), "all": B}

    # A. 逐比特 MCV
    A = {k: per_bit_mcv(v) for k, v in blocks.items()}

    # B. NIST SP 800-90B 非 IID
    txt = open(EA_OUT).read()
    h90b = float(re.search(r"H_original:\s*([0-9.]+)", txt).group(1))
    estimators = {m.group(1).strip(): float(m.group(2)) for m in re.finditer(r"\n\t(.+?) = ([0-9.]+) / 1 bit", txt)}

    # C. 联合估计
    pairs = significant_pairs(B)
    clusters = clusters_from_pairs(pairs, Q)
    C = {}
    for k in ("tasks 1-10", "tasks 11-20"):
        tot, det = joint_entropy(blocks[k], clusters)
        C[k] = dict(rate=tot / Q, per_word=tot, clusters=[x for x in det if x["size"] > 1])
    c_rate = min(v["rate"] for v in C.values())

    rates = {"A_per_bit_mcv": A["all"], "B_sp800_90b_non_iid": h90b, "C_joint_worst_block": c_rate}
    h_cert = min(rates.values())
    m_out = int((h_cert * N_IN - EPS_LOSS) * MARGIN)
    m_out -= m_out % 8
    m_old = 5496
    need_old = (m_old + EPS_LOSS) / N_IN       # 现稿提取率在 ε=2^-100 下要求的最小熵率

    out = dict(
        raw_bits=int(B.size), shots=int(N), conf=CONF,
        A_per_bit_mcv=A, B_sp800_90b=dict(H_original=h90b, estimators=estimators,
                                         note="700000 个样本，少于工具建议的 10^6；取各估计量的最小值"),
        C_joint=dict(significant_pairs=[dict(a=a, b=b, r=r, p=p) for a, b, r, p in pairs],
                     cluster_sizes=[len(g) for g in clusters if len(g) > 1], blocks=C),
        rates=rates, certified_rate=h_cert, binding_method=min(rates, key=rates.get),
        old_extraction=dict(m_out=m_old, rate=m_old / N_IN, required_min_entropy_rate=need_old,
                            still_valid=bool(h_cert >= need_old)),
        new_extraction=dict(n_in=N_IN, m_out=m_out, rate=m_out / N_IN, eps_loss_bits=EPS_LOSS, margin=MARGIN),
    )
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)

    print(f"A 逐比特 MCV（99%）: 全部 {A['all']:.4f}；块 1-10 {A['tasks 1-10']:.4f}；块 11-20 {A['tasks 11-20']:.4f}")
    print(f"B SP 800-90B 非 IID: {h90b:.4f}（取最小值的估计量：{min(estimators, key=estimators.get)}）")
    print(f"C 联合估计：显著比特对 {len(pairs)} 个，簇大小 {[len(g) for g in clusters if len(g) > 1]}；"
          + "；".join(f"{k} {v['rate']:.4f}" for k, v in C.items()))
    for k, v in C.items():
        for cl in v["clusters"]:
            print(f"   {k}: 簇 {cl['bits']} 联合 {cl['h_min']:.2f} bit，逐比特相加 {cl['h_indep_sum']:.2f} bit")
    print(f"认证熵率 = {h_cert:.4f}（{out['binding_method']}）；现稿提取率 0.785 需要 ≥ {need_old:.4f} → "
          f"{'仍成立' if out['old_extraction']['still_valid'] else '不成立'}")
    print(f"新提取：每块 {N_IN} → {m_out} bit，提取率 {m_out / N_IN:.4f}")


if __name__ == "__main__":
    main()
