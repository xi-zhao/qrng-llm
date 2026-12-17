"""阶段 1：按认证熵率重新提取，并在等长前缀上重跑 NIST SP 800-22 子集。

- 提取率取自 data/phase1/entropy.json 的 new_extraction（由 phase1_entropy.py 按取用规则算出）。
- Toeplitz 种子比特第一次由 os.urandom 生成并存档，之后复用存档，保证可复现（种子须均匀且独立于熵源）。
- 提取算法与 analyze_qrng.py 的 toeplitz_extract 相同：块间共用同一个矩阵，T[i,j] = seed[i - j + n_in - 1]。

在项目根目录运行：  python code/phase1_reextract.py
输出到 data/phase1/reextract/：toeplitz_seed_bits.npy、extracted_bits.npy、reextract.json。
之后在该目录下运行 ../../../code/qsample.py 与 ../../../code/attack.py 重跑下游实验。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import nist_sts as nist  # noqa: E402

RAW = "data/qz03_qrng_raw.json"
ENT = "data/phase1/entropy.json"
OUTDIR = "data/phase1/reextract"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    ne = json.load(open(ENT))["new_extraction"]
    n_in, m_out = ne["n_in"], ne["m_out"]

    seed_path = os.path.join(OUTDIR, "toeplitz_seed_bits.npy")
    if os.path.exists(seed_path):
        seed = np.load(seed_path)
    else:
        nbits = m_out + n_in - 1
        raw = np.frombuffer(os.urandom((nbits + 7) // 8), dtype=np.uint8)
        seed = np.unpackbits(raw)[:nbits].astype(np.int8)
        np.save(seed_path, seed)
    assert seed.size == m_out + n_in - 1

    d = json.load(open(RAW))
    B = np.array([[int(c) for c in s] for t in d["tasks"] for s in t["memory"]], dtype=np.int8)
    raw = B.reshape(-1)
    nblocks = raw.size // n_in
    S = raw[:nblocks * n_in].reshape(nblocks, n_in).astype(np.int64)
    i = np.arange(m_out)[:, None]
    j = np.arange(n_in)[None, :]
    T = seed[i - j + (n_in - 1)].astype(np.int64)
    ext = ((S @ T.T) & 1).reshape(-1).astype(np.int8)
    np.save(os.path.join(OUTDIR, "extracted_bits.npy"), ext)

    L = min(raw.size, ext.size)
    L -= L % (32 * 32)
    nr, ne_ = nist.run_all(raw[:L]), nist.run_all(ext[:L])
    rp = sum(v >= 0.01 for v in nr.values())
    ep = sum(v >= 0.01 for v in ne_.values())
    out = dict(n_in=n_in, m_out=m_out, rate=m_out / n_in, nblocks=nblocks, out_bits=int(ext.size),
               ones_frac_ext=float(ext.mean()), seed_bits=int(seed.size), seed_source="os.urandom, archived",
               tests_len=int(L), nist_raw=nr, nist_ext=ne_, nist_raw_pass=int(rp), nist_ext_pass=int(ep),
               nist_total=len(nr), uniforms16=int(ext.size // 16))
    json.dump(out, open(os.path.join(OUTDIR, "reextract.json"), "w"), ensure_ascii=False, indent=1)
    print(f"提取：{nblocks} 块 × ({n_in} → {m_out}) = {ext.size} bit，提取率 {m_out / n_in:.4f}，为 1 的频率 {ext.mean():.5f}")
    print(f"NIST（前缀 {L} bit）：原始 {rp}/{len(nr)}，提取后 {ep}/{len(ne_)}")
    for k in nr:
        print(f"  {k:24s} {nr[k]:8.4f} {ne_[k]:8.4f}")
    print(f"16 位均匀数 {ext.size // 16} 个（qsample 需要 25000）")


if __name__ == "__main__":
    main()
