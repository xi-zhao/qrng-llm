# Biased Superconducting Bits Meet Decoder Preprocessing

**A Takagi Scaling Law and Same-Word Replay Audit for Quantum-Random Language Model Sampling**

**Author:** [Xi Zhao](https://www.alphaxiv.org/@xi-zhao-3) (Independent Researcher · `zx4612@mail.ustc.edu.cn`)

- **alphaXiv Preprint:** [alphaXiv:2612.takagi-scaling-quantum-random-sampling](https://www.alphaxiv.org/abs/2612.takagi-scaling-quantum-random-sampling) ([PDF](https://www.alphaxiv.org/pdf/2612.takagi-scaling-quantum-random-sampling))
- **Paper Copy (12-page English PDF):** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Self-contained offline replay archive:** [`paper/qrng-replay.zip`](paper/qrng-replay.zip) ([instructions](paper/replay-readme.md))

---

## Overview

When noisy measurements from a cloud superconducting quantum processor (QZ03; 700,000 raw bits, $\bar{p}_1 = 0.451923$) drive $w$-bit midpoint inverse-CDF nucleus sampling in an autoregressive language model, token selection is governed jointly by:

1. **Source-side bit bias & hardware readout phase** — modeled exactly by our phase-averaged independent-bit model ($M_0$) and to first order by a model-agnostic **Takagi scaling law**, $F(x) - x = 2\bar{\delta}\,T_w(x) + \mathcal{O}(\delta^2)$, which predicts unconditional sharpening under probability-descending CDF ordering and sign reversals under vocabulary-ID ordering.
2. **Decoder-side score preprocessing & cutpoint geometry** — audited by replaying identical 32-bit random words through `Qwen2.5-0.5B-Instruct` (`Transformers 5.22.2`), isolating inherited `repetition_penalty = 1.1` flips and their nonlinear coupling with the Takagi peak at $x = 2/3$.

### Headline Verified Results

- **1,060-condition out-of-sample transfer grid** (`stories15M` + `Qwen2.5-0.5B-Instruct`, 50 TinyStories prefixes, 3 sampling regimes, 2 CDF orderings, $w \in \{16, 32\}$; fit tasks 1–10, test tasks 11–20):
  - Nominal target $P$ rejected in **743/743 (100%)** large-shift conditions (median $\text{TV}(\text{emp}, P) = 0.0648$).
  - Exact $M_0$ unrejected in **1,055/1,060 (99.5%)** (median residual $\text{TV} = 0.63\times$ the 97.5% noise floor).
  - Probability-descending ordering shifts top-token probability positively in **530/530 (100%)** conditions (mean $+4.53$ pp; $M_0$ MAE $0.23$ pp) and sharpens 20-step `stories15M` sequences ($+4.38$ pp top-token rate, $+0.0766$ mean log-probability).
- **Same-word decoder replay** (`Qwen2.5-0.5B-Instruct`, 6 prefixes, 48 formal external requests):
  - Inherited `repetition_penalty = 1.1` flips **16/48** first tokens (exact uniform-word flip rate **30.03%**, P4 **79.66%**), dropping to **0/48** and **0.00457%** (45.7 ppm) when set to `1.0`.
  - On P2, preprocessing shifts the top-token cutpoint from `0.934` onto the Takagi peak at `0.702`, amplifying the exact same raw words' shift from `+2.59 pp` to `+7.03 pp`.
  - Stratifying 12,000 raw words on P1 by hardware starting phase ($32j \bmod 35$) uncovers a **48.98%–81.92%** swing predicted out-of-sample by $M_0$ ($r = 0.955$, MAE $1.82$ pp).
- **Extraction, latency, and supply cost**:
  - Conservative NIST SP 800-90B non-IID min-entropy working estimate $h = 0.692990$ bit/bit $\to$ Toeplitz extraction of 441,600 bits (11/11 corrected NIST STS subset unrejected vs.\ 2/11 raw) eliminates excess CDF distortion across all prompts and matched hardware task groups.
  - Preloaded M3 Pro CPU `QRNG/CSPRNG` mean paired latency ratio: **1.00333** (95% block CI `[0.99604, 1.01121]`).
  - Historical QZ03 batch charge (CNY 200) $\to$ **CNY 452.90/Mbit** (**CNY 14.49 / 1,000 tokens** at 32 bit/token), motivating NIST SP 800-90C DRBG seeding + CSPRNG XOR hybrid architectures.

---

## Reproducing Offline Checks and Figures

Install statistical dependencies (`numpy`, `scipy`, `matplotlib`):

```bash
python3 -m pip install -r requirements.txt
```

Run offline ledger verification, statistical replay checks, and figure/table regeneration (no model weights or network required):

```bash
python3 -B code/engineering.py verify
python3 -B code/revision_checks.py
python3 -B code/build_alphaxiv_assets.py
```

For exact model-forward replay (`Qwen/Qwen2.5-0.5B-Instruct`, pinned commit `7ae557604adf67be50417f59c2c2f167def9a775`, SHA-256 verified against `data/engineering/run-20261115/metadata.json`):

```bash
python3 -m pip install -r requirements-engineering.txt
hf download Qwen/Qwen2.5-0.5B-Instruct \
  config.json generation_config.json model.safetensors merges.txt \
  tokenizer.json tokenizer_config.json vocab.json \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --local-dir model/qwen2.5-0.5b-instruct
python3 -B code/replay_decoder.py
python3 -B code/revision_checks.py --model model/qwen2.5-0.5b-instruct
```

---

## Citation

```bibtex
@misc{zhao2026takagiqrng,
  title={Biased Superconducting Bits Meet Decoder Preprocessing: A Takagi Scaling Law and Same-Word Replay Audit for Quantum-Random Language Model Sampling},
  author={Xi Zhao},
  year={2026},
  howpublished={alphaXiv:2612.takagi-scaling-quantum-random-sampling},
  url={https://www.alphaxiv.org/abs/2612.takagi-scaling-quantum-random-sampling}
}
```
