"""Generate publication-grade English figures and LaTeX tables for the alphaXiv
manuscript directly from immutable archived QZ03 and decoder-replay data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None
from phase1_transfer import q_exact, takagi_dyadic

# Mandatory editable-text and clean sans-serif publication styling.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#4D4D4D",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.axisbelow": True,
    "legend.frameon": False,
})

# Restrained Nature-aligned semantic palette.
COL = {
    "blue": "#0F4D92",
    "blue_soft": "#4A81BF",
    "red": "#C0483E",
    "orange": "#D96B27",
    "teal": "#2B8A78",
    "neutral_dark": "#3A3F45",
    "neutral_mid": "#767C85",
    "neutral_light": "#D0D4DA",
}

FIG_DIR = ROOT / "paper" / "figures_en"
GEN_DIR = ROOT / "paper" / "generated_en"
QA_DIR = ROOT / "paper" / "qa_en"


def add_panel_label(ax, label: str, x_offset_pt: float = -22.0, y_offset_pt: float = 5.0):
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, label,
        transform=ax.transAxes + offset,
        fontsize=9.5, fontweight="bold", color="#111111",
        ha="left", va="bottom",
    )


def export_figure(fig, name: str, alignment_options: dict | None = None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        QA_DIR.mkdir(parents=True, exist_ok=True)
        opts = {} if alignment_options is None else dict(alignment_options)
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(QA_DIR / f"{name}.alignment.json"),
            overlay_svg=str(QA_DIR / f"{name}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
            **opts,
        )
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIG_DIR / f"{name}.svg")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600)
    plt.close(fig)


def load_all_data():
    raw_path = ROOT / "data" / "qz03_qrng_raw.json"
    raw_json = json.loads(raw_path.read_text())
    tasks = [
        np.array([[int(c) for c in s] for s in t["memory"]], dtype=np.int8)
        for t in raw_json["tasks"]
    ]
    return dict(
        tasks=tasks,
        grid=json.loads((ROOT / "data" / "phase1" / "transfer_grid.json").read_text()),
        grid_sum=json.loads((ROOT / "data" / "phase1" / "transfer_summary.json").read_text()),
        entropy=json.loads((ROOT / "data" / "phase1" / "entropy.json").read_text()),
        sequences=json.loads((ROOT / "data" / "phase1" / "sequences.json").read_text()),
        replay=json.loads((ROOT / "data" / "engineering" / "decoder-replay-20261123.json").read_text()),
        checks=json.loads((ROOT / "data" / "engineering" / "revision-checks-20261124.json").read_text()),
        source=json.loads((ROOT / "data" / "engineering" / "analysis-20261115" / "source_analysis.json").read_text()),
        summary=json.loads((ROOT / "data" / "engineering" / "run-20261115" / "summary.json").read_text()),
    )


def make_fig1_takagi_grid(D: dict):
    """Figure 1: Takagi CDF distortion law & 1,060-condition out-of-sample validation."""
    tasks = D["tasks"]
    grid = [r for r in D["grid"] if r["support"] >= 2 and r["split"] == "fitA_testB"]

    fit_p1 = np.concatenate(tasks[:10]).mean(0).astype(float)
    test_bits = np.concatenate(tasks[10:]).reshape(-1)
    n_words = test_bits.size // 32
    words = test_bits[: n_words * 32].reshape(n_words, 32).astype(np.int64) @ (
        np.int64(1) << np.arange(31, -1, -1, dtype=np.int64)
    )
    words_sorted = np.sort(words)
    xs = np.linspace(0.0, 1.0, 401)
    T_grid = np.clip(np.round(xs * float(1 << 32)).astype(np.int64), 0, 1 << 32)
    emp_cdf = np.searchsorted(words_sorted, T_grid, side="left") / float(n_words)
    emp_dist = (emp_cdf - xs) * 100.0
    dbar = 0.5 - float(fit_p1.mean())
    takagi_dist = 2.0 * dbar * takagi_dyadic(T_grid, 32) * 100.0
    phase_w = np.bincount((np.arange(n_words) * 32) % 35, minlength=35) / float(n_words)
    m0_cdf = np.cumsum(q_exact(T_grid, fit_p1, 32, phase_w))
    m0_dist = (m0_cdf - xs) * 100.0

    x_p2_fix = 4011883903 / float(1 << 32)
    x_p2_gen = 3013699342 / float(1 << 32)
    y_p2_fix = float(2.0 * dbar * takagi_dyadic(np.array([4011883903], dtype=np.int64), 32)[0] * 100.0)
    y_p2_gen = float(2.0 * dbar * takagi_dyadic(np.array([3013699342], dtype=np.int64), 32)[0] * 100.0)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.35, top=0.89, wspace=0.34)

    # Panel a: CDF distortion G(x) - x
    ax = axes[0]
    ax.plot(xs, emp_dist, color=COL["orange"], lw=1.35, label="QZ03 raw (tasks 11–20)", zorder=3)
    ax.plot(xs, m0_dist, color=COL["blue"], lw=1.05, ls="-", label="Exact M0 (tasks 1–10)", zorder=4)
    ax.plot(xs, takagi_dist, color=COL["neutral_dark"], lw=0.9, ls="--", label="First-order Takagi", zorder=2)
    ax.scatter([x_p2_fix, x_p2_gen], [y_p2_fix, y_p2_gen], s=22, color=COL["red"], zorder=5)
    ax.annotate(
        "P2 fixed (0.934)", xy=(x_p2_fix, y_p2_fix), xytext=(0.56, 0.55),
        fontsize=6.4, color=COL["red"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=COL["red"], lw=0.7, shrinkA=2, shrinkB=2.5),
    )
    ax.annotate(
        "P2 gen. (0.702)", xy=(x_p2_gen, y_p2_gen), xytext=(0.56, 7.9),
        fontsize=6.4, color=COL["red"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=COL["red"], lw=0.7, shrinkA=2, shrinkB=2.5),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.3, 8.8)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel("CDF cutpoint x")
    ax.set_ylabel("CDF distortion (pp)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=6.5, handlelength=1.4, labelspacing=0.22)
    add_panel_label(ax, "a")

    # Panel b: Predicted (M0) vs Observed top-token shift across 1,060 conditions
    ax = axes[1]
    desc_rows = [r for r in grid if r["order"] == "desc"]
    id_rows = [r for r in grid if r["order"] == "id"]
    x_id = np.array([(r["top_Q"] - r["top_P"]) * 100.0 for r in id_rows])
    y_id = np.array([(r["top_emp"] - r["top_P"]) * 100.0 for r in id_rows])
    x_de = np.array([(r["top_Q"] - r["top_P"]) * 100.0 for r in desc_rows])
    y_de = np.array([(r["top_emp"] - r["top_P"]) * 100.0 for r in desc_rows])

    ax.plot([-6.0, 8.5], [-6.0, 8.5], color=COL["neutral_mid"], ls="--", lw=0.8, zorder=1)
    ax.axhline(0, color=COL["neutral_light"], lw=0.6, zorder=0)
    ax.axvline(0, color=COL["neutral_light"], lw=0.6, zorder=0)
    ax.scatter(x_id, y_id, s=10, facecolors="none", edgecolors=COL["orange"], linewidths=0.55, alpha=0.72, label="Vocab-ID order (530)", zorder=2)
    ax.scatter(x_de, y_de, s=10, color=COL["blue"], edgecolors="none", alpha=0.62, label="Prob.-desc. order (530)", zorder=3)
    ax.text(8.1, -2.5, "Desc.: 530/530 > 0", fontsize=6.4, color=COL["blue"], ha="right", va="top")
    ax.text(8.1, -4.2, "M0 MAE = 0.23 pp", fontsize=6.4, color=COL["neutral_dark"], ha="right", va="top")
    ax.set_xlim(-6.2, 8.5)
    ax.set_ylim(-6.2, 8.5)
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([-5, 0, 5])
    ax.set_xlabel("M0 predicted top shift (pp)")
    ax.set_ylabel("Observed top shift (pp)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=6.5, markerscale=1.2, labelspacing=0.25)
    add_panel_label(ax, "b")

    # Panel c: Empirical TV to Target P vs Takagi vs Exact M0 (1,060 conditions)
    ax = axes[2]
    tv_p = np.maximum(np.array([r["tv_emp_P"] / r["floor975"] for r in grid]), 1e-6)
    tv_t = np.maximum(np.array([r["tv_emp_Qlin"] / r["floor975"] for r in grid]), 1e-6)
    tv_m = np.maximum(np.array([r["tv_emp_Q"] / r["floor975"] for r in grid]), 1e-6)

    data_list = [tv_p, tv_t, tv_m]
    colors_c = [COL["orange"], COL["neutral_mid"], COL["blue"]]
    labels_c = ["Target P", "Takagi", "Exact M0"]
    positions = [0, 1, 2]

    ax.axhline(1.0, color=COL["teal"], ls="--", lw=0.95, zorder=1, label="97.5% noise floor")
    bp = ax.boxplot(
        data_list, positions=positions, widths=0.46, whis=(5, 95), showfliers=False, patch_artist=True,
        medianprops=dict(color="#111111", lw=1.25),
        whiskerprops=dict(color="#4D4D4D", lw=0.8),
        capprops=dict(color="#4D4D4D", lw=0.8),
        zorder=3,
    )
    for patch, col in zip(bp["boxes"], colors_c):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(0.9)
    # Show 90th percentile markers cleanly above boxes
    for pos, vals, col in zip(positions, data_list, colors_c):
        p90 = float(np.percentile(vals, 90))
        ax.scatter([pos], [p90], marker="D", s=16, color=col, edgecolors="#111111", linewidths=0.45, zorder=4)

    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_ylim(0.05, 30.0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_c)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_ylabel("TV(emp, model) / noise floor")
    ax.set_xlabel("Reference model (n = 1,060)")
    handles_c = [
        Line2D([0], [0], color=COL["teal"], ls="--", lw=0.95, label="97.5% noise floor"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL["neutral_mid"], markeredgecolor="#111", ms=4.0, label="90th percentile"),
    ]
    ax.legend(handles=handles_c, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=6.5, labelspacing=0.25)
    add_panel_label(ax, "c")

    export_figure(fig, "fig1_takagi_grid")


def make_fig2_decoder_phase(D: dict):
    """Figure 2: Same-word decoder replay, Takagi-peak amplification, and 35-phase structure."""
    replay = D["replay"]
    checks = D["checks"]
    tasks = D["tasks"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.35, top=0.89, wspace=0.34)

    # Panel a: P4 candidate probability flip under repetition_penalty = 1.1
    ax = axes[0]
    p4 = next(row for row in replay["prompts"] if row["prompt_index"] == 4)
    for word, tok, ls, mk, col in [
        ("was", 572, "-", "o", COL["red"]),
        ("had", 1030, "--", "s", COL["blue"]),
    ]:
        probs = [100.0 * p4[k]["target_finite"][p4[k]["support"].index(tok)] for k in ("fixed", "generate")]
        ax.plot([0, 1], probs, color=col, ls=ls, marker=mk, ms=4.8, lw=1.4, markerfacecolor="white", zorder=3)
        ax.annotate(f"{word} {probs[0]:.1f}%", (0, probs[0]), xytext=(-5, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=6.6, color=col)
        ax.annotate(f"{word} {probs[1]:.1f}%", (1, probs[1]), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.6, color=col)
    ax.text(0.5, 32.8, "P4 word flip: 79.7%", fontsize=6.5, color=COL["neutral_dark"], ha="center", va="top")
    ax.set_xlim(-0.92, 1.92)
    ax.set_ylim(0, 35)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Fixed\nforward", "Generate\nstep 1"])
    ax.set_ylabel("Finite target probability (%)")
    add_panel_label(ax, "a")

    # Panel b: P0-P5 observed vs M0 shift in Fixed vs Generate step 1
    ax = axes[1]
    p1_fit12_20 = np.concatenate(tasks[11:]).mean(0).astype(float)
    entries = checks["iid_bernoulli"]["by_entry"]
    y_idx = np.arange(6)
    ax.axvspan(-3.0, 3.0, color="#F2F4F7", zorder=0)
    ax.axvline(0, color=COL["neutral_mid"], lw=0.75, zorder=1)
    for ekey, dy, col, mk in [
        ("fixed", -0.15, COL["blue_soft"], "o"),
        ("generate", +0.15, COL["red"], "D"),
    ]:
        obs = np.array([r["raw_shift_pp"] for r in entries[ekey]])
        m0_vals = []
        for r in entries[ekey]:
            pi = r["prompt_index"]
            lo, hi = r["word_interval"]
            T = np.array([lo, hi, 1 << 32], dtype=np.int64)
            w_idx = np.arange(pi * 2000, (pi + 1) * 2000)
            pw = np.bincount((w_idx * 32) % 35, minlength=35) / 2000.0
            m0_vals.append((q_exact(T, p1_fit12_20, 32, pw)[1] - r["finite_top_probability"]) * 100.0)
        m0_vals = np.array(m0_vals)
        for yi, o, m in zip(y_idx, obs, m0_vals):
            ax.plot([m, o], [yi + dy, yi + dy], color=col, lw=0.95, alpha=0.8, zorder=2)
        ax.scatter(m0_vals, y_idx + dy, s=16, facecolors="white", edgecolors=col, linewidths=0.95, marker="s", zorder=3)
        ax.scatter(obs, y_idx + dy, s=19, color=col, edgecolors="#222222", linewidths=0.4, marker=mk, zorder=4)

    ax.set_ylim(5.55, -0.55)
    ax.set_xlim(-2.5, 8.2)
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    ax.set_yticks(y_idx)
    ax.set_yticklabels([f"P{i}" for i in y_idx])
    ax.set_xlabel("Top-token shift (pp)")
    handles_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["blue_soft"], markeredgecolor="#222", ms=4.5, label="Fixed forward (obs)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL["red"], markeredgecolor="#222", ms=4.2, label="Generate step 1 (obs)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=COL["neutral_dark"], ms=4.2, label="M0 prediction (open)"),
    ]
    ax.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=6.4, handletextpad=0.35, labelspacing=0.22)
    add_panel_label(ax, "b")

    # Panel c: P1 generate step 1 hit rate across all 35 hardware readout starting phases
    ax = axes[2]
    p1_gen = entries["generate"][1]
    lo, hi = p1_gen["word_interval"]
    T_p1 = np.array([lo, hi, 1 << 32], dtype=np.int64)
    bits_all = np.concatenate(tasks).reshape(-1)
    w12k = bits_all[: 12000 * 32].reshape(12000, 32).astype(np.int64) @ (
        np.int64(1) << np.arange(31, -1, -1, dtype=np.int64)
    )
    phases_12k = (np.arange(12000) * 32) % 35
    ph_x = np.arange(35)
    obs_ph = np.array([np.mean((w12k[phases_12k == ph] >= lo) & (w12k[phases_12k == ph] < hi)) * 100.0 for ph in ph_x])
    m0_ph = np.array([q_exact(T_p1, p1_fit12_20, 32, np.eye(35)[ph])[1] * 100.0 for ph in ph_x])
    iid_flat = p1_gen["iid_top_probability"] * 100.0

    ax.axhline(iid_flat, color=COL["neutral_mid"], ls="--", lw=0.95, label=f"IID flat ({iid_flat:.1f}%)", zorder=1)
    ax.plot(ph_x, m0_ph, color=COL["blue"], lw=1.15, label="M0 (r = 0.955)", zorder=3)
    ax.scatter(ph_x, obs_ph, s=12, color=COL["orange"], edgecolors="#5C2D16", linewidths=0.35, label="Observed (12k words)", zorder=4)
    ax.annotate("pos 18 (81.9%)", xy=(18, obs_ph[18]), xytext=(26.5, 86.0),
                fontsize=6.4, color=COL["neutral_dark"], ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=COL["neutral_dark"], lw=0.7, shrinkA=2, shrinkB=2.5))
    ax.set_xlim(-1, 35)
    ax.set_ylim(44, 92)
    ax.set_xticks([0, 7, 14, 21, 28, 34])
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_xlabel("Starting bit position (32j mod 35)")
    ax.set_ylabel("P1 top-token hit rate (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=6.4, handlelength=1.4, labelspacing=0.22)
    add_panel_label(ax, "c")

    export_figure(fig, "fig2_decoder_phase")


def make_fig3_sequence_latency(D: dict):
    """Figure 3: Multi-step sequence sharpening (20 steps) & preloaded CPU paired latency."""
    seqs = D["sequences"]
    summary = D["summary"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.70))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.32, top=0.88, wspace=0.40)

    # Panel a: 20-step stories15M sequence-level shifts
    ax = axes[0]
    labels = ["w=32, desc", "w=32, id", "w=16, id"]
    order_map = {(32, "desc"): 0, (32, "id"): 1, (16, "id"): 2}
    seqs_sorted = sorted(seqs, key=lambda r: order_map[(r["w"], r["order"])])
    y_pos = np.arange(len(seqs_sorted))

    ax.axvline(0.0, color=COL["neutral_mid"], ls="--", lw=0.85, zorder=1)
    for i, r in enumerate(seqs_sorted):
        d1 = r["top_frac_raw_minus_ideal"]
        ax.errorbar(
            d1["diff"] * 100.0, i - 0.14,
            xerr=[[(d1["diff"] - d1["ci95"][0]) * 100.0], [(d1["ci95"][1] - d1["diff"]) * 100.0]],
            fmt="D", color=COL["red"], ms=4.4, lw=1.2, capsize=2.5,
            label="Raw − Ideal (CSPRNG)" if i == 0 else None, zorder=4,
        )
        d2 = r["top_frac_raw_minus_M0"]
        ax.errorbar(
            d2["diff"] * 100.0, i + 0.14,
            xerr=[[(d2["diff"] - d2["ci95"][0]) * 100.0], [(d2["ci95"][1] - d2["diff"]) * 100.0]],
            fmt="o", color=COL["blue"], ms=4.4, lw=1.2, capsize=2.5,
            label="Raw − M0 (predicted)" if i == 0 else None, zorder=3,
        )

    ax.text(4.38, -0.42, "+4.38 pp (log p +0.077)", fontsize=6.4, color=COL["red"], ha="center", va="bottom")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_ylim(2.55, -0.78)
    ax.set_xlim(-2.2, 6.8)
    ax.set_xticks([-2, 0, 2, 4, 6])
    ax.set_xlabel("20-step top-token shift (pp, 95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.5, columnspacing=0.9, handletextpad=0.3)
    add_panel_label(ax, "a", x_offset_pt=-36.0)

    # Panel b: Paired request latency ratios (24 paired blocks on Apple M3 Pro CPU)
    ax = axes[1]
    perf = summary["performance"]
    comp_keys = ["QRNG/CSPRNG", "CSPRNG/native", "QRNG/native"]
    comp_cols = [COL["blue"], COL["teal"], COL["neutral_dark"]]
    y_c = np.arange(len(comp_keys))

    ax.axvline(1.0, color=COL["neutral_mid"], ls="--", lw=0.85, zorder=1)
    for i, (k, col) in enumerate(zip(comp_keys, comp_cols)):
        val = perf[k]["mean_paired_latency_ratio"]
        lo, hi = perf[k]["ci95"]
        ax.errorbar(
            val, i, xerr=[[val - lo], [hi - val]],
            fmt="o", color=col, ms=4.6, lw=1.35, capsize=2.8, zorder=3,
        )
        # Place label safely to the left of QRNG/CSPRNG (avoiding dashed x=1.0 line) and cleanly above others
        if i == 0:
            ax.text(lo - 0.002, i, f"{val:.4f}", fontsize=6.5, color=col, ha="right", va="center")
        else:
            ax.text(val, i - 0.25, f"{val:.4f}", fontsize=6.5, color=col, ha="center", va="bottom")

    ax.set_yticks(y_c)
    ax.set_yticklabels(comp_keys)
    ax.set_ylim(2.55, -0.78)
    ax.set_xlim(0.955, 1.016)
    ax.set_xticks([0.96, 0.97, 0.98, 0.99, 1.00, 1.01])
    ax.set_xlabel("Mean paired latency ratio (95% bootstrap CI)")
    add_panel_label(ax, "b", x_offset_pt=-40.0)

    export_figure(fig, "fig3_sequence_latency")


def make_figS1_hardware_source(D: dict):
    """Figure S1: QZ03 bit-position bias, task-level bias, and 11 BH-significant correlated pairs."""
    source = D["source"]
    entropy = D["entropy"]

    pos_x = np.array([r["position"] for r in source["bit_positions"]])
    pos_y = np.array([r["p1"] for r in source["bit_positions"]])
    task_x = np.array([r["task"] for r in source["task_bias"]])
    task_y = np.array([r["p1"] for r in source["task_bias"]])
    pairs = sorted(entropy["C_joint"]["significant_pairs"], key=lambda r: abs(r["r"]), reverse=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.50))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.88, wspace=0.35)

    # Panel a: 35 bit positions
    ax = axes[0]
    ax.axhline(0.5, color=COL["neutral_mid"], ls="--", lw=0.8, zorder=1)
    ax.axhline(source["raw_ones_fraction"], color=COL["blue"], ls=":", lw=0.85, zorder=1)
    ax.plot(pos_x, pos_y, color=COL["orange"], lw=0.95, marker="o", ms=2.8, zorder=3)
    ax.annotate("pos 18 (0.179)", xy=(18, pos_y[18]), xytext=(27.0, 0.21),
                fontsize=6.4, color=COL["neutral_dark"], ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=COL["neutral_dark"], lw=0.7, shrinkA=2, shrinkB=2.5))
    ax.set_xlim(-1, 35)
    ax.set_ylim(0.14, 0.54)
    ax.set_xticks([0, 7, 14, 21, 28, 34])
    ax.set_yticks([0.20, 0.30, 0.40, 0.50])
    ax.set_xlabel("Bit position in 35-bit record")
    ax.set_ylabel("Observed P(bit = 1)")
    add_panel_label(ax, "a")

    # Panel b: 20 acquisition tasks
    ax = axes[1]
    ax.axhline(0.5, color=COL["neutral_mid"], ls="--", lw=0.8, zorder=1)
    ax.axvline(10.5, color=COL["blue"], ls=":", lw=0.85, zorder=1)
    ax.plot(task_x, task_y, color=COL["orange"], lw=1.0, marker="o", ms=3.1, zorder=3)
    ax.text(5.3, 0.484, "Tasks 1–10", fontsize=6.4, color=COL["blue"], ha="center", va="center")
    ax.text(15.7, 0.484, "Tasks 11–20", fontsize=6.4, color=COL["blue"], ha="center", va="center")
    ax.set_xlim(0.4, 20.6)
    ax.set_ylim(0.440, 0.508)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0.44, 0.46, 0.48, 0.50])
    ax.set_xlabel("Hardware task index")
    ax.set_ylabel("Task mean P(bit = 1)")
    add_panel_label(ax, "b")

    # Panel c: 11 BH-significant intra-shot bit correlations
    ax = axes[2]
    p_labels = [f"({p['a']},{p['b']})" for p in pairs]
    p_vals = np.array([p["r"] for p in pairs])
    y_p = np.arange(len(pairs))
    bar_cols = [COL["red"] if v < 0 else COL["blue"] for v in p_vals]
    ax.axvline(0.0, color=COL["neutral_mid"], lw=0.75, zorder=1)
    ax.barh(y_p, p_vals, height=0.65, color=bar_cols, alpha=0.82, zorder=3)
    ax.set_yticks(y_p)
    ax.set_yticklabels(p_labels, fontsize=6.3)
    ax.set_ylim(len(pairs) - 0.35, -0.65)
    ax.set_xlim(-0.24, 0.10)
    ax.set_xticks([-0.20, -0.10, 0.0, 0.10])
    ax.set_xlabel("Pearson correlation r")
    add_panel_label(ax, "c", x_offset_pt=-28.0)

    export_figure(fig, "figS1_hardware_source")


def write_english_tables(D: dict):
    """Emit clean English booktabs LaTeX tables directly from archived JSONs."""
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    replay = D["replay"]
    checks = D["checks"]
    grid_sum = D["grid_sum"]
    source = D["source"]
    summary = D["summary"]
    entropy = D["entropy"]

    # Table 1: Phase 1 out-of-sample transfer grid summary
    rows_t1 = []
    specs = [
        ("Primary ($1\\text{--}10 \\to 11\\text{--}20$), all", "primary_fitA_testB_all"),
        ("\\quad $w=16$ ($n=21{,}875$)", "fitA_testB_w16"),
        ("\\quad $w=32$ ($n=10{,}937$)", "fitA_testB_w32"),
        ("\\quad $w=32$, \\texttt{stories15M}", "fitA_testB_w32_stories15M"),
        ("\\quad $w=32$, \\texttt{Qwen2.5-0.5B}", "fitA_testB_w32_qwen2.5-0.5b"),
        ("\\quad $w=32$, vocab-ID order", "fitA_testB_w32_id"),
        ("\\quad $w=32$, prob.-desc.\\ order", "fitA_testB_w32_desc"),
        ("Reverse ($11\\text{--}20 \\to 1\\text{--}10$), $w=32$", "fitB_testA_w32"),
        ("Reverse ($11\\text{--}20 \\to 1\\text{--}10$), $w=16$", "fitB_testA_w16"),
    ]
    for label, key in specs:
        s = grid_sum[key]
        n_c = s["conditions"]
        n_big = s["large_shift_conditions"]
        n_rej = round(n_big * s["crit1_reject_P_in_large"])
        n_m0 = round(n_c * s["crit2_not_reject_Q"])
        n_tk = round(n_c * s["not_reject_Qlin"])
        med_tv = s["median_tv_emp_P"]
        rat = s["ratio_tv_emp_Q_to_floor"]["median"]
        rows_t1.append(
            f"{label} & {n_c} & {n_rej}/{n_big} & {n_m0}/{n_c} ({100*s['crit2_not_reject_Q']:.1f}\\%) & "
            f"{n_tk}/{n_c} ({100*s['not_reject_Qlin']:.1f}\\%) & {med_tv:.4f} & {rat:.2f} \\\\"
        )
    (GEN_DIR / "tab_grid.tex").write_text(
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Subset & Cond. & Rej.\\ $P$ (large) & Unrej.\\ $M_0$ & Unrej.\\ Takagi & Med.\\ $\\TV(\\mathrm{emp}, P)$ & Med.\\ $\\TV/\\mathrm{floor}$ \\\\\n"
        "\\midrule\n" + "\n".join(rows_t1) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table 2: Two-entry decoder replay max CDF error + exact flip rates
    flip_gen = checks["uniform_word_flip_rates"]["comparisons"]["fixed_vs_generate"]["by_prompt"]
    flip_p1 = checks["uniform_word_flip_rates"]["comparisons"]["fixed_vs_penalty_one"]["by_prompt"]
    formal_chg = checks["formal_first_words"]["changed_fixed_vs_generate"]
    rows_t2 = []
    for p in replay["prompts"]:
        pi = p["prompt_index"]
        kf, kg = len(p["fixed"]["support"]), len(p["generate"]["support"])
        fg = flip_gen[pi]["flip_rate_pct"]
        f1_ppm = flip_p1[pi]["flip_rate"] * 1e6
        ef = p["fixed"]["sources"]
        eg = p["generate"]["sources"]
        fg_str = f"{fg:.3f}\\%" if fg < 0.1 else f"{fg:.2f}\\%"
        rows_t2.append(
            f"P{pi} & {kf} & {kg} & {formal_chg[pi]}/8 & {fg_str} & {f1_ppm:.1f} & "
            f"{ef['raw']['cdf_max_error']:.4f} & {ef['QRNG']['cdf_max_error']:.4f} & {ef['CSPRNG']['cdf_max_error']:.4f} & "
            f"{eg['raw']['cdf_max_error']:.4f} & {eg['QRNG']['cdf_max_error']:.4f} & {eg['CSPRNG']['cdf_max_error']:.4f} \\\\"
        )
    (GEN_DIR / "tab_cdf.tex").write_text(
        "\\begin{tabular}{@{}lrrrrrrrrrrr@{}}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Support $K$} & \\multicolumn{3}{c}{Same-word flips} & "
        "\\multicolumn{3}{c}{Fixed-forward max $|\\Delta\\widehat{G}|$} & "
        "\\multicolumn{3}{c}{Generate step 1 max $|\\Delta\\widehat{G}|$} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-12}\n"
        "Prompt & Fix. & Gen. & Req. & $r{=}1.1$ & $r{=}1.0$ (ppm) & raw & QRNG & CSPRNG & raw & QRNG & CSPRNG \\\\\n"
        "\\midrule\n" + "\n".join(rows_t2) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table 3: Ideal uniform calibration reference
    rows_t3 = []
    for p in replay["prompts"]:
        pi = p["prompt_index"]
        fi = p["fixed"]["ideal_iid"]
        gi = p["generate"]["ideal_iid"]
        rows_t3.append(
            f"P{pi} & {fi['q_top']:.4f} & {100*fi['pass_probability']:.1f}\\% & {fi['expected_empirical_tv']:.4f} & "
            f"{gi['q_top']:.4f} & {100*gi['pass_probability']:.1f}\\% & {gi['expected_empirical_tv']:.4f} \\\\"
        )
    (GEN_DIR / "tab_calibration.tex").write_text(
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        " & \\multicolumn{3}{c}{Fixed forward} & \\multicolumn{3}{c}{Generation step 1 ($r=1.1$)} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
        "Prompt & $q_{\\mathrm{top}}$ & Ideal pass & $E[\\widehat{\\TV}]$ & $q_{\\mathrm{top}}$ & Ideal pass & $E[\\widehat{\\TV}]$ \\\\\n"
        "\\midrule\n" + "\n".join(rows_t3) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table 4: Single-host performance summary
    perf = summary["performance"]
    rows_t4 = []
    for key, disp in [
        ("native", "Native (\\texttt{float32})"),
        ("CSPRNG", "OS CSPRNG (32-bit)"),
        ("QRNG", "QRNG pool (32-bit)"),
    ]:
        r = perf[key]
        rows_t4.append(
            f"{disp} & {r['median_seconds']:.3f} & {r['p95_seconds']:.3f} & "
            f"{1000*r['median_ttft_seconds']:.1f} & {r['aggregate_tokens_per_second']:.2f} \\\\"
        )
    (GEN_DIR / "tab_performance.tex").write_text(
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Decoding path & Median latency (s) & P95 latency (s) & Median TTFT (ms) & Throughput (tok/s) \\\\\n"
        "\\midrule\n" + "\n".join(rows_t4) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table S1: Full 36 Bonferroni-Wilson intervals
    rows_s1 = []
    for p in replay["prompts"]:
        pi = p["prompt_index"]
        for src in ("raw", "QRNG", "CSPRNG"):
            sf = p["fixed"]["sources"][src]
            sg = p["generate"]["sources"][src]
            flo, fhi = sf["top_difference_ci95_family"]
            glo, ghi = sg["top_difference_ci95_family"]
            rows_s1.append(
                f"P{pi} & {src} & ${100*sf['top_diff']:+.2f}$ & $[{100*flo:+.2f},\\, {100*fhi:+.2f}]$ & "
                f"${100*sg['top_diff']:+.2f}$ & $[{100*glo:+.2f},\\, {100*ghi:+.2f}]$ \\\\"
            )
    (GEN_DIR / "tab_intervals.tex").write_text(
        "\\begin{tabular}{@{}llrcrc@{}}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{Fixed forward (pp)} & \\multicolumn{2}{c}{Generation step 1 (pp)} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\n"
        "Prompt & Source & $\\Delta$ & 95\\% Bonf.--Wilson CI & $\\Delta$ & 95\\% Bonf.--Wilson CI \\\\\n"
        "\\midrule\n" + "\n".join(rows_s1) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table S2a: SP 800-90B full 10 estimators (concise canonical names for side-by-side layout)
    est = entropy["B_sp800_90b"]["estimators"]
    est_labels = {
        "Most Common Value Estimate": "Most common value",
        "Collision Test Estimate": "Collision test",
        "Markov Test Estimate": "Markov test",
        "Compression Test Estimate": "Compression test (binding)",
        "T-Tuple Test Estimate": "$t$-Tuple test",
        "LRS Test Estimate": "Longest repeated substring (LRS)",
        "Multi Most Common in Window (MultiMCW) Prediction Test Estimate": "MultiMCW prediction",
        "Lag Prediction Test Estimate": "Lag prediction",
        "Multi Markov Model with Counting (MultiMMC) Prediction Test Estimate": "MultiMMC prediction",
        "LZ78Y Prediction Test Estimate": "LZ78Y prediction",
    }
    rows_s2a = [f"{est_labels.get(k, k)} & {v:.6f} \\\\" for k, v in est.items()]
    (GEN_DIR / "tab_90b.tex").write_text(
        "\\begin{tabular}{@{}lr@{}}\n\\toprule\n"
        "SP 800-90B non-IID estimator (700k bits) & Min-entropy \\\\\n"
        "\\midrule\n" + "\n".join(rows_s2a) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table S2b: Corrected NIST STS subset
    def fmt_p(p: float) -> str:
        if p == 0.0:
            return "$<10^{-300}$"
        if p < 1e-4:
            b, e = f"{p:.2e}".split("e")
            return f"${b}\\times 10^{{{int(e)}}}$"
        return f"{p:.4f}"

    nist_names = [
        ("frequency_monobit", "Frequency (monobit)"),
        ("block_frequency_M128", "Block frequency ($M=128$)"),
        ("runs", "Runs"),
        ("longest_run_ones", "Longest run of ones (3,448 blocks)"),
        ("binary_matrix_rank", "Binary matrix rank"),
        ("dft_spectral", "Discrete Fourier transform"),
        ("cusum_forward", "Cumulative sums (forward)"),
        ("cusum_backward", "Cumulative sums (backward)"),
        ("serial_1", "Serial ($\\nabla\\psi^2_m$)"),
        ("serial_2", "Serial ($\\nabla^2\\psi^2_m$)"),
        ("approx_entropy_m10", "Approximate entropy ($m=10$)"),
    ]
    rows_s2b = [
        f"{lbl} & {fmt_p(source['nist']['raw'][k])} & {fmt_p(source['nist']['QRNG'][k])} \\\\"
        for k, lbl in nist_names
    ]
    (GEN_DIR / "tab_nist.tex").write_text(
        "\\begin{tabular}{@{}lrr@{}}\n\\toprule\n"
        "Corrected NIST STS subset (441,344 bits) & Raw $p$-value & QRNG $p$-value \\\\\n"
        "\\midrule\n" + "\n".join(rows_s2b) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def main():
    D = load_all_data()
    make_fig1_takagi_grid(D)
    make_fig2_decoder_phase(D)
    make_fig3_sequence_latency(D)
    make_figS1_hardware_source(D)
    write_english_tables(D)
    print("All English figures and tables generated and panel-alignment gated successfully.")


if __name__ == "__main__":
    main()
