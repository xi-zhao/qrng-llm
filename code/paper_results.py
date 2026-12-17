"""Recompute corrected source diagnostics, tables and figures from archived evidence.

No model, network, fresh random source or quantum API is used. Derived outputs
are replaceable; the immutable run directory and historical evidence are not.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from engineering import ROOT, DEFAULT_RUN, dump, load, raw_bits, sha
from nist_sts import run_all
from replay_archive import verify_measurements

COLORS = {'raw': '#eb6834', 'QRNG': '#2a78d6', 'CSPRNG': '#1baf7a', 'native': '#6c737d'}
MARKERS = {'raw': 'D', 'QRNG': 'o', 'CSPRNG': 's', 'native': '^'}
NIST_LABELS = ['Monobit', 'Block frequency', 'Runs', 'Longest run', 'Matrix rank',
               'DFT', 'Cusum forward', 'Cusum backward', 'Serial 1', 'Serial 2', 'Approx. entropy']


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def table(path, columns, header, rows):
    text = '\\begin{tabular}{' + columns + '}\n\\toprule\n'
    text += ' & '.join(header) + ' \\\\\n\\midrule\n'
    text += ''.join(' & '.join(map(str, row)) + ' \\\\\n' for row in rows)
    text += '\\bottomrule\n\\end{tabular}\n'
    path.write_text(text)


def pvalue(p):
    if p == 0:
        return '0（数值）'
    if p < .0001:
        base, exp = f'{p:.2e}'.split('e')
        return f'${base}\\times10^{{{int(exp)}}}$'
    return f'{p:.4f}'


def source_analysis(run):
    path = ROOT / 'data/qz03_qrng_raw.json'
    verify_measurements(path, load(run / 'metadata.json')['input_hashes']['raw'])
    raw = raw_bits(path)
    ext = np.load(run / 'extracted_bits.npy', allow_pickle=False)
    old = load(run / 'evidence/reextract/reextract.json')
    n = old['tests_len']
    diagnostics = {name: {k: float(v) for k, v in run_all(bits[:n]).items()}
                   for name, bits in [('raw', raw), ('QRNG', ext)]}
    tasks = load(path)['tasks']
    if {t['currency'] for t in tasks} != {'CNY'}:
        raise ValueError('costs must have a common currency')
    windows = []
    for start, label in [(0, 'all_20_tasks'), (1, 'tasks_2_to_20')]:
        group = tasks[start:]
        created = min(t['created_at'] for t in group)
        completed = max(t['completed_at'] for t in group)
        seconds = (datetime.fromisoformat(completed) - datetime.fromisoformat(created)).total_seconds()
        n_raw = sum(sum(len(s) for s in t['memory']) for t in group)
        n_ext = n_raw // old['n_in'] * old['m_out']
        windows.append(dict(window=label, created=created, completed=completed,
                            seconds=seconds, raw_bits=n_raw, extracted_bits=n_ext,
                            raw_bits_per_second=n_raw / seconds,
                            extracted_bits_per_second=n_ext / seconds,
                            draws16_per_second=n_ext / seconds / 16,
                            draws32_per_second=n_ext / seconds / 32))
    shots = raw.reshape(-1, 35)
    cost = sum(t['cost'] for t in tasks)
    return dict(raw_bits=int(raw.size), extracted_bits=int(ext.size), tests_bits=n,
                raw_ones_fraction=float(raw.mean()), extracted_ones_fraction=float(ext.mean()),
                bit_positions=[dict(position=i, p1=float(v)) for i, v in enumerate(shots.mean(0))],
                task_bias=[dict(task=i + 1, p1=float(raw_bits_for_task(t).mean())) for i, t in enumerate(tasks)],
                nist=diagnostics, nist_not_rejected={k: sum(p >= .01 for p in v.values()) for k, v in diagnostics.items()},
                longest_run_correction=dict(old_blocks=49, new_blocks=n // 128,
                    old_raw=old['nist_raw']['longest_run_ones'], old_extracted=old['nist_ext']['longest_run_ones'],
                    new_raw=diagnostics['raw']['longest_run_ones'], new_extracted=diagnostics['QRNG']['longest_run_ones']),
                windows=windows, currency='CNY', historical_cost=cost,
                cny_per_mbit=cost / ext.size * 1e6,
                cny_per_1000_tokens_16=cost / ext.size * 16000,
                cny_per_1000_tokens_32=cost / ext.size * 32000,
                input_hashes={'raw': sha(path), 'extracted': sha(run / 'extracted_bits.npy'),
                              'historical_reextract': sha(run / 'evidence/reextract/reextract.json')},
                diagnostic_code_sha256=sha(ROOT / 'code/nist_sts.py'))


def raw_bits_for_task(task):
    return np.frombuffer(''.join(task['memory']).encode('ascii'), dtype=np.uint8) - ord('0')


def make_tables(run, source, out, generated):
    summary = load(run / 'summary.json')
    quality = load(run / 'fidelity.json')
    quality_rows = []
    for r in quality:
        lo, hi = r['top_difference_ci95_family']
        quality_rows.append(dict(prompt=r['prompt_index'], source=r['source'], n=r['n'],
                                candidates=len(r['support']), top_target=r['top_target'],
                                top_difference=r['top_diff'], ci_lower=lo, ci_upper=hi,
                                within_margin=r['within_margin'], tv=r['tv_empirical_finite'],
                                quantization_tv=r['tv_finite_float'], cdf_error=r['cdf_max_error']))
    csv_write(out / 'fidelity.csv', quality_rows)
    table(generated / 'fidelity.tex', 'rlrrrrl',
          ['提示', '源', '$K$', r'$\Delta$ (百分点)', '区间 (百分点)', '经验 TV', '容限内'],
          [[r['prompt'], r['source'], r['candidates'], f"{100*r['top_difference']:+.2f}",
            f"[{100*r['ci_lower']:+.2f}, {100*r['ci_upper']:+.2f}]", f"{r['tv']:.4f}",
            '是' if r['within_margin'] else '证据不足'] for r in quality_rows])
    performance = [dict(path=p, **summary['performance'][p]) for p in ('native', 'CSPRNG', 'QRNG')]
    # CSV rows have the same keys, including unavailable native instrumentation.
    for r in performance:
        r.setdefault('sampler_fraction', None)
        r.setdefault('bits_per_token', None)
    csv_write(out / 'performance.csv', performance)
    table(generated / 'performance.tex', 'lrrrr', ['路径', '中位时延 (s)', 'P95 (s)', '首 token (ms)', 'token/s'],
          [[r['path'], f"{r['median_seconds']:.3f}", f"{r['p95_seconds']:.3f}",
            f"{1000*r['median_ttft_seconds']:.1f}", f"{r['aggregate_tokens_per_second']:.2f}"] for r in performance])
    pairs = [dict(comparison=p, **summary['performance'][p]) for p in ('QRNG/CSPRNG', 'CSPRNG/native', 'QRNG/native')]
    table(generated / 'ratios.tex', 'lrr', ['比较', '平均配对时延比', r'95\% bootstrap 区间'],
          [[r['comparison'], f"{r['mean_paired_latency_ratio']:.4f}",
            f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"] for r in pairs])
    nist_rows = [dict(test=key, raw=source['nist']['raw'][key], QRNG=source['nist']['QRNG'][key])
                 for key in source['nist']['raw']]
    csv_write(out / 'nist_corrected.csv', nist_rows)
    table(generated / 'nist.tex', 'lrr', ['检验输出', 'raw', 'QRNG'],
          [[label, pvalue(r['raw']), pvalue(r['QRNG'])] for label, r in zip(NIST_LABELS, nist_rows)])
    csv_write(out / 'source_bit_positions.csv', source['bit_positions'])
    csv_write(out / 'source_tasks.csv', source['task_bias'])
    csv_write(out / 'supply_windows.csv', source['windows'])
    table(generated / 'supply.tex', 'lrrrr', ['归档窗口', '时长 (s)', '原始 bit/s', '提取 bit/s', '32 bit 抽样/s'],
          [[label, f"{r['seconds']:.0f}", f"{r['raw_bits_per_second']:.1f}",
            f"{r['extracted_bits_per_second']:.1f}", f"{r['draws32_per_second']:.1f}"]
           for label, r in zip(['全部 20 任务', '任务 2--20'], source['windows'])])
    history = load(run / 'evidence/transfer_summary.json')
    history_rows = []
    for direction in ('fitA_testB', 'fitB_testA'):
        for width in (16, 32):
            h = history[f'{direction}_w{width}']
            history_rows.append(dict(direction=direction, width=width, conditions=h['conditions'],
                                     large_shift=h['large_shift_conditions'],
                                     reject_P=round(h['large_shift_conditions'] * h['crit1_reject_P_in_large']),
                                     not_reject_M0=round(h['conditions'] * h['crit2_not_reject_Q']),
                                     not_reject_fraction=h['crit2_not_reject_Q']))
    csv_write(out / 'historical_transfer.csv', history_rows)
    table(generated / 'history.tex', 'lrrrr', ['拟合/检验', '位宽', '有效条件', '大偏移拒绝 $P$', '未拒绝 M0'],
          [[r'$A\to B$' if r['direction']=='fitA_testB' else r'$B\to A$', r['width'], r['conditions'],
            f"{r['reject_P']}/{r['large_shift']}", f"{r['not_reject_M0']}/{r['conditions']}"] for r in history_rows])
    seq = load(run / 'evidence/sequences.json')
    table(generated / 'sequences.tex', 'lrrr', ['位宽/排列', '序列数 raw/M0/ideal', r'$\Delta$ top-fraction', r'原记录 95\% 区间'],
          [[f"{r['w']}/{r['order']}", '/'.join(str(r['n_seq'][s]) for s in ('raw', 'M0', 'ideal')),
            f"{r['top_frac_raw_minus_M0']['diff']:+.5f}",
            '[' + ', '.join(f'{v:+.5f}' for v in r['top_frac_raw_minus_M0']['ci95']) + ']'] for r in seq])
    p = summary['performance']
    ratio = p['QRNG/CSPRNG']
    macros = {'QuantumBits': f"{source['extracted_bits']:,}",
              'RawBits': f"{source['raw_bits']:,}",
              'QuantumRate': f"{p['QRNG']['aggregate_tokens_per_second']:.2f}",
              'SourceRatio': f"{ratio['mean_paired_latency_ratio']:.4f}",
              'SourceRatioLow': f"{ratio['ci95'][0]:.4f}", 'SourceRatioHigh': f"{ratio['ci95'][1]:.4f}",
              'CostMbit': f"{source['cny_per_mbit']:.2f}",
              'CostToken': f"{source['cny_per_1000_tokens_32']:.2f}",
              'ExtractTime': f"{summary['extraction']['extraction_seconds']*1000:.2f}"}
    (generated / 'numbers.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()))
    return quality


def savefig(fig, directory, name):
    fig.savefig(directory / f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(directory / f'{name}.png', dpi=190, bbox_inches='tight')
    plt.close(fig)


def figures(run, source, quality, directory):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': '#252a32',
                         'text.color': '#252a32', 'xtick.color': '#545b66', 'ytick.color': '#545b66',
                         'axes.edgecolor': '#c7cbd1', 'axes.spines.top': False, 'axes.spines.right': False,
                         'grid.color': '#e7e9ed', 'grid.linewidth': .6, 'axes.axisbelow': True,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4), layout='constrained')
    for ax, rows, field, title, xlabel in [(axs[0], source['bit_positions'], 'position', 'a  Bias across recorded bit positions', 'Position in 35-bit record'),
                                         (axs[1], source['task_bias'], 'task', 'b  Bias across acquisition tasks', 'Task index')]:
        ax.plot([r[field] for r in rows], [r['p1'] for r in rows], color=COLORS['raw'],
                marker='D', ms=5, lw=1, markeredgecolor='white', markeredgewidth=.6)
        ax.axhline(.5, color='#545b66', ls='--', lw=.8)
        ax.set(title=title, xlabel=xlabel, ylabel='Observed fraction of ones')
        ax.grid(axis='y')
    axs[0].text(.98, .04, 'Raw QZ03 records', ha='right', transform=axs[0].transAxes)
    axs[1].text(.98, .96, 'Raw QZ03 records', ha='right', va='top', transform=axs[1].transAxes)
    savefig(fig, directory, 'source_bias')

    fig, ax = plt.subplots(figsize=(9.0, 4.7), layout='constrained')
    ax.axvspan(-3, 3, facecolor='#edf0f4', edgecolor='#d1d5dc', hatch='///', alpha=.45, zorder=0)
    ax.axvline(0, color='#6c737d', lw=.8)
    for name, shift in [('raw', -.23), ('QRNG', 0), ('CSPRNG', .23)]:
        rows = [r for r in quality if r['source'] == name]
        delta = 100 * np.array([r['top_diff'] for r in rows])
        bounds = 100 * np.array([r['top_difference_ci95_family'] for r in rows])
        ax.errorbar(delta, np.arange(6)+shift, xerr=np.array([delta-bounds[:, 0], bounds[:, 1]-delta]),
                    fmt=MARKERS[name], ms=7, markeredgecolor='white', markeredgewidth=.7,
                    color=COLORS[name], elinewidth=1.2, capsize=2, label=f'{name} ({sum(r["within_margin"] for r in rows)}/6 within margin)')
    ax.set_yticks(range(6), [f'P{i}  |  K={len(quality[3*i]["support"])}' for i in range(6)])
    ax.invert_yaxis()
    ax.set(xlabel='Top-token probability difference (percentage points)',
           title='Conditional sampling fidelity: 2,000 draws per prompt and source')
    ax.grid(axis='x')
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=1, fontsize=9)
    ax.text(.01, -.20, 'Shaded band: illustrative ±3 pp margin. Intervals: Bonferroni-adjusted Wilson, under an IID model.',
            transform=ax.transAxes, fontsize=8.5)
    savefig(fig, directory, 'fidelity')

    import json
    rows = [json.loads(line) for line in (run / 'requests.jsonl').read_text().splitlines()]
    p = load(run / 'summary.json')['performance']
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={'width_ratios': [1, 1.35]}, layout='constrained')
    for i, name in enumerate(('native', 'CSPRNG', 'QRNG')):
        latency = np.array([r['seconds'] for r in rows if r['path'] == name])
        # Deterministic offsets encode request order; no generated observations.
        offsets = np.linspace(-.13, .13, len(latency))
        axs[0].scatter(i+offsets, latency, c=COLORS[name], marker=MARKERS[name], s=28,
                       edgecolors='white', linewidths=.5, label=name)
        axs[0].plot([i-.19, i+.19], [np.median(latency)]*2, color='#252a32', lw=1.5)
    axs[0].set_xticks(range(3), ['native', 'CSPRNG', 'QRNG'])
    axs[0].set(ylabel='Request latency (s)', title='a  24 requests per path')
    axs[0].legend(loc='upper right', fontsize=8)
    axs[0].grid(axis='y')
    comparisons = ['QRNG/CSPRNG', 'CSPRNG/native', 'QRNG/native']
    for i, key in enumerate(comparisons):
        r = p[key]
        x = r['mean_paired_latency_ratio']
        lo, hi = r['ci95']
        color = COLORS[key.split('/')[0]]
        axs[1].errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt=MARKERS[key.split('/')[0]],
                        color=color, ms=7, capsize=3, lw=1.3, markeredgecolor='white')
    axs[1].axvline(1, color='#6c737d', lw=.8, ls='--')
    axs[1].set_yticks(range(3), comparisons)
    axs[1].set_ylim(2.6, -.6)
    axs[1].set(xlabel='Mean paired latency ratio (95% bootstrap CI)', title='b  Source and adapter comparisons')
    axs[1].grid(axis='x')
    savefig(fig, directory, 'performance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/engineering/analysis-20261115')
    parser.add_argument('--paper', type=Path, default=ROOT / 'paper')
    args = parser.parse_args()
    args.run, args.output, args.paper = args.run.resolve(), args.output.resolve(), args.paper.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    generated, figs = args.paper / 'generated', args.paper / 'figures'
    generated.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    source = source_analysis(args.run)
    dump(args.output / 'source_analysis.json', source)
    quality = make_tables(args.run, source, args.output, generated)
    figures(args.run, source, quality, figs)
    products = [*args.output.glob('*.csv'), args.output / 'source_analysis.json', *generated.glob('*.tex'), *figs.glob('*')]
    dump(args.output / 'manifest.json', {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): sha(p) for p in sorted(products)})
    print('Derived tables and figures:', args.output)
    print('Corrected NIST subset:', source['nist_not_rejected'])
    print('Longest-run correction:', source['longest_run_correction'])
    print('Historical cost per Mbit:', source['cny_per_mbit'])


if __name__ == '__main__':
    main()
