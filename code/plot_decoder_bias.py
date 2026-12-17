"""Plot the P4 decoder change and the IID biased-bit reference from archived data."""
import argparse
from pathlib import Path

from paper_results import COLORS, ROOT, load, savefig
import matplotlib.pyplot as plt
import numpy as np


def plot_probabilities(ax, prompt):
    for word, token, style, marker in [('was', 572, '-', 'o'), ('had', 1030, '--', 's')]:
        targets = [prompt[key] for key in ('fixed', 'generate')]
        probabilities = [100 * target['target_finite'][target['support'].index(token)]
                         for target in targets]
        ax.plot([0, 1], probabilities, color='#343b43', linestyle=style, marker=marker,
                markersize=5, linewidth=1.4, markerfacecolor='white', zorder=3)
        for x, value in enumerate(probabilities):
            offset = -5 if x == 0 else 5
            ax.annotate(f'{word} {value:.1f}', (x, value), xytext=(offset, 0),
                        textcoords='offset points', ha='right' if x == 0 else 'left',
                        va='center', fontsize=8.6)
    ax.set(xlim=(-.82, 1.82), ylim=(0, 32), yticks=[0, 10, 20, 30],
           xticks=[0, 1], xticklabels=['Fixed\nforward', 'Generation\nstep 1'],
           ylabel='Finite target probability (%)')
    ax.set_title('a   P4 candidate probabilities', loc='left')
    ax.grid(axis='y')


def plot_bias(ax, rows, title):
    prompts = np.array([row['prompt_index'] for row in rows])
    observed = np.array([row['raw_shift_pp'] for row in rows])
    predicted = np.array([row['iid_shift_pp'] for row in rows])
    # The small vertical offset keeps a prediction visible when it matches an observation.
    for i, p, obs in zip(prompts, predicted, observed, strict=True):
        ax.plot([p, obs], [i - .105, i + .105], color='#9a9fa5', lw=1.0, zorder=1)
    ax.scatter(predicted, prompts - .105, marker='s', s=26, c='white',
               edgecolors='#363d45', linewidths=1.2, zorder=2, label='IID prediction')
    ax.scatter(observed, prompts + .105, marker='D', s=28, c=COLORS['raw'],
               edgecolors='#643722', linewidths=.65, zorder=3, label='Raw observation')
    ax.axvline(0, color='#737981', lw=.8, zorder=0)
    ax.set(ylim=(max(prompts) + .48, min(prompts) - .48), xlim=(-2.4, 8.2),
           xticks=[-2, 0, 2, 4, 6, 8], yticks=prompts, yticklabels=[f'P{i}' for i in prompts])
    ax.set_title(title, loc='left')
    ax.grid(axis='x')


def make_figure(replay, checks):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.4,
                         'axes.titlesize': 10.3, 'axes.titlepad': 12, 'axes.labelcolor': '#292e35',
                         'text.color': '#292e35', 'xtick.color': '#414750', 'ytick.color': '#414750',
                         'axes.edgecolor': '#b6bcc3', 'axes.spines.top': False, 'axes.spines.right': False,
                         'grid.color': '#e5e8eb', 'grid.linewidth': .6, 'axes.axisbelow': True,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.0), gridspec_kw={'width_ratios': [1.15, 1, 1]})
    fig.subplots_adjust(left=.065, right=.988, bottom=.25, top=.83, wspace=.29)
    prompt = next(row for row in replay['prompts'] if row['prompt_index'] == 4)
    plot_probabilities(axes[0], prompt)
    entries = checks['iid_bernoulli']['by_entry']
    plot_bias(axes[1], entries['fixed'], 'b   Fixed forward')
    plot_bias(axes[2], entries['generate'], 'c   Generation step 1')
    for ax in axes:
        ax.tick_params(axis='both', length=2.6, width=.6)
    center = (axes[1].get_position().x0 + axes[2].get_position().x1) / 2
    fig.text(center, .105, 'Top-token frequency shift (percentage points)', ha='center', fontsize=9.3)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(center, -.035),
               ncol=2, frameon=False, handlelength=1.0, handletextpad=.45, columnspacing=1.3,
               fontsize=8.8)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'paper/figures')
    args = parser.parse_args()
    data = ROOT / 'data/engineering'
    figure = make_figure(load(data / 'decoder-replay-20261123.json'),
                         load(data / 'revision-checks-20261124.json'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    savefig(figure, args.output_dir, 'decode_bias')
