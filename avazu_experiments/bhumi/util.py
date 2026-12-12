"""Plots, tables and small helpers shared by every experiment."""

import os

import matplotlib
matplotlib.use('Agg')                                   # save plots without opening windows
import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402

COLORS = {'e-Greedy': '#1f77b4', 'UCB1': '#ff7f0e', 'EXP3': '#2ca02c', 'EXP3S': '#d62728',
          'UCB-RS I': '#9467bd', 'UCB-RS II': '#8c564b', 'UCB-RS III': '#e377c2',
          'Recency UCB-RS III': '#17becf', 'UCB-RS + EXP3S': '#bcbd22', 'K-means UCB-RS III': '#7f7f7f'}
BASELINES = ('e-Greedy', 'UCB1', 'EXP3', 'EXP3S')


def out_path(args, name):
    os.makedirs(args.output_dir, exist_ok=True)
    return os.path.join(args.output_dir, name)


def tag(args):
    """Parameter tag used in every file name, e.g. K50-users150-seeds5."""
    return f'K{args.num_products}-users{args.test_users}-seeds{args.seeds}'


def print_table(df, columns):
    with np.printoptions(precision=2):
        print(df[columns].to_string(index=False, float_format=lambda v: f'{v:.2f}'))


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.3)


def plot_skew(df, path):
    """Mean CTR (with 95% bootstrap band) and reach across popularity levels. Dashed = baselines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for name, g in df.groupby('agent', sort=False):
        style = '--' if name in BASELINES else '-'
        c = COLORS.get(name)
        ax1.plot(g['level'], g['mean_ctr_%'], style, marker='o', color=c, label=name)
        ax1.fill_between(g['level'], g['ci_low_%'], g['ci_high_%'], color=c, alpha=0.08)
        ax2.plot(g['level'], g['reach_%'], style, marker='o', color=c, label=name)
    ax1.set_title('Mean per-shopper replay CTR (band = 95% bootstrap CI)')
    ax1.set_ylabel('CTR on scored steps (%)')
    ax2.set_title('Reach: test shoppers with at least one click')
    ax2.set_ylabel('Shoppers (%)')
    for ax in (ax1, ax2):
        ax.set_xlabel('Popularity skew level (1 = uniform, 7 = power law)')
        _style(ax)
    ax2.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cdf(ctrs_by_agent, level, path):
    """CDF of per-shopper CTR, like Fig. 3 of the paper. Lower curve = more shoppers clicking."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, ctrs in ctrs_by_agent.items():
        values = np.unique(np.round(np.asarray(ctrs) * 100, 6))
        y = np.array([np.mean(np.asarray(ctrs) * 100 <= v + 1e-9) for v in values])
        x = np.r_[values, 100.0]
        y = np.r_[y, 1.0]
        ax.step(x, y, where='post',
                linestyle='--' if name in BASELINES else '-', color=COLORS.get(name), label=name)
    ax.set_xlabel('Per-shopper CTR on scored steps (%)')
    ax.set_ylabel('Fraction of scored shoppers')
    ax.set_title(f'Shopper CTR CDF, level {level}')
    _style(ax)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scored(records_by_agent, level, path):
    """How many scored steps each shopper got (answers: is a 1-in-50 replay enough?)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(records_by_agent)
    data = [records_by_agent[n][:, 0] for n in names]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=30)
    ax.set_ylabel('Scored steps per shopper')
    ax.set_title(f'Scored (matched) steps per test shopper, level {level}')
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(df, param, path):
    """One UCB-RS parameter at a time: mean CTR (error bars = 95% CI) and reach for each variant."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, g in df.groupby('agent', sort=False):
        c = COLORS.get(name)
        err = [g['mean_ctr_%'] - g['ci_low_%'], g['ci_high_%'] - g['mean_ctr_%']]
        ax1.errorbar(g['value'], g['mean_ctr_%'], yerr=err, marker='o', capsize=3, color=c, label=name)
        ax2.plot(g['value'], g['reach_%'], marker='o', color=c, label=name)
    for ax, title in ((ax1, 'Mean per-shopper CTR (%)'), (ax2, 'Reach (%)')):
        ax.set_xlabel(param)
        ax.set_title(title)
        _style(ax)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grid(table, metric, path):
    """Heat map of a metric over lambda (rows) and N (columns)."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(table.to_numpy(), cmap='viridis', origin='lower', aspect='auto')
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel('N (look-alikes)')
    ax.set_ylabel('lambda (weight on own history)')
    mid = np.nanmean([np.nanmin(table.to_numpy()), np.nanmax(table.to_numpy())])
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(j, i, f'{v:.1f}', ha='center', va='center', color='k' if v > mid else 'w', fontsize=8)
    fig.colorbar(im, label=metric)
    ax.set_title(f'{metric}: lambda x N')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(df, metric, group, path, title):
    """Grouped bars of one metric: one group per value of `group`, one bar per agent."""
    groups = list(dict.fromkeys(df[group]))
    agents = list(dict.fromkeys(df['agent']))
    width = 0.8 / len(agents)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, name in enumerate(agents):
        g = df[df['agent'] == name].set_index(group).reindex(groups)
        x = np.arange(len(groups)) + i * width
        if metric == 'mean_ctr_%':
            err = [g['mean_ctr_%'] - g['ci_low_%'], g['ci_high_%'] - g['mean_ctr_%']]
            ax.bar(x, g[metric], width, yerr=err, capsize=2, color=COLORS.get(name), label=name)
        else:
            ax.bar(x, g[metric], width, color=COLORS.get(name), label=name)
    ax.set_xticks(np.arange(len(groups)) + 0.4 - width / 2, [f'{group} {v}' for v in groups])
    ax.set_ylabel(metric)
    ax.set_title(title)
    _style(ax)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_combined(df, path):
    """Default vs tuned settings: mean CTR (error bars = 95% CI) across levels, one panel per UCB-RS variant."""
    agents = list(dict.fromkeys(df['agent']))
    fig, axes = plt.subplots(1, len(agents), figsize=(5 * len(agents), 4.5), sharey=False)
    for ax, name in zip(np.atleast_1d(axes), agents):
        for setting, style in (('default', '--'), ('tuned', '-')):
            g = df[(df['agent'] == name) & (df['setting'] == setting)]
            err = [g['mean_ctr_%'] - g['ci_low_%'], g['ci_high_%'] - g['mean_ctr_%']]
            ax.errorbar(g['level'], g['mean_ctr_%'], yerr=err, fmt=style + 'o', capsize=3,
                        color=COLORS.get(name), alpha=1.0 if setting == 'tuned' else 0.5, label=setting)
        ax.set_title(name)
        ax.set_xlabel('Popularity skew level')
        ax.set_ylabel('Mean CTR (%)')
        _style(ax)
        ax.legend(fontsize=8)
    fig.suptitle('Default vs tuned settings, all changed together (95% CI)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
