import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from avazu_env import (
    load_avazu_slice,
    build_popularity_level_data,
    build_reference_set,
    AvazuReplayEnv,
)
from agent_ucb_rs import UCB_RSAgent
from agent_ucb1 import UCB1Agent
from agent_exp3s import EXP3SAgent


DEFAULTS = {
    'K': 50,
    'lmbda': 0.5,
    'N': 15,
    'alpha': 0.05,
    'theta': 0.5,
}

LEVELS_ALL = [1, 2, 3, 4, 5, 6, 7]
PLOT_LEVELS = [1, 3, 5, 7]
K_VALUES = [50, 100, 200]


def bootstrap_mean_ci(user_ctrs, n_boot=1000, seed=42):
    """Computes Mean CTR, bootstrap 95% CI of the mean, and Active Clicker Rate."""
    if not user_ctrs:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(user_ctrs, dtype=np.float64)
    mean_ctr = float(np.mean(arr))
    active_rate = float(np.mean(arr > 0.0))

    if len(arr) == 1:
        return mean_ctr, mean_ctr, mean_ctr, active_rate

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return mean_ctr, ci_low, ci_high, active_rate


def evaluate_agent(cache_entry, agent, seed=42):
    """Evaluates an agent deterministically on the cached level environment."""
    np.random.seed(seed)
    env = cache_entry['env']
    test_users_list = cache_entry['test_users']
    _, _, _, user_ctrs = env.eval_agent_replay(agent, test_users_list)
    mean_ctr, ci_low, ci_high, active_rate = bootstrap_mean_ci(user_ctrs, n_boot=1000, seed=seed)
    return {
        'tested_users': len(user_ctrs),
        'mean_ctr_pct': mean_ctr * 100.0,
        'ci_low_pct': ci_low * 100.0,
        'ci_high_pct': ci_high * 100.0,
        'active_clicker_pct': active_rate * 100.0,
    }


def build_cache(df, k_values, levels):
    """Pre-builds and caches environments, reference profiles, and test cohorts."""
    cache = {}
    total = len(k_values) * len(levels)
    done = 0
    for k in k_values:
        for lvl in levels:
            t0 = time.time()
            df_sub, std_dev, _ = build_popularity_level_data(df, level_idx=lvl, num_products=k)
            ref_profiles, test_users = build_reference_set(df_sub, num_products=k)
            test_users_list = sorted(test_users)[:150]
            env = AvazuReplayEnv(df_sub, num_products=k)
            cache[(k, lvl)] = {
                'env': env,
                'ref_profiles': ref_profiles,
                'test_users': test_users_list,
                'std_dev': std_dev,
            }
            done += 1
            print(
                "  Cached ({}/{}) K={:<3d} Level={} | std_dev={:.2f}% | ref={} | test_pool={} ({:.2f}s)".format(
                    done, total, k, lvl, std_dev, len(ref_profiles), len(test_users_list), time.time() - t0
                )
            )
    return cache


def run_oat_sweep(cache, sweep_name, param_name, param_values):
    """Runs a one-at-a-time hyperparameter sweep for UCB-RS III across all 7 levels."""
    rows = []
    k = DEFAULTS['K']
    print("\n=== Running OAT Sweep: {} ({}) ===".format(sweep_name, param_values))
    for val in param_values:
        t0 = time.time()
        params = {
            'alpha': DEFAULTS['alpha'],
            'lmbda': DEFAULTS['lmbda'],
            'N': DEFAULTS['N'],
            'theta': DEFAULTS['theta'],
        }
        params[param_name] = val

        level_means = []
        level_actives = []
        for lvl in LEVELS_ALL:
            entry = cache[(k, lvl)]
            agent = UCB_RSAgent(
                entry['ref_profiles'],
                num_products=k,
                mode='III',
                alpha=params['alpha'],
                lmbda=params['lmbda'],
                N=params['N'],
                theta=params['theta'],
            )
            metrics = evaluate_agent(entry, agent, seed=42)
            level_means.append(metrics['mean_ctr_pct'])
            level_actives.append(metrics['active_clicker_pct'])
            rows.append({
                'sweep_name': sweep_name,
                'param_name': param_name,
                'param_value': val,
                'K': k,
                'level': lvl,
                'std_dev': round(entry['std_dev'], 4),
                'agent': 'UCB-RS III',
                'tested_users': metrics['tested_users'],
                'mean_ctr_pct': round(metrics['mean_ctr_pct'], 4),
                'ci_low_pct': round(metrics['ci_low_pct'], 4),
                'ci_high_pct': round(metrics['ci_high_pct'], 4),
                'active_clicker_pct': round(metrics['active_clicker_pct'], 4),
            })
        print(
            "  {}={:<5} | 7-Lvl Avg CTR={:5.2f}% | 7-Lvl Avg Active={:5.2f}% ({:.2f}s)".format(
                param_name, val, np.mean(level_means), np.mean(level_actives), time.time() - t0
            )
        )
    return rows


def run_catalog_k_sweep(cache):
    """Runs catalog size K in [50, 100, 200] comparing UCB-RS III, UCB1, and EXP3S."""
    rows = []
    print("\n=== Running Catalog Size Sweep: K in {} ===".format(K_VALUES))
    for k in K_VALUES:
        for lvl in LEVELS_ALL:
            t0 = time.time()
            entry = cache[(k, lvl)]
            agents = {
                'UCB-RS III': UCB_RSAgent(
                    entry['ref_profiles'],
                    num_products=k,
                    mode='III',
                    alpha=DEFAULTS['alpha'],
                    lmbda=DEFAULTS['lmbda'],
                    N=DEFAULTS['N'],
                    theta=DEFAULTS['theta'],
                ),
                'UCB1': UCB1Agent(num_products=k, alpha=0.2),
                'EXP3S': EXP3SAgent(num_products=k, gamma=0.05, delta=0.001),
            }
            summary_parts = []
            for agent_name, agent in agents.items():
                metrics = evaluate_agent(entry, agent, seed=42)
                rows.append({
                    'sweep_name': 'catalog_k',
                    'param_name': 'K',
                    'param_value': k,
                    'K': k,
                    'level': lvl,
                    'std_dev': round(entry['std_dev'], 4),
                    'agent': agent_name,
                    'tested_users': metrics['tested_users'],
                    'mean_ctr_pct': round(metrics['mean_ctr_pct'], 4),
                    'ci_low_pct': round(metrics['ci_low_pct'], 4),
                    'ci_high_pct': round(metrics['ci_high_pct'], 4),
                    'active_clicker_pct': round(metrics['active_clicker_pct'], 4),
                })
                summary_parts.append("{}: {:5.2f}%".format(agent_name, metrics['mean_ctr_pct']))
            print("  K={:<3d} Level={} | {} ({:.2f}s)".format(k, lvl, " | ".join(summary_parts), time.time() - t0))
    return rows


def _plot_oat_panel(ax, df_sweep, param_vals, x_positions, x_labels, metric_col, default_pos, xlabel, ylabel, title, show_ci=True):
    """Helper to plot Levels [1, 3, 5, 7] + 7-Level Average on a single axis."""
    colors = {1: '#1f77b4', 3: '#2ca02c', 5: '#ff7f0e', 7: '#d62728'}
    labels = {
        1: 'Level 1 (Balanced)',
        3: 'Level 3 (Medium)',
        5: 'Level 5 (High-Burst)',
        7: 'Level 7 (Extreme Skew)',
    }
    offsets = {1: -0.09, 3: -0.03, 5: 0.03, 7: 0.09}

    for lvl in PLOT_LEVELS:
        sub = df_sweep[df_sweep['level'] == lvl].set_index('param_value').reindex(param_vals)
        y = sub[metric_col].values
        x = np.asarray(x_positions, dtype=np.float64) + offsets[lvl]
        if show_ci and metric_col == 'mean_ctr_pct':
            yerr_low = np.maximum(0.0, y - sub['ci_low_pct'].values)
            yerr_high = np.maximum(0.0, sub['ci_high_pct'].values - y)
            ax.errorbar(
                x, y, yerr=[yerr_low, yerr_high],
                color=colors[lvl], marker='o', markersize=5, linewidth=1.6,
                capsize=3, alpha=0.88, label=labels[lvl]
            )
        else:
            ax.plot(
                x, y, color=colors[lvl], marker='o', markersize=5,
                linewidth=1.6, alpha=0.88, label=labels[lvl]
            )

    avg_series = df_sweep.groupby('param_value')[metric_col].mean().reindex(param_vals).values
    ax.plot(
        x_positions, avg_series, color='black', linestyle='--', marker='D',
        markersize=5.5, linewidth=2.3, label='7-Level Mean'
    )

    if default_pos is not None:
        ax.axvline(default_pos, color='gray', linestyle=':', linewidth=1.4, label='Baseline Default')

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)


def make_plots(df_res, out_dir):
    """Generates the four tuning summary plots."""
    # 1. tuning_lambda.png
    df_lam = df_res[df_res['sweep_name'] == 'lambda']
    lam_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    _plot_oat_panel(
        axes[0], df_lam, lam_vals, lam_vals, [str(v) for v in lam_vals],
        'mean_ctr_pct', 0.5, 'History Blending Weight (lambda)',
        'Mean Replay CTR (%)', 'UCB-RS III: Mean CTR vs. lambda (with 95% Bootstrap CI)', show_ci=True
    )
    _plot_oat_panel(
        axes[1], df_lam, lam_vals, lam_vals, [str(v) for v in lam_vals],
        'active_clicker_pct', 0.5, 'History Blending Weight (lambda)',
        'Active Clicker Rate (1 - CDF(0)) (%)', 'UCB-RS III: Shopper Reach vs. lambda', show_ci=False
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Hyperparameter Sensitivity: History Blending Weight (lambda) [K=50, N=15, alpha=0.05, theta=0.5]',
                 fontsize=12.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    plt.savefig(os.path.join(out_dir, 'tuning_lambda.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. tuning_top_n.png
    df_n = df_res[df_res['sweep_name'] == 'top_n']
    n_vals = [5, 10, 15, 20, 25, 30, 35, 40]
    x_pos_n = list(range(len(n_vals)))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    _plot_oat_panel(
        axes[0], df_n, n_vals, x_pos_n, [str(v) for v in n_vals],
        'mean_ctr_pct', x_pos_n[n_vals.index(15)], 'Reference Neighbors (top-N)',
        'Mean Replay CTR (%)', 'UCB-RS III: Mean CTR vs. top-N (with 95% Bootstrap CI)', show_ci=True
    )
    _plot_oat_panel(
        axes[1], df_n, n_vals, x_pos_n, [str(v) for v in n_vals],
        'active_clicker_pct', x_pos_n[n_vals.index(15)], 'Reference Neighbors (top-N)',
        'Active Clicker Rate (1 - CDF(0)) (%)', 'UCB-RS III: Shopper Reach vs. top-N', show_ci=False
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Hyperparameter Sensitivity: Reference Neighbors (top-N) [K=50, lambda=0.5, alpha=0.05, theta=0.5]',
                 fontsize=12.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    plt.savefig(os.path.join(out_dir, 'tuning_top_n.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. tuning_alpha_theta.png
    df_alpha = df_res[df_res['sweep_name'] == 'alpha']
    df_theta = df_res[df_res['sweep_name'] == 'theta']
    alpha_vals = [0.01, 0.05, 0.1, 0.25, 0.5]
    theta_vals = [0.25, 0.5, 1.0, 2.0, 4.0]
    x_pos_a = list(range(len(alpha_vals)))
    x_pos_t = list(range(len(theta_vals)))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    _plot_oat_panel(
        axes[0], df_alpha, alpha_vals, x_pos_a, [str(v) for v in alpha_vals],
        'mean_ctr_pct', x_pos_a[alpha_vals.index(0.05)], 'Exploration Strength (alpha)',
        'Mean Replay CTR (%)', 'UCB-RS III: Mean CTR vs. alpha (95% Bootstrap CI)', show_ci=True
    )
    _plot_oat_panel(
        axes[1], df_theta, theta_vals, x_pos_t, [str(v) for v in theta_vals],
        'mean_ctr_pct', x_pos_t[theta_vals.index(0.5)], 'Organic Browsing Weight (theta)',
        'Mean Replay CTR (%)', 'UCB-RS III: Mean CTR vs. theta (95% Bootstrap CI)', show_ci=True
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Hyperparameter Sensitivity: Exploration (alpha) & Organic Weight (theta) [K=50, lambda=0.5, N=15]',
                 fontsize=12.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    plt.savefig(os.path.join(out_dir, 'tuning_alpha_theta.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. tuning_catalog_k.png
    df_k = df_res[df_res['sweep_name'] == 'catalog_k']
    agent_styles = {
        'UCB-RS III': {'color': '#1f77b4', 'marker': 'o', 'linestyle': '-'},
        'UCB1': {'color': '#ff7f0e', 'marker': 's', 'linestyle': '--'},
        'EXP3S': {'color': '#2ca02c', 'marker': '^', 'linestyle': '-.'},
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    for idx, k in enumerate(K_VALUES):
        ax = axes[idx]
        sub_k = df_k[df_k['K'] == k]
        for agent_name, st in agent_styles.items():
            sub_a = sub_k[sub_k['agent'] == agent_name].sort_values('level')
            x = sub_a['level'].values
            y = sub_a['mean_ctr_pct'].values
            lo = sub_a['ci_low_pct'].values
            hi = sub_a['ci_high_pct'].values
            ax.plot(
                x, y, label=agent_name, color=st['color'],
                marker=st['marker'], linestyle=st['linestyle'], linewidth=2.0
            )
            ax.fill_between(x, lo, hi, color=st['color'], alpha=0.14)
        ax.set_xticks(LEVELS_ALL)
        ax.set_xlabel('Popularity Skew Level (1=Balanced, 7=Extreme)', fontsize=10)
        if idx == 0:
            ax.set_ylabel('Mean Replay CTR (%)', fontsize=10.5)
        ax.set_title('Catalog Size K = {}'.format(k), fontsize=11.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Catalog Size Scaling (K = 50, 100, 200): UCB-RS III vs. UCB1 & EXP3S (with 95% Bootstrap CI)',
                 fontsize=12.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.09, 1, 0.94])
    plt.savefig(os.path.join(out_dir, 'tuning_catalog_k.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    t_start = time.time()
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='divide by zero encountered in true_divide')

    csv_path = os.path.join(SCRIPT_DIR, 'data', 'avazu_sample.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join(SCRIPT_DIR, 'data', 'train.csv.gz')

    print("=== Loading Avazu Dataset (1,000,000 rows) ===")
    t0 = time.time()
    df = load_avazu_slice(csv_path, nrows=1000000)
    print("Loaded {} rows ({} unique C14 ads) in {:.2f}s".format(len(df), df['C14'].nunique(), time.time() - t0))

    print("\n=== Pre-building & Caching Datasets / Reference Sets ===")
    cache = build_cache(df, K_VALUES, LEVELS_ALL)

    all_rows = []
    all_rows.extend(run_oat_sweep(cache, 'lambda', 'lmbda', [0.1, 0.3, 0.5, 0.7, 0.9]))
    all_rows.extend(run_oat_sweep(cache, 'top_n', 'N', [5, 10, 15, 20, 25, 30, 35, 40]))
    all_rows.extend(run_oat_sweep(cache, 'alpha', 'alpha', [0.01, 0.05, 0.1, 0.25, 0.5]))
    all_rows.extend(run_oat_sweep(cache, 'theta', 'theta', [0.25, 0.5, 1.0, 2.0, 4.0]))
    all_rows.extend(run_catalog_k_sweep(cache))

    df_res = pd.DataFrame(all_rows)
    csv_out = os.path.join(SCRIPT_DIR, 'tuning_results_summary.csv')
    df_res.to_csv(csv_out, index=False)

    print("\n=== Generating Matplotlib Figures ===")
    make_plots(df_res, SCRIPT_DIR)

    print("\n=== Completed All Tuning Sweeps in {:.2f}s ===".format(time.time() - t_start))
    print("Saved:")
    print(" - {}".format(csv_out))
    for fn in ['tuning_lambda.png', 'tuning_top_n.png', 'tuning_alpha_theta.png', 'tuning_catalog_k.png']:
        print(" - {}".format(os.path.join(SCRIPT_DIR, fn)))


if __name__ == '__main__':
    main()
