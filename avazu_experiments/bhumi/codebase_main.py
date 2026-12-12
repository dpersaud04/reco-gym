"""
DS 669 final project, Group 19: UCB-RS (Nguyen-Thanh et al., 2019) on real Avazu shoppers.

"""

import time

import numpy as np
import pandas as pd

import util
from codebase_agents import (HybridAgent, RecencyUCBRSAgent, UCB1Agent, UCBRSAgent, build_baselines,
                             build_ucbrs, compress_reference)
from codebase_data import level_exponents, load_avazu, make_level, make_sample, split_shoppers
from codebase_replay import evaluate_agents
from get_args import get_args

DEFAULT_SWEEPS = {
    'lam': [0.1, 0.3, 0.5, 0.7, 0.9],          # paper Fig. 4
    'top_n': [5, 10, 15, 25, 40],              # paper Fig. 5
    'alpha': [0.001, 0.01, 0.05, 0.1, 0.5],
    'theta': [0.1, 0.5, 1.0, 2.0, 5.0],
    'num_products': [50, 100, 200],            # paper Fig. 6
}


class Experiment:
    """Loads Avazu once per K and hands out the shoppers of any popularity level."""

    def __init__(self, args):
        self.args = args
        self.cache = {}

    def data(self, num_products):
        if ('data', num_products) not in self.cache:
            start = time.time()
            self.cache[('data', num_products)] = load_avazu(self.args.data, self.args.nrows, num_products)
            print(f'Loaded {len(self.cache[("data", num_products)]):,} impressions of the top {num_products} ads '
                  f'from the first {self.args.nrows:,} rows ({time.time() - start:.1f}s)')
        return self.cache[('data', num_products)]

    def level(self, level, num_products):
        """Thinned data of one level (thinning uses a fixed seed so every run sees the same catalogue)."""
        key = ('level', level, num_products)
        if key not in self.cache:
            exponent = level_exponents(self.args.num_levels, self.args.max_skew)[level - 1]
            self.cache[key] = make_level(self.data(num_products), exponent, num_products, seed=level)
        return self.cache[key]

    def shoppers(self, level, seed, num_products=None, organic_share=None):
        """Test episodes and reference set for one level and seed."""
        a = self.args
        k = num_products or a.num_products
        share = a.organic_share if organic_share is None else organic_share
        key = ('shoppers', level, seed, k, share)
        if key not in self.cache:
            data, _ = self.level(level, k)
            self.cache[key] = split_shoppers(data, k, share, a.test_users, a.min_test_events, a.max_test_events,
                                             a.reference_users, a.min_ref_events, seed=seed)
        return self.cache[key]

    def run(self, level, make_agents, num_products=None, organic_share=None):
        """Replay every agent from make_agents(k, episodes, ref_ctr, ref_views, ref_hour, seed) over all seeds."""
        k = num_products or self.args.num_products
        agents_by_seed, episodes_by_seed = {}, {}
        for seed in range(self.args.seeds):
            episodes, ref_ctr, ref_views, ref_hour = self.shoppers(level, seed, k, organic_share)
            episodes_by_seed[seed] = episodes
            agents_by_seed[seed] = make_agents(k, episodes, ref_ctr, ref_views, ref_hour, seed)
        return evaluate_agents(agents_by_seed, episodes_by_seed, self.args.bootstrap)


def rows_from(results, **extra):
    rows = []
    for name, (summary, _, seconds, _) in results.items():
        rows.append({**extra, 'agent': name, **summary, 'seconds': seconds})
    return rows


def all_agents(args):
    def make(k, episodes, ref_ctr, ref_views, ref_hour, seed):
        return build_baselines(args, k, seed) + build_ucbrs(args, k, ref_ctr, ref_views, seed)
    return make


COLUMNS = ['agent', 'mean_ctr_%', 'ci_low_%', 'ci_high_%', 'pooled_ctr_%', 'reach_%', 'zero_click_%',
           'scored_mean', 'scored_median', 'no_scored_%']


# ------------------------------------------------------------------------------------------------
# Methods
# ------------------------------------------------------------------------------------------------

def test_data(args, exp):
    """Print what each popularity level looks like, so you can check there are enough shoppers."""
    rows = []
    for level in range(1, args.num_levels + 1):
        data, share_std = exp.level(level, args.num_products)
        episodes, ref_ctr, _, _ = exp.shoppers(level, 0)
        steps = np.mean([len(ep['arms']) for ep in episodes]) if episodes else 0
        rows.append({'level': level, 'share_std_%': share_std, 'impressions': len(data),
                     'shoppers': data['user'].nunique(), 'test_shoppers': len(episodes),
                     'reference_shoppers': len(ref_ctr), 'ctr_%': 100 * data['click'].mean(),
                     'replayed_steps_per_test_shopper': steps,
                     'expected_scored_steps': steps / args.num_products})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    if table['test_shoppers'].min() < args.test_users:
        print(f'\nWARNING: some levels have fewer than {args.test_users} test shoppers. '
              f'Raise -nrows or lower -min_test_events.')
    table.to_csv(util.out_path(args, f'test_data-{util.tag(args)}.csv'), index=False)


def worked_example(args, exp):
    """Numbers for one shopper's first ad: what UCB1 does versus how UCB-RS III scores each ad."""
    level = (args.levels or [args.num_levels])[0]
    episodes, ref_ctr, ref_views, _ = exp.shoppers(level, 0)
    ep = max(episodes, key=lambda e: e['views'].sum())          # shopper with the most organic views
    k = args.num_products

    ucb1 = UCB1Agent(k, alpha=args.ucb1_alpha)
    ucb1.new_user(ep['views'], ep['hour'])
    print(f'Level {level}, one test shopper with {int(ep["views"].sum())} organic views.\n')
    print('UCB1 at step 1: no ad has been shown, so every score is mu + sqrt(alpha log t / 0) = infinity.')
    print(f'It must show all {k} ads once before its scores mean anything; it picks ad {ucb1.select_action()} at random.\n')

    agent = UCBRSAgent(k, ref_ctr, ref_views, variant='III', top_n=args.top_n, lam=args.lam,
                       alpha=args.alpha, theta=args.theta, horizon=args.horizon)
    agent.new_user(ep['views'], ep['hour'])
    parts = agent.score_parts()
    share = ep['views'] / ep['views'].sum()
    top = np.argsort(-parts['index'])[:5]
    table = pd.DataFrame({
        'ad': top,
        'own view share': share[top],
        'own CTR': agent.user_ctr()[top],
        'own estimate': parts['own'][top],
        'look-alike estimate': parts['look-alikes'][top],
        'blended (eq. 9)': parts['blended'][top],
        'bonus (eq. 8)': parts['bonus'][top],
        'index U (eq. 7)': parts['index'][top],
    })
    print(f'UCB-RS III at step 1 (lambda={args.lam}, theta={args.theta}, alpha={args.alpha}, N={args.top_n}, '
          f'T={args.horizon}), top 5 ads:')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    a = top[0]
    print(f'\nAd {a}: own = 0 CTR + {args.theta} x {share[a]:.4f} views = {parts["own"][a]:.4f}')
    print(f'        blended = {args.lam} x {parts["own"][a]:.4f} + {1 - args.lam} x {parts["look-alikes"][a]:.4f} '
          f'= {parts["blended"][a]:.4f}')
    print(f'        bonus = sqrt({args.alpha} x ln {args.horizon}) = {parts["bonus"][a]:.4f}  (same for every unshown ad)')
    print(f'        U = {parts["blended"][a]:.4f} + {parts["bonus"][a]:.4f} = {parts["index"][a]:.4f}  -> UCB-RS shows ad {a}')
    table.to_csv(util.out_path(args, f'example-level{level}.csv'), index=False)


def skew(args, exp):
    """Replication of the paper's popularity sweep (Table II) and shopper CDF (Fig. 3) on Avazu."""
    levels = args.levels or list(range(1, args.num_levels + 1))
    rows, last = [], None
    for level in levels:
        _, share_std = exp.level(level, args.num_products)
        results = exp.run(level, all_agents(args))
        rows += rows_from(results, level=level, share_std_pct=share_std)
        print(f'\n=== Level {level} (ad share std {share_std:.2f}%) ===')
        util.print_table(pd.DataFrame(rows_from(results)), COLUMNS)
        last = (level, results)

    df = pd.DataFrame(rows)
    name = f'skew-{util.tag(args)}'
    df.to_csv(util.out_path(args, name + '.csv'), index=False)
    util.plot_skew(df, util.out_path(args, name + '.png'))
    level, results = last
    util.plot_cdf({n: r[1] for n, r in results.items()}, level, util.out_path(args, f'cdf-level{level}-{util.tag(args)}.png'))
    util.plot_scored({n: r[3] for n, r in results.items()}, level,
                     util.out_path(args, f'scored_steps-level{level}-{util.tag(args)}.png'))
    print(f'\nMean CTR (%) by level:\n{df.pivot(index="agent", columns="level", values="mean_ctr_%").round(2)}')
    print(f'\nReach (%) by level:\n{df.pivot(index="agent", columns="level", values="reach_%").round(1)}')


def sweep(args, exp):
    """Step 4: change ONE UCB-RS parameter, keep the others at their defaults."""
    param = args.sweep_param
    values = args.sweep_values or DEFAULT_SWEEPS[param]
    levels = args.levels or [args.num_levels]
    variants = ('III',) if param == 'theta' else ('I', 'II', 'III')
    rows = []
    for level in levels:
        for value in values:
            if param == 'num_products':
                k = int(value)

                def make(k, episodes, ref_ctr, ref_views, ref_hour, seed):
                    return ([UCB1Agent(k, alpha=args.ucb1_alpha, seed=seed)] + build_baselines(args, k, seed)[3:]
                            + build_ucbrs(args, k, ref_ctr, ref_views, seed))
                results = exp.run(level, make, num_products=k)
            else:
                v = int(value) if param == 'top_n' else value

                def make(k, episodes, ref_ctr, ref_views, ref_hour, seed, v=v):
                    return build_ucbrs(args, k, ref_ctr, ref_views, seed, variants, **{param: v})
                results = exp.run(level, make)
            rows += rows_from(results, level=level, param=param, value=value)
            print(f'level {level}  {param} = {value:g}')
            util.print_table(pd.DataFrame(rows_from(results)), COLUMNS[:6] + ['scored_mean'])

    df = pd.DataFrame(rows)
    for level in levels:
        name = f'sweep_{param}-level{level}-{util.tag(args)}'
        util.plot_sweep(df[df['level'] == level], param, util.out_path(args, name + '.png'))
    df.to_csv(util.out_path(args, f'sweep_{param}-{util.tag(args)}.csv'), index=False)


def grid(args, exp):
    """lambda and N changed together, to catch interactions a one-at-a-time sweep misses."""
    levels = args.levels or [args.num_levels]
    rows = []
    for level in levels:
        for lam in args.grid_lam:
            for n in args.grid_top_n:
                def make(k, episodes, ref_ctr, ref_views, ref_hour, seed, lam=lam, n=n):
                    return build_ucbrs(args, k, ref_ctr, ref_views, seed, (args.grid_variant,), lam=lam, top_n=n)
                results = exp.run(level, make)
                rows += rows_from(results, level=level, lam=lam, top_n=n)
                s = results[f'UCB-RS {args.grid_variant}'][0]
                print(f'level {level}  lambda {lam:.1f}  N {n:3d}  ->  CTR {s["mean_ctr_%"]:.2f}%  reach {s["reach_%"]:.1f}%')
    df = pd.DataFrame(rows)
    df.to_csv(util.out_path(args, f'grid_{args.grid_variant}-{util.tag(args)}.csv'), index=False)
    for level in levels:
        sub = df[df['level'] == level]
        for metric in ('mean_ctr_%', 'reach_%'):
            table = sub.pivot(index='lam', columns='top_n', values=metric)
            short = metric.replace('_%', '')
            util.plot_grid(table, metric, util.out_path(args, f'grid_{args.grid_variant}_{short}-level{level}-{util.tag(args)}.png'))


def split(args, exp):
    """How much the 40% organic stand-in matters: rerun with other organic shares."""
    levels = args.levels or [args.num_levels]
    rows = []
    for level in levels:
        for share in args.split_values:
            results = exp.run(level, all_agents(args), organic_share=share)
            rows += rows_from(results, level=level, organic_share=share)
            print(f'\nlevel {level}, organic share {share:.0%}')
            util.print_table(pd.DataFrame(rows_from(results)), COLUMNS[:6] + ['scored_mean'])
    df = pd.DataFrame(rows)
    df.to_csv(util.out_path(args, f'split-{util.tag(args)}.csv'), index=False)
    for level in levels:
        sub = df[df['level'] == level]
        for metric in ('mean_ctr_%', 'reach_%'):
            util.plot_bars(sub, metric, 'organic_share',
                           util.out_path(args, f'split_{metric.replace("_%", "")}-level{level}-{util.tag(args)}.png'),
                           f'{metric} by organic share, level {level}')


def hybrid(args, exp):
    """New agents against EXP3S and UCB-RS III at the bursty levels (5-7)."""
    levels = args.levels or [5, 6, 7]

    def make(k, episodes, ref_ctr, ref_views, ref_hour, seed):
        params = dict(top_n=args.top_n, lam=args.lam, alpha=args.alpha, theta=args.theta, horizon=args.horizon)
        c_ctr, c_views, c_size = compress_reference(ref_ctr, ref_views, k=args.kmeans, seed=seed)
        kmeans = UCBRSAgent(k, c_ctr, c_views, variant='III', seed=seed, ref_weight=c_size,
                            **{**params, 'top_n': min(args.top_n, len(c_ctr))})
        kmeans.name = 'K-means UCB-RS III'
        helper = UCBRSAgent(k, ref_ctr, ref_views, variant='III', seed=seed, **params)
        return [build_baselines(args, k, seed)[3],
                UCBRSAgent(k, ref_ctr, ref_views, variant='III', seed=seed, **params),
                RecencyUCBRSAgent(k, ref_ctr, ref_views, variant='III', seed=seed, ref_hour=ref_hour,
                                  tau_hours=args.tau_hours, **params),
                HybridAgent(k, helper, beta=args.hybrid_beta, gamma=args.gamma, delta=args.delta, seed=seed),
                kmeans]

    rows = []
    for level in levels:
        results = exp.run(level, make)
        rows += rows_from(results, level=level)
        print(f'\n=== Level {level} ===')
        util.print_table(pd.DataFrame(rows_from(results)), COLUMNS[:6] + ['scored_mean', 'seconds'])
    df = pd.DataFrame(rows)
    df.to_csv(util.out_path(args, f'hybrid-{util.tag(args)}.csv'), index=False)
    for metric in ('mean_ctr_%', 'reach_%', 'seconds'):
        util.plot_bars(df, metric, 'level', util.out_path(args, f'hybrid_{metric.replace("_%", "")}-{util.tag(args)}.png'),
                       f'New agents vs EXP3S and UCB-RS III: {metric}')


def combined(args, exp):
    """Slide 23: do the tuned settings still help when all of them change together?"""
    levels = args.levels or list(range(1, args.num_levels + 1))
    configs = {'default': args.combo_default, 'tuned': args.combo_tuned}
    rows = []
    for level in levels:
        for label, (alpha, theta, n, lam) in configs.items():
            def make(k, episodes, ref_ctr, ref_views, ref_hour, seed, a=alpha, t=theta, n=int(n), l=lam):
                return build_ucbrs(args, k, ref_ctr, ref_views, seed, alpha=a, theta=t, top_n=n, lam=l)
            results = exp.run(level, make)
            rows += rows_from(results, level=level, setting=label, alpha=alpha, theta=theta, top_n=int(n), lam=lam)
        print(f'level {level} done')
    df = pd.DataFrame(rows)
    name = f'combined-{util.tag(args)}' + ('' if args.levels is None else '-L' + ''.join(map(str, levels)))
    df.to_csv(util.out_path(args, name + '.csv'), index=False)
    util.plot_combined(df, util.out_path(args, name + '.png'))
    print(df.pivot_table(index=['agent', 'setting'], columns='level', values='mean_ctr_%').round(2))
    print(df.pivot_table(index=['agent', 'setting'], columns='level', values='reach_%').round(1))


def main():
    args = get_args()
    start = time.time()
    if args.method == 'make-sample':
        n = make_sample(args.data)
        print(f'Wrote {n:,} Avazu-format rows to {args.data} (synthetic, for testing the code only)')
        return

    exp = Experiment(args)
    {'test-data': test_data, 'example': worked_example, 'skew': skew, 'sweep': sweep,
     'grid': grid, 'split': split, 'hybrid': hybrid, 'combined': combined}[args.method](args, exp)
    print(f'\nFinished -method {args.method} in {(time.time() - start) / 60:.1f} min. Outputs are in {args.output_dir}/')


if __name__ == '__main__':
    main()
