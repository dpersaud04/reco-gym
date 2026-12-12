import argparse


def get_args():
    parser = argparse.ArgumentParser()

    # Method
    parser.add_argument('-method', type=str,
                        choices=['make-sample', 'test-data', 'example', 'skew', 'sweep', 'grid', 'split', 'hybrid', 'combined'],
                        default='test-data',
                        help='make-sample: write a small Avazu-format file for testing | '
                             'test-data: print the data at every popularity level | '
                             'example: worked UCB1 vs UCB-RS score for one shopper | '
                             'skew: all agents across the 7 popularity levels (replication) | '
                             'sweep: change one UCB-RS parameter at a time (Step 4) | '
                             'grid: lambda x N together | '
                             'split: change the organic share of each timeline | '
                             'hybrid: new agents (recency UCB-RS, UCB-RS + EXP3S, K-means) | '
                             'combined: default vs tuned UCB-RS settings, all changed together')

    # Data
    parser.add_argument('-data', type=str, default='train.gz', help='path to the Avazu train.gz file')
    parser.add_argument('-nrows', type=int, default=3_000_000, help='rows read from the start of train.gz')
    parser.add_argument('-num_products', type=int, default=50, help='K, number of ads (arms), top values of C14')
    parser.add_argument('-num_levels', type=int, default=7, help='number of popularity skew levels')
    parser.add_argument('-max_skew', type=float, default=1.2,
                        help='power-law exponent at the top level (level 1 is always 0 = uniform)')
    parser.add_argument('-levels', type=int, nargs='+', default=None,
                        help='levels to run (default: all for skew, 7 for sweep/grid/split, 5 6 7 for hybrid)')
    parser.add_argument('-organic_share', type=float, default=0.4,
                        help='first share of each timeline used as organic views; the rest is replayed')
    parser.add_argument('-split_values', type=float, nargs='+', default=[0.2, 0.4, 0.6],
                        help='organic shares tested by -method split')

    # Shoppers
    parser.add_argument('-test_users', type=int, default=150, help='test shoppers per level')
    parser.add_argument('-min_test_events', type=int, default=60, help='minimum impressions for a test shopper')
    parser.add_argument('-max_test_events', type=int, default=300, help='cap on impressions per test shopper')
    parser.add_argument('-reference_users', type=int, default=2000, help='size of the UCB-RS reference set')
    parser.add_argument('-min_ref_events', type=int, default=8,
                        help='reference shoppers need more than this many impressions OR at least one click')

    # Repeats
    parser.add_argument('-seeds', type=int, default=1, help='random seeds, in range [0, seeds)')
    parser.add_argument('-bootstrap', type=int, default=1000, help='bootstrap resamples for the 95% CI')

    # Baseline parameters
    parser.add_argument('-epsilon', type=float, default=0.1, help='exploration rate of epsilon-greedy')
    parser.add_argument('-ucb1_alpha', type=float, default=0.5, help='exploration strength of UCB1')
    parser.add_argument('-gamma', type=float, default=0.1, help='uniform mixing share of EXP3 / EXP3S')
    parser.add_argument('-delta', type=float, default=0.01, help='weight sharing (forgetting) of EXP3S')

    # UCB-RS parameters (defaults shown on the paper-presentation slides)
    parser.add_argument('-alpha', type=float, default=0.05, help='UCB-RS exploration strength')
    parser.add_argument('-theta', type=float, default=1.0, help='UCB-RS III weight on browsing')
    parser.add_argument('-top_n', type=int, default=15, help='N, number of look-alike shoppers')
    parser.add_argument('-lam', type=float, default=0.5, help='lambda, weight on the shopper\'s own history')
    parser.add_argument('-horizon', type=int, default=1000, help='T, fixed horizon in the bonus of an unplayed ad')

    # Step 4: one-at-a-time sweep and grid
    parser.add_argument('-sweep_param', type=str, default='lam',
                        choices=['lam', 'top_n', 'alpha', 'theta', 'num_products'],
                        help='UCB-RS parameter changed by -method sweep')
    parser.add_argument('-sweep_values', type=float, nargs='+', default=None,
                        help='values tried (default depends on -sweep_param)')
    parser.add_argument('-grid_lam', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument('-grid_top_n', type=int, nargs='+', default=[5, 10, 15, 25, 40])
    parser.add_argument('-grid_variant', type=str, default='III', choices=['I', 'II', 'III'])

    # New agents
    parser.add_argument('-tau_hours', type=float, default=24.0,
                        help='recency UCB-RS: a look-alike seen tau hours away counts 1/e as much')
    parser.add_argument('-hybrid_beta', type=float, default=5.0,
                        help='UCB-RS + EXP3S: how strongly the look-alike estimate sets the starting weights')
    parser.add_argument('-kmeans', type=int, default=20, help='number of K-means centroids replacing the reference set')

    # Combined settings (final slides, slide 23): alpha, theta, N, lambda changed together
    parser.add_argument('-combo_default', type=float, nargs=4, default=[0.05, 0.5, 15, 0.5],
                        metavar=('ALPHA', 'THETA', 'N', 'LAMBDA'), help='default settings (slide 23)')
    parser.add_argument('-combo_tuned', type=float, nargs=4, default=[0.10, 0.25, 25, 0.5],
                        metavar=('ALPHA', 'THETA', 'N', 'LAMBDA'), help='tuned settings (slide 23)')

    # Output
    parser.add_argument('-output_dir', type=str, default='results', help='folder for CSV files and plots')

    return parser.parse_args()
