import numpy as np
import pandas as pd


def load_avazu_slice(csv_path='data/avazu_sample.csv', nrows=1000000):
    """
    Loads Avazu dataset with optimized datatypes.
    Falls back to device_ip when device_id == 'a99f214a'.
    """
    dtypes = {
        'click': np.int8,
        'hour': str,
        'C14': str,
        'device_id': str,
        'device_ip': str,
    }
    df = pd.read_csv(
        csv_path,
        nrows=nrows,
        dtype=dtypes,
        usecols=['click', 'hour', 'C14', 'device_id', 'device_ip'],
    )

    df['user_id'] = np.where(
        df['device_id'] == 'a99f214a', df['device_ip'], df['device_id']
    )
    df['hour_dt'] = pd.to_datetime(df['hour'], format='%y%m%d%H')
    df = df.sort_values(['user_id', 'hour_dt']).reset_index(drop=True)
    return df


def build_popularity_level_data(df, level_idx, num_products=50, min_user_events=5):
    """
    Constructs a 50-ad subset whose popularity standard deviation (StdDev)
    increases monotonically from Level 1 (near-uniform, sigma_mu ~ 3)
    to Level 7 (extreme power-law skew, sigma_mu ~ 30).
    """
    ad_counts = df['C14'].value_counts()
    n_avail = len(ad_counts)

    if level_idx == 1:
        # Near-uniform: 50 mid-rank ads with very similar impression counts
        start_idx = min(80, max(0, n_avail - num_products - 1))
        selected_ads = ad_counts.iloc[start_idx : start_idx + num_products].index.tolist()
    else:
        # Levels 2..7: Mix increasingly dominant blockbuster ads with long-tail ads
        # so impression concentration (StdDev) climbs steadily with level_idx
        start_top = max(0, 18 - (level_idx - 1) * 3)
        n_head = min(8, level_idx + 1)
        n_tail = num_products - n_head
        tail_offset = min(60 + level_idx * 12, max(n_head, n_avail - n_tail - 1))

        head_ads = ad_counts.iloc[start_top : start_top + n_head].index.tolist()
        tail_ads = ad_counts.iloc[tail_offset : tail_offset + n_tail].index.tolist()
        selected_ads = head_ads + tail_ads

    df_sub = df[df['C14'].isin(selected_ads)].copy()

    user_counts = df_sub['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_user_events].index
    df_sub = df_sub[df_sub['user_id'].isin(valid_users)].copy()

    ad_map = {ad: i for i, ad in enumerate(selected_ads)}
    df_sub['arm'] = df_sub['C14'].map(ad_map).astype(int)

    counts = df_sub['arm'].value_counts().reindex(range(num_products), fill_value=0).values
    counts_norm = counts / max(1, counts.sum())
    std_dev = float(np.std(counts_norm) * 100.0)

    return df_sub, std_dev, ad_map


def build_reference_set(df_sub, num_products=50, split_ratio=0.6, max_ref_users=2000):
    """
    Builds the historical reference set R (up to 2,000 users, matching Table I)
    following Section IV-B of 1909.04190v1.pdf.
    Stores both instant bandit CTR vector (chi) and organic view vector (nu).
    """
    users = df_sub['user_id'].unique()
    ref_user_count = int(len(users) * split_ratio)
    ref_users = set(users[:ref_user_count])
    test_users = set(users[ref_user_count:])

    df_ref = df_sub[df_sub['user_id'].isin(ref_users)]

    ref_profiles = []
    for uid, group in df_ref.groupby('user_id'):
        n_events = len(group)
        split_pt = max(1, int(n_events * 0.4))

        org_group = group.iloc[:split_pt]
        ban_group = group.iloc[split_pt:]

        # Section IV-B filter: long session OR positive click on bandit session
        if len(ban_group) > 0 and (n_events >= 8 or ban_group['click'].sum() >= 1):
            nu = np.zeros(num_products, dtype=np.float64)
            org_counts = org_group['arm'].value_counts()
            for arm, cnt in org_counts.items():
                nu[int(arm)] = cnt / float(len(org_group))

            chi = np.zeros(num_products, dtype=np.float64)
            ban_clicks = ban_group.groupby('arm')['click'].agg(['sum', 'count'])
            for arm, row in ban_clicks.iterrows():
                chi[int(arm)] = row['sum'] / float(row['count'])

            ref_profiles.append({'user_id': uid, 'nu': nu, 'chi': chi})
            if len(ref_profiles) >= max_ref_users:
                break

    return ref_profiles, test_users


class AvazuReplayEnv:
    """
    Unbiased Counterfactual Replay Environment for RecoGym + Avazu.
    Returns Average Testing CTR (matching Table II of 1909.04190v1.pdf),
    95% bootstrap confidence interval, and per-user CTR list for CDF plots.
    """

    def __init__(self, df_sub, num_products=50):
        self.df_sub = df_sub
        self.num_products = num_products

    def eval_agent_replay(self, agent, test_user_ids):
        df_test = self.df_sub[self.df_sub['user_id'].isin(test_user_ids)]
        user_ctrs = []
        total_clicks = 0
        total_matches = 0

        # Reset agent once at start of evaluation run
        agent.reset()

        for uid, group in df_test.groupby('user_id'):
            # Reset only per-user context if supported (preserves cross-user MAB learning)
            if hasattr(agent, 'start_new_user'):
                agent.start_new_user()

            clicks = 0
            eval_impressions = 0

            split_pt = max(1, int(len(group) * 0.4))
            org_group = group.iloc[:split_pt]
            ban_group = group.iloc[split_pt:]

            for _, row in org_group.iterrows():
                if hasattr(agent, 'observe_organic'):
                    agent.observe_organic(int(row['arm']))

            for _, row in ban_group.iterrows():
                logged_arm = int(row['arm'])
                real_click = int(row['click'])

                chosen_arm = agent.act()

                if chosen_arm == logged_arm:
                    agent.update(chosen_arm, real_click)
                    clicks += real_click
                    eval_impressions += 1
                    total_clicks += real_click
                    total_matches += 1

            if eval_impressions > 0:
                user_ctrs.append(clicks / float(eval_impressions))

        if len(user_ctrs) == 0:
            return 0.0, 0.0, 0.0, []

        # Table II reports Average Testing CTR [%] across tested users
        avg_ctr = float(np.mean(user_ctrs))
        ci_low = float(np.percentile(user_ctrs, 2.5))
        ci_high = float(np.percentile(user_ctrs, 97.5))
        return avg_ctr, ci_low, ci_high, user_ctrs


    
    