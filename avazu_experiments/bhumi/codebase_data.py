"""
Turn the Avazu click log into the shopper data UCB-RS needs.

Avazu (Kaggle, 2014): about 40 million real mobile-ad impressions over 10 days, sorted by
hour, each with a click label. There is no simulator, so the agents are scored by replay
(see codebase_replay.py).

How Avazu stands in for the paper's RecoGym setup
-------------------------------------------------
- Product / ad (arm)   = one of the K most frequent values of C14 (anonymised ad creative id).
- Shopper              = device_ip + device_model (device_id is one placeholder value for most rows).
- Organic views        = the first `organic_share` (40%) of each shopper's impressions, counted per ad.
                         RecoGym shows organic browsing before any ad; Avazu has no browsing log,
                         so earlier ad exposure is the closest stand-in.
- Bandit steps         = the remaining 60% of each shopper's impressions, replayed in time order.
- Popularity levels    = the paper sweeps product popularity (sigma_mu, Table II). Here level 1
                         thins each ad's impressions to equal shares (near-uniform catalogue) and
                         level 7 thins them to a power law with exponent `max_skew`.
- Reference set        = up to 2,000 shoppers who are NOT test shoppers and have more than
                         `min_ref_events` impressions or at least one click (Section IV-B of the paper).
"""

import gzip

import numpy as np
import pandas as pd

AVAZU_COLUMNS = ['id', 'click', 'hour', 'C1', 'banner_pos', 'site_id', 'site_domain', 'site_category',
                 'app_id', 'app_domain', 'app_category', 'device_id', 'device_ip', 'device_model',
                 'device_type', 'device_conn_type', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']


def load_avazu(path, nrows, num_products):
    """
    Read the first `nrows` rows of train.gz and keep impressions of the K most frequent ads.

    Returns a DataFrame in time order with integer columns:
        hour  (hours since the first row), user, arm (0..K-1, 0 = most frequent ad), click
    """
    usecols = ['click', 'hour', 'C14', 'device_ip', 'device_model']
    dtypes = {'hour': 'int64', 'C14': 'int64', 'device_ip': 'category', 'device_model': 'category', 'click': 'int8'}
    raw = pd.read_csv(path, nrows=nrows, usecols=usecols, dtype=dtypes)

    top_ads = raw['C14'].value_counts().head(num_products).index
    if len(top_ads) < num_products:
        raise ValueError(f'Only {len(top_ads)} different ads in the first {nrows:,} rows; '
                         f'lower -num_products or raise -nrows.')
    data = raw[raw['C14'].isin(top_ads)]
    ad_index = {ad: i for i, ad in enumerate(top_ads)}

    # Avazu's hour is YYMMDDHH, e.g. 14102100 = 21 Oct 2014, 00:00
    day = (data['hour'] // 100) % 100
    hour = (day - day.min()) * 24 + data['hour'] % 100

    out = pd.DataFrame({
        'hour': hour.to_numpy(),
        'user': data.groupby(['device_ip', 'device_model'], sort=False, observed=True).ngroup().to_numpy(),
        'arm': data['C14'].map(ad_index).to_numpy(),
        'click': data['click'].to_numpy(),
    })
    return out


def level_exponents(num_levels, max_skew):
    """Power-law exponent of each popularity level: 0 (uniform) at level 1 up to max_skew at the top level."""
    return np.linspace(0.0, max_skew, num_levels)


def make_level(data, exponent, num_products, seed=0):
    """
    Thin each ad's impressions so ad k (rank k+1) keeps a share proportional to (k+1)^-exponent.

    Every ad keeps as many impressions as the target allows without needing more than it has.
    Returns the thinned data (time order kept) and the std. dev. of the ads' impression shares in %.
    """
    counts = np.bincount(data['arm'], minlength=num_products).astype(float)
    target = np.arange(1, num_products + 1, dtype=float) ** -exponent
    target /= target.sum()
    scale = np.min(counts / target)                     # largest total that every ad can supply
    keep_prob = np.minimum(1.0, scale * target / counts)

    rng = np.random.default_rng(seed)
    keep = rng.random(len(data)) < keep_prob[data['arm'].to_numpy()]
    level = data[keep]
    shares = np.bincount(level['arm'], minlength=num_products) / len(level)
    return level, 100 * shares.std()


def split_shoppers(level, num_products, organic_share=0.4, test_users=150, min_test_events=20,
                   max_test_events=300, reference_users=2000, min_ref_events=8, seed=0):
    """
    Pick test shoppers and reference shoppers (no overlap) and build their records.

    Test episode (one per test shopper), a dict with
        views:  (K,) organic view counts from the first organic_share of the timeline
        arms, clicks: the remaining impressions in time order (what replay walks through)
        hour:   hour of the first replayed impression (used by recency UCB-RS)

    Reference set, arrays with one row per reference shopper
        ref_ctr   (R, K): click rate on each ad over the whole timeline
        ref_views (R, K): share of organic views on each ad
        ref_hour  (R,):   middle hour of the shopper's timeline
    """
    # Sort once by shopper (stable, so each shopper's impressions stay in time order) and slice,
    # instead of building one small DataFrame per shopper, which is slow on real Avazu.
    users, user_code = np.unique(level['user'].to_numpy(), return_inverse=True)
    order = np.argsort(user_code, kind='stable')
    arm_all, click_all, hour_all = (level[c].to_numpy()[order] for c in ('arm', 'click', 'hour'))
    sizes = np.bincount(user_code, minlength=len(users))
    clicks = np.bincount(user_code, weights=level['click'].to_numpy(), minlength=len(users))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rng = np.random.default_rng(seed)

    def rows(u, limit=None):
        a, n = starts[u], sizes[u] if limit is None else min(sizes[u], limit)
        return arm_all[a:a + n], click_all[a:a + n], hour_all[a:a + n]

    eligible = np.flatnonzero(sizes >= min_test_events)
    test_ids = rng.choice(eligible, size=min(test_users, len(eligible)), replace=False)

    episodes = []
    for u in test_ids:
        arms, clk, hours = rows(u, max_test_events)
        cut = max(1, int(round(organic_share * len(arms))))
        episodes.append({
            'views': np.bincount(arms[:cut], minlength=num_products).astype(float),
            'arms': arms[cut:],
            'clicks': clk[cut:],
            'hour': int(hours[cut]) if cut < len(arms) else int(hours[-1]),
        })

    is_test = np.zeros(len(users), dtype=bool)
    is_test[test_ids] = True
    keep = np.flatnonzero(~is_test & ((sizes > min_ref_events) | (clicks > 0)))
    candidates = keep[np.argsort(-sizes[keep], kind='stable')][:reference_users]

    ref_ctr, ref_views, ref_hour = [], [], []
    for u in candidates:
        arms, clk, hours = rows(u)
        cut = max(1, int(round(organic_share * len(arms))))
        impressions = np.bincount(arms, minlength=num_products)
        ref_ctr.append(np.bincount(arms, weights=clk, minlength=num_products) / np.maximum(impressions, 1))
        views = np.bincount(arms[:cut], minlength=num_products).astype(float)
        ref_views.append(views / views.sum())
        ref_hour.append(np.median(hours))

    return episodes, np.array(ref_ctr), np.array(ref_views), np.array(ref_hour)


def make_sample(path, num_users=6000, num_ads=220, hours=48, seed=0):
    """
    Write a small file in the same format as Avazu's train.gz, for testing the code only.

    Shoppers have hidden tastes over ads, see popular ads more often, and some ads have
    short viral bursts. Numbers from this file say nothing about real shoppers.
    """
    rng = np.random.default_rng(seed)
    ad_ids = rng.choice(np.arange(15000, 25000), size=num_ads, replace=False)
    popularity = np.arange(1, num_ads + 1, dtype=float) ** -0.8
    popularity /= popularity.sum()
    base_ctr = rng.uniform(0.05, 0.25, num_ads)
    burst_ads = rng.choice(num_ads, size=5, replace=False)
    burst_hour = rng.integers(0, hours, size=5)

    taste_groups = rng.dirichlet(np.ones(num_ads) * 0.3, size=8)   # 8 kinds of shoppers
    rows = []
    for user in range(num_users):
        group = rng.integers(8)
        exposure = 0.5 * popularity + 0.5 * taste_groups[group]
        liking = 0.3 + 4.0 * taste_groups[group] / taste_groups[group].max()
        n_events = int(np.clip(rng.lognormal(2.8, 0.9), 2, 400))
        start = rng.integers(0, hours)
        for step in range(n_events):
            hour = min(hours - 1, start + step // 15)
            ad = rng.choice(num_ads, p=exposure)
            ctr = base_ctr[ad] * liking[ad]
            for b, h in zip(burst_ads, burst_hour):
                if ad == b and h <= hour < h + 4:
                    ctr *= 3
            rows.append((hour, ad_ids[ad], user, rng.random() < min(ctr, 0.9)))

    rows.sort(key=lambda r: r[0])
    with gzip.open(path, 'wt') as f:
        f.write(','.join(AVAZU_COLUMNS) + '\n')
        for i, (hour, ad, user, click) in enumerate(rows):
            day, hh = divmod(hour, 24)
            stamp = 14102100 + day * 100 + hh
            f.write(f'{i},{int(click)},{stamp},1005,0,s1,d1,c1,a1,ad1,ac1,a99a,ip{user},m{user % 37},'
                    f'1,0,{ad},320,50,1722,0,35,-1,79\n')
    return len(rows)
