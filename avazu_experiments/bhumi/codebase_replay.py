"""
Replay evaluation (Li et al., 2011) and the numbers reported for each agent.

Avazu has no simulator, so we cannot see what a shopper would have done with an ad Avazu
did not show. Replay walks through each shopper's logged impressions in time order:
the agent picks an ad, and only when its pick equals the logged ad is the step SCORED
(the agent sees the real click and learns from it). Other steps are skipped.

With K = 50 ads, about 1 step in 50 is scored, so each shopper gets only a few scored
steps. That is why every table also reports scored steps per shopper (classmate feedback).
"""

import time

import numpy as np


def replay(agent, episodes):
    """
    Run one agent over every test shopper.

    Returns a (num_shoppers, 3) array: scored steps, clicks on scored steps, replayed steps.
    """
    out = np.zeros((len(episodes), 3), dtype=int)
    for i, ep in enumerate(episodes):
        agent.new_user(ep['views'], ep['hour'])
        scored = clicked = 0
        for logged_arm, click in zip(ep['arms'], ep['clicks']):
            action = agent.select_action()
            if action == logged_arm:
                agent.update(action, int(click))
                scored += 1
                clicked += int(click)
        out[i] = (scored, clicked, len(ep['arms']))
    return out


def bootstrap_ci(values, resamples=1000, seed=0):
    """95% bootstrap confidence interval of the mean (percentile method)."""
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarise(records, resamples=1000):
    """
    Numbers for one agent from the stacked replay records of all seeds.

    mean_ctr_%      mean per-shopper CTR, over shoppers with at least one scored step
    ci_low/high_%   95% bootstrap CI of that mean
    pooled_ctr_%    all clicks / all scored steps
    reach_%         share of ALL test shoppers who clicked at least once (paper's Fig. 3 idea)
    zero_click_%    share of scored shoppers with 0% CTR (where the CDF starts)
    scored_mean     mean scored steps per shopper; scored_median the median
    no_scored_%     share of test shoppers who were never scored
    """
    scored, clicks = records[:, 0], records[:, 1]
    has = scored > 0
    ctr = clicks[has] / scored[has]
    low, high = bootstrap_ci(ctr, resamples)
    return {
        'mean_ctr_%': 100 * ctr.mean() if has.any() else np.nan,
        'ci_low_%': 100 * low,
        'ci_high_%': 100 * high,
        'pooled_ctr_%': 100 * clicks.sum() / max(scored.sum(), 1),
        'reach_%': 100 * (clicks > 0).mean(),
        'zero_click_%': 100 * (ctr == 0).mean() if has.any() else np.nan,
        'scored_mean': scored.mean(),
        'scored_median': float(np.median(scored)),
        'no_scored_%': 100 * (~has).mean(),
        'shoppers': len(records),
    }


def evaluate_agents(agents_by_seed, episodes_by_seed, resamples=1000):
    """
    agents_by_seed: {seed: [agents]}; episodes_by_seed: {seed: episodes}.
    Returns {agent name: (summary dict, per-shopper CTRs of scored shoppers, seconds, raw records)}.
    """
    stacked, seconds = {}, {}
    for seed, agents in agents_by_seed.items():
        for agent in agents:
            start = time.time()
            rec = replay(agent, episodes_by_seed[seed])
            seconds[agent.name] = seconds.get(agent.name, 0) + time.time() - start
            stacked.setdefault(agent.name, []).append(rec)
    results = {}
    for name, recs in stacked.items():
        rec = np.vstack(recs)
        has = rec[:, 0] > 0
        results[name] = (summarise(rec, resamples), rec[has, 1] / rec[has, 0], seconds[name], rec)
    return results
