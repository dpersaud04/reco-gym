"""
Bandit agents for choosing which ad to show a shopper.

Every agent has the same interface:
    new_user(views, hour)   -> a new shopper arrives with their organic view counts (one per ad)
    select_action()         -> index of the ad to show
    update(action, reward)  -> learn from a click (1) or no click (0)

Baselines (learn each shopper from scratch, as in the UCB-RS paper):
    Epsilon-Greedy, UCB1 (eq. 1), EXP3 (eq. 2, 3a), EXP3S (eq. 3b)
UCB-RS I / II / III (Nguyen-Thanh et al., 2019, Algorithm 2, eq. 4-9)
New agents for the final project:
    Recency UCB-RS   - look-alikes seen close in time to the shopper count more
    UCB-RS + EXP3S   - EXP3S whose starting weights come from the look-alikes
    K-means UCB-RS   - the reference set replaced by a few cluster centres (speed)
"""

import numpy as np


def argmax_random_tie(values, rng):
    """Index of the largest value, breaking ties at random (plain argmax always favours ad 0)."""
    best = np.flatnonzero(values >= values.max() - 1e-12)
    return int(rng.choice(best))


def view_share(view_counts):
    """Turn raw view counts into proportions (all zeros if there are no views)."""
    total = view_counts.sum()
    return view_counts / total if total > 0 else np.zeros_like(view_counts)


class BaseAgent:
    """Shared bookkeeping: this shopper's clicks, impressions and organic views."""

    name = 'Base'

    def __init__(self, num_products, seed=0):
        self.num_products = num_products
        self.rng = np.random.default_rng(seed)
        self.new_user(np.zeros(num_products))

    def new_user(self, views, hour=0):
        self.views = np.asarray(views, dtype=float)
        self.hour = hour
        self.clicks = np.zeros(self.num_products)
        self.impressions = np.zeros(self.num_products)
        self.step = 0

    def select_action(self):
        raise NotImplementedError

    def update(self, action, reward):
        self.clicks[action] += reward
        self.impressions[action] += 1
        self.step += 1

    def user_ctr(self):
        """Click rate of this shopper on each ad so far."""
        return self.clicks / np.maximum(self.impressions, 1)


class EpsilonGreedyAgent(BaseAgent):
    """With probability epsilon show a random ad, otherwise the ad with the best click rate so far."""

    name = 'e-Greedy'

    def __init__(self, num_products, epsilon=0.1, seed=0):
        self.epsilon = epsilon
        super().__init__(num_products, seed)

    def select_action(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_products))
        return argmax_random_tie(self.user_ctr(), self.rng)


class UCB1Agent(BaseAgent):
    """UCB1, eq. (1): show every ad once, then the highest  mean + sqrt(alpha * log t / N_i)."""

    name = 'UCB1'

    def __init__(self, num_products, alpha=0.5, seed=0):
        self.alpha = alpha
        super().__init__(num_products, seed)

    def scores(self):
        t = self.step + 1
        bonus = np.where(self.impressions == 0, np.inf,
                         np.sqrt(self.alpha * np.log(t) / np.maximum(self.impressions, 1)))
        return self.user_ctr() + bonus

    def select_action(self):
        unplayed = np.flatnonzero(self.impressions == 0)
        if unplayed.size > 0:                     # stage 1: every ad once
            return int(self.rng.choice(unplayed))
        return argmax_random_tie(self.scores(), self.rng)


class EXP3Agent(BaseAgent):
    """
    EXP3, eq. (2) and (3a): sample an ad from weights mixed with a uniform share gamma / K,
    then boost the shown ad's weight by reward / probability.
    EXP3S, eq. (3b): also give every ad a share delta of the total weight each step,
    so no ad is ever written off and the agent can follow changing tastes.
    """

    name = 'EXP3'

    def __init__(self, num_products, gamma=0.1, delta=0.0, seed=0):
        self.gamma = gamma
        self.delta = delta
        if delta > 0:
            self.name = 'EXP3S'
        super().__init__(num_products, seed)

    def new_user(self, views, hour=0):
        super().new_user(views, hour)
        self.weights = self.start_weights()

    def start_weights(self):
        return np.ones(self.num_products)

    def probabilities(self):
        k = self.num_products
        return (1 - self.gamma) * self.weights / self.weights.sum() + self.gamma / k

    def select_action(self):
        self._probs = self.probabilities()
        return int(self.rng.choice(self.num_products, p=self._probs))

    def update(self, action, reward):
        super().update(action, reward)
        k = self.num_products
        total = self.weights.sum()
        self.weights[action] *= np.exp(self.gamma * (reward / self._probs[action]) / k)
        if self.delta > 0:
            self.weights += np.e * self.delta / k * total
        self.weights /= self.weights.max()         # rescale to avoid overflow; probabilities unchanged


class UCBRSAgent(BaseAgent):
    """
    UCB-RS, Algorithm 2 of Nguyen-Thanh et al. (2019).

    Variants (Section V):
        I    look-alikes by click rate,          estimate = look-alikes' click rate
        II   look-alikes by organic views,       estimate = look-alikes' click rate
        III  look-alikes by both,                estimate = click rate + theta * view share
    """

    def __init__(self, num_products, ref_ctr, ref_views, variant='III', top_n=15, lam=0.5,
                 alpha=0.05, theta=1.0, horizon=1000, seed=0, ref_weight=None):
        self.ref_ctr = ref_ctr
        self.ref_views = ref_views
        self.variant = variant
        self.top_n = min(top_n, len(ref_ctr))
        self.lam = lam
        self.alpha = alpha
        self.theta = theta
        self.horizon = horizon
        self.ref_weight = np.ones(len(ref_ctr)) if ref_weight is None else ref_weight  # e.g. cluster sizes
        self.name = f'UCB-RS {variant}'
        self.ref_features = self._features(ref_ctr, ref_views)
        self.ref_norms = np.linalg.norm(self.ref_features, axis=1) + 1e-12
        super().__init__(num_products, seed)

    def _features(self, ctr, views):
        """Vector(s) compared with cosine similarity, eq. (4)."""
        if self.variant == 'I':
            return ctr
        if self.variant == 'II':
            return views
        return np.concatenate([ctr, self.theta * views], axis=-1)

    def new_user(self, views, hour=0):
        super().new_user(views, hour)
        self._cache = None

    def update(self, action, reward):
        super().update(action, reward)
        if self.variant != 'II':                  # II's features (views) do not change during replay
            self._cache = None

    def extra_weight(self):
        """Per-reference-shopper multiplier on the similarity weights (1 for plain UCB-RS)."""
        return self.ref_weight

    def neighbours(self):
        """Top-N look-alikes and their weights, eq. (4)-(5). Cached until the shopper's features change."""
        if self._cache is not None:
            return self._cache
        user = self._features(self.user_ctr(), view_share(self.views))
        user_norm = np.linalg.norm(user)
        if user_norm == 0:                        # brand-new shopper: N look-alikes at random
            idx = self.rng.choice(len(self.ref_ctr), self.top_n, replace=False)
            weights = np.ones(self.top_n)
        else:
            sims = self.ref_features @ user / (self.ref_norms * user_norm)
            score = sims * self.extra_weight()
            idx = np.argpartition(-score, self.top_n - 1)[: self.top_n]
            weights = np.clip(score[idx], 0, None)
            if weights.sum() == 0:
                weights = np.ones(self.top_n)
        self._cache = (idx, weights)
        return self._cache

    def neighbour_estimate(self):
        """Eq. (6): look-alikes' click rate (and view share for III), weighted by similarity."""
        idx, w = self.neighbours()
        ctr_hat = w @ self.ref_ctr[idx] / w.sum()
        if self.variant != 'III':
            return ctr_hat
        return ctr_hat + self.theta * (w @ self.ref_views[idx] / w.sum())

    def own_estimate(self):
        own = self.user_ctr()
        if self.variant != 'III':
            return own
        return own + self.theta * view_share(self.views)

    def bonus(self):
        """Eq. (8): fixed bonus sqrt(alpha log T) for an unshown ad, shrinking bonus otherwise."""
        t = self.step + 1
        return np.where(self.impressions == 0, np.sqrt(self.alpha * np.log(self.horizon)),
                        np.sqrt(self.alpha * np.log(t) / np.maximum(self.impressions, 1)))

    def score_parts(self):
        """Every piece of eq. (7) and (9), used by the worked example."""
        own, hat = self.own_estimate(), self.neighbour_estimate()
        blended = self.lam * own + (1 - self.lam) * hat
        bonus = self.bonus()
        return {'own': own, 'look-alikes': hat, 'blended': blended, 'bonus': bonus, 'index': blended + bonus}

    def select_action(self):
        blended = self.lam * self.own_estimate() + (1 - self.lam) * self.neighbour_estimate()
        return argmax_random_tie(blended + self.bonus(), self.rng)


class RecencyUCBRSAgent(UCBRSAgent):
    """
    New agent: UCB-RS whose look-alikes are discounted by how far apart in time they shopped.

    A reference shopper seen |dt| hours from this shopper gets weight exp(-|dt| / tau),
    so a static 2,000-shopper set behaves more like a recent one when ads trend for a few hours.
    """

    def __init__(self, *args, ref_hour=None, tau_hours=24.0, **kwargs):
        self.ref_hour = ref_hour
        self.tau_hours = tau_hours
        super().__init__(*args, **kwargs)
        self.name = f'Recency UCB-RS {self.variant}'

    def extra_weight(self):
        return self.ref_weight * np.exp(-np.abs(self.ref_hour - self.hour) / self.tau_hours)


class HybridAgent(EXP3Agent):
    """
    New agent: UCB-RS warm start + EXP3S forgetting (suggested in class after our paper presentation).

    At the start of each shopper, the look-alikes' estimate sets EXP3S's starting weights:
        w_i = exp(beta * estimate_i / max estimate)
    After that it is plain EXP3S, which keeps every ad alive and can follow viral bursts.
    """

    def __init__(self, num_products, ucbrs, beta=5.0, gamma=0.1, delta=0.01, seed=0):
        self.ucbrs = ucbrs
        self.beta = beta
        super().__init__(num_products, gamma=gamma, delta=delta, seed=seed)
        self.name = 'UCB-RS + EXP3S'

    def start_weights(self):
        if not hasattr(self, 'ucbrs'):            # called once from BaseAgent.__init__
            return np.ones(self.num_products)
        self.ucbrs.new_user(self.views, self.hour)
        estimate = self.ucbrs.neighbour_estimate()
        top = estimate.max()
        return np.exp(self.beta * estimate / top) if top > 0 else np.ones(self.num_products)


def compress_reference(ref_ctr, ref_views, k=20, iters=25, seed=0):
    """
    New: replace the reference shoppers by k K-means centroids (on click rate + view share).

    UCB-RS then compares each shopper with k centres instead of 2,000 people.
    Returns centroid click rates, centroid view shares and cluster sizes (used as weights).
    """
    data = np.concatenate([ref_ctr, ref_views], axis=1)
    rng = np.random.default_rng(seed)
    centres = data[rng.choice(len(data), size=min(k, len(data)), replace=False)]
    for _ in range(iters):
        dist = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        label = dist.argmin(axis=1)
        for c in range(len(centres)):
            members = data[label == c]
            if len(members) > 0:
                centres[c] = members.mean(axis=0)
    sizes = np.bincount(label, minlength=len(centres)).astype(float)
    keep = sizes > 0
    p = ref_ctr.shape[1]
    return centres[keep, :p], centres[keep, p:], sizes[keep] / sizes[keep].mean()


def build_baselines(args, num_products, seed):
    return [
        EpsilonGreedyAgent(num_products, epsilon=args.epsilon, seed=seed),
        UCB1Agent(num_products, alpha=args.ucb1_alpha, seed=seed),
        EXP3Agent(num_products, gamma=args.gamma, seed=seed),
        EXP3Agent(num_products, gamma=args.gamma, delta=args.delta, seed=seed),
    ]


def build_ucbrs(args, num_products, ref_ctr, ref_views, seed, variants=('I', 'II', 'III'), **override):
    params = dict(top_n=args.top_n, lam=args.lam, alpha=args.alpha, theta=args.theta, horizon=args.horizon)
    params.update(override)
    return [UCBRSAgent(num_products, ref_ctr, ref_views, variant=v, seed=seed, **params) for v in variants]
