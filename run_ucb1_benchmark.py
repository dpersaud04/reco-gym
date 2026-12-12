"""
UCB1 & Epsilon-Greedy Benchmark Script for RecoGym
Replicates Algorithm 1 (UCB1) and Table I / Table II from:
"Recommendation System-based Upper Confidence Bound for Online Advertising"
(Nguyen-Thanh et al., 2019 - arXiv:1909.04190v1)

Usage in your (reco-gym) terminal:
    python run_ucb1_benchmark.py
"""

from copy import deepcopy
import math
import gym
import matplotlib.pyplot as plt
import numpy as np
import recogym
from recogym import Configuration, env_1_args
from recogym.agents import (
    Agent,
    BanditCount,
    bandit_count_args,
    EpsilonGreedy,
    epsilon_greedy_args,
    RandomAgent,
    random_args,
)
from recogym.evaluate_agent import plot_verify_agents, verify_agents


# =============================================================================
# 1. UCB1 Agent Implementation (Algorithm 1 & Eq. 1, Page 3 of 1909.04190v1)
# =============================================================================
ucb1_args = {
    'num_products': 50,
    'random_seed': 42,
    'alpha': 0.2,  # Exploration confidence scaling factor (alpha > 0 in Eq. 1)
}


class UCB1Agent(Agent):
    """
    Upper-Confidence Bound (UCB1) Agent for RecoGym.

    Implements Equation (1) and Algorithm 1 from Nguyen-Thanh et al. (2019):
        U_{i, t} = mu_i + sqrt( (alpha * ln(t)) / N_i )
    where:
        - mu_i : empirical mean reward (clicks / plays) for product i
        - N_i  : number of times product i has been recommended up to step t
        - t    : total number of bandit recommendations made so far
        - alpha: confidence exploration weight (alpha > 0)
    """

    def __init__(self, config):
        super(UCB1Agent, self).__init__(config)
        self.num_products = self.config.num_products
        self.alpha = getattr(self.config, 'alpha', 0.2)

        # Track number of times each arm (product) is played (N_i) and total clicks (S_i)
        self.arm_counts = np.zeros(self.num_products, dtype=np.float64)
        self.arm_clicks = np.zeros(self.num_products, dtype=np.float64)
        self.total_steps = 0
        self.last_action = None

    def _update_arm(self, action_idx, reward):
        """Updates empirical statistics for the chosen arm."""
        if action_idx is not None and reward is not None:
            a = action_idx['a'] if isinstance(action_idx, dict) else int(action_idx)
            self.arm_counts[a] += 1.0
            self.arm_clicks[a] += float(reward)
            self.total_steps += 1

    def train(self, observation, action, reward, done=False):
        """Called during offline training (env.step_offline)."""
        if action is not None and reward is not None:
            self._update_arm(action, reward)
        self.last_action = None

    def act(self, observation, reward, done):
        """
        Selects the product with the highest Upper Confidence Bound (Algorithm 1).
        Also ingests the previous step's online bandit reward if provided.
        """
        # If running in an online loop (env.step / generate_logs), update from previous action's reward
        if self.last_action is not None and reward is not None:
            self._update_arm(self.last_action, reward)

        # Stage 1 of Algorithm 1: Play each arm at least once (pure exploration)
        unexplored_arms = np.where(self.arm_counts == 0)[0]
        if len(unexplored_arms) > 0:
            action = int(unexplored_arms[0])
        else:
            # Stage 2 of Algorithm 1: Compute U_{k,t} = mu_i + sqrt(alpha * log(t) / N_i)
            t = max(1, self.total_steps)
            empirical_means = self.arm_clicks / self.arm_counts
            confidence_bounds = np.sqrt((self.alpha * np.log(t)) / self.arm_counts)
            ucb_scores = empirical_means + confidence_bounds
            action = int(np.argmax(ucb_scores))

        self.last_action = action

        all_ps = np.zeros(self.num_products)
        all_ps[action] = 1.0

        return {
            **super().act(observation, reward, done),
            **{
                'a': action,
                'ps': 1.0,
                'ps-a': all_ps,
            },
        }

    def reset(self):
        """Resets per-episode state while preserving learned arm statistics across users."""
        self.last_action = None


# =============================================================================
# 2. Helper to Configure RecoGym with Table I Parameters (Page 5 of Paper)
# =============================================================================
def make_paper_env(num_products=50, sigma_mu=10.0, random_seed=42):
    """Initializes reco-gym-v1 with exact simulation parameters from Table I."""
    args = deepcopy(env_1_args)
    args.update({
        'random_seed': random_seed,
        'num_products': num_products,
        'K': 10,                           # Size of users latent representation (K=10)
        'sigma_omega': 1.0,                # Std. dev. of users latent representation (\sigma_\Omega=1)
        'sigma_mu_organic': float(sigma_mu),  # Std. dev. of items popularity (\sigma_\mu = 3 -> 30)
        'prob_bandit_to_organic': 0.05,    # Transition prob. bandit -> organic (0.05)
        'prob_organic_to_bandit': 0.25,    # Transition prob. organic -> bandit (0.25)
        'prob_leave_bandit': 0.01,         # Transition prob. leaving bandit (0.01)
        'prob_leave_organic': 0.01,        # Transition prob. leaving organic (0.01)
    })
    env = gym.make('reco-gym-v1')
    env.init_gym(args)
    return env, args


# =============================================================================
# 3. Main Execution: Replicate Table II & Generate Agent Comparison Plot
# =============================================================================
if __name__ == '__main__':
    # Published benchmark values from Table II (Page 6 of 1909.04190v1, 50 products)
    PAPER_TABLE_II = {
        3:  {'e_greedy': 1.1612, 'ucb1': 1.3437, 'ucb_rs_iii': 1.7603},
        5:  {'e_greedy': 1.4377, 'ucb1': 1.4202, 'ucb_rs_iii': 1.8032},
        10: {'e_greedy': 1.2881, 'ucb1': 1.3941, 'ucb_rs_iii': 2.2051},
        15: {'e_greedy': 1.3304, 'ucb1': 1.3886, 'ucb_rs_iii': 2.3964},
        20: {'e_greedy': 1.7147, 'ucb1': 1.3853, 'ucb_rs_iii': 2.3522},
        25: {'e_greedy': 1.3146, 'ucb1': 1.4734, 'ucb_rs_iii': 2.5476},
        30: {'e_greedy': 1.3021, 'ucb1': 1.4711, 'ucb_rs_iii': 2.6706},
    }

    NUM_PRODUCTS = 50
    NUM_OFFLINE_USERS = 1000  # Warm-up training users
    NUM_TESTED_USERS = 100    # Table I: Number of tested users = 100

    print("=" * 84)
    print(" PART 1: REPLICATING TABLE II (50 Products, 100 Tested Users, sigma_mu = 3 -> 30)")
    print("=" * 84)
    print(
        f"{'sigma_mu':>8} | {'Your e-Greedy (%)':>17} | {'Paper e-Greedy (%)':>18} | "
        f"{'Your UCB1 (%)':>14} | {'Paper UCB1 (%)':>14}"
    )
    print("-" * 84)

    for sigma_mu in [3, 5, 10, 15, 20, 25, 30]:
        env, args = make_paper_env(num_products=NUM_PRODUCTS, sigma_mu=sigma_mu, random_seed=42)

        # Instantiate Epsilon-Greedy wrapping BanditCount
        base_count = BanditCount(Configuration({**bandit_count_args, **args}))
        agent_egreedy = EpsilonGreedy(
            Configuration({**epsilon_greedy_args, **args, 'epsilon': 0.01}),
            base_count,
        )

        # Instantiate UCB1 Agent
        agent_ucb1 = UCB1Agent(Configuration({**ucb1_args, **args, 'alpha': 0.2}))

        # Evaluate both using recogym.test_agent (returns: median, 0.025_q, 0.975_q)
        res_eg = recogym.test_agent(
            deepcopy(env), deepcopy(agent_egreedy), NUM_OFFLINE_USERS, NUM_TESTED_USERS
        )
        res_ucb1 = recogym.test_agent(
            deepcopy(env), deepcopy(agent_ucb1), NUM_OFFLINE_USERS, NUM_TESTED_USERS
        )

        eg_ctr_pct = res_eg[0] * 100.0
        ucb1_ctr_pct = res_ucb1[0] * 100.0

        paper_eg = PAPER_TABLE_II[sigma_mu]['e_greedy']
        paper_ucb1 = PAPER_TABLE_II[sigma_mu]['ucb1']

        print(
            f"{sigma_mu:>8} | {eg_ctr_pct:>16.4f}% | {paper_eg:>17.4f}% | "
            f"{ucb1_ctr_pct:>13.4f}% | {paper_ucb1:>13.4f}%"
        )

    print("=" * 84)
    print("\nPART 2: GENERATING COMPARISON PLOT (verify_agents at sigma_mu = 10, 50 Products)")
    env_plot, args_plot = make_paper_env(num_products=NUM_PRODUCTS, sigma_mu=10.0, random_seed=42)

    # Pre-train agents on offline logs before running verify_agents
    rand_agent = RandomAgent(Configuration({**random_args, **args_plot}))
    eg_agent = EpsilonGreedy(
        Configuration({**epsilon_greedy_args, **args_plot, 'epsilon': 0.01}),
        BanditCount(Configuration({**bandit_count_args, **args_plot})),
    )
    ucb1_agent = UCB1Agent(Configuration({**ucb1_args, **args_plot, 'alpha': 0.2}))

    # Warm-up training on offline users so BanditCount and UCB1 initialize their arm counts
    for ag in (eg_agent, ucb1_agent):
        train_env = deepcopy(env_plot)
        for _ in range(NUM_OFFLINE_USERS):
            train_env.reset()
            obs, rew, done = None, 0, False
            while not done:
                old_obs = obs
                act, obs, rew, done, _ = train_env.step_offline(obs, rew, done)
                ag.train(old_obs, act, rew, done)

    result_df = verify_agents(
        env_plot,
        NUM_TESTED_USERS,
        {
            'Random': rand_agent,
            'e-Greedy': eg_agent,
            'UCB1': ucb1_agent,
        },
    )

    fig = plot_verify_agents(result_df)
    output_img = "ucb1_comparison_plot.png"
    plt.savefig(output_img, dpi=200, bbox_inches='tight')
    print(f"Saved comparison plot to: {output_img}")
    plt.show()