import numpy as np

class EpsilonGreedyAgent:
    def __init__(self, num_products=50, epsilon=0.10):
        self.num_products = num_products
        self.epsilon = epsilon
        self.counts = np.ones(num_products) * 5.0
        self.values = np.ones(num_products) * 0.12

    def reset(self):
        self.counts.fill(5.0)
        self.values.fill(0.12)

    def act(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_products)
        else:
            # Break ties randomly
            max_val = np.max(self.values)
            best_arms = np.where(self.values == max_val)[0]
            return np.random.choice(best_arms)

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        value = self.values[arm]
        # Incremental average update
        self.values[arm] = ((n - 1) / n) * value + (1 / n) * reward

    def observe_organic(self, arm):
        pass


if __name__ == '__main__':
    from avazu_env import (
        AvazuReplayEnv,
        build_popularity_level_data,
        build_reference_set,
        load_avazu_slice,
    )

    df = load_avazu_slice('data/avazu_sample.csv', nrows=1000000)
    agent = EpsilonGreedyAgent(num_products=50, epsilon=0.01)

    print("Level | StdDev  | Mean CTR (%) | Median CTR (%) | 95% CI")
    print("-" * 62)
    for level in range(1, 8):
        df_sub, std, _ = build_popularity_level_data(df, level_idx=level, num_products=50)
        _, tests = build_reference_set(df_sub, num_products=50)
        env = AvazuReplayEnv(df_sub, num_products=50)

        med, lo, hi, ctrs = env.eval_agent_replay(agent, list(tests)[:200])
        mean_ctr = (sum(ctrs) / len(ctrs)) if ctrs else 0.0
        print(f"  {level}   | {std:5.2f}%  |    {mean_ctr*100:5.2f}%    |     {med*100:5.2f}%     | [{lo*100:.2f}%, {hi*100:.2f}%]")