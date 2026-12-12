
import numpy as np


class EXP3Agent:
    def __init__(self, num_products=50, gamma=0.05):
        self.K = num_products
        self.gamma = gamma
        self.weights = np.ones(num_products)
        self.p = np.ones(num_products) / num_products

    def reset(self):
        self.weights.fill(1.0)
        self.p.fill(1.0 / self.K)

    def act(self):
        sum_w = np.sum(self.weights)
        self.p = (1.0 - self.gamma) * (self.weights / sum_w) + (self.gamma / self.K)
        # Handle floating point inaccuracies
        self.p /= np.sum(self.p)
        return int(np.random.choice(self.K, p=self.p))

    def update(self, arm, reward):
        estimated_reward = reward / self.p[arm]
        # Weight update with numerical clipping stability
        growth = np.exp((self.gamma * estimated_reward) / self.K)
        self.weights[arm] = min(self.weights[arm] * growth, 1e12)

    def observe_organic(self, arm):
        pass
