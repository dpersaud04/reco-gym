import numpy as np

class EXP3SAgent:
    def __init__(self, num_products=50, gamma=0.05, delta=0.001):
        self.K = num_products
        self.gamma = gamma
        self.delta = delta
        self.weights = np.ones(num_products)
        self.p = np.ones(num_products) / num_products

    def reset(self):
        self.weights.fill(1.0)
        self.p.fill(1.0 / self.K)

    def act(self):
        sum_w = np.sum(self.weights)
        self.p = (1.0 - self.gamma) * (self.weights / sum_w) + (self.gamma / self.K)
        self.p /= np.sum(self.p)
        return int(np.random.choice(self.K, p=self.p))

    def update(self, arm, reward):
        estimated_reward = reward / self.p[arm]
        growth = np.exp((self.gamma * estimated_reward) / self.K)
        
        sum_w = np.sum(self.weights)
        # Equation 3b: EXP3S mixing term
        mixing = (np.e * self.delta / self.K) * sum_w
        self.weights[arm] = self.weights[arm] * growth + mixing
        
        # Normalize to prevent overflow unbounded expansion
        if np.max(self.weights) > 1e6:
            self.weights /= np.max(self.weights)

    def observe_organic(self, arm):
        pass
