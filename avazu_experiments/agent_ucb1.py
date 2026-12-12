import numpy as np

class UCB1Agent:
    def __init__(self, num_products=50, alpha=0.2):
        self.num_products = num_products
        self.alpha = alpha
        self.counts = np.zeros(num_products)
        self.values = np.zeros(num_products)
        self.t = 0

    def reset(self):
        self.counts.fill(0)
        self.values.fill(0)
        self.t = 0

    def act(self):
        self.t += 1
        # Play each arm once initially to avoid divide by zero
        unplayed = np.where(self.counts == 0)[0]
        if len(unplayed) > 0:
            return np.random.choice(unplayed)
            
        ucb_values = self.values + np.sqrt((self.alpha * np.log(self.t)) / self.counts)
        return int(np.argmax(ucb_values))

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        val = self.values[arm]
        self.values[arm] = ((n - 1) / n) * val + (1 / n) * reward

    def observe_organic(self, arm):
        pass
