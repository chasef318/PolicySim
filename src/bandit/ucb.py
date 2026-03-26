import numpy as np
import matplotlib.pyplot as plt


class UCB:
    def __init__(self, n_arms):
        self.n_arms = n_arms
        self.counts = np.zeros([n_arms, n_arms])
        self.values = np.zeros([n_arms, n_arms])
        self.total_count = 0

    def select_arm(self):
        ucb_values = np.zeros([self.n_arms, self.n_arms])
        for a in range(self.n_arms):
            for b in range(self.n_arms):
                if self.counts[a][b] > 0:
                    ucb_values[a][b] = self.values[a][b] + np.sqrt(2 * np.log(self.total_count) / self.counts[a][b])
                else:
                    ucb_values[a][b] = float('inf')
        max_index = np.unravel_index(np.argmax(ucb_values), ucb_values.shape)
        return max_index



    def update(self, arm, reward):
        self.counts[arm] += 1
        self.total_count += 1
        self.values[arm] = self.values[arm] + (reward - self.values[arm]) / self.counts[arm]

    def generate_reward(self, arm):
        return np.random.normal(1/((arm[0]+1) * (arm[1]+1)), 0.1)



# 主程序
def run_ucb(n_arms, n_steps):
    ucb = UCB(n_arms)
    rewards = np.zeros(n_steps)
    for step in range(n_steps):
        arm = ucb.select_arm()
        reward = ucb.generate_reward(arm)
        ucb.update(arm, reward)
        rewards[step] = reward

    return rewards
