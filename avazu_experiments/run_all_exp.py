import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from avazu_env import load_avazu_slice, build_popularity_level_data, build_reference_set, AvazuReplayEnv
from agent_egreedy import EpsilonGreedyAgent
from agent_ucb1 import UCB1Agent
from agent_exp3 import EXP3Agent
from agent_exp3s import EXP3SAgent
from agent_ucb_rs import UCB_RSAgent

def run_suite():
    print("=== Loading Avazu Dataset ===")
    csv_path = 'data/avazu_sample.csv'
    if not os.path.exists(csv_path):
        csv_path = 'data/train.csv.gz'
        
    df = load_avazu_slice(csv_path, nrows=1000000)
    
    results = []
    cdf_store = {}

    print("\n=== Beginning Popularity Level Experiments (1 to 7) ===")
    for level in range(1, 8):
        df_sub, std_dev, _ = build_popularity_level_data(df, level_idx=level, num_products=50)
        ref_profiles, test_users = build_reference_set(df_sub, num_products=50)
        
        env = AvazuReplayEnv(df_sub, num_products=50)
        test_users_list = list(test_users)[:150] # Evaluate over 150 test users per level
        
        agents = {
            'e-Greedy': EpsilonGreedyAgent(num_products=50, epsilon=0.01),
            'UCB1': UCB1Agent(num_products=50, alpha=0.2),
            'EXP3': EXP3Agent(num_products=50, gamma=0.05),
            'EXP3S': EXP3SAgent(num_products=50, gamma=0.05, delta=0.001),
            'UCB-RS I': UCB_RSAgent(ref_profiles, num_products=50, mode='I'),
            'UCB-RS II': UCB_RSAgent(ref_profiles, num_products=50, mode='II'),
            'UCB-RS III': UCB_RSAgent(ref_profiles, num_products=50, mode='III')
        }
        
        level_res = {'Level': level, 'StdDev': std_dev}
        
        for name, agent in agents.items():
            med_ctr, ci_low, ci_high, user_ctrs = env.eval_agent_replay(agent, test_users_list)
            level_res[f"{name}_CTR"] = med_ctr
            level_res[f"{name}_CI"] = f"[{ci_low:.3f}, {ci_high:.3f}]"
            
            if level == 7:
                cdf_store[name] = user_ctrs
                
        results.append(level_res)
        print(f"Completed Level {level}/7 (StdDev: {std_dev:.2f}%) | UCB-RS III CTR: {level_res['UCB-RS III_CTR']*100:.2f}% vs UCB1: {level_res['UCB1_CTR']*100:.2f}%")

    # Format output DataFrame
    df_results = pd.DataFrame(results)
    df_results.to_csv('avazu_results_table.csv', index=False)
    
    print("\n=== Summary Table: Real-Shopper CTR (%) Across Popularity Levels ===")
    summary_cols = ['Level', 'StdDev'] + [f"{a}_CTR" for a in ['e-Greedy', 'UCB1', 'EXP3', 'EXP3S', 'UCB-RS I', 'UCB-RS II', 'UCB-RS III']]
    df_summary = df_results[summary_cols].copy()
    for col in df_summary.columns:
        if '_CTR' in col:
            df_summary[col] = df_summary[col].apply(lambda x: f"{x*100:.2f}%")
    print(df_summary.to_string(index=False))

    # Plot 1: Popularity Skew Performance Scaling
    plt.figure(figsize=(10, 6))
    levels = df_results['Level']
    for name in ['e-Greedy', 'UCB1', 'EXP3', 'EXP3S', 'UCB-RS I', 'UCB-RS II', 'UCB-RS III']:
        ctrs = df_results[f"{name}_CTR"] * 100
        style = '--' if 'RS' not in name else '-'
        marker = 'o' if 'RS' in name else 's'
        plt.plot(levels, ctrs, label=name, linestyle=style, marker=marker, linewidth=2)
        
    plt.xlabel('Popularity Skew Level (1 = Near-Uniform, 7 = Extreme Power-Law)', fontsize=11)
    plt.ylabel('Median Replay CTR (%)', fontsize=11)
    plt.title('Avazu Real-Shopper Evaluation: CTR vs Popularity Skew', fontsize=13, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig('avazu_popularity_comparison.png', dpi=300)
    plt.close()

    # Plot 2: Cumulative Distribution Function (CDF) at Level 7
    plt.figure(figsize=(9, 5.5))
    for name, ctrs in cdf_store.items():
        if len(ctrs) > 0:
            sorted_ctrs = np.sort(ctrs)
            yvals = np.arange(1, len(sorted_ctrs) + 1) / float(len(sorted_ctrs))
            plt.plot(sorted_ctrs * 100, yvals, label=name, linewidth=2)
            
    plt.xlabel('Individual Shopper CTR (%)', fontsize=11)
    plt.ylabel('Cumulative Probability (CDF)', fontsize=11)
    plt.title('Shopper CTR Cumulative Distribution Function (Level 7)', fontsize=13, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('avazu_cdf_comparison.png', dpi=300)
    plt.close()
    
    print("\nSaved artifacts:")
    print(" - Output Table: avazu_results_table.csv")
    print(" - Popularity Comparison Chart: avazu_popularity_comparison.png")
    print(" - CDF Performance Chart: avazu_cdf_comparison.png")

if __name__ == '__main__':
    run_suite()
