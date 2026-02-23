import os
import glob

import numpy as np
import matplotlib.pyplot as plt

def plot_eval(result_log, dir, epoch=None):
    if epoch:
        dir_save = os.path.join(dir, f"results_{epoch}.png")
    else:
        dir_save = os.path.join(dir, f"results.png")

    fig, ax1 = plt.subplots(figsize=(12, 5))

    ax1.plot(result_log["data"], color="k", alpha=0.8)
    ax1.tick_params(axis='y')
    
    ax2 = ax1.twiny()
    color_score = 'tab:red'
    ax2.plot(result_log["anomaly_score"], color=color_score, alpha=0.8)
    ax2.tick_params(axis='y', labelcolor=color_score)

    plt.title(f"Result (Mean: {np.mean(result_log["anomaly_score"]):.6}, Max: {np.max(result_log["anomaly_score"]):.6}, min: {np.min(result_log["anomaly_score"]):.6})")
    plt.savefig(dir_save)

def plot_sample(result_log, dir, epoch=None):
    if epoch:
        dir_save = os.path.join(dir, f"sample_{epoch}.png")
    else:
        dir_save = os.path.join(dir, f"sample.png")

    plt.figure(figsize=(8, 8))
    plt.plot(result_log["sample"][0][0].squeeze(), color="k", alpha=0.8)
    plt.plot(result_log["sample"][1][0].squeeze(), color="r", alpha=0.8)

    plt.grid()
    plt.title(f"Sample Visualization")
    plt.savefig(dir_save)