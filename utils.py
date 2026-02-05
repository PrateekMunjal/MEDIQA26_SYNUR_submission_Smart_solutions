import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import logging
import os
from datetime import datetime

def setup_logger(
    name: str = "app",
    log_dir: str = "./logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Creates and returns a configured logger.
    Logs go both to console and a timestamped file in log_dir.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # avoid duplicate logs if root logger exists

    # Formatter
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(level)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    fh.setLevel(level)

    # Add handlers if not already added
    if not logger.handlers:
        logger.addHandler(ch)
        logger.addHandler(fh)

    return logger


def update_config(config, **kwargs):
    if isinstance(config, (tuple, list)):
        for c in config:
            update_config(c, **kwargs)
    else:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
            elif "." in k:
                # allow --some_config.some_param=True
                config_name, param_name = k.split(".")
                if type(config).__name__ == config_name:
                    if hasattr(config, param_name):
                        setattr(config, param_name, v)
                    else:
                        # In case of specialized config we can warm user
                        print(f"Warning: {config_name} does not accept parameter: {k}")
            else:
                pass

def make_bar_plot(dictvalues, gt_counts=None, xlabel="keys", ylabel="values", title="Bar Plot", save_fpath="./bar_plot.png"):

    sns.set_theme(style="whitegrid", context="talk")  # context='talk' makes fonts larger

    fig, ax = plt.subplots(figsize=(12, 8))

    categories = list(dictvalues.keys())
    categories = sorted(categories)

    values = [dictvalues[x] for x in categories]

    total_values = sum(values)
    if gt_counts is not None:
        total_cat_values = [gt_counts[x] for x in categories]

    idx = 0
    bars = sns.barplot(x=categories, y=values, palette='muted', ax=ax)
    for bar in bars.patches:
        height = bar.get_height()
        if gt_counts is None:
            bar_acc = 100. * (height / total_values)
        else:
            bar_acc = 100. * (height / total_cat_values[idx])
        idx += 1
        ax.annotate(f'{int(height)} ({bar_acc:.2f} %)',
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 5),
                    textcoords='offset points',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
  
    ax.set_title(f"{title} (Total={total_values})", fontsize=16, fontweight='bold')
    sns.despine()
    plt.tight_layout()
    plt.savefig(save_fpath, dpi=300)
