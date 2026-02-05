import pandas as pd
import json
import ast
import numpy as np
from matplotlib import pyplot as plt

train_df = pd.read_json("train.jsonl", lines=True)
print("Train: ", train_df.shape)

all_n_observations = []
idx = 0
for idx in range(train_df.shape[0]):
    observations = train_df.iloc[idx]['observations']
    observations = ast.literal_eval(observations)
    n_observation = len(observations)
    all_n_observations.append(n_observation)

all_n_observations = np.array(all_n_observations)
plt.hist(all_n_observations)
plt.show()
plt.savefig("n_queries_train.png")
print(f"#Number of queries in train file are min: {np.min(all_n_observations)} | average: {np.mean(all_n_observations)} | max: {np.max(all_n_observations)}")
