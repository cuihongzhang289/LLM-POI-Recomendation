import numpy as np
import torch
from typing import Union, List

def mean_reciprocal_rank(predictions, ground_truth):
    predictions = _to_numpy(predictions)
    ground_truth = _to_numpy(ground_truth)
    batch_size = ground_truth.shape[0]
    mrr_sum = 0.0
    count = 0
    for i in range(batch_size):
        if ground_truth[i] == -1: continue
        if len(predictions.shape) == 1 or predictions.shape[1] > len(ground_truth):
            rank_list = np.argsort(predictions[i])[::-1]
        else:
            rank_list = predictions[i]
        try:
            rank = np.where(rank_list == ground_truth[i])[0][0] + 1
            mrr_sum += 1.0 / rank
            count += 1
        except IndexError:
            count += 1
    return mrr_sum / count if count > 0 else 0.0

def mrr(predictions, ground_truth):
    return mean_reciprocal_rank(predictions, ground_truth)

def compute_mrr_batch(predictions, ground_truth):
    return {"MRR": mean_reciprocal_rank(predictions, ground_truth)}

def _to_numpy(x):
    if isinstance(x, torch.Tensor): return x.cpu().numpy()
    elif isinstance(x, list): return np.array(x)
    return x
