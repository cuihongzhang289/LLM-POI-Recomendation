import numpy as np
import torch
from typing import Union, List

def ndcg_at_k(predictions, ground_truth, k=10):
    predictions = _to_numpy(predictions)
    ground_truth = _to_numpy(ground_truth)
    batch_size = ground_truth.shape[0]
    ndcg_sum = 0.0
    count = 0
    for i in range(batch_size):
        if ground_truth[i] == -1: continue
        if len(predictions.shape) == 1 or predictions.shape[1] > k:
            rank_list = np.argsort(predictions[i])[::-1][:k]
        else:
            rank_list = predictions[i][:k]
        dcg = 0.0
        for pos, pred_id in enumerate(rank_list):
            if pred_id == ground_truth[i]:
                dcg = 1.0 / np.log2(pos + 2)
                break
        idcg = 1.0 / np.log2(2)
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_sum += ndcg
        count += 1
    return ndcg_sum / count if count > 0 else 0.0

def dcg_at_k(predictions, ground_truth, k=10):
    predictions = _to_numpy(predictions)
    ground_truth = _to_numpy(ground_truth)
    batch_size = ground_truth.shape[0]
    dcg_sum = 0.0
    for i in range(batch_size):
        if ground_truth[i] == -1: continue
        if len(predictions.shape) == 1 or predictions.shape[1] > k:
            rank_list = np.argsort(predictions[i])[::-1][:k]
        else:
            rank_list = predictions[i][:k]
        for pos, pred_id in enumerate(rank_list):
            if pred_id == ground_truth[i]:
                dcg_sum += 1.0 / np.log2(pos + 2)
                break
    return dcg_sum / batch_size if batch_size > 0 else 0.0

def idcg_at_k(k=10):
    return 1.0 / np.log2(2)

def compute_all_ndcg_at_k(predictions, ground_truth, k_list=[5,10,20]):
    return {f"NDCG@{k}": ndcg_at_k(predictions, ground_truth, k) for k in k_list}

def _to_numpy(x):
    if isinstance(x, torch.Tensor): return x.cpu().numpy()
    elif isinstance(x, list): return np.array(x)
    return x
