import numpy as np
import torch
from typing import Union, List

def accuracy_at_k(predictions, ground_truth, k=10):
    predictions = _to_numpy(predictions)
    ground_truth = _to_numpy(ground_truth)
    if len(predictions.shape) == 1 or predictions.shape[1] > k:
        top_k_indices = np.argsort(predictions, axis=1)[:, -k:][:, ::-1]
    else:
        top_k_indices = predictions[:, :k]
    batch_size = ground_truth.shape[0]
    hits = sum(1 for i in range(batch_size) if ground_truth[i] in top_k_indices[i])
    return hits / batch_size if batch_size > 0 else 0.0

def hit_rate_at_k(predictions, ground_truth, k=10):
    return accuracy_at_k(predictions, ground_truth, k)

def compute_all_acc_at_k(predictions, ground_truth, k_list=[1,5,10,20]):
    return {f"Acc@{k}": accuracy_at_k(predictions, ground_truth, k) for k in k_list}

def _to_numpy(x):
    if isinstance(x, torch.Tensor): return x.cpu().numpy()
    elif isinstance(x, list): return np.array(x)
    return x
