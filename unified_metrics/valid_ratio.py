import numpy as np
import torch
from typing import Union, List

def valid_ratio(predictions, prediction_type="retrieval"):
    if prediction_type == "retrieval":
        return 1.0
    elif prediction_type == "generation":
        predictions = _to_list(predictions)
        valid_count = sum(1 for pred in predictions if pred and str(pred).strip())
        return valid_count / len(predictions) if len(predictions) > 0 else 0.0
    else:
        raise ValueError(f"Unknown prediction_type: {prediction_type}")

def compute_valid_ratio_batch(predictions, prediction_type="retrieval"):
    return {"ValidRatio": valid_ratio(predictions, prediction_type)}

def _to_list(x):
    if isinstance(x, torch.Tensor): return x.cpu().numpy().tolist()
    elif isinstance(x, np.ndarray): return x.tolist()
    return x
