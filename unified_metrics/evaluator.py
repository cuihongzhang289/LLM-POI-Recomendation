import numpy as np
import torch
import json
from pathlib import Path
from unified_metrics.accuracy import compute_all_acc_at_k
from unified_metrics.mrr import mean_reciprocal_rank
from unified_metrics.ndcg import compute_all_ndcg_at_k
from unified_metrics.valid_ratio import valid_ratio

class Evaluator:
    def __init__(self, acc_k_list=[1,5,10,20], ndcg_k_list=[5,10,20]):
        self.acc_k_list = acc_k_list
        self.ndcg_k_list = ndcg_k_list
    
    def evaluate(self, predictions, ground_truth, prediction_type="retrieval"):
        results = {}
        results.update(compute_all_acc_at_k(predictions, ground_truth, self.acc_k_list))
        results["MRR"] = mean_reciprocal_rank(predictions, ground_truth)
        results.update(compute_all_ndcg_at_k(predictions, ground_truth, self.ndcg_k_list))
        results["ValidRatio"] = valid_ratio(predictions, prediction_type)
        return results
    
    def evaluate_and_save(self, predictions, ground_truth, output_path, prediction_type="retrieval", model_name=None, dataset_name=None):
        results = self.evaluate(predictions, ground_truth, prediction_type)
        output = {"model_name": model_name, "dataset_name": dataset_name, "prediction_type": prediction_type, "num_samples": len(ground_truth), "metrics": results}
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        return results
    
    def print_results(self, results):
        print("\n" + "="*60)
        print("Evaluation Results")
        print("="*60)
        print("\nAccuracy@K:")
        for k in self.acc_k_list:
            key = f"Acc@{k}"
            if key in results: print(f"  {key:10s}: {results[key]:.6f}")
        print("\nRanking:")
        if "MRR" in results: print(f"  {"MRR":10s}: {results["MRR"]:.6f}")
        print("\nNDCG@K:")
        for k in self.ndcg_k_list:
            key = f"NDCG@{k}"
            if key in results: print(f"  {key:10s}: {results[key]:.6f}")
        print("\nValidity:")
        if "ValidRatio" in results: print(f"  {"ValidRatio":10s}: {results["ValidRatio"]:.6f}")
        print("="*60 + "\n")

def evaluate_predictions(predictions, ground_truth, prediction_type="retrieval"):
    return Evaluator().evaluate(predictions, ground_truth, prediction_type)
