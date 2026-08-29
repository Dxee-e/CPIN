from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoModel
from torch import nn, Tensor
import torch
from typing import List, Dict
import evaluate
from .dataset_config import CONFIG
import os


class Metrics:
    def __init__(self,
        dataset_name: str, 
    ):
        self.config = CONFIG[dataset_name]
    
        # preload metrics
        self.metrics_method = {}
        for metric_name in self.config["metrics"]:
            self.metrics_method[metric_name] = self.load_metric(metric_name)

    def load_metric(self, metric_name: str):
        if metric_name == "accuracy":
            return evaluate.load("accuracy") # no use
        elif metric_name == "macro_f1":
            return evaluate.load("f1")
        elif metric_name == "BERTScore":
            return evaluate.load("bertscore")
        elif metric_name == "Perplexity":
            return evaluate.load("perplexity")
        # elif metric_name in ["Distinct-1", "Distinct-2"]:
        #     return evaluate.load("distinct") # not exist
        elif metric_name == "MAUVE":
            return evaluate.load("mauve")
        else:
            raise ValueError(f"Unsupported metric: {metric_name}")
        
    def text_to_idx(self, predictions: List[str], references: List[str]) -> float:
        all_label = [label.strip().lower() for label in self.config["label_convert"]]
        label_to_id = {label: idx for idx, label in enumerate(all_label)}
        ref_ids = [label_to_id.get(ref.strip().lower(), -1) for ref in references]
        pred_ids = []
        for pred in predictions:
            found = False
            for label in all_label:
                if label == pred.strip().lower():
                    pred_ids.append(label_to_id[label])
                    found = True
                    break
            if not found:
                pred_ids.append(-1)
        return pred_ids, ref_ids
    
    def compute_metric(self, metric_name: str, predictions: List[str], references: List[str]) -> Dict[str, float]:
        predictions = ['None' if pred.strip() == '' else pred for pred in predictions]

        if metric_name == "accuracy":
            # metric = self.metrics_method.get("accuracy")
            pred_ids, ref_ids = self.text_to_idx(predictions, references)
            results = sum([p == r for p, r in zip(pred_ids, ref_ids)]) / len(ref_ids)
            return {"accuracy": results}
        elif metric_name == "macro_f1":
            metric = self.metrics_method.get("macro_f1")
            pred_ids, ref_ids = self.text_to_idx(predictions, references)
            label_to_id = {label.strip().lower(): idx for idx, label in enumerate(self.config["label_convert"])}
            results = metric.compute(predictions=pred_ids, references=ref_ids, average='macro', labels=list(label_to_id.values()))
            results = results['f1']
            return {"macro_f1": results}
        elif metric_name == "BERTScore":
            metric = self.metrics_method.get("BERTScore")
            results = metric.compute(predictions=predictions, references=references, lang='en')
            avg_f1 = sum(results['f1']) / len(results['f1'])
            return {"BERTScore": avg_f1}
        elif metric_name == "Perplexity":
            metric = self.metrics_method.get("Perplexity")
            results_target = metric.compute(model_id="Qwen/Qwen3-0.6B", predictions=predictions, batch_size=1)['mean_perplexity'].item()
            results_label = metric.compute(model_id="Qwen/Qwen3-0.6B", predictions=references, batch_size=1)['mean_perplexity'].item()
            return {"Perplexity-target": results_target, "Perplexity-label": results_label}
        elif metric_name == "MAUVE":
            metric = self.metrics_method.get("MAUVE")
            results = metric.compute(predictions=predictions, references=references)
            return {"MAUVE": results.mauve}
        else:
            raise NotImplementedError(f"Metric {metric_name} computation not implemented.")

    def get_metrics(self, predict_texts: List[str], target_texts: List[str]) -> Dict[str, float]:
        metrics = {}
        for metric_name in self.config["metrics"]:
            metric_result = self.compute_metric(metric_name, predict_texts, target_texts)
            metrics.update(metric_result)
        return metrics


if __name__ == "__main__":
    # test
    dataset_name = "euclaise/writingprompts"
    metrics = Metrics(dataset_name=dataset_name)
    
    preds = ["This is a test.", "Another test."]
    refs = ["This is a test.", "Different text."]

    results = metrics.get_metrics(preds, refs)
    print(results)