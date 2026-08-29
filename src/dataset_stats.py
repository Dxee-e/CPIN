from transformers import AutoTokenizer
from matplotlib import pyplot as plt
import numpy as np
from .dataset_config import CONFIG
import argparse
from datasets import load_dataset
from .utils import get_logger
import os

def stats(dataset_name, model_name):
    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    config = CONFIG[dataset_name]
    save_dir = os.path.join('./data_stats', dataset_name.replace('/', '_'), model_name.replace('/', '_'))
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(__name__, log_file=os.path.join(save_dir, 'data_stats.log'))

    # load dataset
    if 'need_version' in config:
        dataset = load_dataset(dataset_name, config['need_version'])
    elif 'need_revision' in config:
        dataset = load_dataset(dataset_name, revision=config['need_revision'])
    else:
        dataset = load_dataset(dataset_name)

    if 'test_as_validation' in config and config['test_as_validation']:
        validation_split = 'test'
    else:
        validation_split = 'validation'
    train_dataset = dataset['train'].select(range(config['num_samples_train']))
    val_dataset = dataset[validation_split].select(range(config['num_samples_validation']))

    # convert label
    if 'label_convert' in config:
        label_name = config['label_name']
        def convert_label(example):
           example['__temp_new_label'] = config['label_convert'][example[label_name]]
           return example
        train_dataset = train_dataset.map(convert_label, load_from_cache_file=False)
        train_dataset = train_dataset.remove_columns(label_name)
        train_dataset = train_dataset.rename_column("__temp_new_label", label_name)
        val_dataset = val_dataset.map(convert_label, load_from_cache_file=False)
        val_dataset = val_dataset.remove_columns(label_name)
        val_dataset = val_dataset.rename_column("__temp_new_label", label_name)
    
    # per-feature and label length stats + plots
    for feature_name in config['features_name'] + [config['label_name']]:
        # compute lengths
        def compute_length(example):
            tokens = tokenizer(example[feature_name], add_special_tokens=False, truncation=False)
            example['__temp_length'] = len(tokens['input_ids'])
            return example
        train_dataset = train_dataset.map(compute_length, load_from_cache_file=False)
        val_dataset = val_dataset.map(compute_length, load_from_cache_file=False)

        train_lengths = [example['__temp_length'] for example in train_dataset]
        val_lengths = [example['__temp_length'] for example in val_dataset]
        lengths = train_lengths + val_lengths
        
        # 99 percentile
        p99 = float(np.percentile(lengths, 99)) if lengths else 0.0

        # log stats (max/min/mean/99th percentile)
        def safe_stats(vals):
            if not vals:
                return (0, 0, 0.0)
            return (max(vals), min(vals), float(sum(vals) / len(vals)))
        tr_max, tr_min, tr_mean = safe_stats(train_lengths)
        va_max, va_min, va_mean = safe_stats(val_lengths)
        all_max, all_min, all_mean = safe_stats(lengths)

        logger.info(f"[{feature_name}] Train max/min/mean: {tr_max}/{tr_min}/{tr_mean:.2f}")
        logger.info(f"[{feature_name}] Valid max/min/mean: {va_max}/{va_min}/{va_mean:.2f}")
        logger.info(f"[{feature_name}] All max/min/mean/99th: {all_max}/{all_min}/{all_mean:.2f}/{p99:.2f}")

        # plot histograms and save
        if lengths:
            plt.figure(figsize=(6,4))
            plt.hist(lengths, bins=50, alpha=0.75, color="#4e79a7")
            plt.axvline(p99, color="#59a14f", linestyle="--", label=f"99th: {p99:.2f}")
            plt.xlabel(f"{feature_name} token count")
            plt.ylabel("frequency")
            plt.title(f"{feature_name} length histogram")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{feature_name.replace('/', '_')}_length_hist.png"), dpi=600)
            plt.close()

    # classification stats: class counts and plot/log
    if 'label_convert' in config:
        label_name = config['label_name']
        train_labels = [ex[label_name] for ex in train_dataset]
        val_labels = [ex[label_name] for ex in val_dataset]
        # aggregate counts
        from collections import Counter
        tr_counts = Counter(train_labels)
        va_counts = Counter(val_labels)
        classes = sorted(set(list(tr_counts.keys()) + list(va_counts.keys())))
        logger.info("Class counts (train): " + ", ".join([f"{c}: {tr_counts.get(c, 0)}" for c in classes]))
        logger.info("Class counts (valid): " + ", ".join([f"{c}: {va_counts.get(c, 0)}" for c in classes]))
        # bar plot side-by-side
        x = np.arange(len(classes))
        tr_vals = [tr_counts.get(c, 0) for c in classes]
        va_vals = [va_counts.get(c, 0) for c in classes]
        plt.figure(figsize=(max(6, len(classes)*0.8), 4))
        width = 0.4
        plt.bar(x - width/2, tr_vals, width, label="train", color="#e15759")
        plt.bar(x + width/2, va_vals, width, label="valid", color="#76b7b2")
        plt.xticks(x, classes, rotation=45, ha="right")
        plt.ylabel("count")
        plt.title("Class distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "class_counts.png"), dpi=600)
        plt.close()

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--dataset_name", type=str, required=True, help="Dataset name in CONFIG")
    args.add_argument("--model_name", type=str, required=True, help="Model name in CONFIG")
    parsed_args = args.parse_args()

    dataset_name = parsed_args.dataset_name
    model_name = parsed_args.model_name

    if dataset_name not in CONFIG:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    stats(dataset_name, model_name)

if __name__ == "__main__":
    main()
