import os
import random
from typing import Dict, Any, List, Optional

import torch
from datasets import load_dataset, ClassLabel
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .dataset_config import CONFIG
from .utils import get_logger


class Dataload:
    def __init__(
        self,
        dataset_name: str,
        llm_name: str,
        batch_size: int,
        logger_path: str,
    ):
        self.logger = get_logger(__name__, log_file=logger_path)

        self.dataset_name = dataset_name
        self.llm_name = llm_name

        self.config = CONFIG[self.dataset_name]
        self.label_convert = self.config.get("label_convert", None)

        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # load dataset
        if 'need_version' in self.config:
            dataset = load_dataset(dataset_name, self.config['need_version'])
        elif 'need_revision' in self.config:
            dataset = load_dataset(dataset_name, revision=self.config['need_revision'])
        else:
            dataset = load_dataset(dataset_name)

        train_dataset = dataset["train"].select(range(self.config["num_samples_train"]))
        if self.config.get("test_as_validation", False):
            validation_dataset = dataset["test"]
        else:
            validation_dataset = dataset["validation"]
        validation_dataset = validation_dataset.select(range(self.config["num_samples_validation"]))

        self.train_dataset = train_dataset.map(
            self.encode_for_train,
            load_from_cache_file=True,
            remove_columns=train_dataset.column_names,
            batched=False,
            num_proc=4,
        )
        self.validation_dataset = validation_dataset.map(
            self.encode_for_validation,
            load_from_cache_file=True,
            remove_columns=validation_dataset.column_names,
            batched=False,
            num_proc=4,
        )

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self.collate_for_train,
            pin_memory=True,
            # pin_memory=False,
        )
        self.validation_dataloader = DataLoader(
            self.validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.collate_for_validation,
            pin_memory=True,
            # pin_memory=False,
        )

    def _label_to_text(self, label_value: Any) -> str:
        """Always return string label; numeric label optionally mapped by label_convert."""
        if self.label_convert is None:
            return str(label_value)

        try:
            idx = int(label_value)
            return str(self.label_convert[idx])
        except Exception:
            return str(label_value)

    def _build_prompt_ids(self, example: Dict[str, Any]) -> List[int]:
        task_prompt = self.config["task_prompt"]
        feat_names = self.config["features_name"]

        feat_i = 0
        parts: List[int] = []
        for seg in task_prompt:
            if seg is None:
                if feat_i >= len(feat_names):
                    raise ValueError("task_prompt has more None placeholders than features_name")
                prompt_item = str(example[feat_names[feat_i]])
                max_length = self.config["features_max_length"][feat_i]
                prompt_ids = self.tokenizer(
                    prompt_item, add_special_tokens=False, truncation=True, max_length=max_length
                )["input_ids"]
                feat_i += 1
            else:
                prompt_item = str(seg)
                prompt_ids = self.tokenizer(prompt_item, add_special_tokens=False)["input_ids"]
            parts.extend(prompt_ids)
        return parts

    def encode_for_train(self, example: Dict[str, Any]) -> Dict[str, Any]:
        label_name = self.config["label_name"]

        prompt_ids = self._build_prompt_ids(example)
        label_text = self._label_to_text(example[label_name])

        label_max_length = self.config["label_max_length"]
        label_ids = self.tokenizer(label_text, add_special_tokens=False, truncation=True, max_length=label_max_length)["input_ids"]
        end_ids = self.tokenizer("# End", add_special_tokens=False)["input_ids"]

        input_ids = prompt_ids + label_ids + end_ids + [self.tokenizer.eos_token_id]
        attention_mask = [1] * len(input_ids)

        labels = [-100] * len(prompt_ids) + label_ids + end_ids + [self.tokenizer.eos_token_id]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label_ids": labels,
            "label_texts": label_text,
        }

    def encode_for_validation(self, example: Dict[str, Any]) -> Dict[str, Any]:
        label_name = self.config["label_name"]

        prompt_ids = self._build_prompt_ids(example)
        label_text = self._label_to_text(example[label_name])

        attention_mask = [1] * len(prompt_ids)

        return {
            "input_ids": prompt_ids,
            "attention_mask": attention_mask,
            "label_texts": label_text,
        }

    def collate_for_train(self, batch):
        max_len = max(len(item["input_ids"]) for item in batch)

        input_ids = []
        attention_mask = []
        label_ids = []
        label_texts = []

        for x in batch:
            pad_len = max_len - len(x["input_ids"])

            input_ids.append([self.tokenizer.pad_token_id] * pad_len + x["input_ids"])
            attention_mask.append([0] * pad_len + x["attention_mask"])
            label_ids.append([-100] * pad_len + x["label_ids"])
            label_texts.append(x["label_texts"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "label_ids": torch.tensor(label_ids, dtype=torch.long),
            "label_texts": label_texts,
        }
    
    def collate_for_validation(self, batch):
        max_len = max(len(item["input_ids"]) for item in batch)

        input_ids = []
        attention_mask = []
        label_texts = []

        for x in batch:
            pad_len = max_len - len(x["input_ids"])

            input_ids.append([self.tokenizer.pad_token_id] * pad_len + x["input_ids"])
            attention_mask.append([0] * pad_len + x["attention_mask"])
            label_texts.append(x["label_texts"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "label_texts": label_texts,
        }


if __name__ == "__main__":
    # cli to preprocess the dataset
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, help="Dataset name")
    parser.add_argument("--llm_name", type=str, help="Pretrained LLM name")
    args = parser.parse_args()

    dataload = Dataload(
        dataset_name=args.dataset_name,
        llm_name=args.llm_name,
        batch_size=2,
    )