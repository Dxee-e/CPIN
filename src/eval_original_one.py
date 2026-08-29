import torch
import yaml
import argparse
from dataclasses import dataclass
from src import utils
from icecream import ic
from tqdm import tqdm
import time
import os
import json
from .dataset_load import Dataload
from .model_original import ModelOriginal
from .metrics import Metrics
from transformers import AutoTokenizer
from typing import Optional, List

TQDM_INTERVAL = 1
if os.getenv("TQDM_SLOW") == "1":
    TQDM_INTERVAL = 60

@dataclass
class EvalConfig:
    job_name: str
    seed: int
    device: str

    llm_name: str
    dataset_name: str

    label_max_length: int = 500


def eval(config: EvalConfig, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    utils.set_random_seed(config.seed)

    model = ModelOriginal.from_pretrained(
        config.llm_name,
        device_map=config.device,
        dtype=torch.float16,
        attn_implementation="flash_attention_2",
    )
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    
    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.llm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with torch.inference_mode():
        start = attention_mask.sum().item()
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.label_max_length,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
        gen_ids = outputs[0, start:].detach().cpu().tolist()
        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    print("######## Prediction ########")
    print(pred_text)   

