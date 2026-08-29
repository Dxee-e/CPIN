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
from transformers import AutoTokenizer
from .model_pn_noncausal import get_instance_of_cls_model_pi_noise  # PN model (noncausal)
from .dataset_load import Dataload
from .metrics import Metrics

TQDM_INTERVAL = 1
if os.getenv("TQDM_SLOW") == "1":
    TQDM_INTERVAL = 60


@dataclass
class EvalConfig:
    job_name: str
    seed: int
    device: str
    
    results_dir: str

    llm_name: str
    dataset_name: str

    pn_config: dict
    label_max_length: 500


def eval(config: EvalConfig, input_texts: list[str]):
    utils.set_random_seed(config.seed)

    pi_noise = get_instance_of_cls_model_pi_noise(
        model_name=config.llm_name,
        device=config.device,
        pn_config=config.pn_config,
    )
    pi_noise.load_state_dict(
        torch.load(os.path.join(config.results_dir, 'tpn_final.pth')),
        strict=False
    )
    for param in pi_noise.parameters():
        param.requires_grad = False
    pi_noise.eval()


    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.llm_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id


    with torch.inference_mode():
        predict_texts_all = []

        for batch in tqdm(input_texts, desc="Iteration", leave=False, mininterval=TQDM_INTERVAL):
            inputs = tokenizer(batch, return_tensors='pt', padding=True)
            input_ids = inputs['input_ids'].to(config.device)
            attention_mask = inputs['attention_mask'].to(config.device)
            outputs = pi_noise.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=config.label_max_length,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=False,
            )

            batch_size = outputs.size(0)
            for i in range(batch_size):
                # use per-sample true prompt length (handles padding)
                start = attention_mask.shape[1]
                gen_ids = outputs[i, start:].detach().cpu() if outputs.size(1) > start else torch.tensor([], dtype=torch.long)
                pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                predict_texts_all.append(pred_text)

    print(predict_texts_all)
