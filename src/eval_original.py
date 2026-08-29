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
from typing import Optional

TQDM_INTERVAL = 1
if os.getenv("TQDM_SLOW") == "1":
    TQDM_INTERVAL = 60

@dataclass
class EvalConfig:
    job_name: str
    seed: int
    device: str
    batch_size: int
    results_dir: str

    llm_name: str

    dataset_name: str


class EvalOriginal:
    """eval original model"""

    def __init__(self,
        config: EvalConfig,
    ):
        self.config = config

        # save directory
        dataset_name_sanitized = self.config.dataset_name.replace("/", "_")
        llm_name_sanitized = self.config.llm_name.replace("/", "_")
        self.save_dir = os.path.join(
            self.config.results_dir,
            dataset_name_sanitized, 
            llm_name_sanitized,
            self.config.job_name
        )
        # if os.path.exists(self.save_dir):
        #     raise ValueError(f"Save directory {self.save_dir} already exists.")
        os.makedirs(self.save_dir, exist_ok=True)

        self.logger = utils.get_logger(
            name='EvalOriginal',
            log_file=os.path.join(self.save_dir, 'eval.log')
        )
        self.logger.info("Start job: %s", self.config.job_name)
        self.logger.info("Configuration: %s", self.config)

        utils.set_random_seed(self.config.seed)

        gpu_mem_before_init = torch.cuda.memory_allocated(self.config.device)
        self.dataload = Dataload(
            dataset_name=self.config.dataset_name,
            llm_name=self.config.llm_name,
            batch_size=self.config.batch_size,
            logger_path=os.path.join(self.save_dir, 'dataload.log'),
        )
        self.model = ModelOriginal.from_pretrained(
            self.config.llm_name,
            device_map=self.config.device,
            dtype=torch.float16,
            attn_implementation="flash_attention_2",
        )
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        self.metrics = Metrics(dataset_name=self.config.dataset_name)
        gpu_mem_after_init = torch.cuda.memory_allocated(self.config.device)
        self.logger.info("GPU memory used for model and dataset initialization: "
              f"{(gpu_mem_after_init - gpu_mem_before_init) / (1024 ** 2):.2f} MB")
        
        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token


    def eval(self):
        self.logger.info("Evaluation started...")

        records = {
            'validation': {'time': [], 'memory': []},
        }

        # validation
        start_time = time.time()
        start_memory = torch.cuda.memory_allocated(self.config.device)
        with torch.inference_mode():
            predict_texts_all = []
            label_texts_all = []

            for batch in tqdm(self.dataload.validation_dataloader, desc="Validation Iteration", leave=False, mininterval=TQDM_INTERVAL):
                input_ids = batch["input_ids"].to(self.config.device)
                attention_mask = batch["attention_mask"].to(self.config.device)
                input_width = input_ids.shape[1]
                label_texts = batch["label_texts"]

                gen_outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.dataload.config["label_max_length"],
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    do_sample=False,
                )

                batch_size = gen_outputs.size(0)  # now always 1

                for i in range(batch_size):
                    gen_ids = gen_outputs[i, input_width:].cpu()
                    pred_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

                    predict_texts_all.append(pred_text)
                    label_texts_all.append(label_texts[i])
                
        elapsed_time = time.time() - start_time
        used_memory = torch.cuda.memory_allocated(self.config.device) - start_memory

        # compute metrics
        self.model = self.model.to('cpu')
        del self.model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        metrics = self.metrics.get_metrics(predict_texts_all, label_texts_all)

        records['validation']['time'].append(elapsed_time)
        records['validation']['memory'].append(used_memory / (1024 ** 2))
        for k, v in metrics.items():
            if k not in records['validation']:
                records['validation'][k] = []
            records['validation'][k].append(v)
        
        self.logger.info(
            " | ".join([f"Validation {k}: {v:.4f}" for k, v in metrics.items()]) + " | "
            f"Time: {elapsed_time:.2f}s | "
            f"Memory: {used_memory / (1024 ** 2):.2f} MB"
        )

        # save records
        records_save_path = os.path.join(self.save_dir, 'eval_records.json')
        with open(records_save_path, 'w') as f:
            json.dump(records, f, indent=4)
        self.logger.info(f"Evaluation records saved to {records_save_path}")


def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--config', type=str, required=True, help='Path to yaml config file.')
    args = argparser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    # build EvalConfig from yaml and run
    eval_conf = EvalConfig(**config['config'])
    evaluator = EvalOriginal(config=eval_conf)
    evaluator.eval()


if __name__ == "__main__":
    main()
