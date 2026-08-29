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
from matplotlib import pyplot as plt
import re
from transformers import AutoTokenizer
from .model_pn_noncausal import get_instance_of_cls_model_pi_noise  # PN model instance (noncausal)
from .dataset_load import Dataload

TQDM_INTERVAL = 1
if os.getenv("TQDM_SLOW") == "1":
    TQDM_INTERVAL = 60

@dataclass
class TrainerConfig:
    job_name: str
    seed: int
    epochs: int
    device: str
    batch_size: int
    
    results_dir: str

    llm_name: str

    dataset_name: str
    pn_config: dict

    task_type: str = None


class PiNoiseTrainer:
    """pi-noise Trainer"""

    def __init__(self,
        config: TrainerConfig,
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
            name='PiNoiseTrainer',
            log_file=os.path.join(self.save_dir, 'train.log')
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
        self.config.task_type = self.dataload.config["task_type"]
        self.pi_noise = get_instance_of_cls_model_pi_noise(
            model_name=self.config.llm_name,
            device=self.config.device,
            pn_config=self.config.pn_config,
            task_type=self.config.task_type,
        )

        for param in self.pi_noise.parameters():
            param.requires_grad = False
        for param in self.pi_noise.pi_noise.parameters():
            param.requires_grad = True
        self.pi_noise.eval()
        gpu_mem_after_init = torch.cuda.memory_allocated(self.config.device)
        self.logger.info("GPU memory used for model and dataset initialization: "
              f"{(gpu_mem_after_init - gpu_mem_before_init) / (1024 ** 2):.2f} MB")
        self.logger.info(self.pi_noise.pi_noise)
        self.logger.info("Number of trainable parameters in Pi-Noise: "
              f"{sum(p.numel() for p in self.pi_noise.pi_noise.parameters() if p.requires_grad)}")
        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id


    def train(self):
        self.logger.info("Training started...")

        optimizer = torch.optim.AdamW(
            self.pi_noise.pi_noise.parameters(),
            lr=1e-3,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            float(self.config.epochs)
        )

        records = {
            'last_data': {},
            'train': {
                'time': [],
                'memory': [],
                'loss': [],
            },
        }
        for epoch in tqdm(range(1, self.config.epochs + 1), desc="Epoch", leave=True, mininterval=TQDM_INTERVAL):

            self.pi_noise.pi_noise.train()
            step_losses = []
            start_time = time.time()
            start_memory = torch.cuda.memory_allocated(self.config.device)

            for batch in tqdm(self.dataload.train_dataloader, desc="Train Iteration", leave=False, mininterval=TQDM_INTERVAL):
                input_ids = batch['input_ids'].to(self.config.device)
                attention_mask = batch['attention_mask'].to(self.config.device)
                label_ids = batch['label_ids'].to(self.config.device)

                outputs = self.pi_noise(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=label_ids,
                )

                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                step_losses.append(loss.item())

            # epoch means
            epoch_total = (sum(step_losses) / max(1, len(step_losses)))
            records['train']['loss'].append(epoch_total)  # compatibility alias

            elapsed_time = time.time() - start_time
            used_memory = torch.cuda.memory_allocated(self.config.device) - start_memory
            records['train']['time'].append(elapsed_time)
            records['train']['memory'].append(used_memory / (1024 ** 2))

            self.logger.info(
                f"Epoch {epoch}/{self.config.epochs} | "
                f"total: {records['train']['loss'][-1]:.4f} | "
                f"Time: {elapsed_time:.2f}s | "
                f"Memory: {used_memory / (1024 ** 2):.2f} MB"
            )

            scheduler.step()

        # last data
        for phase in ['train']:
            records['last_data'][phase] = {}
            for k, v in records[phase].items():
                records['last_data'][phase][k] = v[-1]

        # Save final model
        model_save_path = os.path.join(self.save_dir, 'tpn_final.pth')
        torch.save(self.pi_noise.pi_noise.state_dict(), model_save_path)
        self.logger.info(f"Final model saved to {model_save_path}")

        # save records
        records_save_path = os.path.join(self.save_dir, 'training_records.json')
        with open(records_save_path, 'w') as f:
            json.dump(records, f, indent=4)
        self.logger.info(f"Training records saved to {records_save_path}")

        # plot metrics
        try:
            self.plot_metrics(records)
        except Exception as e:
            self.logger.warning("Failed to plot metrics: %s", str(e))


    def plot_metrics(self, records: dict, save_prefix: str = "metric"):
        def _sanitize(name: str) -> str:
            return re.sub(r'[^0-9a-zA-Z_-]', '_', name)

        # gather metric names from train and validation, excluding time/memory
        train_metrics = set(records.get('train', {}).keys())
        excluded = {'time', 'memory'}
        all_metrics = sorted(train_metrics - excluded)

        if not all_metrics:
            self.logger.info("No metrics to plot (excluding time and memory).")
            return

        for metric in all_metrics:
            train_series = records.get('train', {}).get(metric, [])

            plt.figure(figsize=(6, 4))
            plotted = False
            if train_series:
                x_train = list(range(1, len(train_series) + 1))
                plt.plot(x_train, train_series, marker='o', label='Train')
                plotted = True
        
            if not plotted:
                plt.close()
                continue

            plt.xlabel('Epoch')
            plt.ylabel('Value')
            title_metric = metric.replace('_', ' ').capitalize()
            if train_series:
                plt.title(f'Train {title_metric}')

            plt.grid(True)
            plt.legend()
            plt.tight_layout()

            fname = f"{save_prefix}_{_sanitize(metric)}.png"
            save_path = os.path.join(self.save_dir, fname)
            plt.savefig(save_path)
            plt.close()
            self.logger.info(f"Saved metric plot for '{metric}' to {save_path}")


def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--config', type=str, required=True, help='Path to yaml config file.')
    args = argparser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    trainer = PiNoiseTrainer(config=TrainerConfig(**config['config']))
    trainer.train()


if __name__ == "__main__":
    main()