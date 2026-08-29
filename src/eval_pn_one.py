import torch
from dataclasses import dataclass
from src import utils
import os
from transformers import AutoTokenizer
from .model_pn import get_instance_of_cls_model_pi_noise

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

def eval(config: EvalConfig, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    utils.set_random_seed(config.seed)

    pi_noise = get_instance_of_cls_model_pi_noise(
        model_name=config.llm_name,
        device=config.device,
        pn_config=config.pn_config,
        task_type='generation'
    )
    pi_noise.pi_noise.load_state_dict(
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
        start = attention_mask.sum().item()
        outputs = pi_noise.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.label_max_length,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
        # print(tokenizer.decode(outputs[0], skip_special_tokens=False).strip())
        
        # print(start, input_ids.shape, outputs.shape)
        gen_ids = outputs[0, start:].detach().cpu().tolist()
        # gen_ids = outputs[0, :].detach().cpu().tolist()
        # print(len(gen_ids))
        # print(gen_ids)
        # print(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    
        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # cut_key_words = ['You are an AI assistant', ]
        # for key_word in cut_key_words:
        #     if key_word in pred_text:
        #         pred_text = pred_text.split(key_word)[0].strip()
        #         break


        print("######## Prediction ########")
        print(pred_text)
        # print("######## full prediction ########")
        # print(tokenizer.decode(outputs[0], skip_special_tokens=False).strip())