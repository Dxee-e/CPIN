all_dataset_names = [
    # "stanfordnlp/sst2",
    # "SetFit/mrpc",
    # "SetFit/mnli",
    # "fancyzhx/ag_news",
    # "EdinburghNLP/xsum",
    # "abisee/cnn_dailymail",
    # "rajpurkar/squad_v2",
    "euclaise/writingprompts",
]
all_model_names = [
    # "meta-llama/Llama-3.1-8B-Instruct",
    # "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen2.5-7B-Instruct",
]

device = 'cuda'
from src import utils
utils.set_random_seed(42)
import torch
from src.dataset_load import Dataload
from src.model_pn import get_instance_of_cls_model_pi_noise
from transformers import AutoTokenizer
import os
from tqdm import tqdm 
import json

def calculate_entropy(logits: torch.Tensor) -> float:
    # logits shape: [batch_size, seq_length, vocab_size]
    probabilities = torch.softmax(logits, dim=-1)  # Convert logits to probabilities
    log_probabilities = torch.log(probabilities + 1e-12)  # Avoid log(0) by adding a small constant
    entropy = -torch.sum(probabilities * log_probabilities, dim=-1)  # Entropy calculation
    mean_entropy = entropy.mean().item()  # Average over batch and sequence length
    return mean_entropy

def calculate_entropy_label(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.shape[1] != labels.shape[1]:
        max_length = min(logits.shape[1], labels.shape[1])
        labels = labels[:, : max_length]
        logits = logits[:, : max_length, :]
    # logits shape: [batch_size, seq_length, vocab_size]
    # labels shape: [batch_size, seq_length]
    probabilities = torch.softmax(logits, dim=-1)  # Convert logits to probabilities
    log_probabilities = torch.log(probabilities + 1e-12)  # Avoid log(0) by adding a small constant

    # Gather the probabilities corresponding to the true labels
    label_probabilities = probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    label_log_probabilities = log_probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    entropy = -label_probabilities * label_log_probabilities  # Entropy calculation for true labels
    mean_entropy = entropy.mean().item()  # Average over batch and sequence length
    return mean_entropy

model = "None of Model"

# # original
# from src.model_original import ModelOriginal
# for llm_name in all_model_names:
#     del model
#     import gc
#     gc.collect()
#     torch.cuda.empty_cache()
#     model = ModelOriginal.from_pretrained(
#         llm_name,
#         device_map=device,
#         dtype=torch.float16,
#         attn_implementation="flash_attention_2" if device=='cuda' else None,
#     )
#     model.eval()
    
#     for dataset_name in all_dataset_names:
#         if os.path.exists(
#             os.path.join(
#                 'entropy_results',
#                 f'entropy_original_{llm_name.replace("/", "_")}_{dataset_name.replace("/", "_")}.json',
#             )
#         ):
#             print(f"Skipping existing result for {llm_name} on {dataset_name}")
#             continue
#         dataload = Dataload(
#             dataset_name=dataset_name,
#             llm_name=llm_name,
#             batch_size=1,
#             logger_path='temp.log',
#         )
#         dataloader = dataload.validation_dataloader

#         entropies = []
#         entropies_label = []
#         for batch in tqdm(dataloader, desc=f"Processing {llm_name} on {dataset_name}", leave=False, disable=False):
#             input_ids = batch['input_ids'].to(device)
#             attention_mask = batch['attention_mask'].to(device)
#             label_texts = batch['label_texts']
#             label_ids = dataload.tokenizer(
#                 label_texts,
#                 return_tensors='pt',
#                 padding=False,
#                 add_special_tokens=False,
#             ).input_ids

#             with torch.inference_mode():
#                 outputs = model.generate(
#                     input_ids=input_ids,
#                     attention_mask=attention_mask,
#                     max_new_tokens=dataload.config["label_max_length"],
#                     pad_token_id=dataload.tokenizer.pad_token_id,
#                     eos_token_id=dataload.tokenizer.eos_token_id,
#                     do_sample=False,
#                     output_logits=True,
#                     return_dict_in_generate=True
#                 )
#                 logits = torch.concat(outputs.logits, dim=0).unsqueeze(0) # [B, S, V]

#             entropy = calculate_entropy(logits)
#             entropy_label = calculate_entropy_label(logits, label_ids.to(logits.device))

#             entropies.append(entropy)
#             entropies_label.append(entropy_label)

#         avg_entropy = sum(entropies) / len(entropies)
#         avg_entropy_label = sum(entropies_label) / len(entropies_label)

#         result = {
#             'model': llm_name,
#             'dataset': dataset_name,
#             'average_entropy': avg_entropy,
#             'average_entropy_label': avg_entropy_label,
#             'history_entropy': entropies,
#             'history_entropy_label': entropies_label,
#         }
#         output_file = os.path.join(
#             'entropy_results',
#             f'entropy_original_{llm_name.replace("/", "_")}_{dataset_name.replace("/", "_")}.json',
#         )
#         with open(output_file, 'w') as f:
#             json.dump(result, f)
#         print(f"Saved results to {output_file}")

# del model
# import gc
# gc.collect()
# torch.cuda.empty_cache()

pi_noise = "None of PN Model"
# with pn
for llm_name in all_model_names:
    del pi_noise
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    pi_noise = get_instance_of_cls_model_pi_noise(
        model_name=llm_name,
        device=device,
        pn_config={
            'n_heads': 32,
            'entangled_base': 256,
        },
        task_type='generation',
        attn_implementation="flash_attention_2" if device=='cuda' else None,
    )
    pi_noise.eval()
    
    for dataset_name in all_dataset_names:
        if os.path.exists(
            os.path.join(
                'entropy_results',
                f'entropy_pn_{llm_name.replace("/", "_")}_{dataset_name.replace("/", "_")}.json',
            )
        ):
            print(f"Skipping existing result for PN {llm_name} on {dataset_name}")
            continue
        dataload = Dataload(
            dataset_name=dataset_name,
            llm_name=llm_name,
            batch_size=1,
            logger_path='temp.log',
        )
        dataloader = dataload.validation_dataloader

        pi_noise.pi_noise.load_state_dict(
            torch.load(os.path.join(f'./results/basic/{dataset_name.replace("/", "_")}/{llm_name.replace("/", "_")}/pn', 'tpn_final.pth')),
        )
        pi_noise.pi_noise.eval()

        entropies = []
        entropies_label = []
        for batch in tqdm(dataloader, desc=f"Processing PN {llm_name} on {dataset_name}", leave=False, disable=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label_texts = batch['label_texts']
            label_ids = dataload.tokenizer(
                label_texts,
                return_tensors='pt',
                padding=False,
                add_special_tokens=False,
            ).input_ids

            with torch.inference_mode():
                outputs = pi_noise.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=dataload.config["label_max_length"],
                    pad_token_id=dataload.tokenizer.pad_token_id,
                    eos_token_id=dataload.tokenizer.eos_token_id,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True
                )
                logits = torch.concat(outputs.logits, dim=0).unsqueeze(0).detach().cpu() # [S, V]

            entropy = calculate_entropy(logits.detach().cpu())
            entropy_label = calculate_entropy_label(logits.detach().cpu(), label_ids.detach().cpu())

            entropies.append(entropy)
            entropies_label.append(entropy_label)

        avg_entropy = sum(entropies) / len(entropies)
        avg_entropy_label = sum(entropies_label) / len(entropies_label)
        result = {
            'model': llm_name,
            'dataset': dataset_name,
            'average_entropy': avg_entropy,
            'average_entropy_label': avg_entropy_label,
            'history_entropy': entropies,
            'history_entropy_label': entropies_label,
        }
        output_file = os.path.join(
            'entropy_results',
            f'entropy_pn_{llm_name.replace("/", "_")}_{dataset_name.replace("/", "_")}.json',
        )
        with open(output_file, 'w') as f:
            json.dump(result, f)
        print(f"Saved results to {output_file}")
