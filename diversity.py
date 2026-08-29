from src import utils
utils.set_random_seed(42)
import torch
from src.dataset_load import Dataload
from src.model_pn import get_instance_of_cls_model_pi_noise
from transformers import AutoTokenizer
import os
from tqdm import tqdm 


llm_name = "meta-llama/Llama-3.1-8B-Instruct"
dataset_name = "abisee/cnn_dailymail"
output_length = 100
data_idx = 3
device = 'cpu'

dataload = Dataload(
    dataset_name=dataset_name,
    llm_name=llm_name,
    batch_size=1,
    logger_path='temp.log',
)
dataloader = dataload.validation_dataloader
dataloader_iter = iter(dataloader)
for i in range(data_idx+1):
    batch = next(dataloader_iter)
input_ids = batch['input_ids'].to(device)
attention_mask = batch['attention_mask'].to(device)
label_texts = batch['label_texts']

start = int(attention_mask.sum().item())
prompt_text = dataload.tokenizer.decode(input_ids[0, :start].detach().cpu().tolist(), skip_special_tokens=True).strip()

with open('diversity.txt', 'w', encoding='utf-8') as f:
    f.write("######## PROMPT ########\n")
    f.write(prompt_text + "\n\n")
    f.write("######## LABELS ########\n")
    if isinstance(label_texts, (list, tuple)):
        for j, lt in enumerate(label_texts):
            f.write(f"[{j}] {lt}\n")
    else:
        f.write(str(label_texts) + "\n")
    f.write("\n")

    from src.model_original import ModelOriginal
    model = ModelOriginal.from_pretrained(
        llm_name,
        device_map=device,
        dtype=torch.float16,
        attn_implementation="flash_attention_2" if device=='cuda' else None,
    )
    model.eval()

    f.write("######## Original Prediction (do_sample=True, n=3) ########\n")
    with torch.inference_mode():
        for k in range(3):
            torch.manual_seed(42 + k)
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=output_length,
                pad_token_id=dataload.tokenizer.pad_token_id,
                eos_token_id=dataload.tokenizer.eos_token_id,
                do_sample=True,
            )
            gen_ids = outputs[0, start:].detach().cpu().tolist()
            pred_text = dataload.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            f.write(f"[sample {k}]\n{pred_text}\n\n")

    del model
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
    pi_noise.pi_noise.load_state_dict(
        torch.load(os.path.join(f'./results/basic/{dataset_name.replace("/", "_")}/{llm_name.replace("/", "_")}/pn', 'tpn_final.pth')),
        strict=False
    )
    pi_noise.eval()

    f.write("######## PN Prediction (do_sample=True, n=3) ########\n")
    with torch.inference_mode():
        for k in range(3):
            torch.manual_seed(4242 + k)
            outputs = pi_noise.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=output_length,
                pad_token_id=dataload.tokenizer.pad_token_id,
                eos_token_id=dataload.tokenizer.eos_token_id,
                do_sample=True,
            )
            gen_ids = outputs[0, start:].detach().cpu().tolist()
            pred_text = dataload.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            f.write(f"[sample {k}]\n{pred_text}\n\n")