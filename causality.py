from dataclasses import dataclass
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch
from torch import nn, Tensor
from typing import Optional, Any, Dict, Tuple, Literal
import torch.nn.functional as F
from icecream import ic
from transformers.cache_utils import DynamicCache, Cache
import numpy as np

records = {
    "attention": [],
    "entropy_original": [],
    "entropy_pn": [],
    "logits_original": [],
    "logits_pn": [],
    "feat": [],
    "noise": [],
}

class CausalAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = True
        self.config = PretrainedConfig(_attn_implementation="flash_attention_2")

        self.to_qkv = nn.Linear(d_model, d_model * 3, bias=False)

    def forward(
        self,
        feat: Tensor,
        attention_mask: Optional[Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Tensor:
        B, S, D = feat.shape

        qkv = self.to_qkv(feat)  # (B, S, 3*D)
        qkv = qkv.view(B, S, 3, self.n_heads, self.head_dim).transpose(1, 3)  # (B, H, 3, S, Dh)
        q, k, v = qkv.unbind(dim=2)  # (B, H, S, Dh)

        # DynamicCache.update expects (B, H, S, Dh)
        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            k, v = past_key_values.update(k, v, 0, cache_kwargs)  # -> (B, H, S_total, Dh)

        mask = None
        if attention_mask is not None:
            mask = attention_mask.view(B, 1, 1, -1)  # (B, 1, 1, S_total)
            mask = mask.to(torch.bool)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask, 
            dropout_p=0.0,
            is_causal=True #if S > 1 else False
        )


        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        if self.is_causal:
            query_length = q.size(-2)
            key_length = k.size(-2)
            causal_mask = torch.ones((query_length, key_length), dtype=torch.bool, device=q.device).tril(diagonal=key_length - query_length)
            attn_weights.masked_fill_(~causal_mask.view(1, 1, query_length, key_length), float("-inf"))
        if mask is not None:
            attn_weights.masked_fill_(~mask, float("-inf"))
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        records["attention"].append(attn_weights.detach().cpu().float().numpy())


        out = out.transpose(1, 2).contiguous().view(B, S, D)  # (B, S, H, Dh) -> (B, S, D)
        return out


class PNModule(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 16,
        entangled_base: int = 256,
        disable_mu: bool = False,
        disable_std: bool = False,
    ):
        super().__init__()

        self.d_model = d_model
        self.entangled_base = entangled_base

        # Provide fields that DynamicCache (and helpers) commonly expect.
        self.cache_config = PretrainedConfig(
            num_hidden_layers=1,
            num_attention_heads=n_heads,
            hidden_size=d_model,
        )

        self.causal_layer = CausalAttention(
            d_model=d_model,
            n_heads=n_heads,
        )
        self.mlp_noise = nn.Linear(self.d_model, self.d_model * 2)  # mu and std

        self.noise_map = nn.Linear(self.entangled_base, self.d_model, bias=False)

        # ablation option
        self.disable_mu = disable_mu
        self.disable_std = disable_std

    def forward(
        self,
        embed_feat: Tensor,
        pn_past_key_values: Optional[DynamicCache] = None,
        attention_mask: Optional[Tensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> Dict[str, Tensor]:
        B, S, D = embed_feat.shape
        device = embed_feat.device
        dtype = embed_feat.dtype

        if use_cache and pn_past_key_values is None:
            pn_past_key_values = DynamicCache(config=self.cache_config)

        if cache_position is None:
            past_seen_tokens = pn_past_key_values.get_seq_length() if pn_past_key_values is not None else 0
            cache_position = torch.arange(past_seen_tokens, past_seen_tokens + S, device=device)

        hs = self.causal_layer(
            feat=embed_feat,
            attention_mask=attention_mask,
            past_key_values=pn_past_key_values,
            cache_position=cache_position,
        )

        mu, std = self.mlp_noise(hs).chunk(2, dim=-1)
        std = std.abs()

        noise = torch.randn((B, S, self.entangled_base), device=device, dtype=dtype)
        noise = self.noise_map(noise)
        if self.disable_mu:
            mu = 0.0
        if self.disable_std:
            std = 1.0
        noise = noise * std + mu

        # debug
        # print(noise.mean().item(), noise.std().item(), noise.max().item(), noise.min().item())
        # print(mu.mean().item(), mu.std().item(), mu.max().item(), mu.min().item())
        # print(std.mean().item(), std.std().item(), std.max().item(), std.min().item())

        return {
            "noise": noise,
            "pn_past_key_values": pn_past_key_values,
        }

@dataclass
class CasualLMWithPNOutput(CausalLMOutputWithPast):
    pn_past_key_values: Optional[Any] = None


def get_instance_of_cls_model_pi_noise(
    model_name: str, 
    device: str, 
    pn_config: Dict[str, Any], 
    task_type: Literal["classification", "generation"], 
    kl_loss_alpha: float = 0.05,
    attn_implementation: str = "flash_attention_2",
):
    if model_name == "Qwen/Qwen2.5-7B-Instruct":
        from transformers import Qwen2ForCausalLM
        father_cls = Qwen2ForCausalLM
    elif model_name == "meta-llama/Llama-3.1-8B-Instruct":
        from transformers import LlamaForCausalLM
        father_cls = LlamaForCausalLM
    elif model_name == "mistralai/Mistral-7B-Instruct-v0.3":
        from transformers import MistralForCausalLM
        father_cls = MistralForCausalLM
    else:
        raise ValueError(f"Model {model_name} not supported for TPN")

    class ModelPiNoise(father_cls):
        def __init__(self, config):
            super().__init__(config)
            self.pi_noise = PNModule(**config.pn)
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

            if task_type == "generation":
                self.enable_kl_loss = True
                self.kl_loss_alpha = kl_loss_alpha
            else:
                self.enable_kl_loss = False

        def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
            model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, **kwargs)
            if hasattr(outputs, "pn_past_key_values"):
                model_kwargs["pn_past_key_values"] = outputs.pn_past_key_values
            return model_kwargs

        def prepare_inputs_for_generation(
                self,
                input_ids,
                past_key_values=None,
                attention_mask=None,
                pn_past_key_values=None,
                **kwargs,
            ):
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                input_ids = input_ids[:, -1:]

            return {
                "input_ids": input_ids,
                "past_key_values": past_key_values,
                "attention_mask": attention_mask,
                "use_cache": True,
                "pn_past_key_values": pn_past_key_values,
            }
        
        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            past_key_values=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=False,
            pn_past_key_values=None, # PN cache
            return_dict=True,
        ):
            embed_feat = self.get_input_embeddings()(input_ids)  # [B, S, D]

            outputs = self.model(
                inputs_embeds=embed_feat,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            feat = outputs.last_hidden_state.detach()  # [B, S, D]
            
            # inference stage
            noise_dict = self.pi_noise(
                embed_feat=embed_feat,
                pn_past_key_values=pn_past_key_values,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )
            if feat.shape[1] == 1:
                feat_noised = noise_dict['noise'] + feat
            else:
                feat_noised = feat
                feat_noised[:, -1, :] = feat[:, -1, :] + noise_dict['noise'][:, -1, :]
            logits = self.lm_head(feat_noised)  # [B, S, V]

            logits_original = self.lm_head(feat)  # [B, S, V]
            entropy_orig = calculate_entropy(logits_original)
            records['entropy_original'].append(entropy_orig)
            entropy_pn = calculate_entropy(logits)
            records['entropy_pn'].append(entropy_pn)
            records['logits_original'].append(logits_original.detach().cpu().float().numpy())
            records['logits_pn'].append(logits.detach().cpu().float().numpy())
            records['feat'].append(feat.detach().cpu().float().numpy())
            records['noise'].append(noise_dict['noise'].detach().cpu().float().numpy())
            # print(f"Logits entropy: {entropy_orig - entropy_pn}, with shape {logits.shape}")

            out = CasualLMWithPNOutput(
                loss=None,
                logits=logits,
                past_key_values=outputs.past_key_values,
                attentions=outputs.attentions,
                pn_past_key_values=noise_dict['pn_past_key_values'],
            )
            return out

    config = AutoConfig.from_pretrained(model_name)
    config.pn = {"d_model": config.hidden_size, **pn_config}
    instance = ModelPiNoise.from_pretrained(
        model_name,
        config=config,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    instance.gradient_checkpointing_enable()
    return instance


def calculate_entropy(logits: torch.Tensor) -> float:
    # logits shape: [batch_size, seq_length, vocab_size]
    probabilities = torch.softmax(logits, dim=-1)  # Convert logits to probabilities
    log_probabilities = torch.log(probabilities + 1e-12)  # Avoid log(0) by adding a small constant
    entropy = -torch.sum(probabilities * log_probabilities, dim=-1)  # Entropy calculation
    mean_entropy = entropy.mean().item()  # Average over batch and sequence length
    return mean_entropy






from src import utils
utils.set_random_seed(42)
import torch
from src.dataset_load import Dataload
from transformers import AutoTokenizer
import os
from tqdm import tqdm 


llm_name = "meta-llama/Llama-3.1-8B-Instruct"
dataset_name = "abisee/cnn_dailymail"
output_length = 100
data_idx = 84
device = 'cuda'

dataload = Dataload(
    dataset_name=dataset_name,
    llm_name=llm_name,
    batch_size=1,
    logger_path='temp.log',
)
dataloader = dataload.validation_dataloader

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

dataloader_iter = iter(dataloader)
for i in range(data_idx+1):
    batch = next(dataloader_iter)
# def fn_single(batch):
if True:
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    label_texts = batch['label_texts']

    start = int(attention_mask.sum().item())
    prompt_text = dataload.tokenizer.decode(input_ids[0, :start].detach().cpu().tolist(), skip_special_tokens=True).strip()

    with open('causality.txt', 'w', encoding='utf-8') as f:
        f.write("######## PROMPT ########\n")
        f.write(prompt_text + "\n\n")
        f.write("######## LABELS ########\n")
        if isinstance(label_texts, (list, tuple)):
            for j, lt in enumerate(label_texts):
                f.write(f"[{j}] {lt}\n")
        else:
            f.write(str(label_texts) + "\n")
        f.write("\n")

        f.write("######## PN Prediction (do_sample=True, n=3) ########\n")
        with torch.inference_mode():
            outputs = pi_noise.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=output_length,
                pad_token_id=dataload.tokenizer.pad_token_id,
                eos_token_id=dataload.tokenizer.eos_token_id,
                do_sample=False,
            )
            gen_ids = outputs[0, start:].detach().cpu().tolist()
            pred_text = dataload.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            f.write(f"[sample]\n{pred_text}\n\n")

    # mean entropy
    mean_entropy = np.mean(records['entropy_original'][1:])
    print(f"Mean original entropy: {mean_entropy}")
    mean_entropy_pn = np.mean(records['entropy_pn'][1:])
    print(f"Mean PN entropy: {mean_entropy_pn}")
    delta = np.mean(records['entropy_original'][-1]) - np.mean(records['entropy_pn'][-1])
    print(f"Delta entropy (original - pn): {delta}")

    import pickle
    pickle.dump(records, open('causality_records.pkl', 'wb'))

    # return (mean_entropy, mean_entropy_pn)


# from tqdm import tqdm
# test = []
# for batch in tqdm(dataloader, desc=f"Processing {dataset_name} with {llm_name}", total=len(dataloader), leave=False, disable=False):
#     entropy_original, entropy_pn = fn_single(batch)
#     test.append(entropy_original - entropy_pn)

# # 最大的test和idx
# max_delta = max(test)
# max_idx = test.index(max_delta)
# print(f"Max Delta Entropy: {max_delta} at index {max_idx}")
