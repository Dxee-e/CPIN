from dataclasses import dataclass
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch
from torch import nn, Tensor
from typing import Optional, Any, Dict, Tuple, Literal
import torch.nn.functional as F
from icecream import ic
from transformers.cache_utils import DynamicCache, Cache

class PNModule(nn.Module):
    def __init__(
        self,
        d_model: int,
        entangled_base: int = 256,
    ):
        super().__init__()

        self.d_model = d_model
        self.entangled_base = entangled_base

        self.mlp_noise = nn.Linear(self.d_model, self.d_model * 2)  # mu and std

        self.noise_map = nn.Linear(self.entangled_base, self.d_model)

    def forward(self, embed_feat: Tensor) -> Tensor:
        B, S, D = embed_feat.shape
        device = embed_feat.device
        dtype = embed_feat.dtype

        mu, std = self.mlp_noise(embed_feat).chunk(2, dim=-1)
        std = std.abs()

        noise = torch.randn((B, S, self.entangled_base), device=device, dtype=dtype)
        noise = self.noise_map(noise)
        noise = noise * std + mu
        
        return noise
    

def get_instance_of_cls_model_pi_noise(
    model_name: str, 
    device: str, 
    pn_config: Dict[str, Any], 
    task_type: Literal["classification", "generation"], 
    kl_loss_alpha: float = 0.1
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

            if task_type == "classification":
                self.enable_kl_loss = True
                self.kl_loss_alpha = kl_loss_alpha
            else:
                self.enable_kl_loss = False

        def prepare_inputs_for_generation(
                self,
                input_ids,
                past_key_values=None,
                attention_mask=None,
                **kwargs,
            ):
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                input_ids = input_ids[:, -1:]

            return {
                "input_ids": input_ids,
                "past_key_values": past_key_values,
                "attention_mask": attention_mask,
                "use_cache": True,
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
            
            # train stage
            if labels is not None:
                noise = self.pi_noise(feat)
                feat_noised = noise + feat
                logits = self.lm_head(feat_noised)  # [B, S, V]

                # CE Loss
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = self.loss_fn(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1)
                )
                # KL Loss
                if self.enable_kl_loss:
                    logits_original = self.lm_head(feat)  # [B, S, V]
                    log_p_noised = F.log_softmax(logits, dim=-1)
                    p_original = F.softmax(logits_original, dim=-1)
                    kl_loss = F.kl_div(
                        log_p_noised.view(-1, log_p_noised.size(-1)),
                        p_original.view(-1, p_original.size(-1)),
                        reduction="batchmean"
                    )
                    loss = loss + kl_loss * (loss / kl_loss).detach() * self.kl_loss_alpha

                out = CausalLMOutputWithPast(
                    loss=loss,
                    logits=None,
                    past_key_values=None,
                    attentions=None,
                )
                return out

            # inference stage
            noise = self.pi_noise(feat)
            feat_noised = noise + feat
            logits = self.lm_head(feat_noised)  # [B, S, V]

            out = CausalLMOutputWithPast(
                loss=None,
                logits=logits,
                past_key_values=outputs.past_key_values,
                attentions=outputs.attentions,
            )
            return out

    config = AutoConfig.from_pretrained(model_name)
    config.pn = {"d_model": config.hidden_size, **pn_config}
    instance = ModelPiNoise.from_pretrained(
        model_name,
        config=config,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    instance.gradient_checkpointing_enable()
    return instance


if __name__ == "__main__":
    # debug test
    import os
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    text = """Analysis the sentiment of the following sentence.\nSentence: "I love programming and solving problems!"\nAnswer: """
    label = "Positive"
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    label_ids = tokenizer(label, return_tensors="pt")["input_ids"]

    full_input_ids = torch.cat([input_ids, label_ids], dim=1)
    model = get_instance_of_cls_model_pi_noise(
        model_name="meta-llama/Llama-3.1-8B-Instruct",
        device="cuda",
        pn_config={},
    )
    print(model)
    print("number of params:", sum(p.numel() for p in model.pi_noise.parameters()) / 1e6, "M")

    # test train
    attention_mask = torch.ones_like(full_input_ids).bool()
    attention_mask[0, :2] = 0  # mask the last token of prompt
    outputs = model(
        input_ids=full_input_ids.to(model.device),
        labels=full_input_ids.to(model.device),
        attention_mask=attention_mask.to(model.device),
    )
    print(outputs.loss)
    import time
    time.sleep(10)

    # test generate
    model.generate(full_input_ids.to(model.device), max_new_tokens=16, do_sample=False)

    if torch.cuda.is_available():
        print(torch.cuda.memory_allocated() / 1024**3)