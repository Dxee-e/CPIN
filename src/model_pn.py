from dataclasses import dataclass
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch
from torch import nn, Tensor
from typing import Optional, Any, Dict, Tuple, Literal
import torch.nn.functional as F
from icecream import ic
from transformers.cache_utils import DynamicCache, Cache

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

            self.enable_kl_loss = True
            self.kl_loss_alpha = kl_loss_alpha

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
            
            # train stage
            if labels is not None:
                noise_dict = self.pi_noise(
                    embed_feat=embed_feat,
                    pn_past_key_values=None,
                    attention_mask=attention_mask,
                    use_cache=use_cache,
                )
                feat_noised = noise_dict['noise'] + feat
                logits = self.lm_head(feat_noised)  # [B, S, V]

                # CE Loss
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = self.loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)),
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

                out = CasualLMWithPNOutput(
                    loss=loss,
                    logits=None,
                    past_key_values=None,
                    attentions=None,
                    pn_past_key_values=None,
                )
                return out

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
        device="auto",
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