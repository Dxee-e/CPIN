#!/bin/bash

all_dataset_name=(
    "sst2"
    "mnli"
    "agnews"
    "mrpc"
    "squadv2"
    "writingprompts"
    "xsum"
    "cnndailymail"
)

all_model_name=(
    "llama"
    "qwen"
    "mistral"
)

export TQDM_SLOW=1

# eval original
for dataset_name in "${all_dataset_name[@]}"; do
    for model_name in "${all_model_name[@]}"; do
        python -m src.eval_original --config configs/basic/${dataset_name}/eval_original_${model_name}.yaml 2>&1 | tee logs/basic/${dataset_name}_eval_original_${model_name}.log
    done
done

# train pn
for dataset_name in "${all_dataset_name[@]}"; do
    for model_name in "${all_model_name[@]}"; do
        python -m src.train_pn --config configs/basic/${dataset_name}/train_pn_${model_name}.yaml 2>&1 | tee logs/basic/${dataset_name}_train_pn_${model_name}.log && \
        python -m src.eval_pn --config configs/basic/${dataset_name}/train_pn_${model_name}.yaml 2>&1 | tee logs/basic/${dataset_name}_eval_pn_${model_name}.log
    done
done

