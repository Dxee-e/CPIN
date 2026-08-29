#!/bin/bash


# train eval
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

all_train_mode=(
    "nomu"
    "nostd"
)

export TQDM_SLOW=1

# train pn
for dataset_name in "${all_dataset_name[@]}"; do
    for model_name in "${all_model_name[@]}"; do
        for train_mode in "${all_train_mode[@]}"; do
            python -m src.train_pn --config configs/ablation/${dataset_name}/train_pn_${model_name}_${train_mode}.yaml 2>&1 | tee logs/ablation/${dataset_name}_train_pn_${model_name}_${train_mode}.log && \
            python -m src.eval_pn --config configs/ablation/${dataset_name}/train_pn_${model_name}_${train_mode}.yaml 2>&1 | tee logs/ablation/${dataset_name}_eval_pn_${model_name}_${train_mode}.log
        done
    done
done

