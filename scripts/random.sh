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

export TQDM_SLOW=1

# train pn
for dataset_name in "${all_dataset_name[@]}"; do
    for model_name in "${all_model_name[@]}"; do
        python -m src.eval_pn_random --config configs/random/${dataset_name}/train_pn_${model_name}.yaml 2>&1 | tee logs/random/${dataset_name}_eval_pn_${model_name}.log
    done
done

