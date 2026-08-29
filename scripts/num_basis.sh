#!/bin/bash



# train eval
all_dataset_name=(
    # "sst2"
    # "mnli"
    "agnews"
    "mrpc"
    "squadv2"
    # "writingprompts"
    # "xsum"
    # "cnndailymail"
)

all_model_name=(
    "llama"
    "qwen"
    "mistral"
)

all_num_basis=(
    "16"
    "128"
    "512"
    "1024"
)

export TQDM_SLOW=1

# train pn
for dataset_name in "${all_dataset_name[@]}"; do
    for model_name in "${all_model_name[@]}"; do
        for num_basis in "${all_num_basis[@]}"; do
            python -m src.train_pn --config configs/num_basis/${num_basis}/${dataset_name}/train_pn_${model_name}.yaml 2>&1 | tee logs/num_basis/${num_basis}/${dataset_name}_train_pn_${model_name}.log && \
            python -m src.eval_pn --config configs/num_basis/${num_basis}/${dataset_name}/train_pn_${model_name}.yaml 2>&1 | tee logs/num_basis/${num_basis}/${dataset_name}_eval_pn_${model_name}.log
        done
    done
done

