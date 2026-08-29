#!/bin/bash

#!/bin/bash



# ------------------ fix 
export TQDM_SLOW=1
# python -m src.train_pn --config configs/basic/writingprompts/train_pn_mistral.yaml 2>&1 | tee logs/basic/writingprompts_train_pn_mistral.log
# python -m src.eval_pn --config configs/basic/writingprompts/train_pn_mistral.yaml 2>&1 | tee logs/basic/writingprompts_eval_pn_mistral.log


python calculate_entropy.py 2>&1 | tee calculate_entropy.log

# ------------------ random ------------------
./scripts/random.sh


# ------------------ num basis ------------------
./scripts/num_basis.sh