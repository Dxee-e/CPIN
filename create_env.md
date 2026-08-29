create virtual environment
uv venv --python 3.10.19

load env
source load_env

torch 2.9.1 + cu128
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 





uv pip install transformers tqdm icecream einops black isort pyyaml datasets matplotlib accelerate evaluate scikit-learn flash-attn setuptools tensorly tensorly-torch bert_score mauve-text protobuf sentencepiece