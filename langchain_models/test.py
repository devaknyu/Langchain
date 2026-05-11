import langchain

print(langchain.__version__)

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"PyTorch installed: {torch.__file__}")

# Try importing transformers
try:
    from transformers import pipeline
    print("Transformers imported successfully!")
except Exception as e:
    print(f"Transformers import error: {e}")