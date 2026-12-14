
import os

os.environ["HF_HOME"] = r"D:\LLM_Models"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("Device:", device)

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=dtype
).to(device)

model.eval()

# Prepare a short prompt
messages = [
    {"role": "user", "content": "Explain KV cache in one sentence."}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True
).to(device)

# Run the model and request KV cache
with torch.inference_mode():
    outputs = model(**inputs, use_cache=True)

# Inspect the cache
cache = outputs.past_key_values

print("\n========== KV CACHE INSPECTION ==========")

print("Cache type:", type(cache))
print("Number of transformer layers:", len(cache))

# Inspect the first layer using DynamicCache attributes
key = cache.layers[0].keys
value = cache.layers[0].values

print("\nFirst layer:")
print("Key shape:", key.shape)
print("Value shape:", value.shape)

print("Cached sequence length:", cache.get_seq_length())
print("Prompt token count:", inputs["input_ids"].shape[1])
