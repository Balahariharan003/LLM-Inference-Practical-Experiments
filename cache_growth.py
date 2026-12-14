
import os

os.environ["HF_HOME"] = r"D:\LLM_Models"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=dtype
).to(device)

model.eval()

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

with torch.inference_mode():

    # Step 1: Process the complete prompt (Prefill)
    outputs = model(**inputs, use_cache=True)

    cache = outputs.past_key_values

    print("Before adding a token:")
    print("Cache length:", cache.get_seq_length())

    # Step 2: Select the next token
    next_token = outputs.logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True
    )

    # Step 3: Process only the new token using the existing cache
    attention_mask = torch.ones(
        (1, cache.get_seq_length() + 1),
        dtype=torch.long,
        device=device
    )

    next_outputs = model(
        input_ids=next_token,
        past_key_values=cache,
        attention_mask=attention_mask,
        use_cache=True
    )

    updated_cache = next_outputs.past_key_values

    print("\nAfter adding one token:")
    print("Cache length:", updated_cache.get_seq_length())
