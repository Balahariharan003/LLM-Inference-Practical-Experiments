import os

# Store Hugging Face downloads and cache files on the D: drive.
# Set this before importing transformers or huggingface_hub.
os.environ["HF_HOME"] = r"D:\LLM_Models"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {device}")
    print(f"Hugging Face cache: {os.environ['HF_HOME']}")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype
    ).to(device)

    model.eval()
    print("Model loaded successfully!")

    messages = [
        {
            "role": "user",
            "content": "Explain how a Transformer works in simple terms."
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(device)

    print("\nGenerating response...")
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=500,
            do_sample=False,
            use_cache=True
        )

    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, prompt_length:]

    print("\nLLM response:")
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
