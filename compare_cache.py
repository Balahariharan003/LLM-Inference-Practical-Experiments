
import os
import time

os.environ["HF_HOME"] = r"D:\LLM_Models"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("Device:", device)

    # Load tokenizer and model only once
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype
    ).to(device)

    model.eval()

    print("Model loaded successfully!")

    # Same prompt for both experiments
    messages = [
        {
            "role": "user",
            "content": "Explain how a Transformer works."
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(device)

    max_tokens = 100

    def run_generation(cache_status):

        if device == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                use_cache=cache_status
            )

        if device == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = outputs[0, prompt_length:]

        response = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        elapsed_time = end_time - start_time

        print("\nGenerated response:")
        print(response)

        print("\nGenerated tokens:", len(new_tokens))
        print("Generation time:", round(elapsed_time, 3), "seconds")

        return elapsed_time

    print("\n========== TEST A: CACHE ON ==========")
    time_cache_on = run_generation(True)

    print("\n========== TEST B: CACHE OFF ==========")
    time_cache_off = run_generation(False)

    print("\n========== COMPARISON ==========")
    print("Cache ON :", round(time_cache_on, 3), "seconds")
    print("Cache OFF:", round(time_cache_off, 3), "seconds")

    if time_cache_on < time_cache_off:
        print("\nCache ON was faster in this run.")
    else:
        print("\nCache OFF was faster in this run.")

    print("\nExperiment completed!")


if __name__ == "__main__":
    main()
