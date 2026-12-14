# LLM Inference – Practical Experiments

Hands-on exploration of **Large Language Model (LLM) inference** using PyTorch and Hugging Face Transformers.

This repository focuses on understanding how pretrained LLMs generate text, how KV Cache improves inference performance, and how Key and Value tensors are stored and reused during token generation.

## Model Details

| Property | Details |
|---|---|
| Model | Qwen2.5-0.5B-Instruct |
| Framework | PyTorch |
| Model Library | Hugging Face Transformers |
| Hardware | NVIDIA GeForce GTX 1650 |
| GPU Memory | 4 GB |
| Execution | CUDA |

## Experiments

### Experiment 1 – Loading an LLM and Text Generation

**Objective:** Load a pretrained LLM and generate text using a custom prompt.

- Loaded the Qwen2.5-0.5B-Instruct model and tokenizer.
- Used GPU acceleration with FP16 precision.
- Converted prompts into token IDs.
- Generated responses using `model.generate()`.
- Decoded generated token IDs into readable text.

**Outcome:** Successfully loaded the pretrained model and generated text locally.

### Experiment 2 – KV Cache ON vs OFF

**Objective:** Compare LLM generation performance with KV Cache enabled and disabled.

- Generated 100 tokens with KV Cache enabled.
- Generated 100 tokens with KV Cache disabled.
- Measured generation time using `time.perf_counter()`.
- Compared the execution times.

**Observed Results:**

| Configuration | Tokens Generated | Time |
|---|---:|---:|
| KV Cache ON | 100 | 4.758 seconds |
| KV Cache OFF | 100 | 27.432 seconds |

**Observation:** KV Cache ON was approximately **5.76× faster** in this particular experiment.

### Experiment 3 – KV Cache Inspection and Growth

**Objective:** Inspect Key and Value tensors and understand how the KV Cache grows during decoding.

- Extracted the cache from the model output.
- Inspected the `DynamicCache` object.
- Examined Key and Value tensor shapes.
- Observed the number of Transformer layers.
- Processed an additional token using the existing cache.

**Observed Results:**

| Property | Value |
|---|---|
| Cache Type | DynamicCache |
| Transformer Layers | 24 |
| Key Tensor Shape | `[1, 2, 37, 64]` |
| Value Tensor Shape | `[1, 2, 37, 64]` |
| Initial Cache Length | 37 |
| Updated Cache Length | 38 |

**Observation:** The cache sequence length increased from 37 to 38 after processing one additional token.

## Project Structure

```text
LLM_Practical/
│
├── run_model.py
├── compare_cache.py
├── inspect_kv_cache.py
├── cache_growth.py
│
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- CUDA
- Qwen2.5-0.5B-Instruct

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd LLM_Practical
```

### 2. Create a virtual environment

```bash
python -m venv llm_venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\llm_venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install torch transformers accelerate
```

Install a PyTorch build compatible with your CUDA environment if GPU acceleration is required.

### 5. Run the experiments

```bash
python run_model.py
```

```bash
python compare_cache.py
```

```bash
python inspect_kv_cache.py
```

```bash
python cache_growth.py
```

The pretrained model will be downloaded from Hugging Face on the first run. Sufficient disk space and internet access are required.

## Key Learning Outcomes

- Understanding the LLM inference workflow.
- Loading and running pretrained language models locally.
- Understanding the Prefill and Decode phases.
- Understanding the purpose of Key, Query, and Value tensors.
- Learning how KV Cache is created and reused.
- Observing the impact of KV Cache on generation performance.
- Inspecting tensor dimensions and cache sequence length.

## Conclusion

These experiments provide practical experience with LLM inference, from loading a pretrained model to understanding KV Cache creation, reuse, and performance benefits during autoregressive text generation.

**Learning by implementing and observing how LLM inference works internally.**