# **Multi-Head Causal Self-Convolution Language Model**

A novel conceptual project exploring language modeling using **Multi-Head Causal Self-Convolution with a Dual-Stream (Syntax + Equivalence) architecture**.

## Overview

This repository implements `CausalConvLM`, a new type of sequence model that approaches the typical language modeling objective through a purely convolutional lens in the time dimension. 

Instead of full self-attention ($O(N^2)$), this model learns self-convolution kernels ($O(N \log N)$ during training and prefill via FFT). It features:

- **Dual-Stream Projections:** Each input token is projected into `alpha` (a standard linear projection) and `beta` (an activated linear projection). These two streams interact structurally to provide temporal meaning.

```
x ──► Linear ──────────────────────► alpha  (standard projection)
x ──► Mish ──► Linear ──► SiLU ───► beta   (activated projection)
```
These streams are combined via causal convolution:

```
output[t] = Σ_{τ≤t}  alpha[τ] · beta[t − τ]
```

- **Learnable Exponential Decay (Bias):** The core of the model is `alpha * beta`, where `*` denotes convolution. There exists a time-decay on the convolutional connections that acts as a bias. This decay bias is not necessary for the model to work, but it was explicitly designed to help the model learn syntactic dependencies *faster* at initialization.
- **Group Normalization:** GroupNorm is applied after the inner residual inside the convolutional block (operating over the channel dimension), rather than LayerNorm. The hypothesis is that GroupNorm provides better energy stability across the sequence dimension, though this remains an open empirical question.

## Architecture & Complexity

The primary objective of this architecture **was not to solve Transformer inference expense** But to explore other ways to achieve attention like behavior; and what their inductive bias is and how it affects the model's ability to learn and generate outputs. 
* **Inference decode (Time Domain):** Scales at $O(T)$ per generated token (similar to standard auto-regressive decoding), achieved by caching individual token projections and computing a dot-product over time. It's important to clarify that **time-domain convolution does not see much computational scaling benefits for long sequences**. However, compared to a transformer during inference, the constant factor is twice as small; **`4 * T * Dh`** for transformer and **`2 * T * Dh`** total flops per step for this model.
* **Pretraining & Prefill (Frequency Domain):** Relies on Fast Fourier Transform (FFT) for causal convolutions. **This is specifically where the architecture sees benefits.** For extremely long sequences (e.g., > 2048 tokens), $O(N \log N)$ FFT causal convolutions during training and inference prefill show scaling advantages over standard $O(N^2)$ dense attention.

## Pilot Evaluation

This is a young project and empirical evaluations are minimal at this time. However, a small-scale pilot experiment yielded promising signals:

* **Dataset:** meryyllebr543/lunaris-ultrafineweb-20b-tokenized
* **Size:** 70 Million parameters
* **Training Data:** 7 Billion tokens from UltraFineWeb
* **Vocabulary size:** 65k tokens (Lunaris tokenizer)
* **Validation Loss:** 3.62
* **Hellaswag (zero-shot):** 29.2

For reference, GPT-2 Small (117M parameters) achieves ~28–30 on Hellaswag zero-shot with 10b tokens. CausalConvLM reaches a comparable score at 70M parameters under a completely novel, attention-free architecture; confirming the core hypothesis that multi-head causal convolution is a viable modeling primitive.

These results are preliminary. Thorough scaling analysis and cross-benchmark evaluation are planned.

## Project Layout

```text
.
├── config.py       # TrainConfig dataclass — all hyperparameters
├── model.py        # MultiHeadSelfConv, GatedMLP, RMSNorm, CausalConvLM
├── data.py         # Dataset fetching and tokenization (HuggingFace + clipboard)
├── train.py        # Training loop, gradient estimation, evaluation
├── inference.py    # Interactive CLI generation session
└── main.py         # Entrypoint — ties training and inference together
```



| Parameter | Default | Description |
|-----------|---------|-------------|
| d_model | 128 | Model width |
| num_layers | 1 | Number of conv + MLP blocks |
| num_alpha_heads | 1 | Number of convolution heads |
| max_seq_len | 128 | Context window length |
| use_dataset | False | True → HuggingFace; False → clipboard |
| dataset_name | roneneldan/TinyStories | HuggingFace dataset identifier |


## Usage
```bash
# Python 3.10+ recommended
pip install torch transformers datasets tiktoken
```
You can launch a training session and interactive evaluator immediately by running:

```bash
python main.py
```

Settings like `d_model`, `num_layers`, `dataset`, and learning hyperparameters can all be modified within `config.py`.

## Status

This architecture is an open experiment. Further rigorous analysis into scaling laws, the empirical impact of the Group Normalization strategy, and larger context window efficiency are our next steps.

## Future Work

- Scaling study: Characterize loss scaling laws vs. model size and training tokens to understand where the architecture falls on the efficiency frontier.
- Benchmarking: Evaluate on a broader task suite (ARC, WinoGrande, LAMBADA) to map the architecture's strengths and failure modes.
- Ablations: Quantify the individual contribution of the beta stream, learnable decay, and GroupNorm via controlled ablation studies.
- Decay schedules: Compare learnable decay vs. fixed linear/cosine schedules for long-range dependency capture.
- Kernel optimization: Implement a FlashAttention-style fused kernel for the time-domain dot-product path to reduce memory bandwidth at inference.
- Alternative activations: Explore GELU and SwiGLU for the beta projection in place of Mish + SiLU.
- Longer contexts: Benchmark FFT-path throughput vs. Transformers at sequence lengths of 4K, 8K, 32K tokens — the regime where $O(N \log N)$ scaling is most meaningful.
- Multi-modal extension: Adapt the convolutional architecture for 2D data (image patches + text) to test modality generalization.

#### This work is licensed under the MIT License.
