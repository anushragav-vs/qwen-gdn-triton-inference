# Qwen3.5 GDN Triton Inference

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-red.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/OpenAI-Triton-green.svg)](https://github.com/triton-lang/triton)
[![Hackathon](https://img.shields.io/badge/IICPC-Winter_AI_Hackathon-purple.svg)](#)

A low-level GPU inference implementation for **Qwen3.5-0.8B**, combining custom OpenAI Triton kernels with a bucketed CUDA Graph backbone. Built for **IICPC Winter AI Hackathon — Track 2: GPU Inference Optimisation**.

The model architecture contains **18 Gated DeltaNet linear-attention layers** and **6 GQA layers**. This project replaces the performance-critical decode and prefill paths with fused kernels, then eliminates launch overhead with CUDA Graph capture across batch-size buckets.

---

## Highlights

- Custom Triton kernels for Conv1D prefill/decode, gated RMSNorm, GDN decode/prefill, and GQA decode
- FP16 Tensor-Core GDN prefill using a **2-level, 4×8 block WY solver**
- Bucketed CUDA Graph decode for batch sizes `1, 2, 4, 8, 16, 32, 64`
- Fused HBM-efficient GDN prefill preparation and chunk state propagation
- Mixed BF16/FP32 state handling for numerical stability
- End-to-end implementation of the 24-layer Qwen3.5-0.8B backbone

---

## NVIDIA Tesla T4 Benchmarks

| Kernel / component | Speedup | Validation |
|---|---:|---:|
| Conv1D Prefill | **20.37×** | 10/10 PASS |
| Gated RMSNorm | **7.67×** | 16/16 PASS |
| Conv1D Decode | **6.10×** | 11/11 PASS |
| GDN Decode | **4.86× geomean / 6.67× at B=1** | 11/11 PASS |
| GDN Prefill | **1.37× geomean / 1.49× at 1×16384** | 10/10 PASS |
| End-to-End Backbone | **1.84× geomean / 4.92× at batch 1** | 39.19 ms → **7.96 ms** |

### Numerical Agreement

- **Top-1 agreement:** 99.07%
- **KL divergence:** `7.84e-4`

GDN prefill uses FP16 Tensor-Core matrix operations with a 2-level 4×8 block WY solver to reduce sequential state-update work while maintaining output agreement.

---

## Architecture

The complete model implementation is concentrated in [`solution.py`](./solution.py).

### Kernels

- **Gated RMSNorm** — normalizes and applies the learned gate in a fused Triton row kernel
- **Conv1D Decode** — shifts the per-channel convolution state and evaluates the current token
- **Conv1D Prefill** — computes causal Conv1D outputs, stores the final Conv1D state, and updates the cache
- **GDN Decode** — performs the single-token DeltaNet recurrent update with normalized Q/K and learned gates
- **GDN Prefill** — prepares chunk-local Q/K/V tensors, solves the block WY system, propagates recurrent state across chunks, and produces chunk outputs
- **GQA Decode** — writes K/V cache entries and performs online softmax attention for grouped-query heads
- **RMSNorm (zero-centered weights)** — supports the model's weighted RMSNorm formulation

### End-to-End Backbone

`Backbone` loads model weights, constructs GDN and GQA layer metadata, initializes Conv1D/SSM/K/V caches, and dispatches optimized kernels through a `Slots` interface.

- **Prefill:** processes the complete prompt, fills Conv1D and SSM states, and populates GQA KV caches
- **Decode:** captures one-token forward passes in CUDA Graphs bucketed by batch size
- **Graph replay:** updates static input IDs and position buffers, then replays the matching graph
- **Cache management:** retains Conv1D, SSM, and KV state between decode steps

The 24-layer loop applies an attention or linear-attention block followed by a gated MLP residual block for every model layer.

### CUDA Graph Strategy

The decode path preallocates static tensors and is captured once per supported batch-size bucket: `1, 2, 4, 8, 16, 32, 64`. The graph pool is shared across captures, and cache tensors are restored after graph capture setup.

---

## Design Notes

Detailed design PDFs for each optimization component:

1. [GDN Prefill Design](./docs/gdn_prefill.pdf)
2. [GDN Decode Design](./docs/gdn_decode.pdf)
3. [Conv1D Prefill Design](./docs/conv1d_prefill.pdf)
4. [Conv1D Decode Design](./docs/conv1d_decode.pdf)
5. [Gated RMSNorm Design](./docs/gated_rmsnorm.pdf)
6. [Backbone Design](./docs/backbone.pdf)

> The PDF files are stored in [`docs/`](./docs/); links resolve directly to each design document.

---

## Repository Layout

```text
README.md                Project documentation and benchmark summary
solution.py              End-to-end backbone and custom Triton kernels
docs/
  backbone.pdf           CUDA Graph and end-to-end backbone design
  conv1d_decode.pdf      Conv1D decode kernel design
  conv1d_prefill.pdf     Conv1D prefill kernel design
  gated_rmsnorm.pdf      Gated RMSNorm kernel design
  gdn_decode.pdf         GDN decode kernel design
  gdn_prefill.pdf        GDN prefill / block WY design
```

---

## Requirements

- NVIDIA GPU with CUDA support (benchmarked on NVIDIA Tesla T4)
- PyTorch with CUDA
- OpenAI Triton
- The benchmark harness packages `gdnbench` and model dimensions/configuration

---

## Usage

`solution.py` is designed as a benchmark submission module. The primary integration points are:

- `gated_rmsnorm(...)`
- `conv1d_prefill(...)` / `conv1d_decode(...)`
- `gdn_prefill(...)` / `gdn_decode(...)`
- `Backbone(weights, dims)`
- `Backbone.prefill(...)`
- `Backbone.decode(...)`

Example decode flow:

```python
backbone = Backbone(weights, dims)

# Populate prompt and cache state
logits = backbone.prefill(input_ids, max_len=max_len)

# One token per decode step
next_logits = backbone.decode(next_token_ids)
```

Benchmark commands are determined by the `gdnbench` runner supplied by the hackathon environment.

---

## Project Context

Developed for the **IICPC Winter AI Hackathon**, Track 2: GPU Inference Optimisation. The implementation targets kernel-level speedups, end-to-end latency reduction, CUDA Graph decode throughput, and numerical fidelity against the reference implementation.

## Author

**Anush Ragav V S**

- [GitHub](https://github.com/anushragav-vs)
- [LinkedIn](https://www.linkedin.com/in/anush-ragav-v-s-a90777415)
