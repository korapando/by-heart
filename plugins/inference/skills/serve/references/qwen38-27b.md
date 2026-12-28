# Qwen3.8-27B: measurements of an earlier setup

Measured on August 14, 2026, on one RTX 5090 (32 GB), with the plain Q6_K file
(22.884 GB), one 262144-token slot, a Q8 K/V cache and the F16 projector on CPU:

| | |
|---|---|
| Needle found after | 249,956 prompt tokens |
| Prefill | 1,292.15 tokens/s |
| Decode, long prompt | 32.78 tokens/s |
| Decode, short prompt | about 61 tokens/s |
| Total for the needle run | 194.35 s |
| A 64x64 image, projector on CPU | 0.260 s |
| A 64x64 image, projector on GPU | 0.233 s |

With the projector on CPU, Q6 weights and a Q8 K/V cache at the model's native
context fit into the card's 32 GB. Batch size was 512, microbatch 128.

**These numbers are not for the recipe in this repository.** It serves another
file, UD Q6_K, and has not been run live in its present form. Four slots and
overrides have not been measured either. The scripts and raw results of this
measurement are not part of the repository.

The recipe's checksums were read from the Hugging Face revision's metadata on
October 13, 2026. Never pair a file from one revision with the checksums of another.

Settings and tokenizer calls for llama.cpp are in
[`scripts/engines/llamacpp.py`](../scripts/engines/llamacpp.py);
[`scripts/engines/__init__.py`](../scripts/engines/__init__.py) selects that module.
