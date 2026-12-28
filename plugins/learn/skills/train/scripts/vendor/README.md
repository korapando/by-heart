# Vendored llama.cpp sources

Pinned copies of llama.cpp's LoRA converter (`convert_lora_to_gguf.py`), its `conversion/` package
and `gguf-py`, base revision `a94d563ed801d1da1b8c2432946de07d0231bb3d`, MIT license
(`LICENSE` for the converter, `gguf-py/LICENSE` for `gguf-py`). Two passages in
`gguf-py/gguf/vocab.py` come from Hugging Face Transformers, as marked there, under the Apache
License 2.0 (`LICENSE-transformers`). `prepare_adapter.py` mounts this folder read-only into the converter container.

The one local change is in `conversion/qwen.py` (+7/-8): the V-head reorder is expressed as indexing
one original axis, which the converter's existing `LoraTorchTensor.__getitem__` already handles, so a
low-rank adapter converts without merging base weights. For an input permutation P and output
permutation Q, `(W + sBA)P = WP + sB(AP)` and `Q(W + sBA) = QW + s(QB)A`. It is an upstream
candidate, not an upstream submission. `gguf-py`'s tests, examples and scripts are not included.
