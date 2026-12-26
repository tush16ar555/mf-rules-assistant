#!/bin/sh
# Download the two SEBI PDFs and the two models (about 1.6 GB in total).
set -e
mkdir -p data/pdf models
get() { [ -f "$2" ] || { curl -fL "$1" -o "$2.part" && mv "$2.part" "$2"; }; }
get https://www.sebi.gov.in/sebi_data/attachdocs/mar-2026/1774024028162.pdf data/pdf/master_circular_2026-03-20.pdf
get https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792659909505.pdf data/pdf/regulations_2026-10-10.pdf
get https://huggingface.co/ggml-org/embeddinggemma-300m-qat-q8_0-GGUF/resolve/main/embeddinggemma-300m-qat-Q8_0.gguf models/search.gguf
get https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf models/answer.gguf
