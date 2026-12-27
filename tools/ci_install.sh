#!/usr/bin/env bash
# Install the pinned dependencies with CPU-only torch and build the C++ extension.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

torch_pin="$(grep '^torch==' requirements.txt)"
python -m pip install "${torch_pin}" --index-url https://download.pytorch.org/whl/cpu
# The GPU packages in requirements.txt belong to the CUDA build of torch.
grep -vE '^(torch==|nvidia-|cuda-|triton==)' requirements.txt | python -m pip install -r /dev/stdin
python setup.py build_ext --inplace
