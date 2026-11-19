#!/usr/bin/env bash
# Build the three CUDA extensions required by EvoGauss.
#
#   model/head/localagg_react        -> pip package `local_aggregate_react`
#   model/encoder/gaussian_encoder/ops -> `deformable_aggregation_ext`
#   model/head/react_render_ops      -> `_C`
#
# Run inside an environment that has torch, mmcv, mmsegmentation and nvcc
# (CUDA_HOME must point at the CUDA toolkit used to build PyTorch).
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

echo "[1/3] local_aggregate_react (pip install)"
"$PYTHON" -m pip install --no-build-isolation "$PROJECT/model/head/localagg_react"

echo "[2/3] deformable_aggregation_ext (in-place)"
(cd "$PROJECT/model/encoder/gaussian_encoder/ops" && "$PYTHON" setup.py build_ext --inplace)

echo "[3/3] react_render_ops._C (in-place)"
(cd "$PROJECT/model/head/react_render_ops" && "$PYTHON" setup.py build_ext --inplace)

echo
echo "Checking imports..."
cd "$PROJECT"
"$PYTHON" - <<'PY'
import torch

import local_aggregate_react
from model.encoder.gaussian_encoder.ops import deformable_aggregation_ext
from model.head.react_render_ops import _C

print('CUDA extensions import OK (torch.cuda.is_available() = %s)' %
      torch.cuda.is_available())
PY
