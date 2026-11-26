#!/usr/bin/env bash
# One-time setup on the AWS GPU instance (Deep Learning OSS Nvidia Driver AMI GPU PyTorch, Ubuntu 22.04).
# The AMI already has CUDA, PyTorch and numpy: we do NOT touch them; only missing libraries are installed (~1 min).
set -euo pipefail
cd "$(dirname "$0")/../.."                       # package root (holds code/, rev3/, rev4/, daily_dataset/, inputs/)
if [ -f /opt/pytorch/bin/activate ]; then set +u; source /opt/pytorch/bin/activate; set -u; fi
if command -v conda >/dev/null 2>&1 && conda env list | grep -q "^pytorch "; then set +u; source activate pytorch || true; set -u; fi
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count())"
need=""
python -c "import pandas" 2>/dev/null || need="$need pandas"
python -c "import scipy" 2>/dev/null || need="$need scipy"
python -c "import pyarrow" 2>/dev/null || need="$need pyarrow"
python -c "import lightgbm" 2>/dev/null || need="$need lightgbm"
if [ -n "$need" ]; then echo "installing:$need"; python -m pip install --quiet $need; fi
python - <<'PY'
import sys; sys.path.insert(0, "rev4/code")
import numpy, pandas, torch
import bench_stage1, run_v2  # import check only
print("numpy", numpy.__version__, "pandas", pandas.__version__, "torch", torch.__version__)
print("imports ok")
PY
echo "setup done"
