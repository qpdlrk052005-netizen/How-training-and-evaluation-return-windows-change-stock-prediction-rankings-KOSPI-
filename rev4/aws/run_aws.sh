#!/usr/bin/env bash
# Runs the AWS share of the v2 development experiments with a HARD time budget, then packs the results.
#   bash rev4/aws/run_aws.sh            # default: stop training at 95 minutes
#   DEADLINE_MIN=90 bash rev4/aws/run_aws.sh
# Run inside tmux so a dropped SSH connection does not stop it:  tmux new -s v2 'bash rev4/aws/run_aws.sh'
set -uo pipefail
cd "$(dirname "$0")/../.."
if [ -f /opt/pytorch/bin/activate ]; then set +u; source /opt/pytorch/bin/activate; set -u; fi
if command -v conda >/dev/null 2>&1 && conda env list | grep -q "^pytorch "; then set +u; source activate pytorch || true; set -u; fi
export PYTHONIOENCODING=utf-8
DEADLINE_MIN="${DEADLINE_MIN:-95}"
WORKERS="${WORKERS_PER_GPU:-2}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u rev4/code/run_v2.py --preset aws --deadline-min "$DEADLINE_MIN" --workers-per-gpu "$WORKERS" \
  --speedup 2.5 --pack "$HOME/results_aws.tar.gz" 2>&1 | tee -a "$HOME/run_aws.log"
ls -lh "$HOME/results_aws.tar.gz"
echo "DONE. Download ~/results_aws.tar.gz and ~/run_aws.log, then STOP or TERMINATE the instance."
