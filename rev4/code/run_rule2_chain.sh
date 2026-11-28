#!/usr/bin/env bash
# 2026-11-27 rule change chain (V2_DEV_RUN_KO.md 21:26 / 21:50 rows). Deadline from the user: all training before
# 2026-11-28 20:00.
#  1. let Mamba finish its 2018 fold under the old rule, then stop the Mamba runner
#  2. score the 7 finished models under the old rule  -> rev4/results/v2_dev_legacy_epoch1/
#  3. move every cell-fold that kept epoch-1 weights  -> rev4/results/bench/oof_v2_legacy_epoch1/  (not deleted)
#  4. retrain those cell-folds, then the rest of Mamba (cc 2019-2021, all of oc), all with --min-best-epoch 2
#     (Mamba folds 2016-2018 that did not keep epoch-1 weights are identical under the new rule, so they stay)
#  5. score again                                     -> rev4/results/v2_dev_preview/
set -u
cd "$(dirname "$0")/../.."
L=rev4/results/bench/oof_v2/_runner_logs/laptop_runner.log
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
quiet() { grep -v "로그인\|RuntimeWarning\|nanmean(np.array"; }

until [ -f rev4/results/bench/oof_v2/mamba/k2018_s2.npz ]; do sleep 20; done
sleep 5
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_v2.py|bench_stage1.py' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
sleep 5
echo "[runner] $(date +%H:%M:%S) stopped the Mamba runner after k2018_s2 (old rule for Mamba 2016-2018); rule change follows" >> $L
echo "STEP1 old-rule scoring $(date +%H:%M)"
$PY -u -X utf8 rev4/code/r4_v2_dev_eval.py --allow-missing --no-qlib --out rev4/results/v2_dev_legacy_epoch1 2>&1 | quiet | tail -2
echo "STEP2 move $(date +%H:%M)"
OUT=$($PY -X utf8 rev4/code/rerun_epoch1.py --move)
echo "$OUT"
CELLS=$(echo "$OUT" | grep '^CELLS ' | cut -d' ' -f2 | tr ',' '\n' | grep -v '^mamba' | paste -sd, -)
CELLS="${CELLS:+$CELLS,}mamba,mamba__oc"
echo "[runner] $(date +%H:%M:%S) rule change (2026-11-27, before B freeze): epoch-1 weights never kept (--min-best-epoch 2); retrain the cell-folds that kept them, then the rest of Mamba; old files in oof_v2_legacy_epoch1/" >> $L
echo "STEP3 train $CELLS $(date +%H:%M)"
$PY -u rev4/code/run_v2.py --preset all --cells "$CELLS" --order given --granularity year --workers-per-gpu 1 --cpu-workers 1 --min-best-epoch 2 >> $L 2>&1
echo "train exit $?"
tail -3 $L
echo "STEP4 scoring $(date +%H:%M)"
$PY -u -X utf8 rev4/code/r4_v2_dev_eval.py --allow-missing --no-qlib --out rev4/results/v2_dev_preview 2>&1 | quiet | tail -2
$PY -X utf8 rev4/code/rerun_epoch1.py | head -2
echo "ALL DONE $(date +%H:%M)"
