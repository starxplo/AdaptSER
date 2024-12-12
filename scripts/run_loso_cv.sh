#!/bin/bash
# Run leave-one-session-out cross validation on IEMOCAP
# Usage: bash scripts/run_loso_cv.sh [config]

CONFIG=${1:-configs/iemocap_4class.yaml}
RESULTS_DIR=results/loso_$(date +%Y%m%d_%H%M%S)
mkdir -p $RESULTS_DIR

echo "Running LOSO CV with config: $CONFIG"
echo "Results will be saved to: $RESULTS_DIR"

UAS=()
for sess in 1 2 3 4 5; do
    echo ""
    echo "===== Session $sess (test) ====="
    python train.py --config $CONFIG --session $sess 2>&1 | tee $RESULTS_DIR/sess${sess}.log
    # Extract best UA from log
    UA=$(grep "Best validation UA" $RESULTS_DIR/sess${sess}.log | tail -1 | awk '{print $NF}')
    UAS+=($UA)
    echo "Session $sess best UA: $UA"
done

# Compute average
python3 -c "
import sys
uas = [float(x) for x in '${UAS[@]}'.split()]
print(f'UA per session: {uas}')
print(f'Mean UA: {sum(uas)/len(uas):.4f}')
" | tee $RESULTS_DIR/summary.txt
