#!/bin/bash
# The same_z selection-bias simulations through the TXPipe AnaCal cluster
# stages, with one shear response per radial bin or one for all radial bins:
#
#   ./run_txpipe.sh per_rbin    # config_per_rbin.yml, radial_calibration: true
#   ./run_txpipe.sh all_rbin    # config_all_rbin.yml, radial_calibration: false
#
#   TXPIPE_DIR  TXPipe checkout with the AnaCal cluster stages (required)
#   OUT         output folder (default ./output); results go to $OUT/<mode>
#
# The inputs are the pre-built catalogs of pipeline.yml
# (../build_txpipe_inputs.py --case same_z).
set -e
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=${1:?usage: run_txpipe.sh per_rbin|all_rbin}
case $MODE in
    per_rbin|all_rbin) ;;
    *) echo "unknown mode $MODE: use per_rbin or all_rbin" >&2; exit 1 ;;
esac
: "${TXPIPE_DIR:?set TXPIPE_DIR to the TXPipe checkout}"
OUT=${OUT:-$T/output}
mkdir -p "$OUT/$MODE"
OUT=$(cd "$OUT" && pwd)

cd "$TXPIPE_DIR"
export PYTHONPATH=$PWD:$PYTHONPATH OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
ceci "$T/pipeline.yml" \
    config="$T/config_$MODE.yml" \
    output_dir="$OUT/$MODE" \
    log_dir="$OUT/$MODE/logs" \
    pipeline_log="$OUT/$MODE/log.txt"
