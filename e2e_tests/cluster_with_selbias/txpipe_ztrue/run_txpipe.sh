#!/bin/bash
# The z_true selection-bias simulations through the TXPipe AnaCal cluster stages, with one
# shear response per radial bin and with one for all radial bins, then the bias.
#   bash run_txpipe.sh [per_rbin|all_rbin ...]          (image env)
# SIMS: the z_true output of run_selection_sims.py; INPUTS: the folder of shear_catalog.hdf5
# and cluster_catalog.hdf5 from build_txpipe_inputs.py, $SIMS/txpipe (one cluster, default)
# or $SIMS/txpipe_5cl (--nclusters 5); OUT: the TXPipe outputs; TXPIPE_DIR: the TXPipe checkout.
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIMS=${SIMS:-/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/z_true}
INPUTS=${INPUTS:-$SIMS/txpipe}
OUT=${OUT:-$INPUTS/output}
TXPIPE_DIR=${TXPIPE_DIR:-/global/homes/x/xiangchl/superonion/code/TXPipe}
mkdir -p "$OUT"
sed -e "s#@INPUTS@#$INPUTS#g" -e "s#@HERE@#$HERE#g" "$HERE/pipeline.yml" > "$OUT/pipeline.yml"
cd "$TXPIPE_DIR"
export PYTHONPATH=$PWD:$PYTHONPATH OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
for run in ${@:-per_rbin all_rbin}; do
    ceci "$OUT/pipeline.yml" config="$HERE/config_$run.yml" output_dir="$OUT/$run" \
        log_dir="$OUT/$run/logs" pipeline_log="$OUT/$run/log.txt"
done
python "$HERE/measure_bias.py" --out "$OUT" --shear-catalog "$INPUTS/shear_catalog.hdf5" --sims "$SIMS"
