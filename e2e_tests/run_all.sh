#!/bin/bash
# Reproduce every result in this folder from scratch: the three simulation
# tests, their measurements and figures, the TXPipe chain, the
# selection-bias tests and their TXPipe cluster-stage runs.
#
# Needs an environment with the LSST stack and an installed xlens that has
# the external-detection edge cut and the external_detection_id_column
# option (see "Setting up" in README.md), and
#   CATSIM_DIR  folder with OneDegSq.fits
#   TXPIPE_DIR  TXPipe checkout (see cluster_same_z/txpipe/run_gammat.sh and
#               the run_txpipe.sh scripts)
set -e
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CATSIM_DIR:?set CATSIM_DIR to the folder holding OneDegSq.fits}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

python "$E/constant_shear/run_constant_shear.py"
python "$E/constant_shear/measure_constant_shear.py"

python "$E/cluster_same_z/run_cluster_lensing.py"
python "$E/cluster_same_z/measure_tangential_shear.py"

python "$E/cluster_z_true/run_cluster_lensing.py"
python "$E/cluster_z_true/measure_delta_sigma.py"

"$E/cluster_same_z/txpipe/run_gammat.sh"
python "$E/cluster_same_z/txpipe/compare_gammat.py"

# Selection-bias tests: 100 realisations x 2 rotations per case, about
# 25 minutes per case on three cores.  Set SKIP_SELECTION=1 to leave
# them out.
if [ -z "$SKIP_SELECTION" ]; then
    for c in same_z z_true; do
        for w in 0 1 2; do
            OMP_NUM_THREADS=1 python "$E/cluster_with_selbias/run_selection_sims.py" \
                --case $c --seed-start $((w * 34)) \
                --nseed $((w == 2 ? 32 : 34)) &
        done
        wait
        python "$E/cluster_with_selbias/measure_selection_bias.py" --case $c
    done
    # the same catalogs through the TXPipe cluster stages, as one cluster and
    # stacked as five (about two minutes per run)
    for c in same_z z_true; do
        S="$E/cluster_with_selbias/$c"
        T=$([ $c = same_z ] && echo "$E/cluster_with_selbias/txpipe_samez" || echo "$E/cluster_with_selbias/txpipe_ztrue")
        python "$E/cluster_with_selbias/build_txpipe_inputs.py" --case $c
        python "$E/cluster_with_selbias/build_txpipe_inputs.py" --case $c --nclusters 5
        SIMS="$S" INPUTS="$S/txpipe" bash "$T/run_txpipe.sh"
        SIMS="$S" INPUTS="$S/txpipe_5cl" bash "$T/run_txpipe.sh"
    done
fi
