#!/bin/bash
# Reproduce every result in this folder from scratch: the three simulation
# tests, their measurements and figures, and the TXPipe chain.
#
# Needs the image env (source ~/setup_env_image.sh) and
#   CATSIM_DIR  folder with OneDegSq.fits
#   XLENS_DIR   xlens checkout (default: ../xlens next to this folder)
#   TXPIPE_DIR  TXPipe checkout (see cluster_same_z/txpipe/run_gammat.sh)
set -e
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CATSIM_DIR:?set CATSIM_DIR to the folder holding OneDegSq.fits}"
XLENS_DIR=${XLENS_DIR:-$E/../xlens}
export PYTHONPATH=$XLENS_DIR:$PYTHONPATH OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

python "$E/constant_shear/run_constant_shear.py"
python "$E/constant_shear/measure_constant_shear.py"

python "$E/cluster_same_z/run_cluster_lensing.py"
python "$E/cluster_same_z/measure_tangential_shear.py"

python "$E/cluster_z_true/run_cluster_lensing.py"
python "$E/cluster_z_true/measure_delta_sigma.py"

"$E/cluster_same_z/txpipe/run_gammat.sh"
python "$E/cluster_same_z/txpipe/compare_gammat.py"
