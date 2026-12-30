#!/bin/bash
# DP2 v1 cluster lensing (positive control), as v0 (DP2/scripts/submit_cluster.sh):
# 49 SZ/X-ray clusters, M200m > 4e14, 0.08 < z < 0.20; sources = v1 wide
# merge under the diagnostics2 default selection (ShearStatsPipe from
# anacal_diagnostics2.yaml); fpfs1_e is already the optimal FPFS shape; no extra GAIA mask
# (v1 images are GAIA-masked). Then collect (bootstrap) and plot:
#
#   sbatch submit_cluster_v1.sh
#   cd /global/cfs/cdirs/desc-wl/projects/anacal/DP2/scripts
#   python collect_cluster_shear.py --version 1
#   python plot_cluster_shear.py --version 1                # theta * gamma
#   python plot_cluster_shear.py --version 1 --plain-gamma \
#       --out /global/cfs/cdirs/desc-wl/projects/anacal/DP2/DP2-v1/figures2/cluster/cluster_shear_gamma.png
#
#SBATCH --account=m3058
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=dp2v1_clus
#SBATCH --output=/global/cfs/cdirs/desc-wl/projects/anacal/DP2/DP2-v1/logs/clus_%x_%j.log

set -e
source ~/setup/setup_lsst_dp2.bash > /dev/null 2>&1
export PYTHONPATH=/global/u2/x/xiangchl/superonion/code/xlens:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

D=/global/cfs/cdirs/desc-wl/projects/anacal/DP2
cd $D/scripts
date
srun -n "$SLURM_NTASKS" --cpu-bind=cores python cluster_shear.py \
    --version 1 --no-gaia-mask \
    --collection u/xiangchl/anacal-v1/merge \
    --tract-file $D/tracts_galb20_ra10.txt \
    --pipeline $D/DP2-v1/pipelines/anacal_diagnostics2.yaml "$@"
date
