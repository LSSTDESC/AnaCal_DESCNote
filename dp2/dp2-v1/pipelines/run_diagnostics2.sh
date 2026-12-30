#!/bin/bash
# default null test (v1 wide, merged fpfs1_e = optimal FPFS shape): bin ranges -> bps diagnostics2 -> export -> plots -> footprint maps
source ~/setup/setup_lsst_dp2.bash
export PYTHONPATH=/global/u2/x/xiangchl/superonion/code/xlens:$PYTHONPATH
set -euo pipefail
D=/global/cfs/cdirs/desc-wl/projects/anacal/DP2; V=$D/DP2-v1; L=$V/logs
python $D/scripts/compute_bin_ranges.py --trim 2 --ntracts 20 --collection u/xiangchl/anacal-v1/merge --pipeline $V/pipelines/anacal_diagnostics2.yaml --out $V/diagnostics2/bin_ranges.fits > $L/bin_ranges.log 2>&1
echo "binranges done $(date)"
cd $V/pipelines; bps submit bps_diagnostics2.yaml > $L/bps_diagnostics2.log 2>&1
echo "bps done $(date)"
cd $D/scripts; python export_diagnostics.py --version 1 --collection u/xiangchl/anacal-v1/diagnostics2 --root $V/diagnostics2 > $L/export_diagnostics.log 2>&1
tail -1 $L/export_diagnostics.log
cd /global/u2/x/xiangchl/superonion/code/hsc_pdr3_pipeline/diagnostics
python plot_diagnostics.py --version 1 --root $V/diagnostics2 --figdir $V/figures2 --subdirs > $L/plot_diagnostics.log 2>&1
echo "plots done $(date)"
cd $D/scripts
python plot_footprint_maps.py --version 1 --collection u/xiangchl/anacal-v1/merge --pipeline $V/pipelines/anacal_diagnostics2.yaml --nproc 4 > $L/plot_footprint_wide.log 2>&1
echo "ALL DONE $(date)"
