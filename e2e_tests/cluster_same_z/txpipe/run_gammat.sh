#!/bin/bash
# cluster_same_z through TXPipe: ingest -> selection -> calibration -> gamma_t.
# Needs ../merged.fits (run_cluster_lensing.py) and the image env.
#
# The three *.yml files here are templates; this script fills in their
# paths from its own location, so the folder can live anywhere.
# TXPIPE_DIR is the TXPipe checkout to use.
set -e
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$T/output
TXPIPE_DIR=${TXPIPE_DIR:-/home/xiangchong/.local/code/image/TXPipe}
mkdir -p "$R"
for f in ingest pipeline_calib pipeline_gammat; do
    sed -e "s#@OUT@#$R#g" -e "s#@TXDIR@#$T#g" \
        -e "s#@MERGED@#$T/../merged.fits#g" -e "s#@TXPIPE@#$TXPIPE_DIR#g" \
        "$T/$f.yml" > "$R/$f.yml"
done
cd "$TXPIPE_DIR"
export PYTHONPATH=$PWD:$PYTHONPATH OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
ceci "$R/ingest.yml"
python "$T/build_ancillary.py" lens "$R"
ceci "$R/pipeline_calib.yml"
python "$T/build_ancillary.py" metadata "$R"
ceci "$R/pipeline_gammat.yml"
