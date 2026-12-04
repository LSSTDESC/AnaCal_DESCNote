"""Multiplicative bias of the TXPipe DeltaSigma profiles on the z_true simulations.

See ../measure_txpipe_bias.py for the estimator.  The figure is
txpipe_ztrue.png (txpipe_ztrue_<N>cl.png for N clusters) here.

    python measure_bias.py [--inputs DIR] [--out DIR] [--sims DIR]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from measure_txpipe_bias import main  # noqa: E402

if __name__ == "__main__":
    main(HERE, "/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/z_true",
         "txpipe_ztrue.png", cosmology=os.path.join(HERE, "..", "planck18_cosmology.yml"))
