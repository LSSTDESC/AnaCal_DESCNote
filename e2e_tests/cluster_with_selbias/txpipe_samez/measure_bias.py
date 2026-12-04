"""Multiplicative bias of the TXPipe tangential shear g_T profiles on the same_z simulations.

See ../measure_txpipe_bias.py for the estimator.  The figure is
txpipe_samez.png (txpipe_samez_<N>cl.png for N clusters) here.

    python measure_bias.py [--inputs DIR] [--out DIR] [--sims DIR]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from measure_txpipe_bias import main  # noqa: E402

if __name__ == "__main__":
    main(HERE, "/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/same_z",
         "txpipe_samez.png", cosmology=os.path.join(HERE, "..", "planck18_cosmology.yml"))
