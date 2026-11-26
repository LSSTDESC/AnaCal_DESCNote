"""Cluster-lensing (NFW halo) simulation with sources at their true redshifts.

Same as ../cluster_same_z/run_cluster_lensing.py, except that the sources
keep the redshifts of the input galaxy catalog (z_source is not fixed), so
the shear of every galaxy scales with its own lensing efficiency; galaxies
at or below the lens redshift are not lensed.  measure_delta_sigma.py turns
the merged catalog into the excess surface density.

Noiseless LSST r, i, z images of galaxies on a grid, lensed by an NFW halo
at the tract centre, on a tract of 3x3
patches (patchBorder 40 pixels; MeasureCoaddsPipe drops detections within
anacal.bound = 35 pixels of the tract edge).  The detection catalog is the truth catalog (lensed
ra/dec, wsel=1, dwsel_dg=0, plus the truth row number as id).  Every patch is force-measured with
MeasureCoaddsPipe and the tract is merged with MergePipe.

This script only writes the catalogs (truth.fits, detection.fits, merged.fits) and
config.json.

The galaxies are round (force_isotropic=True) with exponential bulge and
disk (force_galaxy_profile=2), so there is no shape noise and a single
realisation is enough.

Usage:
    CATSIM_DIR=../../catsim_test python run_cluster_lensing.py \
        [--npix 1400] [--outdir DIR]

``--npix`` is the inner size of one patch.
"""

import argparse
import json
import os
import sys

import fitsio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
from e2e_common import (  # noqa: E402
    BANDS,
    NPATCH,
    PATCH_BORDER,
    PIXEL_SCALE,
    make_skymap,
    select_galaxies,
    simulate_measure_merge,
    truth_detection,
)

from xlens.simulator.catalog import (  # noqa: E402
    CatalogHaloTask,
    CatalogHaloTaskConfig,
)

# z_source None: every galaxy keeps its catalog redshift
HALO = dict(mass=4e14, conc=3.8, z_lens=0.25, z_source=None)


def run_one(skymap, seed, outdir, save_images):
    cconfig = CatalogHaloTaskConfig()
    cconfig.layout = "grid"
    select_galaxies(cconfig)
    # the default extend_ratio (1.08) puts galaxies up to and beyond the
    # tract edge, so the edge cut of the measurement is exercised
    cconfig.mass = HALO["mass"]
    cconfig.conc = HALO["conc"]
    cconfig.z_lens = HALO["z_lens"]
    cconfig.z_source = HALO["z_source"]
    truth_all = CatalogHaloTask(config=cconfig).run(
        tract_info=skymap[0], seed=seed,
    ).truthCatalog
    detection = truth_detection(truth_all)
    cat = simulate_measure_merge(
        skymap, truth_all, detection, seed, outdir, "halo", save_images,
    )
    fitsio.write(os.path.join(outdir, "truth.fits"), truth_all,
                 clobber=True)
    fitsio.write(os.path.join(outdir, "detection.fits"), detection,
                 clobber=True)
    fitsio.write(os.path.join(outdir, "merged.fits"), cat,
                 clobber=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npix", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()
    outdir = args.outdir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(outdir, exist_ok=True)

    skymap = make_skymap(args.npix)
    run_one(skymap, args.seed, outdir, not args.no_save_images)
    config = {
        "halo": HALO, "bands": BANDS,
        "npatch": NPATCH, "patch_npix": args.npix,
        "patch_border": PATCH_BORDER,
        "pixel_scale": PIXEL_SCALE, "seed": args.seed,
    }
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
