"""Constant-shear isolated-galaxy simulation, measured through the merge.

Noiseless (draw_image_noise=False) LSST r, i, z images of galaxies on a
grid, with constant shear -g (mode 0) and +g (mode 1), on a tract of 3x3
patches (patchBorder 40 pixels; MeasureCoaddsPipe drops detections within
anacal.bound = 35 pixels of the tract edge).  The detection catalog is the truth catalog (ra/dec,
wsel=1, dwsel_dg=0: truth positions cannot respond to shear).  Every patch
is force-measured with MeasureCoaddsPipe and the tract is merged with
MergePipe.  This script only writes the catalogs (truth_*, detection_*,
merged_*) and config_<target>.json; measure_constant_shear.py reads the
merged catalogs and estimates m and c.

The galaxies are round (force_isotropic=True) with exponential bulge and
disk (force_galaxy_profile=2), so there is no shape noise and a single
realisation per shear sign is enough.

Usage:
    CATSIM_DIR=../../catsim_test python run_constant_shear.py \
        [--target g1] [--npix 1400] [--outdir DIR]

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
    CatalogShearTask,
    CatalogShearTaskConfig,
)

SHEAR = 0.02


def run_one(skymap, mode, target, seed, outdir, save_images):
    tag = f"{target}_mode{mode}"
    # truth catalog: grid layout, constant shear
    cconfig = CatalogShearTaskConfig()
    cconfig.layout = "grid"
    select_galaxies(cconfig)
    # the default extend_ratio (1.08) puts galaxies up to and beyond the
    # tract edge, so the edge cut of the measurement is exercised
    cconfig.kappa_value = 0.0
    cconfig.test_value = SHEAR
    cconfig.test_target = target
    cconfig.mode = mode
    truth_all = CatalogShearTask(config=cconfig).run(
        tract_info=skymap[0], seed=seed,
    ).truthCatalog
    detection = truth_detection(truth_all)
    cat = simulate_measure_merge(
        skymap, truth_all, detection, seed, outdir, tag, save_images,
    )
    fitsio.write(os.path.join(outdir, f"truth_{tag}.fits"), truth_all,
                 clobber=True)
    fitsio.write(os.path.join(outdir, f"detection_{tag}.fits"), detection,
                 clobber=True)
    fitsio.write(os.path.join(outdir, f"merged_{tag}.fits"), cat,
                 clobber=True)
    return cat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="g1", choices=["g1", "g2"])
    parser.add_argument("--npix", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()
    outdir = args.outdir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(outdir, exist_ok=True)

    skymap = make_skymap(args.npix)
    # mode 0: -g, mode 1: +g
    for mode in (0, 1):
        run_one(skymap, mode, args.target, args.seed, outdir,
                not args.no_save_images)
    config = {
        "target": args.target, "shear": SHEAR,
        "bands": BANDS, "npatch": NPATCH, "patch_npix": args.npix,
        "patch_border": PATCH_BORDER,
        "pixel_scale": PIXEL_SCALE, "seed": args.seed,
    }
    with open(os.path.join(outdir, f"config_{args.target}.json"), "w") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
