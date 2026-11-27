"""Cluster-lensing simulations for the selection-bias tests.

Same NFW halo, tract, bands and measurement as ../cluster_same_z and
../cluster_z_true, with two differences:

* the galaxies keep their catalog shapes (force_isotropic=False).  A
  magnitude cut biases the shear only through the intrinsic shapes: the
  measured flux of a galaxy depends on how its shape is aligned with the
  shear, so round galaxies would show no selection bias at all;
* every realisation is drawn twice, the second time with each galaxy
  rotated in place by 90 degrees (truth ``angles`` + pi/2) under the same
  lensing.  The two copies have opposite intrinsic ellipticities, so the
  shape noise cancels in their sum, except for the pairs the selection
  splits -- which is the selection bias being tested.

Many realisations (different galaxies, ``--seed-start``/``--nseed``) are
needed, because only galaxies close to the magnitude cut constrain the
selection response.  For every realisation one small catalog is written,
catalog/seed_<seed>.fits, with both copies and only the columns the
measurement needs, including the magnitude (i band, from the FPFS flux)
and its sheared versions

    mag_1p = mag + DG * dmag/dg1,    mag_1m = mag - DG * dmag/dg1,
    mag_2p = mag + DG * dmag/dg2,    mag_2m = mag - DG * dmag/dg2.

Realisations that are already on disk are skipped, so several processes
with different seed ranges can fill the same folder.

Usage:
    python run_selection_sims.py --case same_z|z_true \
        [--seed-start 0] [--nseed 100] [--outdir DIR]
"""

import argparse
import json
import os
import sys

import fitsio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from e2e_common import (  # noqa: E402
    BANDS,
    NPATCH,
    PATCH_BORDER,
    PIXEL_SCALE,
    SURVEY,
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
HALO = {
    "same_z": dict(mass=4e14, conc=3.8, z_lens=0.25, z_source=1.0),
    "z_true": dict(mass=4e14, conc=3.8, z_lens=0.25, z_source=None),
}
MAG_BAND = "i"  # the selection magnitude
DG = 0.02  # shear step of the sheared magnitudes
KEEP = ["object_id", "ra", "dec", "wsel", "dwsel_dg1", "dwsel_dg2",
        "fpfs1_e1", "fpfs1_e2", "fpfs1_de1_dg1", "fpfs1_de2_dg2"]
TRUTH = ["dx", "dy", "gamma1", "gamma2", "kappa", "redshift"]


def reduced(cat, truth, seed, rot):
    """The columns of one merged catalog that the measurement needs."""
    row = cat["object_id"]  # row in the truth catalog
    mag = cat[f"{SURVEY}_{MAG_BAND}_mag_fpfs1"]
    dmag = [cat[f"{SURVEY}_{MAG_BAND}_dmag_fpfs1_dg{i}"] for i in (1, 2)]
    cols = {"seed": np.full(len(cat), seed, dtype=np.int32),
            "rot": np.full(len(cat), rot, dtype=np.int16)}
    cols.update({name: cat[name] for name in KEEP})
    cols.update({name: truth[name][row] for name in TRUTH})
    cols.update({
        "mag": mag, "dmag_dg1": dmag[0], "dmag_dg2": dmag[1],
        "mag_1p": mag + DG * dmag[0], "mag_1m": mag - DG * dmag[0],
        "mag_2p": mag + DG * dmag[1], "mag_2m": mag - DG * dmag[1],
    })
    out = np.zeros(len(cat), dtype=[(k, np.asarray(v).dtype)
                                    for k, v in cols.items()])
    for k, v in cols.items():
        out[k] = v
    return out


def run_one(skymap, halo, seed, outdir):
    cconfig = CatalogHaloTaskConfig()
    cconfig.layout = "grid"
    select_galaxies(cconfig)
    cconfig.mass = halo["mass"]
    cconfig.conc = halo["conc"]
    cconfig.z_lens = halo["z_lens"]
    cconfig.z_source = halo["z_source"]
    truth = np.asarray(CatalogHaloTask(config=cconfig).run(
        tract_info=skymap[0], seed=seed,
    ).truthCatalog)
    detection = truth_detection(truth)
    parts = []
    for rot in (0, 1):
        # rotate every galaxy in place by 90 degrees; positions and
        # lensing stay as they are
        rotated = truth.copy()
        rotated["angles"] = truth["angles"] + rot * np.pi / 2.0
        cat = simulate_measure_merge(
            skymap, rotated, detection, seed, outdir,
            f"seed{seed}_rot{rot}", False, isotropic=False,
        )
        parts.append(reduced(cat, truth, seed, rot))
    assert np.array_equal(parts[0]["object_id"], parts[1]["object_id"])
    return np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(HALO))
    parser.add_argument("--npix", type=int, default=1400)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--nseed", type=int, default=100)
    parser.add_argument("--outdir", default=None)
    args = parser.parse_args()
    outdir = args.outdir or os.path.join(HERE, args.case)
    catdir = os.path.join(outdir, "catalog")
    os.makedirs(catdir, exist_ok=True)

    config = {
        "halo": HALO[args.case], "bands": BANDS, "npatch": NPATCH,
        "patch_npix": args.npix, "patch_border": PATCH_BORDER,
        "pixel_scale": PIXEL_SCALE, "mag_band": MAG_BAND, "dg": DG,
    }
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    skymap = make_skymap(args.npix)
    for seed in range(args.seed_start, args.seed_start + args.nseed):
        name = os.path.join(catdir, f"seed_{seed:04d}.fits")
        if os.path.exists(name):
            continue
        cat = run_one(skymap, HALO[args.case], seed, outdir)
        # write under another name first, so a partial file is never read
        fitsio.write(name + ".tmp", cat, clobber=True)
        os.replace(name + ".tmp", name)
        print(f"{args.case} seed {seed}: {len(cat)} rows", flush=True)


if __name__ == "__main__":
    main()
