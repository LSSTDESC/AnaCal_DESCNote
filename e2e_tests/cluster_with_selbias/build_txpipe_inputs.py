"""TXPipe inputs for the selection-bias simulations: one cluster, all realisations.

The realisations (both rotations) of ``run_selection_sims.py --case <case>``
are the sources of a single cluster at the tract centre.  The saved catalogs
are not full merged catalogs, so the AnaCal shear catalog is written directly,
in the layout of TXIngestAnacal:

    e1, e2 = wsel * fpfs1_e    e1_raw, e2_raw = fpfs1_e    wsel    weight = 1
    de1_dg1, de2_dg2 = fpfs1_de_dg    weight_dg1, weight_dg2 = dwsel_dg
    mag_i, mag_i_1p ... mag_i_2m = mag, mag_1p ... mag_2m   (the only active cut)
    s2n, m00, m20, esq, n_mask_base: values that pass every other cut
    mean_z, mean_z_1p ... = the redshift of each galaxy (the zmode of the
        simulations: the truth, the same for all variants)

plus seed, dx, dy, gamma1, gamma2, kappa for the bias measurement.  The
field is rotated from RA 0 to RA 180 deg (an exact rotation at Dec ~ 0, no
RA wrap).  Writes <sims>/txpipe/shear_catalog.hdf5 and cluster_catalog.hdf5.

    python build_txpipe_inputs.py --case same_z|z_true [--sims DIR]
"""
import argparse
import glob
import json
import os

import fitsio
import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=["same_z", "z_true"])
    parser.add_argument("--sims", default=None,
                        help="output folder of run_selection_sims.py (default ./<case>)")
    args = parser.parse_args()
    sims = args.sims or os.path.join(HERE, args.case)
    with open(os.path.join(sims, "config.json")) as f:
        cfg = json.load(f)
    names = sorted(glob.glob(os.path.join(sims, "catalog", "seed_*.fits")))
    assert names, f"no catalogs under {sims}/catalog"
    cat = np.concatenate([fitsio.read(n) for n in names])
    n = len(cat)
    one, zero = np.ones(n), np.zeros(n)

    cols = {
        "ra": (cat["ra"] + 180.0) % 360.0, "dec": cat["dec"].astype(float),
        "e1": cat["wsel"] * cat["fpfs1_e1"], "e2": cat["wsel"] * cat["fpfs1_e2"],
        "e1_raw": cat["fpfs1_e1"].astype(float), "e2_raw": cat["fpfs1_e2"].astype(float),
        "wsel": cat["wsel"].astype(float), "weight": one,
        "de1_dg1": cat["fpfs1_de1_dg1"].astype(float), "de2_dg2": cat["fpfs1_de2_dg2"].astype(float),
        "weight_dg1": cat["dwsel_dg1"].astype(float), "weight_dg2": cat["dwsel_dg2"].astype(float),
        "n_mask_base": zero,
        "seed": cat["seed"].astype(np.int64),
        "dx": cat["dx"].astype(float), "dy": cat["dy"].astype(float),
        "gamma1": cat["gamma1"].astype(float), "gamma2": cat["gamma2"].astype(float),
        "kappa": cat["kappa"].astype(float),
    }
    for suf, mag in (("", "mag"), ("_1p", "mag_1p"), ("_1m", "mag_1m"),
                     ("_2p", "mag_2p"), ("_2m", "mag_2m")):
        cols["mag_i" + suf] = cat[mag].astype(float)
        cols["s2n" + suf] = one * 1e4
        cols["m00" + suf] = one
        cols["m20" + suf] = zero
        cols["esq" + suf] = zero
        cols["mean_z" + suf] = cat["redshift"].astype(float)

    out = os.path.join(sims, "txpipe")
    os.makedirs(out, exist_ok=True)
    with h5py.File(os.path.join(out, "shear_catalog.hdf5"), "w") as f:
        g = f.create_group("shear")
        g.attrs["catalog_type"] = "anacal"
        g.attrs["bands"] = ["i"]
        for k, v in cols.items():
            g.create_dataset(k, data=v)

    # the halo at the tract centre: dx = dy = 0 is RA = -0.1", Dec = +0.1"
    # before the rotation
    with h5py.File(os.path.join(out, "cluster_catalog.hdf5"), "w") as f:
        g = f.create_group("clusters")
        for k, v in {"cluster_id": [0], "ra": [180.0 - 0.1 / 3600], "dec": [0.1 / 3600],
                     "redshift": [cfg["halo"]["z_lens"]], "redshift_err": [0.0],
                     "richness": [50.0], "richness_err": [0.0], "scaleval": [1.0]}.items():
            g.create_dataset(k, data=np.array(v))

    rmax = min(np.abs(cat["dx"]).max(), np.abs(cat["dy"]).max())
    print(f"{args.case}: {n} rows from {len(names)} realisations -> {out}; "
          f"r = 60-{rmax:.1f} arcsec (r_max = {rmax / 60:.6f} arcmin)")


if __name__ == "__main__":
    main()
