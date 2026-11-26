"""Compare TXPipe's tangential shear around the halo with the truth.

Reads output/gammat_field_center.sacc (TXGammaTFieldCenters) and, from
../merged.fits + ../truth.fits, recomputes the same radial bins three ways:

  truth      response-weighted true reduced shear of the bin's galaxies
  per-bin R  sum(eT) / sum(R) over the bin (measure_tangential_shear.py)
  global R   sum(eT) / (N_bin * <R>), <R> the single response TXPipe
             calibrates the whole sample with (response/R_2d)

TXPipe divides every galaxy by the one global response, so its numbers
should follow the "global R" column.

Usage:
    python compare_gammat.py
"""

import json
import os
import sys

import h5py
import numpy as np
import sacc
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
from measure_tangential_shear import per_galaxy  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "..")
    tx = os.path.join(here, "output")
    with open(os.path.join(here, "config.yml")) as f:
        conf = yaml.safe_load(f)["TXGammaTFieldCenters"]
    edges = 60.0 * np.geomspace(conf["min_sep"], conf["max_sep"],
                                conf["nbins"] + 1)  # arcsec

    s = sacc.Sacc.load_fits(os.path.join(tx, "gammat_field_center.sacc"))
    gt = np.array([p.value for p in s.data])
    err = np.array([p.tags["error"] for p in s.data])
    npair = np.array([p.tags["npair"] for p in s.data])
    with h5py.File(os.path.join(tx, "shear_tomography_catalog.hdf5")) as f:
        r_global = float(f["response/R_2d"][0])

    d = per_galaxy(outdir)
    rows = []
    print(f"global response R = {r_global:.5f}")
    print(f"{'r [arcsec]':>15} {'N':>5} {'N tx':>5} {'truth':>8} "
          f"{'per-bin R':>9} {'global R':>9} {'TXPipe':>8} {'err':>7} "
          f"{'TXPipe/truth-1':>14}")
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (d["r"] >= lo) & (d["r"] < hi)
        et, rr = d["eT"][sel].sum(), d["R"][sel].sum()
        truth = np.sum(d["R"][sel] * d["gT_true"][sel]) / rr
        row = {"r_lo": lo, "r_hi": hi, "n": int(sel.sum()),
               "n_txpipe": int(npair[i]), "gT_true": truth,
               "gT_per_bin_R": et / rr,
               "gT_global_R": et / (sel.sum() * r_global),
               "gT_txpipe": gt[i], "gT_txpipe_err": err[i]}
        rows.append(row)
        print(f"{lo:7.1f}-{hi:7.1f} {row['n']:5d} {row['n_txpipe']:5d} "
              f"{truth:8.5f} {row['gT_per_bin_R']:9.5f} "
              f"{row['gT_global_R']:9.5f} {gt[i]:8.5f} {err[i]:7.5f} "
              f"{gt[i] / truth - 1.0:+14.3f}")
    with open(os.path.join(tx, "gammat_comparison.json"), "w") as f:
        json.dump({"R_global": r_global, "bins": rows}, f, indent=2)


if __name__ == "__main__":
    main()
