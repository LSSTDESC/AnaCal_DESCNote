"""Shear bias m and c from the merged catalogs of run_constant_shear.py.

Reads merged_<target>_mode<0|1>.fits (mode 0: -g, mode 1: +g) and the
matching truth catalogs from the output directory (default: this folder).  With

    e_i = wsel * fpfs1_e_i,
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i,

summed over the galaxies measured in both signs (the edge cut keeps
slightly different galaxies for -g and +g, see main()),

    m = (sum e(+) - sum e(-)) / (sum R(+) + sum R(-)) / g - 1,
    c = (sum e(+) + sum e(-)) / (sum R(+) + sum R(-)),

where g is the input shear read from the truth catalog.  The cross
component (no input shear) gives a second additive bias.

Usage:
    python measure_constant_shear.py [OUTDIR] [--target g1]
"""

import argparse
import json
import os

import fitsio
import numpy as np


def sums(cat, ic):
    """Sum of weighted e_ic and of its response over a merged catalog."""
    e = cat["wsel"] * cat[f"fpfs1_e{ic}"]
    r = (cat["wsel"] * cat[f"fpfs1_de{ic}_dg{ic}"]
         + cat[f"dwsel_dg{ic}"] * cat[f"fpfs1_e{ic}"])
    return np.sum(e), np.sum(r)


def input_shear(fname, ic):
    """The (constant) input shear of a run, from its truth catalog."""
    g = fitsio.read(fname.replace("merged_", "truth_"))[f"gamma{ic}"]
    assert np.ptp(g) < 1e-12, "input shear is not constant"
    return float(g[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir", nargs="?", default=os.path.dirname(os.path.abspath(__file__)),
                        help="output directory of the run")
    parser.add_argument("--target", default="g1", choices=["g1", "g2"])
    args = parser.parse_args()

    ic = int(args.target[1])
    io = 3 - ic
    files = {
        mode: os.path.join(args.outdir, f"merged_{args.target}_mode{mode}.fits")
        for mode in (0, 1)
    }
    g_minus, g_plus = (input_shear(files[m], ic) for m in (0, 1))
    assert g_plus > 0 and np.isclose(g_minus, -g_plus)

    # object_id is the row of the galaxy in the truth catalog, and the
    # truth catalogs of the two signs list the same galaxies in the same
    # order, so it identifies a galaxy in both.  Only
    # galaxies measured in BOTH signs are used: the shear moves the lensed
    # positions by up to ~40 pixels, so the edge cut of the measurement
    # keeps slightly different galaxies for -g and +g, and the unpaired
    # ones would not cancel in the additive bias.
    cat_m, cat_p = fitsio.read(files[0]), fitsio.read(files[1])
    idx_m, idx_p = cat_m["object_id"], cat_p["object_id"]
    common = np.intersect1d(idx_m, idx_p)
    n_minus, n_plus, n = len(cat_m), len(cat_p), len(common)
    cat_m = cat_m[np.isin(idx_m, common)]
    cat_p = cat_p[np.isin(idx_p, common)]

    em, rm = sums(cat_m, ic)
    ep, rp = sums(cat_p, ic)
    m = (ep - em) / (rp + rm) / g_plus - 1.0
    c = (ep + em) / (rp + rm)
    xm, xrm = sums(cat_m, io)
    xp, xrp = sums(cat_p, io)
    c_x = (xp + xm) / (xrp + xrm)

    summary = {
        "target": args.target, "input_shear": g_plus,
        "n_rows_minus": n_minus, "n_rows_plus": n_plus, "n_common": n,
        "g_minus": em / rm, "g_plus": ep / rp,
        "m": m, f"c_g{ic}": c, f"c_g{io}": c_x,
    }
    print(f"{args.outdir}: input {args.target} = +-{g_plus}, "
          f"{n_minus} / {n_plus} rows, {n} galaxies in both")
    print(f"  g(-) = {em / rm:+.6f}   g(+) = {ep / rp:+.6f}")
    print(f"  m = {m:+.3e}   c_g{ic} = {c:+.3e}   c_g{io} = {c_x:+.3e}")
    with open(os.path.join(args.outdir, f"summary_{args.target}.json"),
              "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
