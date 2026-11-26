"""Tangential shear from the merged catalogs of run_cluster_lensing.py.

Reads merged.fits and truth.fits from the output directory (default: this
folder); the merged ``object_id`` is the row of the galaxy in the truth
catalog.  With

    e_i = wsel * fpfs1_e_i,
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i,
    R = (R_11 + R_22) / 2,

and (eT, eX) the tangential and cross components of (e_1, e_2) about the
halo (the tract centre), each radial bin uses the response of ITS OWN
galaxies:

    gT = sum(eT) / sum(R),    gX = sum(eX) / sum(R).

The truth is the reduced shear g = gamma / (1 - kappa) of the same
galaxies, weighted by the same per-galaxy response:

    m = sum(eT) / sum(R * gT_true) - 1.

The error of m comes from the scatter of the per-galaxy residual
eT - R * gT_true.  The profile is also drawn to tangential_shear.png.

Usage:
    python measure_tangential_shear.py [OUTDIR] [--rmin 60] [--nbins 6]
"""

import argparse
import json
import os
import sys

import fitsio
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
from e2e_plot import plot_profile  # noqa: E402


def tangential(c1, c2, phi):
    """Tangential and cross components of a spin-2 field at angle phi."""
    cos2, sin2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
    return -(c1 * cos2 + c2 * sin2), c1 * sin2 - c2 * cos2


def per_galaxy(outdir):
    """Per-galaxy radius, truth gT, eT, eX and response."""
    cat = fitsio.read(os.path.join(outdir, "merged.fits"))
    truth = fitsio.read(os.path.join(outdir, "truth.fits"))
    # object_id is the row number of the galaxy in the truth catalog
    truth = truth[cat["object_id"]]
    assert np.abs(truth["dec"] - cat["dec"]).max() * 3600.0 < 0.01

    # dx, dy: lensed tangent-plane offsets from the tract centre [arcsec],
    # along the pixel axes the shapes are measured in
    phi = np.arctan2(truth["dy"], truth["dx"])
    out = {"r": np.hypot(truth["dx"], truth["dy"]),
           "dx": truth["dx"], "dy": truth["dy"]}
    g1 = truth["gamma1"] / (1.0 - truth["kappa"])
    g2 = truth["gamma2"] / (1.0 - truth["kappa"])
    out["gT_true"], out["gX_true"] = tangential(g1, g2, phi)
    e1 = cat["wsel"] * cat["fpfs1_e1"]
    e2 = cat["wsel"] * cat["fpfs1_e2"]
    r11 = cat["wsel"] * cat["fpfs1_de1_dg1"] + cat["dwsel_dg1"] * cat["fpfs1_e1"]
    r22 = cat["wsel"] * cat["fpfs1_de2_dg2"] + cat["dwsel_dg2"] * cat["fpfs1_e2"]
    out["eT"], out["eX"] = tangential(e1, e2, phi)
    out["R"] = 0.5 * (r11 + r22)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir", nargs="?", default=os.path.dirname(os.path.abspath(__file__)),
                        help="output directory of the run")
    parser.add_argument("--rmin", type=float, default=60.0,
                        help="inner radius [arcsec]")
    parser.add_argument("--rmax", type=float, default=None,
                        help="outer radius [arcsec]; default: the largest "
                        "full circle inside the detections")
    parser.add_argument("--nbins", type=int, default=6)
    args = parser.parse_args()

    d = per_galaxy(args.outdir)
    assert np.sum(d["gT_true"]) > 0, "tangential sign convention is wrong"

    rmax = args.rmax
    if rmax is None:
        rmax = min(np.abs(d["dx"]).max(), np.abs(d["dy"]).max())
    edges = np.geomspace(args.rmin, rmax, args.nbins + 1)

    def stats(lo, hi):
        sel = (d["r"] >= lo) & (d["r"] < hi)
        et, ex = np.sum(d["eT"][sel]), np.sum(d["eX"][sel])
        rr = np.sum(d["R"][sel])
        rg = np.sum(d["R"][sel] * d["gT_true"][sel])
        res = (d["eT"] - d["R"] * d["gT_true"])[sel]
        res_x = (d["eX"] - d["R"] * d["gX_true"])[sel]
        return {
            "r_lo": lo, "r_hi": hi,
            "r_mean": float(np.mean(d["r"][sel])),
            "n": int(sel.sum()),
            "gT_true": rg / rr,
            "gT": et / rr,
            "gX": ex / rr,
            "gX_err": float(np.sqrt(np.sum(res_x ** 2)) / rr),
            "m": et / rg - 1.0,
            "m_err": float(np.sqrt(np.sum(res ** 2)) / rg)
        }

    summary = {
        "r_edges_arcsec": edges.tolist(),
        "bins": [stats(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])],
        "all": stats(edges[0], edges[-1]),
    }
    print(args.outdir)
    print(f"{'r [arcsec]':>15} {'N':>5} {'gT true':>9} {'gT':>9} "
          f"{'m':>10} {'m err':>8} {'gX':>10}")
    for row in summary["bins"] + [summary["all"]]:
        print(f"{row['r_lo']:7.1f}-{row['r_hi']:7.1f} {row['n']:5d} "
              f"{row['gT_true']:9.5f} {row['gT']:9.5f} {row['m']:+10.2e} "
              f"{row['m_err']:8.1e} {row['gX']:+10.2e}")
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    bins = summary["bins"]
    plot_profile(
        os.path.join(args.outdir, "tangential_shear.png"),
        r=[b["r_mean"] for b in bins],
        tangential=[b["gT"] for b in bins],
        tangential_true=[b["gT_true"] for b in bins],
        frac=[b["m"] for b in bins],
        frac_err=[b["m_err"] for b in bins],
        cross=[b["gX"] for b in bins],
        cross_err=[b["gX_err"] for b in bins],
        tangential_label=r"$g_{\rm T}$",
        frac_label="$g_{\\rm T}/g_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]",
        cross_label=r"$g_\times$",
    )


if __name__ == "__main__":
    main()
