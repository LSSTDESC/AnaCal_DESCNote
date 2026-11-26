"""Excess surface density from the merged catalog of run_cluster_lensing.py.

The sources sit at their true redshifts, so their shears differ by the
lensing efficiency.  Each source's tangential shear is multiplied by its
critical surface density and the sources are combined with the weight
w = Sigma_crit^-2.  With

    e_i = wsel * fpfs1_e_i,
    R = (R_11 + R_22) / 2,  R_ii = wsel * de_i/dg_i + dwsel/dg_i * fpfs1_e_i,

and (eT, eX) the tangential and cross components about the halo (the tract
centre), every radial bin uses the galaxies and responses of that bin:

    DeltaSigma = sum(w * Sigma_crit * eT) / sum(w * R)
               = sum(eT / Sigma_crit) / sum(R / Sigma_crit^2),

and the same with eX for the cross component.  Sources at or below the
lens redshift have no lensing efficiency (w = 0) and drop out.

The truth is built from the true reduced shear g = gamma / (1 - kappa) of
the same galaxies in the same way,

    DeltaSigma_true = sum(w * Sigma_crit * R * gT_true) / sum(w * R),
    m = DeltaSigma / DeltaSigma_true - 1,

and the error of m comes from the scatter of the per-galaxy residual
w * Sigma_crit * (eT - R * gT_true).  The profile is also drawn to
delta_sigma.png.

Sigma_crit = c^2 / (4 pi G) * D_s / (D_l * D_ls) [M_sun / pc^2], physical,
in the Planck18 cosmology the simulation lenses with.  The redshifts are
read from the merged catalog (zmode_0, the truth redshift) and the lens
redshift from config.json.  The merged ``object_id`` is the row of the
galaxy in the truth catalog.

Usage:
    python measure_delta_sigma.py [OUTDIR] [--rmin 60] [--nbins 6]
"""

import argparse
import json
import os
import sys

import astropy.units as u
import fitsio
import numpy as np
from astropy import constants
from astropy.cosmology import Planck18

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
from e2e_plot import plot_profile  # noqa: E402


def tangential(c1, c2, phi):
    """Tangential and cross components of a spin-2 field at angle phi."""
    cos2, sin2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
    return -(c1 * cos2 + c2 * sin2), c1 * sin2 - c2 * cos2


def inverse_sigma_crit(z_lens, z_source):
    """1 / Sigma_crit [pc^2 / M_sun]; zero at or below the lens redshift."""
    z_source = np.asarray(z_source, dtype=np.float64)
    out = np.zeros_like(z_source)
    behind = z_source > z_lens
    d_l = Planck18.angular_diameter_distance(z_lens)
    d_s = Planck18.angular_diameter_distance(z_source[behind])
    d_ls = Planck18.angular_diameter_distance_z1z2(z_lens, z_source[behind])
    factor = 4.0 * np.pi * constants.G / constants.c ** 2
    out[behind] = (factor * d_l * d_ls / d_s).to_value(u.pc ** 2 / u.Msun)
    return out


def per_galaxy(outdir, z_lens):
    """Per-galaxy radius, 1/Sigma_crit, truth gT, eT, eX and response."""
    cat = fitsio.read(os.path.join(outdir, "merged.fits"))
    truth = fitsio.read(os.path.join(outdir, "truth.fits"))
    # object_id is the row number of the galaxy in the truth catalog
    truth = truth[cat["object_id"]]
    assert np.abs(truth["dec"] - cat["dec"]).max() * 3600.0 < 0.01

    # dx, dy: lensed tangent-plane offsets from the tract centre [arcsec],
    # along the pixel axes the shapes are measured in
    phi = np.arctan2(truth["dy"], truth["dx"])
    out = {"r": np.hypot(truth["dx"], truth["dy"]),
           "dx": truth["dx"], "dy": truth["dy"],
           "z": np.asarray(cat["zmode_0"], dtype=np.float64)}
    out["inv_sigma_crit"] = inverse_sigma_crit(z_lens, out["z"])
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
    parser.add_argument("outdir", nargs="?",
                        default=os.path.dirname(os.path.abspath(__file__)),
                        help="output directory of the run")
    parser.add_argument("--rmin", type=float, default=60.0,
                        help="inner radius [arcsec]")
    parser.add_argument("--rmax", type=float, default=None,
                        help="outer radius [arcsec]; default: the largest "
                        "full circle inside the detections")
    parser.add_argument("--nbins", type=int, default=6)
    args = parser.parse_args()

    with open(os.path.join(args.outdir, "config.json")) as f:
        z_lens = json.load(f)["halo"]["z_lens"]
    d = per_galaxy(args.outdir, z_lens)
    isc = d["inv_sigma_crit"]
    behind = isc > 0
    assert np.sum((d["gT_true"] * isc)[behind]) > 0, "tangential sign is wrong"
    # unlensed galaxies must carry no true shear
    assert np.all(d["gT_true"][~behind] == 0.0)

    rmax = args.rmax
    if rmax is None:
        rmax = min(np.abs(d["dx"]).max(), np.abs(d["dy"]).max())
    edges = np.geomspace(args.rmin, rmax, args.nbins + 1)
    # physical transverse distance at the lens per arcsec
    mpc_per_arcsec = (Planck18.angular_diameter_distance(z_lens).to_value(u.Mpc)
                      * np.radians(1.0 / 3600.0))

    def stats(lo, hi):
        sel = (d["r"] >= lo) & (d["r"] < hi) & behind
        # w * Sigma_crit = 1 / Sigma_crit and w = 1 / Sigma_crit^2
        norm = np.sum(isc[sel] ** 2 * d["R"][sel])
        ds = np.sum(isc[sel] * d["eT"][sel]) / norm
        dx = np.sum(isc[sel] * d["eX"][sel]) / norm
        truth = np.sum(isc[sel] * d["R"][sel] * d["gT_true"][sel]) / norm
        res = (isc * (d["eT"] - d["R"] * d["gT_true"]))[sel]
        res_x = (isc * (d["eX"] - d["R"] * d["gX_true"]))[sel]
        return {
            "r_lo": lo, "r_hi": hi,
            "r_mean": float(np.average(d["r"][sel], weights=isc[sel] ** 2)),
            "R_lo_mpc": lo * mpc_per_arcsec, "R_hi_mpc": hi * mpc_per_arcsec,
            "n": int(sel.sum()),
            "n_foreground": int(((d["r"] >= lo) & (d["r"] < hi)
                                 & ~behind).sum()),
            "z_mean": float(np.average(d["z"][sel], weights=isc[sel] ** 2)),
            "delta_sigma_true": truth,
            "delta_sigma": ds,
            "delta_sigma_x": dx,
            "delta_sigma_x_err": float(np.sqrt(np.sum(res_x ** 2)) / norm),
            "m": ds / truth - 1.0,
            "m_err": float(np.sqrt(np.sum(res ** 2)) / norm / truth),
        }

    summary = {
        "z_lens": z_lens, "cosmology": "Planck18",
        "delta_sigma_unit": "Msun / pc^2 (physical)",
        "n_sources": int(behind.sum()),
        "n_foreground": int((~behind).sum()),
        "r_edges_arcsec": edges.tolist(),
        "bins": [stats(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])],
        "all": stats(edges[0], edges[-1]),
    }
    print(f"{args.outdir}\nlens z = {z_lens}; {behind.sum()} sources behind "
          f"the lens, {(~behind).sum()} at or in front of it (weight 0)")
    print(f"{'r [arcsec]':>15} {'R [Mpc]':>11} {'N':>5} {'<z>':>5} "
          f"{'DS true':>9} {'DS':>9} {'m':>10} {'m err':>8} {'DS x':>10}")
    for row in summary["bins"] + [summary["all"]]:
        print(f"{row['r_lo']:7.1f}-{row['r_hi']:7.1f} "
              f"{row['R_lo_mpc']:5.2f}-{row['R_hi_mpc']:5.2f} {row['n']:5d} "
              f"{row['z_mean']:5.2f} {row['delta_sigma_true']:9.2f} "
              f"{row['delta_sigma']:9.2f} {row['m']:+10.2e} "
              f"{row['m_err']:8.1e} {row['delta_sigma_x']:+10.2e}")
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    bins = summary["bins"]
    plot_profile(
        os.path.join(args.outdir, "delta_sigma.png"),
        r=[b["r_mean"] for b in bins],
        tangential=[b["delta_sigma"] for b in bins],
        tangential_true=[b["delta_sigma_true"] for b in bins],
        frac=[b["m"] for b in bins],
        frac_err=[b["m_err"] for b in bins],
        cross=[b["delta_sigma_x"] for b in bins],
        cross_err=[b["delta_sigma_x_err"] for b in bins],
        tangential_label=r"$\Delta\Sigma_{\rm T}$  [$M_\odot\,{\rm pc}^{-2}$]",
        frac_label=("$\\Delta\\Sigma_{\\rm T}/"
                    "\\Delta\\Sigma_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]"),
        cross_label=r"$\Delta\Sigma_\times$",
        cross_unit=r"$M_\odot\,{\rm pc}^{-2}$",
        top_axis=(mpc_per_arcsec, r"$R$ [Mpc]"),
    )


if __name__ == "__main__":
    main()
