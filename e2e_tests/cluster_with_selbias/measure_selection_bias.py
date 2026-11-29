"""Selection-bias correction on the catalogs of run_selection_sims.py.

Reads every catalog/seed_*.fits of one case and stacks them.  The sample S
is cut on the i-band magnitude, ``mag < MAG_CUT``.  With, per galaxy,

    e_i = wsel * fpfs1_e_i,
    R   = (R_11 + R_22) / 2,  R_ii = wsel * de_i/dg_i + dwsel/dg_i * fpfs1_e_i,
    u   = 1 / Sigma_crit   (z_true; u = 1 for same_z, which gives gT),

the uncorrected estimate of a radial bin uses the shear response only,

    uncorrected = sum_S(u * eT) / sum_S(u^2 * R),

and the corrected one adds the selection response,

    corrected = sum_S(u * eT) / [sum_S(u^2 * R) + N_bin * R_sel],

    R_sel = (R_sel,11 + R_sel,22) / 2,
    R_sel,ii = [sum_{S_i+}(u^2 * e_i) - sum_{S_i-}(u^2 * e_i)] / (2 DG N),

where S_i+ and S_i- are the samples cut on the sheared magnitudes
``mag_ip`` and ``mag_im`` (mag +- DG * dmag/dg_i), N is the number of
galaxies in S and N_bin the number in the bin.  R_sel is one number for
the whole catalog (all radii): it is a property of the galaxy sample, and
only the few galaxies that cross the cut constrain it.

The truth is the true reduced shear of the same galaxies,

    truth = sum_S(u * R * gT_true) / sum_S(u^2 * R),    m = estimate / truth - 1,

and the errors are jackknife errors over the realisations (each one
dropped in turn, R_sel recomputed every time).  The same estimate without
any cut (all galaxies, no selection response) is the reference.  The three
profiles -- no selection, selected without the correction, selected with
it -- are drawn to selection_<case>.png next to this script; each is
compared with the truth of its own sample (the line is the truth of the
selected sample).

Usage:
    python measure_selection_bias.py --case same_z|z_true [--outdir DIR]
        [--mag-cut 25.5] [--rmin 60] [--nbins 6]
"""

import argparse
import glob
import json
import os
import sys

import astropy.units as u
import fitsio
import numpy as np
from astropy import constants
from astropy.cosmology import Planck18

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from e2e_plot import plot_profiles  # noqa: E402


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


def load(outdir):
    names = sorted(glob.glob(os.path.join(outdir, "catalog", "seed_*.fits")))
    assert names, f"no catalogs under {outdir}/catalog"
    return np.concatenate([fitsio.read(n) for n in names])


def seed_sums(values, seed_index, nseed):
    """Sum of ``values`` per realisation."""
    return np.bincount(seed_index, weights=values, minlength=nseed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=["same_z", "z_true"])
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--mag-cut", type=float, default=25.5)
    parser.add_argument("--rmin", type=float, default=60.0,
                        help="inner radius [arcsec]")
    parser.add_argument("--rmax", type=float, default=None,
                        help="outer radius [arcsec]; default: the largest "
                        "full circle inside the detections")
    parser.add_argument("--nbins", type=int, default=6)
    args = parser.parse_args()
    outdir = args.outdir or os.path.join(HERE, args.case)
    with open(os.path.join(outdir, "config.json")) as f:
        config = json.load(f)
    z_lens, dg = config["halo"]["z_lens"], config["dg"]

    cat = load(outdir)
    seeds, seed_index = np.unique(cat["seed"], return_inverse=True)
    nseed = len(seeds)
    if args.case == "z_true":
        isc = inverse_sigma_crit(z_lens, cat["redshift"])
        # galaxies in front of the lens must carry no true shear
        assert np.all(cat["gamma1"][isc == 0] == 0.0)
    else:
        isc = np.ones(len(cat))

    # dx, dy: lensed offsets from the tract centre [arcsec]
    phi = np.arctan2(cat["dy"], cat["dx"])
    r = np.hypot(cat["dx"], cat["dy"])
    g_t, _ = tangential(cat["gamma1"] / (1.0 - cat["kappa"]),
                        cat["gamma2"] / (1.0 - cat["kappa"]), phi)
    e = [cat["wsel"] * cat[f"fpfs1_e{i}"] for i in (1, 2)]
    resp = 0.5 * sum(
        cat["wsel"] * cat[f"fpfs1_de{i}_dg{i}"]
        + cat[f"dwsel_dg{i}"] * cat[f"fpfs1_e{i}"] for i in (1, 2))
    e_t, e_x = tangential(e[0], e[1], phi)

    rmax = args.rmax
    if rmax is None:
        rmax = min(np.abs(cat["dx"]).max(), np.abs(cat["dy"]).max())
    edges = np.geomspace(args.rmin, rmax, args.nbins + 1)
    mpc_per_arcsec = (Planck18.angular_diameter_distance(z_lens).to_value(u.Mpc)
                      * np.radians(1.0 / 3600.0))

    def analyse(cut):
        """Per-bin estimates for the sample mag < cut (None: no cut)."""
        if cut is None:
            sel = np.ones(len(cat), dtype=bool)
            diff = np.zeros(nseed)
        else:
            sel = cat["mag"] < cut
            # finite difference of sum(u^2 e_i) between the samples cut on
            # the sheared magnitudes, averaged over the two components
            diff = 0.5 * sum(
                seed_sums((isc ** 2 * e[i - 1])
                          * ((cat[f"mag_{i}p"] < cut).astype(float)
                             - (cat[f"mag_{i}m"] < cut)),
                          seed_index, nseed)
                for i in (1, 2)) / (2.0 * dg)
        n_all = seed_sums(sel.astype(float), seed_index, nseed)

        def estimates(keep, sums):
            """Uncorrected, corrected, cross and truth from seed sums."""
            num, num_x, den, tru, nbin = (s[keep].sum() for s in sums)
            r_sel = diff[keep].sum() / n_all[keep].sum()
            return np.array([num / den, num / (den + nbin * r_sel),
                             num_x / (den + nbin * r_sel), tru / den, r_sel,
                             num_x / den])

        def stats(lo, hi):
            b = sel & (r >= lo) & (r < hi)
            sums = [seed_sums(v * b, seed_index, nseed) for v in (
                isc * e_t, isc * e_x, isc ** 2 * resp, isc * resp * g_t,
                np.ones(len(cat)))]
            full = np.ones(nseed, dtype=bool)
            unc, cor, cross, truth, r_sel, cross_unc = estimates(full, sums)
            # delete-one-realisation jackknife
            jack = np.array([estimates(np.arange(nseed) != k, sums)
                             for k in range(nseed)])
            m_jack = jack[:, :2] / jack[:, 3:4] - 1.0

            def err(x):
                return float(np.sqrt((nseed - 1) / nseed
                                     * np.sum((x - x.mean(axis=0)) ** 2)))

            weight = (isc ** 2)[b]
            return {
                "r_lo": lo, "r_hi": hi,
                "r_mean": float(np.average(r[b], weights=weight)),
                "R_lo_mpc": lo * mpc_per_arcsec,
                "R_hi_mpc": hi * mpc_per_arcsec,
                "n": int(b.sum()),
                "truth": truth,
                "uncorrected": unc, "corrected": cor,
                "m_uncorrected": unc / truth - 1.0,
                "m_uncorrected_err": err(m_jack[:, 0]),
                "m_corrected": cor / truth - 1.0,
                "m_corrected_err": err(m_jack[:, 1]),
                "cross": cross, "cross_err": err(jack[:, 2]),
                "cross_uncorrected": cross_unc,
                "cross_uncorrected_err": err(jack[:, 5]),
                "R_sel": r_sel, "R_sel_err": err(jack[:, 4]),
                "R_shear": float(sums[2].sum() / sums[4].sum()),
            }

        return {"n_selected": int(sel.sum()),
                "bins": [stats(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])],
                "all": stats(edges[0], edges[-1])}

    selected = analyse(args.mag_cut)
    summary = {
        "case": args.case, "mag_cut": args.mag_cut, "dg": dg,
        "n_realisations": int(nseed), "n_rows": int(len(cat)),
        "r_edges_arcsec": edges.tolist(),
        "unit": ("Msun / pc^2 (physical), Planck18"
                 if args.case == "z_true" else "shear"),
        "selected": selected,
        "no_cut": analyse(None),
    }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    a = selected["all"]
    print(f"{args.case}: {nseed} realisations, {len(cat)} rows, "
          f"{selected['n_selected']} with mag < {args.mag_cut}")
    print(f"R_sel = {a['R_sel']:+.3e} +- {a['R_sel_err']:.1e}, mean shear "
          f"response {a['R_shear']:.3e}, ratio {a['R_sel'] / a['R_shear']:+.4f}")
    print(f"{'r [arcsec]':>15} {'N':>7} {'truth':>9} {'uncorr.':>9} "
          f"{'corr.':>9} {'m uncorr.':>19} {'m corr.':>19}")
    for row in selected["bins"] + [a]:
        print(f"{row['r_lo']:7.1f}-{row['r_hi']:7.1f} {row['n']:7d} "
              f"{row['truth']:9.5g} {row['uncorrected']:9.5g} "
              f"{row['corrected']:9.5g} "
              f"{row['m_uncorrected']:+9.2e} +-{row['m_uncorrected_err']:7.1e} "
              f"{row['m_corrected']:+9.2e} +-{row['m_corrected_err']:7.1e}")
    b = summary["no_cut"]["all"]
    print(f"no cut: m = {b['m_uncorrected']:+.2e} +- "
          f"{b['m_uncorrected_err']:.1e}")

    bins, free = selected["bins"], summary["no_cut"]["bins"]
    if args.case == "z_true":
        labels = dict(
            tangential_label=(r"$\Delta\Sigma_{\rm T}$  "
                              r"[$M_\odot\,{\rm pc}^{-2}$]"),
            frac_label=("$\\Delta\\Sigma_{\\rm T}/"
                        "\\Delta\\Sigma_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]"),
            cross_label=r"$\Delta\Sigma_\times$",
            cross_unit=r"$M_\odot\,{\rm pc}^{-2}$",
            top_axis=(mpc_per_arcsec, r"$R$ [Mpc]"),
        )
    else:
        labels = dict(
            tangential_label=r"$g_{\rm T}$",
            frac_label="$g_{\\rm T}/g_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]",
            cross_label=r"$g_\times$",
        )
    plot_profiles(
        os.path.join(HERE, f"selection_{args.case}.png"),
        r=[x["r_mean"] for x in bins],
        tangential_true=[x["truth"] for x in bins],
        series=[
            ("no selection", [x["uncorrected"] for x in free],
             [x["m_uncorrected"] for x in free],
             [x["m_uncorrected_err"] for x in free]),
            ("selected, uncorrected", [x["uncorrected"] for x in bins],
             [x["m_uncorrected"] for x in bins],
             [x["m_uncorrected_err"] for x in bins]),
            ("selected, corrected", [x["corrected"] for x in bins],
             [x["m_corrected"] for x in bins],
             [x["m_corrected_err"] for x in bins]),
        ],
        cross=[[x["cross_uncorrected"] for x in free],
               [x["cross_uncorrected"] for x in bins],
               [x["cross"] for x in bins]],
        cross_err=[[x["cross_uncorrected_err"] for x in free],
                   [x["cross_uncorrected_err"] for x in bins],
                   [x["cross_err"] for x in bins]],
        **labels,
    )


if __name__ == "__main__":
    main()
