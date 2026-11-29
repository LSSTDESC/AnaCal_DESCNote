"""Multiplicative bias of the TXPipe cluster profiles on the same_z simulations.

For each TXPipe run (per_rbin: one shear response per radial bin;
all_rbin: one for all radial bins), the calibrated tangential shear of every
source of the profile is read from cluster_source_quantities.  In each
radial bin, as in measure_selection_bias.py,

    estimate = mean(g_T)                  truth = sum(R_i * gT_true) / sum(R_i)
    m = estimate / truth - 1

with R_i the shear response of each galaxy and gT_true the true reduced
tangential shear.  For all radii, each run is compared with the truth of its
own estimator: with one response per radial bin, sum_k N_k est_k against
sum_k N_k truth_k; with one response for all radial bins, mean(e_T) / R over
all sources against sum(R_i * gT_true) / sum(R_i) over all of them.

Errors are jackknife errors over the realisations, with the response
recomputed every time from the pairs and selections TXPipe used (the
calculation of AnaCalCalculator); the full-sample response is checked against
the one TXPipe wrote.  The runs found in --out (per_rbin, all_rbin) are used,
and their profiles are drawn to txpipe_samez.png next to this script.

    python measure_bias.py [--out DIR] [--shear-catalog FILE]
"""
import argparse
import json
import os
import sys

import yaml

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from e2e_plot import plot_profiles  # noqa: E402
SHEAR_CATALOG = ("/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/"
                 "selection_bias/same_z/txpipe/shear_catalog.hdf5")
SUFFIXES = ("", "_1p", "_1m", "_2p", "_2m")
RUNS = (("per_rbin", "one response per radial bin"), ("all_rbin", "one response for all radial bins"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "output"),
                        help="folder holding the per_rbin and all_rbin TXPipe outputs")
    parser.add_argument("--shear-catalog", default=SHEAR_CATALOG,
                        help="the shear catalog TXPipe ran on (it also has the truth)")
    args = parser.parse_args()
    runs = [(run, label) for run, label in RUNS if os.path.isdir(os.path.join(args.out, run))]
    assert runs, f"no per_rbin or all_rbin run under {args.out}"

    with h5py.File(args.shear_catalog) as f:
        s = {k: f["shear"][k][:] for k in (
            "seed", "dx", "dy", "gamma1", "gamma2", "kappa", "e1", "e2", "e1_raw",
            "e2_raw", "wsel", "de1_dg1", "de2_dg2", "weight_dg1", "weight_dg2")}
    seeds, seed_index = np.unique(s["seed"], return_inverse=True)
    nseed = len(seeds)
    phi = np.arctan2(s["dy"], s["dx"])
    g1, g2 = s["gamma1"] / (1 - s["kappa"]), s["gamma2"] / (1 - s["kappa"])
    gt_true = -(g1 * np.cos(2 * phi) + g2 * np.sin(2 * phi))
    # per-galaxy shear response (R_shape + R_detect of AnaCalCalculator)
    r_gal = 0.5 * (s["wsel"] * (s["de1_dg1"] + s["de2_dg2"])
                   + s["weight_dg1"] * s["e1_raw"] + s["weight_dg2"] * s["e2_raw"])

    def per_seed(values, rows):
        return np.bincount(seed_index[rows], weights=values, minlength=nseed)

    summary = {}
    for run, label in runs:
        d = os.path.join(args.out, run)
        with open(os.path.join(HERE, f"config_{run}.yml")) as f:
            dg = yaml.safe_load(f)["CLClusterShearCalibrator"]["delta_gamma"]
        with h5py.File(os.path.join(d, "cluster_shear_response.hdf5")) as f:
            cal = f["calibration"]
            edges = cal.attrs["distance_bins"]
            radial = bool(cal.attrs["radial_calibration"])
            r_txpipe = np.atleast_1d(cal["bin_zbin_0_richbin_0/R"][:]).ravel()
        with h5py.File(os.path.join(d, "cluster_shear_selection.hdf5")) as f:
            pairs = {k: f["index"][k][:] for k in ("source_index", "distance_arcmin")}
            pairs.update({f"selection{suf}": f["index"][f"selection{suf}"][:] for suf in SUFFIXES})
        with h5py.File(os.path.join(d, "shear_bin_assignments.hdf5")) as f:
            bins = {suf: f[f"bin{suf}"][:] for suf in SUFFIXES}
        with h5py.File(os.path.join(d, "cluster_source_quantities.hdf5")) as f:
            src = f["index"]["source_index"][:]
            dist = f["index"]["distance_arcmin"][:]
            g_t = f["index"]["tangential_comp"][:]
            g_x = f["index"]["cross_comp"][:]
        nbin = len(edges) - 1

        def radial_bin(r):
            k = np.digitize(r, edges) - 1
            k[r == edges[-1]] = nbin - 1
            k[(r < edges[0]) | (k >= nbin)] = -1
            return k

        # the five samples of the pairs, as the calibrator builds them
        pair_bin = radial_bin(pairs["distance_arcmin"])
        sample = {suf: pairs[f"selection{suf}"] & (bins[suf][pairs["source_index"]] >= 0)
                  for suf in SUFFIXES}

        def response_sums(rows):
            """Per-realisation sums from which the response of these pairs is rebuilt."""
            idx = pairs["source_index"]
            base = rows & sample[""]
            out = [per_seed(np.ones(base.sum()), idx[base]), per_seed(r_gal[idx[base]], idx[base])]
            for suf, e in (("_1p", "e1"), ("_1m", "e1"), ("_2p", "e2"), ("_2m", "e2")):
                m = rows & sample[suf]
                out += [per_seed(np.ones(m.sum()), idx[m]), per_seed(s[e][idx[m]], idx[m])]
            return np.array(out)

        def response(sums, keep):
            t = sums[:, keep].sum(axis=1)
            r_sel = 0.5 * ((t[3] / t[2] - t[5] / t[4]) + (t[7] / t[6] - t[9] / t[8])) / (2 * dg)
            return t[1] / t[0] + r_sel

        groups = [pair_bin == k for k in range(nbin)] if radial else [pair_bin >= 0]
        sums_r = [response_sums(rows) for rows in groups]
        full = np.ones(nseed, dtype=bool)
        r_check = np.array([response(x, full) for x in sums_r])
        assert np.allclose(r_check, r_txpipe, rtol=1e-5), (r_check, r_txpipe)

        # per-bin, per-realisation sums of the uncalibrated g_T and of the truth
        src_bin = radial_bin(dist)
        r_used = r_txpipe[src_bin] if radial else np.full(len(src_bin), r_txpipe[0])
        e_t, e_x = g_t * r_used, g_x * r_used
        parts, cross_sums, r_mean = [], [], []
        for k in range(nbin):
            m = src_bin == k
            rows = src[m]
            parts.append((per_seed(e_t[m], rows), per_seed(np.ones(m.sum()), rows),
                          per_seed(r_gal[rows] * gt_true[rows], rows), per_seed(r_gal[rows], rows),
                          sums_r[k] if radial else sums_r[0]))
            cross_sums.append(per_seed(e_x[m], rows))
            r_mean.append(60 * dist[m].mean())

        def profile(k, keep):
            num, n, _, _, rs = parts[k]
            return num[keep].sum() / n[keep].sum() / response(rs, keep)

        def cross(k, keep):
            _, n, _, _, rs = parts[k]
            return cross_sums[k][keep].sum() / n[keep].sum() / response(rs, keep)

        def truth(k):
            _, _, tn, td, _ = parts[k]
            return tn.sum() / td.sum()

        def m_bin(k, keep):
            num, n, tn, td, rs = parts[k]
            est = num[keep].sum() / n[keep].sum() / response(rs, keep)
            return est / (tn[keep].sum() / td[keep].sum()) - 1

        def m_all(keep):
            if radial:
                est = tru = 0.0
                for num, n, tn, td, rs in parts:
                    est += num[keep].sum() / response(rs, keep)
                    tru += n[keep].sum() * tn[keep].sum() / td[keep].sum()
                return est / tru - 1
            num, n, tn, td = (sum(p[i][keep].sum() for p in parts) for i in range(4))
            return (num / n / response(parts[0][4], keep)) / (tn / td) - 1

        def jackknife(func):
            v = np.array([func(np.arange(nseed) != j) for j in range(nseed)])
            return float(np.sqrt((nseed - 1) / nseed * np.sum((v - v.mean()) ** 2)))

        rows_out = []
        print(f"\n{run}: {label}; {nseed} realisations; R = {np.round(r_txpipe, 5).tolist()}")
        print(f"  {'r [arcsec]':>15} {'N':>7} {'m [1e-3]':>18}")
        for k in range(nbin):
            m = m_bin(k, full)
            err = jackknife(lambda keep, k=k: m_bin(k, keep))
            n = int(parts[k][1].sum())
            rows_out.append({"r_lo_arcsec": 60 * edges[k], "r_hi_arcsec": 60 * edges[k + 1],
                             "r_mean_arcsec": r_mean[k], "n": n, "g_t": profile(k, full),
                             "truth": truth(k), "m": m, "m_err": err, "g_x": cross(k, full),
                             "g_x_err": jackknife(lambda keep, k=k: cross(k, keep))})
            print(f"  {60 * edges[k]:7.1f}-{60 * edges[k + 1]:7.1f} {n:7d} {1e3 * m:+9.2f} +- {1e3 * err:5.2f}")
        m, err = m_all(full), jackknife(m_all)
        print(f"  {'all radii':>15} {int(sum(p[1].sum() for p in parts)):7d} {1e3 * m:+9.2f} +- {1e3 * err:5.2f}")
        summary[run] = {"radial_calibration": radial, "R": r_txpipe.tolist(), "bins": rows_out,
                        "all": {"m": m, "m_err": err}}

    # the profiles: all_rbin (orange squares) and per_rbin (blue circles), each
    # against the truth of the same sources
    order = [run for run in ("all_rbin", "per_rbin") if run in summary]
    labels = {"all_rbin": "one response for all radial bins", "per_rbin": "one response per radial bin"}
    ref = summary[order[-1]]["bins"]
    plot_profiles(
        os.path.join(HERE, "txpipe_samez.png"),
        r=[b["r_mean_arcsec"] for b in ref],
        tangential_true=[b["truth"] for b in ref],
        series=[(labels[run], [b["g_t"] for b in summary[run]["bins"]],
                 [b["m"] for b in summary[run]["bins"]], [b["m_err"] for b in summary[run]["bins"]])
                for run in order],
        cross=[[b["g_x"] for b in summary[run]["bins"]] for run in order],
        cross_err=[[b["g_x_err"] for b in summary[run]["bins"]] for run in order],
        tangential_label=r"$g_{\rm T}$",
        frac_label="$g_{\\rm T}/g_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]",
        cross_label=r"$g_\times$",
    )
    print(f"wrote {os.path.join(HERE, 'txpipe_samez.png')}")

    path = os.path.join(args.out, "bias.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
