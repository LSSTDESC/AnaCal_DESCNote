"""Multiplicative bias of the TXPipe cluster profiles on the selection-bias simulations.

Shared by cluster_with_selbias/txpipe_samez (tangential shear, same_z) and
cluster_with_selbias/txpipe_ztrue (DeltaSigma with Sigma_crit^-2 weights, z_true); each
folder's measure_bias.py calls main() with its defaults.

For each TXPipe run (per_rbin: one shear response per radial bin; all_rbin:
one for all radial bins), the calibrated profile of every source (g_T, or
DeltaSigma_i) and its weight w_i (1, or Sigma_crit^-2) are read from
cluster_source_quantities.  In each radial bin

    estimate = sum(w_i x_i) / sum(w_i)
    truth    = sum(w_i Sigma_crit,i R_i gT_true,i) / sum(w_i R_i)    (Sigma_crit = 1 for g_T)
    m        = estimate / truth - 1

with R_i the shear response of each galaxy and gT_true the true reduced
tangential shear: the estimator of measure_selection_bias.py.  For all radii,
per_rbin sums the bins with weights sum(w), all_rbin uses all sources with
its one response.

With more than one cluster, TXPipe also stacks the clusters with CLMM
(cluster_profiles.pkl): the stacked profile is checked against the estimate
above (they are the same weighted mean), and its sample covariance over the
clusters (err_sc) is reported next to err_prof, the jackknife error of the
profile with TXPipe's response held fixed, which it estimates.  The shape noise
cancels between the 90-deg rotated copies, except for the pairs the selection
splits, so the statistical error comes from the selection and its correction R_sel: the error of m, which recomputes R_sel from
the same realisations in every jackknife sample, is the error of that
correction, smaller than that of the profile at a fixed response.

Errors are jackknife errors over the realisations, with the response
recomputed every time from the pairs, selections and weights TXPipe used (the
calculation of AnaCalCalculator); the full-sample response, and Sigma_crit
and the weights, are checked against TXPipe's.
"""
import argparse
import json
import os
import pickle
import sys

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from e2e_plot import plot_profiles  # noqa: E402

SUFFIXES = ("", "_1p", "_1m", "_2p", "_2m")
RUNS = (("per_rbin", "one response per radial bin"), ("all_rbin", "one response for all radial bins"))
PC2_PER_MPC2 = 1e12  # CLMM gives DeltaSigma and Sigma_crit in Msun / Mpc^2


def sigma_crit(z_source, z_lens, cosmology_file):
    """Sigma_crit [Msun / Mpc^2] of each source, as TXPipe (CLMM on the fiducial cosmology)."""
    import clmm.cosmology.ccl
    from txpipe.data_types import FiducialCosmology
    cosmo = clmm.cosmology.ccl.CCLCosmology()
    cosmo.set_be_cosmo(FiducialCosmology(cosmology_file, "r").to_ccl())
    out = np.full(len(z_source), np.inf)
    behind = z_source > z_lens
    out[behind] = cosmo.eval_sigma_crit(z_lens, z_source[behind])
    return out


def main(here, sims, figure, cosmology=None):
    """here: the folder of the configs; sims: the simulation folder; figure: the
    figure name in `here` (with _<N>cl appended for N clusters); cosmology: the
    fiducial cosmology yml of the DeltaSigma runs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sims", default=sims, help="the simulations (config.json, summary.json)")
    parser.add_argument("--inputs", default=None, help="the TXPipe inputs (shear_catalog.hdf5, "
                        "cluster_catalog.hdf5): <sims>/txpipe (default) or <sims>/txpipe_5cl")
    parser.add_argument("--out", default=None, help="folder of the per_rbin and all_rbin TXPipe "
                        "outputs (default <inputs>/output)")
    parser.add_argument("--shear-catalog", default=None, help="the shear catalog TXPipe ran on, "
                        "which also has the truth (default <inputs>/shear_catalog.hdf5)")
    args = parser.parse_args()
    inputs = args.inputs or os.path.join(args.sims, "txpipe")
    out_dir = args.out or os.path.join(inputs, "output")
    shear_catalog = args.shear_catalog or os.path.join(inputs, "shear_catalog.hdf5")
    runs = [(run, label) for run, label in RUNS if os.path.isdir(os.path.join(out_dir, run))]
    assert runs, f"no per_rbin or all_rbin run under {out_dir}"
    with open(os.path.join(args.sims, "config.json")) as f:
        z_lens = json.load(f)["halo"]["z_lens"]

    with h5py.File(shear_catalog) as f:
        s = {k: f["shear"][k][:] for k in (
            "seed", "dx", "dy", "gamma1", "gamma2", "kappa", "e1", "e2", "e1_raw", "e2_raw",
            "wsel", "de1_dg1", "de2_dg2", "weight_dg1", "weight_dg2", "mean_z")}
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

    summary, delta_sigma, ncluster = {}, None, None
    for run, label in runs:
        d = os.path.join(out_dir, run)
        with open(os.path.join(here, f"config_{run}.yml")) as f:
            dg = yaml.safe_load(f)["CLClusterShearCalibrator"]["delta_gamma"]
        with h5py.File(os.path.join(d, "cluster_shear_response.hdf5")) as f:
            cal = f["calibration"]
            edges = cal.attrs["distance_bins"]
            radial = bool(cal.attrs["radial_calibration"])
            delta_sigma = bool(cal.attrs.get("delta_sigma", False))
            r_txpipe = np.atleast_1d(cal["bin_zbin_0_richbin_0/R"][:]).ravel()
        if delta_sigma:
            # Sigma_crit^-2 weights; the sheared versions have the same redshift (mean_z_1p ... = mean_z)
            sig_c = sigma_crit(s["mean_z"], z_lens, cosmology)
            w_gal = 1.0 / sig_c ** 2
        else:
            sig_c, w_gal = np.ones(len(r_gal)), np.ones(len(r_gal))
        # the pairs of each version (variant_pairs of CLClusterSourceSelect)
        pairs = {}
        with h5py.File(os.path.join(d, "cluster_shear_selection.hdf5")) as f:
            ncluster = len(f["catalog/cluster_id"])
            for suf in SUFFIXES:
                g = f[f"index{suf}"]
                pairs[suf] = (g["source_index"][:], g["distance_arcmin"][:])
        with h5py.File(os.path.join(d, "cluster_source_quantities.hdf5")) as f:
            q = {k: f["index"][k][:] for k in ("source_index", "distance_arcmin", "tangential_comp",
                                                 "cross_comp", "weight")}
            if delta_sigma:
                q["sigma_c"] = f["index"]["sigma_c"][:]
        if delta_sigma:
            assert np.allclose(q["sigma_c"], sig_c[q["source_index"]], rtol=1e-10), "Sigma_crit differs from TXPipe's"
        assert np.allclose(q["weight"], w_gal[q["source_index"]], rtol=1e-10), "weights differ from TXPipe's"
        unit = PC2_PER_MPC2 if delta_sigma else 1.0
        nbin = len(edges) - 1

        def radial_bin(r):
            k = np.digitize(r, edges) - 1
            k[r == edges[-1]] = nbin - 1
            k[(r < edges[0]) | (k >= nbin)] = -1
            return k

        def response_sums(k):
            """Per-realisation sums from which the weighted response of radial bin k (all bins: None) is rebuilt."""
            out = []
            for suf, col in (("", None), ("_1p", "e1"), ("_1m", "e1"), ("_2p", "e2"), ("_2m", "e2")):
                idx, dist = pairs[suf]
                kb = radial_bin(dist)
                rows = idx[(kb >= 0) if k is None else (kb == k)]
                out += [per_seed(w_gal[rows], rows),
                        per_seed(w_gal[rows] * (r_gal[rows] if col is None else s[col][rows]), rows)]
            return np.array(out)

        def response(sums, keep):
            t = sums[:, keep].sum(axis=1)
            r_sel = 0.5 * ((t[3] / t[2] - t[5] / t[4]) + (t[7] / t[6] - t[9] / t[8])) / (2 * dg)
            return t[1] / t[0] + r_sel

        sums_r = [response_sums(k) for k in range(nbin)] if radial else [response_sums(None)]
        full = np.ones(nseed, dtype=bool)
        r_check = np.array([response(x, full) for x in sums_r])
        assert np.allclose(r_check, r_txpipe, rtol=1e-5), (r_check, r_txpipe)

        # per-bin, per-realisation sums: the uncalibrated sum(w x_i R), sum(w),
        # and the truth sum(w Sigma_crit R gT_true), sum(w R)
        src, src_bin = q["source_index"], radial_bin(q["distance_arcmin"])
        r_used = r_txpipe[np.clip(src_bin, 0, None)] if radial else np.full(len(src), r_txpipe[0])
        wq = q["weight"]
        num_t, num_x = wq * q["tangential_comp"] * r_used, wq * q["cross_comp"] * r_used
        parts, cross_sums, r_mean = [], [], []
        for k in range(nbin):
            m = src_bin == k
            rows = src[m]
            parts.append((per_seed(num_t[m], rows), per_seed(wq[m], rows),
                          per_seed(w_gal[rows] * sig_c[rows] * r_gal[rows] * gt_true[rows], rows),
                          per_seed(w_gal[rows] * r_gal[rows], rows), per_seed(np.ones(m.sum()), rows),
                          sums_r[k] if radial else sums_r[0]))
            cross_sums.append(per_seed(num_x[m], rows))
            r_mean.append(60 * q["distance_arcmin"][m].mean())

        def est(k, keep, cross=False):
            num, w, _, _, _, rs = parts[k]
            return (cross_sums[k] if cross else num)[keep].sum() / w[keep].sum() / response(rs, keep)

        def truth(k, keep):
            _, _, tn, td, _, _ = parts[k]
            return tn[keep].sum() / td[keep].sum()

        def m_bin(k, keep):
            return est(k, keep) / truth(k, keep) - 1

        def m_all(keep):
            if radial:
                wk = [p[1][keep].sum() for p in parts]
                return sum(wk[k] * est(k, keep) for k in range(nbin)) / sum(wk[k] * truth(k, keep) for k in range(nbin)) - 1
            num, w, tn, td = (sum(p[i][keep].sum() for p in parts) for i in range(4))
            return (num / w / response(parts[0][5], keep)) / (tn / td) - 1

        def jackknife(func):
            v = np.array([func(np.arange(nseed) != j) for j in range(nseed)])
            return float(np.sqrt((nseed - 1) / nseed * np.sum((v - v.mean()) ** 2)))

        # TXPipe's own stack of the clusters (CLMM), with more than one cluster
        stack = None
        with open(os.path.join(d, "cluster_profiles.pkl"), "rb") as f:
            ensemble = pickle.load(f)["bin_zbin_0_richbin_0"]["clmm_cluster_ensemble"]
        if ensemble is not None:
            sd = ensemble.stacked_data
            cov = ensemble.cov.get("tan_sc")
            stack = {"n_clusters": len(ensemble.data),
                     "tangential": np.array(sd["tangential_comp"]) / unit,
                     "cross": np.array(sd["cross_comp"]) / unit,
                     "radius_arcsec": 60 * np.array(sd["radius"]),
                     "err": None if cov is None else np.sqrt(np.diag(cov)) / unit,
                     "per_cluster": np.array(ensemble.data["tangential_comp"]) / unit}
            ours = np.array([est(k, full) for k in range(nbin)]) / unit
            assert np.allclose(stack["tangential"], ours, rtol=1e-8), (stack["tangential"], ours)

        rows_out = []
        name = "DeltaSigma" if delta_sigma else "g_T"
        print(f"\n{run}: {label}; {ncluster} cluster(s), {nseed} realisations; R = {np.round(r_txpipe, 5).tolist()}")
        if stack is not None:
            print(f"  TXPipe/CLMM stack of {stack['n_clusters']} clusters = the weighted mean of the sources (checked); "
                  "profile errors relative to the truth: err_prof, jackknife with the response fixed; "
                  "err_sc, CLMM sample covariance of the clusters")
        print(f"  {'r [arcsec]':>15} {'N':>7} {name:>11} {'truth':>11} {'m [1e-3]':>18}"
              + (f" {'err_prof':>9} {'err_sc':>7}" if stack is not None and stack["err"] is not None else ""))
        for k in range(nbin):
            m, err = m_bin(k, full), jackknife(lambda keep, k=k: m_bin(k, keep))
            n = int(parts[k][4].sum())
            val, tr = est(k, full) / unit, truth(k, full) / unit
            row = {"r_lo_arcsec": 60 * edges[k], "r_hi_arcsec": 60 * edges[k + 1],
                   "r_mean_arcsec": r_mean[k], "n": n, "profile": val, "truth": tr, "m": m, "m_err": err,
                   "cross": est(k, full, True) / unit,
                   "cross_err": jackknife(lambda keep, k=k: est(k, keep, True)) / unit}
            line = f"  {60 * edges[k]:7.1f}-{60 * edges[k + 1]:7.1f} {n:7d} {val:11.5g} {tr:11.5g} {1e3 * m:+9.2f} +- {1e3 * err:5.2f}"
            if stack is not None:
                row["stack_profile"] = float(stack["tangential"][k])
                row["per_cluster_m"] = (stack["per_cluster"][:, k] / tr - 1).tolist()
                if stack["err"] is not None:
                    r_fix = response(parts[k][5], full)
                    row["m_err_profile"] = jackknife(
                        lambda keep, k=k: parts[k][0][keep].sum() / parts[k][1][keep].sum() / r_fix) / truth(k, full)
                    row["m_err_sample_cov"] = float(stack["err"][k] / tr)
                    line += f" {1e3 * row['m_err_profile']:9.2f} {1e3 * row['m_err_sample_cov']:7.2f}"
            rows_out.append(row)
            print(line)
        m, err = m_all(full), jackknife(m_all)
        print(f"  {'all radii':>15} {sum(r['n'] for r in rows_out):7d} {'':>23} {1e3 * m:+9.2f} +- {1e3 * err:5.2f}")
        if stack is not None:
            pc = np.array([r["per_cluster_m"] for r in rows_out])
            print("  per cluster m [1e-3] (rows: radial bins):")
            for k in range(nbin):
                print("    " + " ".join(f"{1e3 * x:+8.2f}" for x in pc[k]))
        summary[run] = {"radial_calibration": radial, "delta_sigma": delta_sigma, "n_clusters": ncluster,
                        "R": r_txpipe.tolist(), "unit": "Msun / pc^2 (physical)" if delta_sigma else "shear",
                        "bins": rows_out, "all": {"m": m, "m_err": err}}

    # the simulation's own estimate (measure_selection_bias.py), for comparison
    sim_path = os.path.join(args.sims, "summary.json")
    if os.path.exists(sim_path):
        with open(sim_path) as f:
            sim = json.load(f)["selected"]
        print("\nmeasure_selection_bias.py (selected, corrected), m [1e-3]:",
              [round(1e3 * b["m_corrected"], 1) for b in sim["bins"]])

    order = [run for run in ("all_rbin", "per_rbin") if run in summary]
    labels = {"all_rbin": "one response for all radial bins", "per_rbin": "one response per radial bin"}
    ref = summary[order[-1]]["bins"]
    if delta_sigma:
        labs = dict(tangential_label=r"$\Delta\Sigma_{\rm T}$  [M$_\odot$ pc$^{-2}$]",
                    frac_label="$\\Delta\\Sigma_{\\rm T}/\\Delta\\Sigma_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]",
                    cross_label=r"$\Delta\Sigma_\times$", cross_unit=r"$M_\odot\,{\rm pc}^{-2}$")
    else:
        labs = dict(tangential_label=r"$g_{\rm T}$", frac_label="$g_{\\rm T}/g_{\\rm T}^{\\rm true}-1$\n[$10^{-3}$]",
                    cross_label=r"$g_\times$")
    root, ext = os.path.splitext(figure)
    fig = os.path.join(here, root + (f"_{ncluster}cl" if ncluster > 1 else "") + ext)
    plot_profiles(
        fig, r=[b["r_mean_arcsec"] for b in ref], tangential_true=[b["truth"] for b in ref],
        series=[(labels[run], [b["profile"] for b in summary[run]["bins"]],
                 [b["m"] for b in summary[run]["bins"]], [b["m_err"] for b in summary[run]["bins"]])
                for run in order],
        cross=[[b["cross"] for b in summary[run]["bins"]] for run in order],
        cross_err=[[b["cross_err"] for b in summary[run]["bins"]] for run in order], **labs)
    print(f"wrote {fig}")
    path = os.path.join(out_dir, "bias.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"wrote {path}")
