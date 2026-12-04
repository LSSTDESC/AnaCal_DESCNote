# cluster_with_selbias/txpipe_samez

Takes the same-redshift selection-bias simulations of
[`cluster_with_selbias`](../README.md) (case `same_z`) through the TXPipe
AnaCal cluster stages, and measures the multiplicative bias of the
calibrated tangential shear g_T, with one shear response per radial bin and with one
for all radial bins. [`txpipe_ztrue`](../txpipe_ztrue/README.md) does the same for `z_true`.

All 100 realisations (both rotations, 952,200 rows) are the sources of a
single NFW halo (4×10¹⁴ M☉, c = 3.8, z = 0.25) at the tract centre, with
every source at z = 1, in one source bin. The only cut is `mag_i < 25.5`,
evaluated on the baseline and the four sheared magnitudes, so the response
includes the selection response. The same catalogs, split in five clusters,
are stacked by TXPipe in [Five clusters](#five-clusters).

```bash
bash run_txpipe.sh [per_rbin|all_rbin ...]     # image env; one cluster
INPUTS=$SIMS/txpipe_5cl bash run_txpipe.sh     # five clusters
```

`run_txpipe.sh` fills the input folder and this folder into `pipeline.yml`,
runs ceci from the TXPipe checkout (`TXPIPE_DIR`) for each config, and then
`measure_bias.py`. The inputs are pre-built on NERSC in
`/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/same_z/`
`txpipe/` (one cluster) and `txpipe_5cl/` (five clusters), by
[`../build_txpipe_inputs.py`](../build_txpipe_inputs.py) `--case same_z
[--nclusters 5]`; the outputs go to `output/` there (`SIMS`, `INPUTS`,
`OUT` override them). Each run takes about a minute.

The configs need the current TXPipe cluster stages: `variant_pairs` in
`CLClusterSourceSelect` pairs each cluster with the sources of every
sheared selection (`index_1p` ... in `cluster_shear_selection`),
`shear_calibration: cluster_stack` calibrates the profiles with the
response of `CLClusterShearCalibrator`, and `delta_sigma`,
`redshift_weight_criterion` and `catalog_redshift_column` in the global
section give the profiles and their response the same weights.

## What runs

`../build_txpipe_inputs.py` writes the shear catalog directly in TXPipe's
AnaCal layout (the saved catalogs are not full merged catalogs, so there is
no ingest), and the cluster catalog. Each ceci command then runs:

`TXAnacalSelection` → `TXSimpleRedshiftSourceTomography` →
`TXComputeShearCalibrationAnacal` → `CLClusterBinningRedshiftRichness` →
`CLClusterSourceSelect` → `CLClusterShearCalibrator` →
`CLClusterEnsembleProfiles`

with `config_per_rbin.yml` (`radial_calibration: true`) or
`config_all_rbin.yml` (`false`), which differ only in that line. The
configs of `same_z` and `z_true` differ only in the weights:

| Setting | Value | Why |
| --- | --- | --- |
| `delta_sigma` (global) | `false` | g_T: uniform weights, in the profiles and their response |
| `redshift_weight_criterion` (global) | `none` | |
| `redshift_cut_criterion`, `delta_z` | `catalog_redshift`, 0 | every source behind the lens, as `measure_selection_bias.py` |
| source bin | [0, 10] | all redshifts |
| `fiducial_cosmology` | [`../planck18_cosmology.yml`](../planck18_cosmology.yml) | Planck18, the cosmology the simulations lens with |

`planck18_cosmology.yml` is astropy's Planck18 in TXPipe's format (TXPipe
reads no neutrino mass, so the 0.06 eV neutrinos are in Ω_c); it enters only the radial-bin conversion, which is in arcmin here, so g_T does not depend on it.
The radial bins are those of `measure_selection_bias.py`: six log bins from
60″ to 408.1″.

## Estimator

`measure_bias.py` (the shared [`../measure_txpipe_bias.py`](../measure_txpipe_bias.py))
reads the calibrated profile x_i and the weight w_i of every source of the
profile (`cluster_source_quantities`); here x_i = g_T,i, w_i = 1
and Σcrit = 1. In each radial bin

    estimate = sum(w_i x_i) / sum(w_i)
    truth    = sum(w_i Σcrit,i R_i gT_true,i) / sum(w_i R_i)
    m        = estimate / truth − 1

with R_i the shear response of each galaxy and gT_true the true reduced
tangential shear; this is the estimator of `measure_selection_bias.py`.
For all radii, per_rbin sums the bins with weights sum(w), and all_rbin
uses all sources with its one response. Errors are jackknife errors over
the 100 realisations, with the response recomputed every time from the
pairs, selections and weights TXPipe used; the full-sample response and the
weights are checked against TXPipe's.

## Result

Orange squares: one response for all radial bins; blue circles: one per
radial bin. Top, g_T against the truth of the same sources; middle, the
fractional difference; bottom, the cross component.

![TXPipe tangential shear of the same_z simulations, with one response for all radial bins and one per radial bin](txpipe_samez.png)

m in 10⁻³ (`measure_selection_bias.py`: selected, corrected):

| Radius (arcsec) | Sources | per_rbin | all_rbin | measure_selection_bias.py |
| --- | --- | --- | --- | --- |
| 60–83 | 3,584 | −8.3 ± 4.9 | +27.9 ± 14.2 | −7.8 ± 4.4 |
| 83–114 | 6,713 | +3.7 ± 3.4 | +20.3 ± 9.2 | +3.4 ± 2.4 |
| 114–157 | 11,713 | −0.8 ± 2.1 | −2.2 ± 8.4 | +1.5 ± 1.9 |
| 157–215 | 21,218 | +1.0 ± 1.8 | −1.9 ± 5.3 | +1.5 ± 1.9 |
| 215–297 | 40,247 | −1.7 ± 1.4 | +2.4 ± 3.9 | +0.1 ± 1.3 |
| 297–408 | 75,927 | −1.3 ± 1.1 | −5.7 ± 2.5 | −1.5 ± 1.3 |
| all | 159,402 | −0.9 ± 0.7 | −0.8 ± 0.6 | −0.1 ± 0.6 |

Both runs are unbiased for all radii and agree with
`measure_selection_bias.py` within the errors (the sources differ by a few
at the bin edges). all_rbin tilts the profile,
because the response changes with radius (per_rbin R = 0.271 at 60″ to
0.260 at 408″; all_rbin R = 0.262).

## Five clusters

`build_txpipe_inputs.py --nclusters 5` splits the 100 realisations in five
clusters of 20 (seeds 0–19, 20–39, ...) and shifts cluster k and its sources
by 5k deg in RA (RA 180°–200°, Dec 0): five clusters of the same mass and
redshift, which TXPipe stacks with CLMM in `CLClusterEnsembleProfiles`. An
RA shift at Dec ≈ 0 is a rotation about the pole, so every separation and
shear angle is unchanged, and the response (one per stack) is that of the
one-cluster run.

The stacked profile of TXPipe (`cluster_profiles.pkl`) equals the weighted
mean of the sources above to 10⁻⁸ in every bin, so m is that of the table
above (`txpipe_samez_5cl.png` is the same figure). CLMM's sample covariance of
the five clusters (`cov_type: sample_covariance`) gives the error of the
profile with the response held fixed, and agrees with the jackknife of that
profile within the noise of five clusters (10⁻³, per_rbin):

| Radius (arcsec) | jackknife | CLMM sample covariance |
| --- | --- | --- |
| 60–83 | 14.0 | 7.4 |
| 83–114 | 9.2 | 4.1 |
| 114–157 | 8.7 | 8.9 |
| 157–215 | 5.8 | 8.3 |
| 215–297 | 4.7 | 3.9 |
| 297–408 | 3.4 | 2.5 |

The shape noise cancels between the 90°-rotated copies of each realisation
(see [`../README.md`](../README.md)), except for the pairs the selection
splits, so the statistical error comes from the selection: each
realisation selects more or fewer galaxies aligned with the shear, and
R_sel, measured on the same galaxies, corrects that. The error of m, which
recomputes R_sel from the same realisations, is the error of the R_sel
correction; the clusters of the stack are calibrated with the R_sel of all
of them, so their own selection noise stays in the profiles and in the CLMM
covariance.

## Files

| File | Content |
| --- | --- |
| `config_per_rbin.yml`, `config_all_rbin.yml` | the stage settings, with one response per radial bin or for all radial bins |
| `pipeline.yml` | the ceci pipeline template (`@INPUTS@`, `@HERE@` filled by `run_txpipe.sh`) |
| `run_txpipe.sh` | runs both configs and `measure_bias.py` |
| `measure_bias.py` | m per radial bin and for all radii (and the CLMM stack with several clusters), written to `output/bias.json`, and the figure |
| `txpipe_samez.png`, `txpipe_samez_5cl.png` | the figures, with one and five clusters |
