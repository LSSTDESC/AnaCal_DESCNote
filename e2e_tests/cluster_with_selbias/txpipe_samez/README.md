# cluster_with_selbias/txpipe_samez

Takes the same-redshift selection-bias simulations of
[`cluster_with_selbias`](../README.md) through the TXPipe AnaCal cluster
stages, and measures the multiplicative bias of the calibrated tangential
shear profile, with one shear response per radial bin and with one for all
radial bins.

All 100 realisations (both rotations, 952,200 rows) are the sources of a
single cluster at the tract centre, in one source redshift bin. The only cut
is `mag_i < 25.5`, evaluated on the baseline and the four sheared
magnitudes, so the response includes the selection response.

```bash
bash run_txpipe.sh [per_rbin|all_rbin ...]                 # image env; one cluster
INPUTS=$SIMS/txpipe_5cl bash run_txpipe.sh                 # five clusters (below)
```

`run_txpipe.sh` fills the input folder into `pipeline.yml`, runs ceci from
the TXPipe checkout (`TXPIPE_DIR`; `pipeline.yml` gives the fiducial
cosmology relative to it) for each config, and then `measure_bias.py`. The
inputs are pre-built on NERSC in
`/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/same_z/`
`txpipe/` (one cluster) and `txpipe_5cl/` (five clusters), by
[`../build_txpipe_inputs.py`](../build_txpipe_inputs.py) `--case same_z
[--nclusters 5]`; the outputs go to `output/` there. Each run takes about a
minute.

The configs need the current TXPipe cluster stages: `variant_pairs` in
`CLClusterSourceSelect` pairs each cluster with the sources of every
sheared selection (`index_1p` ... in `cluster_shear_selection`), and
`shear_calibration: cluster_stack` calibrates the profiles with the
response of `CLClusterShearCalibrator`.

## What runs

`../build_txpipe_inputs.py` writes the shear catalog directly in TXPipe's
AnaCal layout (the saved catalogs are not full merged catalogs, so there is
no ingest), and the cluster catalog (one cluster, or five with
`--nclusters 5`). Each ceci command then runs:

`TXAnacalSelection` → `TXSimpleRedshiftSourceTomography` →
`TXComputeShearCalibrationAnacal` → `CLClusterBinningRedshiftRichness` →
`CLClusterSourceSelect` → `CLClusterShearCalibrator` →
`CLClusterEnsembleProfiles`

with `config_per_rbin.yml` (`radial_calibration: true`) or
`config_all_rbin.yml` (`false`), which differ only in that line, passed to
ceci on the command line with the output folder. The radial bins are those of
`measure_selection_bias.py`: six log bins from 60″ to 408.1″.

## Estimator

`measure_bias.py` (the shared [`../measure_txpipe_bias.py`](../measure_txpipe_bias.py),
with uniform weights) reads the calibrated g_T of every source of the
profile (`cluster_source_quantities`). In each radial bin

    m = mean(g_T) / [ sum(R_i * gT_true) / sum(R_i) ] - 1

For all radii, each run is compared with the truth of its own estimator:
per_rbin sums the bins (sum_k N_k mean_k against sum_k N_k truth_k);
all_rbin is mean(e_T) / R over all sources against the response-weighted
truth of all of them, as in `measure_selection_bias.py`. Errors are
jackknife errors over the 100 realisations, with the response recomputed
every time from the pairs and selections TXPipe used.

## Result

Orange squares: one response for all radial bins; blue circles: one per
radial bin. Top, g_T against the truth of the same sources; middle, the
fractional difference; bottom, the cross component.

![TXPipe tangential shear of the same_z simulations, with one response for all radial bins and one per radial bin](txpipe_samez.png)

m in 10⁻³:

| Radius (arcsec) | Selected | per_rbin | all_rbin |
| --- | --- | --- | --- |
| 60–83 | 3,584 | −8.3 ± 4.9 | +27.9 ± 14.2 |
| 83–114 | 6,713 | +3.7 ± 3.4 | +20.3 ± 9.2 |
| 114–157 | 11,713 | −0.8 ± 2.1 | −2.2 ± 8.4 |
| 157–215 | 21,218 | +1.0 ± 1.8 | −1.9 ± 5.3 |
| 215–297 | 40,247 | −1.7 ± 1.4 | +2.4 ± 3.9 |
| 297–408 | 75,927 | −1.3 ± 1.1 | −5.7 ± 2.5 |
| all | 159,402 | −0.9 ± 0.7 | −0.8 ± 0.7 |

per_rbin agrees with the selection-corrected estimate of
`measure_selection_bias.py` bin by bin (−0.1 ± 0.6 for all radii; the
difference is the noise of the selection response estimated in each radial
bin). all_rbin is unbiased for all radii but tilts the profile, because the
shear response changes with radius (0.271 to 0.260).

## Five clusters

`build_txpipe_inputs.py --nclusters 5` splits the 100 realisations in five
clusters of 20 (seeds 0–19, 20–39, ...) and shifts cluster k and its sources
by 5k deg in RA (RA 180°–200°, Dec 0): five clusters of the same mass and
redshift, which TXPipe stacks with CLMM in `CLClusterEnsembleProfiles`. An
RA shift at Dec ≈ 0 is a rotation about the pole, so every separation and
shear angle is unchanged, and the response (one per stack) is that of the
one-cluster run.

The stacked profile of TXPipe (`cluster_profiles.pkl`) equals the weighted
mean of the sources above to 10⁻⁸ in every bin, so m is the same as with
one cluster (−0.9 ± 0.7 per_rbin, −0.8 ± 0.7 all_rbin;
`txpipe_samez_5cl.png` is the figure above). CLMM's sample covariance of the
five clusters (`cov_type: sample_covariance`) gives the error of the profile
with the response held fixed; it agrees with the jackknife of that profile
within the noise of five clusters (10⁻³, per_rbin):

| Radius (arcsec) | jackknife | CLMM sample covariance |
| --- | --- | --- |
| 60–83 | 14.0 | 7.4 |
| 83–114 | 9.2 | 4.1 |
| 114–157 | 8.7 | 8.9 |
| 157–215 | 5.8 | 8.4 |
| 215–297 | 4.7 | 3.9 |
| 297–408 | 3.4 | 2.5 |

The shape noise cancels between the 90°-rotated copies of each realisation
(see [`../README.md`](../README.md)), except for the pairs the selection
splits, so the statistical error comes from the selection: each realisation selects more or fewer
galaxies aligned with the shear, and R_sel, measured on the same galaxies,
corrects that. The error of m, which recomputes R_sel from the same
realisations, is the error of the R_sel correction; the clusters of the
stack are calibrated with the R_sel of all of them, so their own selection
noise stays in the profiles and in the CLMM covariance.

## Files

| File | Content |
| --- | --- |
| `config_per_rbin.yml`, `config_all_rbin.yml` | the stage settings, with one response per radial bin or for all radial bins |
| `pipeline.yml` | the ceci pipeline template (`@INPUTS@` filled by `run_txpipe.sh`) |
| `run_txpipe.sh` | runs both configs and `measure_bias.py` |
| `measure_bias.py` | m per radial bin and for all radii (and the CLMM stack with several clusters), written to `output/bias.json`, and the figure |
| `txpipe_samez.png`, `txpipe_samez_5cl.png` | the figures, with one and five clusters |
