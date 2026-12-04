# cluster_with_selbias/txpipe_ztrue

Takes the true-redshift selection-bias simulations of
[`cluster_with_selbias`](../README.md) (case
`z_true`) through the TXPipe AnaCal cluster stages, and measures the
multiplicative bias of the calibrated excess surface density ΔΣ, with one
shear response per radial bin and with one for all radial bins. It is the
ΔΣ counterpart of
[`txpipe_samez`](../txpipe_samez/README.md).

All 100 realisations (both rotations, 952,200 rows) are the sources of a
single NFW halo (4×10¹⁴ M☉, c = 3.8, z = 0.25) at the tract centre. Every
source keeps its true redshift (0.04 to 9.3), in one source bin. The only
cut is `mag_i < 25.5`, evaluated on the baseline and the four sheared
magnitudes, so the response includes the selection response.

```bash
bash run_txpipe.sh [per_rbin|all_rbin ...]     # image env; one cluster
INPUTS=$SIMS/txpipe_5cl bash run_txpipe.sh     # five clusters (below)
```

`run_txpipe.sh` fills the input paths into `pipeline.yml`, runs ceci from
the TXPipe checkout (`TXPIPE_DIR`) for each config, and then
`measure_bias.py`. The inputs are pre-built on NERSC in
`/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/z_true/txpipe/`
(`txpipe_5cl/` for five clusters) by
[`../build_txpipe_inputs.py`](../build_txpipe_inputs.py)
`--case z_true [--nclusters 5]`; the outputs go to `output/` there (`SIMS`,
`INPUTS`, `OUT` override them). Each run takes about a minute.

TXPipe must have the Σcrit⁻² weights of `CLClusterShearCalibrator`
(`delta_sigma`, `redshift_weight_criterion`, `catalog_redshift_column`).

## What runs

`TXAnacalSelection` → `TXSimpleRedshiftSourceTomography` →
`TXComputeShearCalibrationAnacal` → `CLClusterBinningRedshiftRichness` →
`CLClusterSourceSelect` → `CLClusterShearCalibrator` →
`CLClusterEnsembleProfiles`

with `config_per_rbin.yml` (`radial_calibration: true`) or
`config_all_rbin.yml` (`false`), which differ only in that line. Against
the same_z configs:

| Setting | Value | Why |
| --- | --- | --- |
| `delta_sigma` (global) | `true` | ΔΣ profiles, and a response with the same Σcrit⁻² weights |
| `redshift_weight_criterion` (global) | `catalog_redshift`, column `mean_z` | Σcrit from the true redshift; the sheared versions use `mean_z_1p` ... |
| `redshift_cut_criterion`, `delta_z` | `catalog_redshift`, 0 | every source behind the lens, as `measure_selection_bias.py` |
| source bin | [0, 10] | all redshifts |
| `fiducial_cosmology` | `planck18_cosmology.yml` | the cosmology the simulations lens with |

`planck18_cosmology.yml` is astropy's Planck18 in TXPipe's format; TXPipe
reads no neutrino mass, so the 0.06 eV neutrinos are in Ω_c. Its Σcrit
matches astropy Planck18 to 5×10⁻⁴ (TXPipe's default fiducial cosmology,
h = 0.71, is off by 3%). The radial bins are those of
`measure_selection_bias.py`: six log bins from 60″ to 408.1″.

## Estimator

`measure_bias.py` (the shared
[`../measure_txpipe_bias.py`](../measure_txpipe_bias.py))
reads the calibrated ΔΣ_i and weight w_i = Σcrit,i⁻² of
every source of the profile (`cluster_source_quantities`). In each radial
bin

    ΔΣ      = sum(w_i ΔΣ_i) / sum(w_i)
    ΔΣ_true = sum(w_i Σcrit,i R_i gT_true,i) / sum(w_i R_i)
    m       = ΔΣ / ΔΣ_true − 1

with R_i the shear response of each galaxy and gT_true the true reduced
tangential shear; this is the estimator of `measure_selection_bias.py`.
For all radii, per_rbin sums the bins with weights sum(w) and all_rbin uses
all sources with one response. Errors are jackknife errors over the 100
realisations, with the Σcrit⁻²-weighted response recomputed every time
from the pairs and selections TXPipe used; the full-sample response, Σcrit
and weights are checked against TXPipe's.

## Result

Orange squares: one response for all radial bins; blue circles: one per
radial bin. Top, ΔΣ against the truth of the same sources; middle, the
fractional difference; bottom, the cross component.

![TXPipe ΔΣ of the z_true simulations, with one response for all radial bins and one per radial bin](txpipe_ztrue.png)

m in 10⁻³ (`measure_selection_bias.py`: selection-corrected, Planck18):

| Radius (arcsec) | Sources | per_rbin | all_rbin | measure_selection_bias.py |
| --- | --- | --- | --- | --- |
| 60–83 | 3,525 | −5.1 ± 6.8 | +32.7 ± 14.8 | −8.7 |
| 83–114 | 6,552 | −2.3 ± 2.8 | +22.2 ± 10.4 | +4.0 |
| 114–157 | 11,404 | +3.2 ± 3.1 | −1.4 ± 8.9 | +2.5 |
| 157–215 | 20,669 | −1.1 ± 2.7 | −3.9 ± 5.7 | +1.0 |
| 215–297 | 39,070 | −1.8 ± 1.8 | +1.1 ± 4.3 | −0.6 |
| 297–408 | 73,788 | −0.8 ± 1.6 | −5.0 ± 3.1 | −1.9 |
| all | 155,008 | −1.0 ± 1.0 | −0.6 ± 1.1 | −0.4 ± 1.1 |

Both runs are unbiased for all radii and agree with
`measure_selection_bias.py`. As for same_z, all_rbin tilts the profile
because the Σcrit⁻²-weighted response changes with radius (per_rbin
R = 0.263 at 60″ to 0.252 at 408″; all_rbin R = 0.253).

## Five clusters

As for same_z ([`txpipe_samez`](../txpipe_samez/README.md#five-clusters)),
`build_txpipe_inputs.py --nclusters 5` makes five clusters of 20
realisations each, at RA 180°, 185°, ..., 200° (Dec 0), with their sources
shifted with them, and TXPipe stacks them with CLMM. The stack equals the
Σcrit⁻²-weighted mean of the sources to 10⁻⁸ in every bin, so m is that of
the table above (`txpipe_ztrue_5cl.png` is the same figure). CLMM's sample
covariance of the five clusters (`cov_type: sample_covariance`) gives the
error of the profile with the response held fixed, and agrees with the
jackknife of that profile within the noise of five clusters (10⁻³,
per_rbin). As for same_z, the shape noise cancels between the rotated
copies, so the statistical error comes from the selection and its R_sel
correction: m, which recomputes R_sel from the same realisations, has a
smaller error than the profile at a fixed response.

| Radius (arcsec) | jackknife | CLMM sample covariance |
| --- | --- | --- |
| 60–83 | 15.1 | 9.9 |
| 83–114 | 10.3 | 5.5 |
| 114–157 | 9.4 | 7.6 |
| 157–215 | 6.3 | 7.6 |
| 215–297 | 5.1 | 6.4 |
| 297–408 | 3.9 | 1.2 |

## Files

| File | Content |
| --- | --- |
| `config_per_rbin.yml`, `config_all_rbin.yml` | the stage settings, with one response per radial bin or for all radial bins |
| `pipeline.yml` | the ceci pipeline template (`@INPUTS@`, `@HERE@` filled by `run_txpipe.sh`) |
| `planck18_cosmology.yml` | the fiducial cosmology (Planck18) |
| `run_txpipe.sh` | runs both configs and `measure_bias.py` |
| `measure_bias.py` | m per radial bin and for all radii (and the CLMM stack with several clusters), written to `output/bias.json`, and the figure |
| `txpipe_ztrue.png`, `txpipe_ztrue_5cl.png` | the figures, with one and five clusters |
