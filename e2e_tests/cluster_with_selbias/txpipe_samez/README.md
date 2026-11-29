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
T=/path/to/cluster_with_selbias/txpipe_samez
OUT=/path/to/output

# one response per radial bin
ceci $T/pipeline.yml config=$T/config_per_rbin.yml output_dir=$OUT/per_rbin \
    log_dir=$OUT/per_rbin/logs pipeline_log=$OUT/per_rbin/log.txt

# one response for all radial bins
ceci $T/pipeline.yml config=$T/config_all_rbin.yml output_dir=$OUT/all_rbin \
    log_dir=$OUT/all_rbin/logs pipeline_log=$OUT/all_rbin/log.txt

python $T/measure_bias.py --out $OUT
```

The inputs are pre-built on NERSC, in
`/global/cfs/cdirs/desc-wl/projects/anacal/image_test_sim_e2e/selection_bias/same_z/txpipe/`
(`shear_catalog.hdf5`, `cluster_catalog.hdf5`), by
[`../build_txpipe_inputs.py`](../build_txpipe_inputs.py) `--case same_z`;
the same script makes those of `z_true`. ceci runs from the TXPipe
checkout because `pipeline.yml` gives the fiducial cosmology relative to it.
Each run takes about a minute; `measure_bias.py` uses whichever of
`$OUT/per_rbin` and `$OUT/all_rbin` it finds.

TXPipe must have the AnaCal cluster stages that pair each cluster with the
sources of every sheared selection (`index/selection`, `selection_1p`, ...
in `cluster_shear_selection`). Earlier versions pair only the baseline
sample and miss the galaxies that enter a sheared selection.

## What runs

`../build_txpipe_inputs.py` writes the shear catalog directly in TXPipe's
AnaCal layout (the saved catalogs are not full merged catalogs, so there is
no ingest), and a one-cluster catalog. Each ceci command then runs:

`TXAnacalSelection` → `TXSimpleRedshiftSourceTomography` →
`TXComputeShearCalibrationAnacal` → `CLClusterBinningRedshiftRichness` →
`CLClusterSourceSelect` → `CLClusterShearCalibrator` →
`CLClusterEnsembleProfiles`

with `config_per_rbin.yml` (`radial_calibration: true`) or
`config_all_rbin.yml` (`false`), which differ only in that line, passed to
ceci on the command line with the output folder. The radial bins are those of
`measure_selection_bias.py`: six log bins from 60″ to 408.1″.

## Estimator

`measure_bias.py` reads the calibrated g_T of every source of the profile
(`cluster_source_quantities`). In each radial bin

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
`measure_selection_bias.py` bin by bin (−0.2 ± 0.7 for all radii; the
difference is the noise of the selection response estimated in each radial
bin). all_rbin is unbiased for all radii but tilts the profile, because the
shear response changes with radius (0.271 to 0.260).

## Files

| File | Content |
| --- | --- |
| `config_per_rbin.yml`, `config_all_rbin.yml` | the stage settings, with one response per radial bin or for all radial bins |
| `pipeline.yml` | the ceci pipeline, on the pre-built inputs |
| `measure_bias.py` | m per radial bin and for all radii, written to `output/bias.json`, and the figure |
| `txpipe_samez.png` | the figure above |
