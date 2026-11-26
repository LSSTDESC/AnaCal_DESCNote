# cluster_same_z/txpipe

Takes the merged catalog of [`cluster_same_z`](../README.md) through
TXPipe: a file-mode ingest, then the selection, calibration and
tangential-shear stages.

TXPipe itself is not modified; the extra stage here is loaded through
`python_paths`. The checkout to use is given by `TXPIPE_DIR`.

The three `*.yml` files are templates with `@...@` placeholders for
paths. `run_gammat.sh` fills them in from its own location and writes the
resolved copies to `output/`, so this folder can live anywhere.

```bash
./run_gammat.sh        # needs ../merged.fits
python compare_gammat.py
```

## Ingest

TXPipe's `TXIngestAnacal` only reads merged catalogs from an LSST butler.
`anacal_fits_ingest.py` adds `TXIngestAnacalFits`, a subclass that reads
one merged catalog from a FITS file and reuses the parent's column
processing, HDF5 layout and aliases unchanged. `ingest.yml` runs it on
`../merged.fits` and writes `output/shear_catalog.hdf5` (tagged
`catalog_type = "anacal"`, one row per merged galaxy).

The ingest needs three column groups that a simulation does not have by
itself. `../../e2e_common.py` puts them into the merged catalog:

| Columns | Value in the simulations |
| --- | --- |
| `zmode_0`, `zmode_1p`, `zmode_1m`, `zmode_2p`, `zmode_2m` | the truth redshift, identical in all five, so the redshift has no shear response |
| `lsst_a_r`, `lsst_a_i`, `lsst_a_z` | zero (no dust) |
| `lsst_<band>_ext_shapeHSM_HsmPsfMoments_*` | measured by the pipeline (`doPsfHsmMoments = True`) |

Because the redshift is already in the merged catalog, no separate photo-z
catalog is needed.

## Selection, calibration and gamma_t

`run_gammat.sh` runs the whole chain:

1. `ingest.yml`: `TXIngestAnacalFits`.
2. `build_ancillary.py lens`: the lens position (the halo, at
   RA = Dec = 0) and uniform randoms over the footprint.
3. `pipeline_calib.yml`: `TXAnacalSelection`,
   `TXSimpleRedshiftSourceTomography`, `TXComputeShearCalibrationAnacal`,
   `TXShearCalibration`.
4. `build_ancillary.py metadata`: the tracer metadata, from the counts the
   calibration wrote.
5. `pipeline_gammat.yml`: `TXJackknifeCenters`, `TXGammaTFieldCenters`.

The chain is split into two ceci pipelines because the gamma_t stage needs
the tracer-metadata file built from the calibration output.

All settings are in `config.yml`.

- **Cuts remove no galaxy.** `s2n_min: 0`, magnitude and colour limits at
  50, `mask_threshold: 2`, `T_min: -1e30`, `emax: 1e10`. All 4761 galaxies
  are selected in the baseline and in the four sheared variants, so the
  selection response is zero.
- **One source bin**, 0.5 < z < 1.5, from `mean_z`.
- **Mean shear is not subtracted**: for a cluster field it is signal.
- **gamma_t bins:** six log bins from 1.0′ to 6.3′ (60–378″), no bin slop,
  shape-noise errors, no randoms subtraction.

## Result

`compare_gammat.py` compares TXPipe's gamma_t with the truth.

| Radius (arcsec) | Galaxies | Truth | Per-bin response | Global response | TXPipe | TXPipe error | TXPipe vs truth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60–82 | 71 | 0.07218 | 0.07205 | 0.07347 | 0.07252 | 0.00433 | +0.5% |
| 82–111 | 132 | 0.05855 | 0.05849 | 0.05632 | 0.05614 | 0.00318 | −4.1% |
| 111–151 | 220 | 0.04734 | 0.04731 | 0.04990 | 0.04995 | 0.00247 | +5.5% |
| 151–205 | 420 | 0.03675 | 0.03673 | 0.03502 | 0.03489 | 0.00178 | −5.1% |
| 205–278 | 768 | 0.02738 | 0.02738 | 0.02667 | 0.02663 | 0.00132 | −2.7% |
| 278–378 | 1440 | 0.01994 | 0.01994 | 0.02003 | 0.02000 | 0.00096 | +0.3% |

TXPipe divides every galaxy by one response for the whole sample
(R = 0.1313), while the per-galaxy response varies strongly with
brightness and size. A bin of 71–1440 galaxies does not have the
sample-average response, so its gamma_t scatters around the truth by a few
per cent; the scatter has no consistent sign.

The "global response" column is sum(eT) / (N × 0.1313) recomputed from
the merged catalog, i.e. TXPipe's estimator. TXPipe's numbers follow it to
within 0.4% in five bins, which shows the ingest, the sign conventions and
the binning are right. In the innermost bin they differ by 1.3%; that
difference has not been tracked down. The "per-bin response" column is the
estimator of `../measure_tangential_shear.py`.

## Files

| File | Content |
| --- | --- |
| `anacal_fits_ingest.py` | the file-mode ingest stage |
| `config.yml` | settings of every stage |
| `ingest.yml` | ceci pipeline for the ingest |
| `pipeline_calib.yml`, `pipeline_gammat.yml` | ceci pipelines for selection and calibration, and for gamma_t |
| `build_ancillary.py` | lens position, randoms and tracer metadata |
| `run_gammat.sh` | runs the chain in order |
| `compare_gammat.py` | compares TXPipe's gamma_t with the truth |
| `output/` | all TXPipe outputs: shear, selection, tomography and binned catalogs, `gammat_field_center.sacc`, its plot, `gammat_comparison.json`, logs |
