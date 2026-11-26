# image_test_sim_e2e

End-to-end image-simulation tests of the xlens / AnaCal shear pipeline:
simulate images with a known input lensing signal, run the same measurement and
merge steps as on real data, and check that the lensing signal can be recovered.

## Tests

| Folder | Lensing signal | Checks | Result |
| --- | --- | --- | --- |
| [`constant_shear/`](constant_shear/README.md) | constant shear, g1 = ±0.02 | multiplicative and additive bias m, c | m = +2.0×10⁻⁴ |
| [`cluster_same_z/`](cluster_same_z/README.md) | NFW halo, all sources at z = 1 | tangential shear in radial bins | m = −2.7×10⁻⁴ ± 4.7×10⁻⁴ over 60–408″ |
| [`cluster_z_true/`](cluster_z_true/README.md) | NFW halo, sources at their catalog redshifts | excess surface density ΔΣ in radial bins | m = −4.2×10⁻⁴ ± 4.8×10⁻⁴ over 60–408″ |

Each folder has its own README with the setup, the estimator, the files
and the numbers. `cluster_same_z` is also taken through TXPipe (ingest,
selection, calibration, gamma_t); that lives in
[`cluster_same_z/txpipe/`](cluster_same_z/txpipe/README.md).

## Cluster profiles

`cluster_same_z`: tangential shear g_T and cross shear g_× against radius.

![Tangential and cross shear against radius, all sources at z = 1](cluster_same_z/tangential_shear.png)

`cluster_z_true`: tangential and cross excess surface density, ΔΣ_T and
ΔΣ_×, against radius.

![Tangential and cross excess surface density against radius, sources at their true redshifts](cluster_z_true/delta_sigma.png)

In each figure the top panel shows the measurement (points) on the truth
(line), the middle panel their fractional difference in units of 10⁻³,
and the bottom panel the cross component, which should be zero. The two
noisier bins near 100″ and 140″ are caused by one bright, extended galaxy
whose light reaches its grid neighbours (see the `cluster_same_z` README).

## What every test shares

The common code is in `e2e_common.py`; `e2e_plot.py` draws the profile
figures.

- **Sky:** one tract of 3×3 patches centred on RA = Dec = 0, each patch
  1400×1400 inner pixels at 0.2″/pixel, with `patchBorder = 40` pixels of
  overlap between neighbouring patches.
- **Galaxies:** the CatSim2017 catalog (`OneDegSq.fits`), placed on a grid
  with 12″ spacing that extends beyond the tract edge (5625 galaxies,
  about 4900 of them on the tract). They are drawn round
  (`force_isotropic = True`) with exponential bulge and disk
  (`force_galaxy_profile = 2`), so there is no shape noise and one
  realisation is enough.
- **Images:** LSST r, i and z, without noise (`draw_image_noise = False`).
- **Detection:** the truth catalog (sky positions, `wsel = 1`, zero
  selection response, since truth positions cannot respond to shear).
  The whole truth catalog is passed in; nothing is cut by the scripts.
- **Link to the truth:** the detection catalog carries a `truth_id`
  column, the row number in the truth catalog. With
  `external_detection_id_column = "truth_id"` the pipeline writes it out as
  `object_id`, so every merged row points at its truth row and no position
  matching is needed.
- **Edge cut:** `MeasureCoaddsPipe` drops external detections within
  `anacal.bound` pixels (default 35) of the edge of a patch image, the
  margin internal detection has always had. Between patches this removes
  only part of the 40-pixel overlap that `is_primary` discards anyway; on
  the tract edge, where the skymap gives a patch no border, it leaves a
  35-pixel margin. Of the 5625 detections about 865 are dropped, either
  off the tract or in that margin.
- **Measurement:** every patch is force-measured in the three bands with
  `MeasureCoaddsPipe`, with noise-bias correction off and PSF moments on.
- **Merge:** `MergePipe` joins the nine patch catalogs, keeps the
  `is_primary` rows and combines the bands. No galaxy may appear twice in
  the merged catalog, which the code asserts.
- **Output:** only the merged tract catalog is written (plus truth,
  detection and the exposures under `image/`); no per-patch or per-band
  measurement catalog is saved. The merged catalog also carries the columns
  TXPipe's ingest needs that a simulation lacks: `zmode_*` (the truth
  redshift) and `lsst_a_<band>` (zero extinction).

In each test one script simulates, measures and merges, and a separate
script estimates the shear from the written merged catalog.

## Running

`run_all.sh` reproduces everything from scratch (about four minutes on
three cores): the three simulations, their measurements and figures, and
the TXPipe chain.

```bash
source ~/setup_env_image.sh                  # conda env with the LSST stack
export CATSIM_DIR=/path/to/catsim_test       # folder with OneDegSq.fits
export XLENS_DIR=/path/to/xlens              # default: ../xlens
export TXPIPE_DIR=/path/to/TXPipe            # for the TXPipe chain
./run_all.sh
```

The steps can also be run one at a time; each test has a run script and a
measurement script, and every run script takes `--npix` (inner patch
size), `--seed`, `--outdir` and `--no-save-images`:

```bash
export PYTHONPATH=$XLENS_DIR:$PYTHONPATH     # prepend, do not replace
python constant_shear/run_constant_shear.py
python constant_shear/measure_constant_shear.py
python cluster_same_z/run_cluster_lensing.py
python cluster_same_z/measure_tangential_shear.py
python cluster_z_true/run_cluster_lensing.py
python cluster_z_true/measure_delta_sigma.py
./cluster_same_z/txpipe/run_gammat.sh        # needs cluster_same_z
python cluster_same_z/txpipe/compare_gammat.py
```

`PYTHONPATH` must be prepended to, not replaced: the LSST stack is found
through it. The xlens checkout needs the external-detection edge cut and
the `external_detection_id_column` option.

Only scripts, READMEs and the two profile figures are kept under version
control; catalogs, exposures and TXPipe outputs are regenerated.
