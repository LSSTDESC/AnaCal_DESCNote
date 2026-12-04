# image_test_sim_e2e

End-to-end image-simulation tests of the xlens / AnaCal shear pipeline:
simulate images with a known input lensing signal, run the same measurement and
merge steps as on real data, and check that the lensing signal can be recovered.

## Tests

| Folder | Lensing signal | Checks | Result |
| --- | --- | --- | --- |
| [`constant_shear/`](constant_shear/README.md) | constant shear, g1 = ±0.02 | multiplicative and additive bias m, c | m = +1.7×10⁻⁴ |
| [`cluster_same_z/`](cluster_same_z/README.md) | NFW halo, all sources at z = 1 | tangential shear in radial bins | m = −4.1×10⁻⁴ ± 0.2×10⁻⁴ over 60–408″ |
| [`cluster_z_true/`](cluster_z_true/README.md) | NFW halo, sources at their catalog redshifts | excess surface density ΔΣ in radial bins | m = −5.4×10⁻⁴ ± 0.3×10⁻⁴ over 60–408″ |
| [`cluster_with_selbias/`](cluster_with_selbias/README.md) | the two NFW cases, galaxies with their catalog shapes, cut at i < 25.5 | selection-bias correction of g_T and ΔΣ_T | same z: m = −8.3×10⁻³ before, −0.1×10⁻³ ± 0.6×10⁻³ after; true z: −10.8×10⁻³ before, −0.4×10⁻³ ± 1.1×10⁻³ after |

Each folder has its own README with the setup, the estimator, the files
and the numbers. `cluster_same_z` is also taken through TXPipe (ingest,
selection, calibration, gamma_t); that lives in
[`cluster_same_z/txpipe/`](cluster_same_z/txpipe/README.md). The
selection-bias simulations go through the TXPipe AnaCal cluster stages, with
one cluster and stacked as five, in
[`cluster_with_selbias/txpipe_samez/`](cluster_with_selbias/txpipe_samez/README.md) (g_T) and
[`cluster_with_selbias/txpipe_ztrue/`](cluster_with_selbias/txpipe_ztrue/README.md) (ΔΣ with Σcrit⁻² weights).

## Cluster profiles

`cluster_same_z`: tangential shear g_T and cross shear g_× against radius.

![Tangential and cross shear against radius, all sources at z = 1](cluster_same_z/tangential_shear.png)

`cluster_z_true`: tangential and cross excess surface density, ΔΣ_T and
ΔΣ_×, against radius.

![Tangential and cross excess surface density against radius, sources at their true redshifts](cluster_z_true/delta_sigma.png)

In each figure the top panel shows the measurement (points) on the truth
(line), the middle panel their fractional difference in units of 10⁻³,
and the bottom panel the cross component, which should be zero.

## Selection bias

[`cluster_with_selbias/`](cluster_with_selbias/README.md): the same two profiles for
galaxies with intrinsic shapes and a magnitude cut, without any selection,
with the selection but no correction, and with the selection-response
correction.

![Selection-bias correction of the tangential shear](cluster_with_selbias/selection_same_z.png)

![Selection-bias correction of the excess surface density](cluster_with_selbias/selection_z_true.png)

## What every test shares

The common code is in `e2e_common.py`; `e2e_plot.py` draws the profile
figures. The selection-bias tests differ in two points, described in
their README: the galaxies keep their shapes, and many realisations are
stacked.

- **Sky:** one tract of 3×3 patches centred on RA = Dec = 0, each patch
  1400×1400 inner pixels at 0.2″/pixel, with `patchBorder = 40` pixels of
  overlap between neighbouring patches.
- **Galaxies:** the CatSim2017 catalog (`OneDegSq.fits`), placed on a grid
  with 12″ spacing that extends beyond the tract edge (5625 galaxies,
  about 4900 of them on the tract). Only galaxies with a disk semi-major
  half-light radius of at most 2″ and i fainter than 20 are used (3655 of
  the 858,502 catalog galaxies are excluded): the tests are for isolated
  galaxies, and a bright galaxy several arcsec across spills light onto
  its grid neighbours. They are drawn round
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

### Setting up

The tests need the LSST Science Pipelines, AnaCal, xlens (commit `7098b7b`
or later, which has the external-detection edge cut and the
`external_detection_id_column` option) and the input galaxy catalog.
TXPipe is needed only for the TXPipe chain.

**On NERSC**, source the prepared environment:

```bash
source /global/cfs/cdirs/desc-wl/projects/anacal/setup/setup_image.sh
```

**Elsewhere**, start from a conda environment with the LSST stack
(`stackvana`), then install xlens from GitHub. AnaCal comes in through
xlens's requirements file, which pins the version xlens is tested with:

```bash
git clone https://github.com/mr-superonion/xlens.git    # or: git pull
cd xlens
conda install -c conda-forge --file requirements.txt     # installs AnaCal
pip install .
```

Re-run `pip install .` after every `git pull`: the scripts import the
installed xlens, not the checkout.

The input galaxy catalog (`OneDegSq.fits`) is in the xlens test-data
archive:

```bash
wget https://github.com/mr-superonion/xlens/releases/download/v0.5.3/catsim_test.tar.xz
tar xvfJ catsim_test.tar.xz
export CATSIM_DIR=$(realpath catsim_test)
```

For the TXPipe chain, clone TXPipe and point `TXPIPE_DIR` at it; its
stages also need the `sacc` and `parallel_statistics` Python packages.

### Running the tests

`run_all.sh` reproduces everything from scratch: the three simulations,
their measurements and figures and the TXPipe chain (about four minutes
on three cores), then the selection-bias tests and their TXPipe
cluster-stage runs (about an hour more; `SKIP_SELECTION=1` leaves them
out).

```bash
export CATSIM_DIR=/path/to/catsim_test       # folder with OneDegSq.fits
export TXPIPE_DIR=/path/to/TXPipe            # for the TXPipe chain
./run_all.sh
```

The steps can also be run one at a time; each test has a run script and a
measurement script. The run scripts of the three round-galaxy tests take
`--npix` (inner patch size), `--seed`, `--outdir` and `--no-save-images`;
`run_selection_sims.py` takes `--npix`, `--seed-start`, `--nseed` and
`--outdir`:

```bash
python constant_shear/run_constant_shear.py
python constant_shear/measure_constant_shear.py
python cluster_same_z/run_cluster_lensing.py
python cluster_same_z/measure_tangential_shear.py
python cluster_z_true/run_cluster_lensing.py
python cluster_z_true/measure_delta_sigma.py
./cluster_same_z/txpipe/run_gammat.sh        # needs cluster_same_z
python cluster_same_z/txpipe/compare_gammat.py
python cluster_with_selbias/run_selection_sims.py --case same_z   # also z_true
python cluster_with_selbias/measure_selection_bias.py --case same_z
python cluster_with_selbias/build_txpipe_inputs.py --case same_z [--nclusters 5]
SIMS=$PWD/cluster_with_selbias/same_z bash cluster_with_selbias/txpipe_samez/run_txpipe.sh
SIMS=$PWD/cluster_with_selbias/z_true bash cluster_with_selbias/txpipe_ztrue/run_txpipe.sh   # after --case z_true
```

The two `run_txpipe.sh` scripts default `SIMS` to the NERSC copies of the
simulations; `INPUTS=$SIMS/txpipe_5cl` runs the five-cluster inputs.

Only scripts, configs, READMEs and the figures shown in the READMEs are
kept under version control; catalogs, exposures and TXPipe outputs are regenerated.
