# DP2 AnaCal shear catalog — v0

> ⚠ **[Known problems](KNOWN_PROBLEMS.md)** — read before using v0: bright-star masking, the RA≈0 gap, PSF-moment units, calibration.

anacal/fpfs shear measurement on the LSST DP2 `deep_coadd` cell coadds, r/i/z,
run through the same xlens pipeline as HSC PDR3. Repo `dp2`, skymap
`lsst_cells_v2`, 820 tracts with `|b_gal| > 15`.

Software: **AnaCal v0.8.2**, **xlens v0.8.2**.

| document | contents |
|---|---|
| [null_tests.md](null_tests.md) | mean shear vs PSF, photometry, survey properties, shape; cluster control — wide and deep |
| [histograms.md](histograms.md) | 1-D and 2-D distributions of the catalog quantities — wide and deep |
| [sim.md](sim.md) | Flagship image simulation and the sim-vs-obs comparison |
| [KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) | caveats to read before using v0 |

| stage | collection | datasets |
|---|---|---|
| systematics | `u/xiangchl/anacal-v0/systematics` | 81,573 patches (mask, GAIA catalog) |
| measurement | `u/xiangchl/anacal-v0/measure` | 81,249 patch catalogs |
| merge | `u/xiangchl/anacal-v0/merge` | 820 tract catalogs, **146.34 M objects**, 144 columns, 129 GB |
| photo-z | `u/xiangchl/anacal-v0/photoz` | 81,249 patch (point estimates + p(z)) — FlexZBoost, riz gauss2 |
| merge+z | `u/xiangchl/anacal-v0/merge_withz` | 820 tracts × (shape, redshift table, p(z) qp.Ensemble) |
| diagnostics | `u/xiangchl/anacal-v0/diagnostics` | 820 × (meanshear, hist), basic cuts |
| diagnostics2 | `u/xiangchl/anacal-v0/diagnostics2` | 820 × (meanshear, hist), full cuts — [null tests](null_tests.md), [histograms](histograms.md) |
| sim | `u/xiangchl/anacal-v0/sim_flagship` | 73,454 patch catalogs over 757 tracts — [sim.md](sim.md) |
| sim merge | `u/xiangchl/anacal-v0/sim_flagship_merged` | 757 tract catalogs, **129.87 M objects**, 144 columns, 99 GB — same schema as `merge` |
| sim systematics (deep) | `u/xiangchl/anacal-v1/systematics_deep_fields` | 3,501 patches over the 43 deep-field tracts (ECDFS 13, EDFS 20, COSMOS 10); v1 config, noise correlation on |
| sim (deep) | `u/xiangchl/anacal-v0/sim_flagship_deep_fields` | 3,351 patch catalogs over 43 tracts |
| sim merge (deep) | `u/xiangchl/anacal-v0/sim_flagship_merged_deep_fields` | 43 tract catalogs, **8.79 M objects**, 144 columns, 6.5 GB — same schema as `merge` |
| sim vs obs | `u/xiangchl/anacal-v0/sim_obs_compare` | 635 tracts (sim ∩ obs) × binned sim/obs histograms |

Deep-field sims use the wide sim's code and saved configs (AnaCal `2472d0f`,
xlens `52f18f5`; systematics xlens `06fc44d` + `e82a0a3`)

Pipelines in `pipelines/`: each `bps_*.yaml` (slurm/parsl settings, collections,
tracts) runs an `anacal_*.yaml` pipeline; `cmd_*.sh` record the actual submit
commands. Simulation files:

| stage | bps (wide / deep) | pipeline |
|---|---|---|
| sim | [`bps_sim_measure_flagship.yaml`](pipelines/bps_sim_measure_flagship.yaml) (+ `_resume`) / [`bps_sim_measure_flagship_deep_fields.yaml`](pipelines/bps_sim_measure_flagship_deep_fields.yaml) | [`anacal_sim_measure_flagship.yaml`](pipelines/anacal_sim_measure_flagship.yaml) |
| sim merge | [`bps_merge_sim_flagship.yaml`](pipelines/bps_merge_sim_flagship.yaml) / [`bps_merge_sim_flagship_deep_fields.yaml`](pipelines/bps_merge_sim_flagship_deep_fields.yaml) | [`anacal_merge_sim_flagship.yaml`](pipelines/anacal_merge_sim_flagship.yaml) |
| sim vs obs | [`bps_compare_sim_obs.yaml`](pipelines/bps_compare_sim_obs.yaml) / — | [`anacal_compare_sim_obs.yaml`](pipelines/anacal_compare_sim_obs.yaml) |
| sim systematics (deep) | `DP2-v1/pipelines/bps_systematics_deep_fields.yaml` on CFS | `DP2-v1/pipelines/anacal_systematics.yaml` |

The two deep-field bps files were reconstructed on 2026-12-04 from the butler
record of the 2026-11-05 runs (originals not saved); their slurm resources are
not the original ones.

Band weights are FIXED survey-wide (r 0.2735, i
0.5373, z 0.1892 — the HSC values (need to update)); detection is the r,i,z
coadd with anacal's own per-cell inverse-variance weights.

## Shape Catalog

One row per primary detection, already filtered by `is_primary` and
`wsel > 1e-5`. `<b>` is `lsst_r`, `lsst_i`, `lsst_z`.

| column | meaning |
|---|---|
| `ra`, `dec` | sky position [deg] |
| `x1`, `x2` / `x1_det`, `x2_det` | patch pixel position, measurement / detection |
| `object_id`, `tract_id`, `patch_x`, `patch_y` | provenance; bootstrap over `tract_id` |
| `fpfs1_e1`, `fpfs1_e2` | band-combined FPFS ellipticity **ε₁, ε₂**, WCS-corrected |
| `fpfs1_de{1,2}_dg{1,2}` | shear response of the shape, ∂ε/∂g |
| `wsel`, `dwsel_dg{1,2}` | selection weight **w** and its shear response |
| `fpfs1_m00`, `fpfs1_m20` (+ `dm*_dg{1,2}`) | band-combined FPFS moments; `trace = (m00+m20)/m00` |
| `esq`, `desq_dg{1,2}` | ε₁²+ε₂² and its response — for an \|ε\| cut in one read |
| `n_mask_base` | Gaussian-weighted masked fraction [0,1] |
| `bkg`, `dbkg_dg{1,2}` | local background |
| `<b>_flux_fpfs1`, `<b>_flux_fpfs1_err`, `<b>_s2n_fpfs1` | per-band FPFS flux and S/N (+ `d*_dg{1,2}`) |
| `<b>_mag_fpfs1`, `<b>_mag_fpfs1_err` | ditto as magnitudes |
| `<b>_flux_gauss2`, `<b>_mag_gauss2` (+ `_err`, `d*_dg{1,2}`) | fixed-aperture Gaussian photometry — use these for magnitudes and colours |
| `<b>_ext_shapeHSM_HsmPsfMoments_{xx,yy,xy,flag}` | PSF second moments at the source |
| `<b>_ext_shapeHSM_HigherOrderMomentsPSF_{03..40}` | PSF moments up to 4th order |

Per-band shapes, the raw detection-band `fpfs_*` columns and the
per-band `fpfs1_m00`/`m20` are dropped by the merge — they exist only in
the per-patch `measure` catalogs.

**Cost.** The wide measurement (81,249 patches — r/i/z detection + forced
FPFS on the cell coadds) is the heavy stage: **~70 node-hours** (16 nodes ×
~4.4 h). The per-tract merge is cheap by comparison (~5 CPU-hours, a few
minutes on one node).

## Photo-z Catalog (FlexZBoost)

Per-object p(z) from a FlexZBoost model (DESC RAIL), trained on riz `gauss2`
magnitudes (the `anacal_riz_gauss2` catalog tag), z ∈ [0, 6] on 601 bins.
Run per patch (`xlens.processor.photoz.photoZPipe`), then combined per tract
by the merge with `do_flexzboost=true`. Each object is estimated for the
undistorted catalog **and** the four shear distortions (`1p, 1m, 2p, 2m`), so
the point estimates carry a full shear response.

`u/xiangchl/anacal-v0/merge_withz` — three per-tract products, all row-aligned
by `object_id`:

| dataset | storage | contents |
|---|---|---|
| `<b>_anacal_merged` | ArrowAstropy | the shape catalog (identical to `merge`; photo-z **not** joined in) |
| `<b>_anacal_flexzboost_redshift` | ArrowAstropy | `zmode/zbest/z025/z160/z500/z840/z975` × `_0/_1p/_1m/_2p/_2m` |
| `<b>_anacal_flexzboost_pdfs` | QPEnsemble | p(z) on the [0,6]/601 grid; `object_id` in the ensemble ancil |

`<b>` = `deep_coadd_cell`. Read the PDFs with `qp.read(path)` (or `butler.get`,
storage class `QPEnsemble`) and join back to the shape/redshift tables by
`object_id`. The deep fields carry the same three products in
`u/xiangchl/anacal-v0/merge_withz_deep_fields`.

Model: `.../DP2-v0/rail/projects/dp2_anacal/data/gold_dp2_anacal_v0/model_inform_fzboost.pkl`;
rail-project config in `.../DP2-v0/rail/config` (rail 2.0, self-contained, no
`rail_astro_tools` clone needed).

**Cost.** One full wide photo-z run is **~10 node-hours** (2 nodes × ~4.7 h;
81,249 single-threaded patch quanta, where the LSST-stack startup + 70 MB
model load per quantum dominate, not the FlexZBoost compute). The per-tract
merge+z adds ~0.7 node-hours (820 tracts, 4 nodes × ~10 min); the deep fields
are ~0.4 node-hours for photo-z plus a few minutes to merge.

## Footprint

Galaxy number density over the DP2 shear footprint (whole merged
catalog, before the diagnostics2 selection).

![galaxy number density](./figures2/ngal_all.png)

## Per-object shear

**ε** (`fpfs1_e{1,2}`) is the measured ellipticity, **w** (`wsel`) the
selection weight, and the weighted ellipticity that enters the estimator is
**e = w ε**.

```python
e1 = wsel * fpfs1_e1                                    # e₁ = w ε₁
e2 = wsel * fpfs1_e2                                    # e₂ = w ε₂
r1 = wsel * fpfs1_de1_dg1 + dwsel_dg1 * fpfs1_e1        # w ∂ε₁/∂g₁ + ε₁ ∂w/∂g₁
r2 = wsel * fpfs1_de2_dg2 + dwsel_dg2 * fpfs1_e2
response = 0.5 * (r1 + r2)
```

The shear of a bin is a **ratio of sums**, per-object shear is defined as
```python
g1 = e1 / (response + response_sel).mean()
g2 = e2 / (response + response_sel).mean()
```

`response` carries the shape response and the `wsel` part of the
selection response. **`response_sel` — the response of the cuts below —
is NOT included.** Those cuts are shear-dependent (an \|ε\| or S/N cut
selects on the quantity being measured) and their response depends on
how the sample is binned, so it has to be built once the binning is
fixed; `desq_dg{1,2}` is there to build the ±γ variant of the \|ε\| cut.
Without it the shear is biased at the level of the selection response,
typically a few percent.

Errors: bootstrap over **tracts** (`tract_id`), not objects —
neighbouring objects share a PSF model, a mask and a background.

Whole sample under the selection below: **20.02 M objects**,
⟨γ₁⟩ = −0.0000004, ⟨γ₂⟩ = +0.00012, mean response 0.347.

## Selection (diagnostics2)

| group | cut | keeps alone |
|---|---|---|
| basic | `lsst_i_mag_gauss2` < 24 | 79.27% |
| basic | `lsst_i_s2n_fpfs1` > 10 | 47.69% |
| basic | \|ε\| < 0.4 | 76.32% |
| basic | `n_mask_base` < 0.035 | 83.86% |
| basic | trace > 0.15 | 72.98% |
| colour | \|r−i\| < 1.3 / \|i−z\| < 1.3 | 92.62% / 96.91% |
| PSF ellipticity | PSF \|e1\| < 0.10 / \|e2\| < 0.10, in **all** of r,i,z | 99.18% / 98.34% |
| flux error | `flux_gauss2_err` < 200 (r) / < 400 (i) / < 600 (z) nJy | 94.57% / 89.84% / 90.27% |
| | **all combined** | **20.63%** (30.19 M of 146.34 M) |

The PSF-ellipticity and flux-error cuts are *survey-properties* selections, so
they choose where on the sky the sample comes from.

Results under this selection: [null tests](null_tests.md) ·
[histograms](histograms.md) · [image simulation](sim.md).
