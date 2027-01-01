# DP2 AnaCal shear catalog — v1

anacal/fpfs shear measurement on the LSST DP2 `deep_coadd` cell coadds, r/i/z,
wide field: **757 tracts** (`|b_gal| > 20`, list in
`DP2/tracts_galb20_ra10.txt` on CFS). Repo `dp2`, skymap `lsst_cells_v2`.

Software: **AnaCal 0.8.6** (commit `02d1769`), **xlens 0.8.6** (commit
`c109465`, "dp2 version 1"; includes `MergePipe.shape_weight_target`, the
tract-averaged noise correlation in the sims and the histogram option for the
optimal FPFS shape).

| document | contents |
|---|---|
| [null_tests.md](null_tests.md) | mean shear vs PSF (incl. 4th order), photometry, survey properties, shape, position; cluster control |
| [histograms.md](histograms.md) | 1-D and 2-D distributions under the default selection |

## Changes from v0

| | v0 | v1 |
|---|---|---|
| bright-star mask | not applied at image level | GAIA mask built per patch in `systematics` |
| PSF moments | pixel² (fixed later in `merge_withz_updated`) | arcsec² |
| photo-z | separate `merge_withz` | joined into `merge` (`zmode_*`, …) + p(z) |
| dereddening | none | `a_lsst_{r,i,z}` columns; cuts on dereddened mags |
| band-combined S/N | none | `fpfs1_s2n`, `fpfs1_ds2n_dg{1,2}` |
| `<b>_n_inputs` | not in the wide merge | in the merge (cell index fixed) |
| shape | FPFS ellipticity ε | optimal FPFS shape e = w_opt ε (below) |
| RA ≈ 0 strip | missing | included |

## Collections

| stage | collection | datasets |
|---|---|---|
| systematics | `u/xiangchl/anacal-v1/systematics` | 73,935 patches (mask, GAIA, PSF images) + 73,813 noise correlations |
| merge systematics | `u/xiangchl/anacal-v1/merge_systematics` | 757 per-tract mean noise correlations |
| measurement | `u/xiangchl/anacal-v1/measure` | 73,760 patch catalogs |
| photo-z | `u/xiangchl/anacal-v1/photoz` | 73,760 patches (point estimates + p(z)) — FlexZBoost, riz gauss2, v0 model |
| merge | `u/xiangchl/anacal-v1/merge` | 757 tracts × (catalog, p(z) `qp.Ensemble`), **137.07 M objects**, 254 columns, 881 GB |
| diagnostics2 | `u/xiangchl/anacal-v1/diagnostics2` | 757 × (meanshear, hist) — [null tests](null_tests.md), [histograms](histograms.md) |

Storage: repo `dp2` (`/global/cfs/cdirs/lsst/production/gen3/rubin/DP2/repo`);
the files of every collection above, and of the deep-field ones, are on CFS
in `/global/cfs/cdirs/desc-wl/projects/anacal/DP2/dp2-repo/anacal-v1/`
(symlinked from the user area `u/xiangchl/anacal-v1/` on pscratch). So are
the deep-field simulations; the wide simulation stays on pscratch until it is
finished.

Deep fields (43 tracts) are measured and shape-merged
(`u/xiangchl/anacal-v1/deep_fields/merge_shape`) but have no photo-z or
diagnostics yet. The v1 image simulation is [below](#image-simulation-flagship).

Pipelines in `pipelines/`: each `bps_*.yaml` runs an `anacal_*.yaml`;
`cmd_*.sh` record the submits; `run_diagnostics2.sh` runs bin ranges →
diagnostics2 → export → plots → footprint maps.

## Image simulation (Flagship)

Flagship galaxies (per-patch truth, 30″ buffer) drawn with the real cell
PSF and the tract-averaged noise correlation (for the noise, the variances
and the renoising), r/i/z, and measured as the data
(`anacal_sim_measure_flagship.yaml`). Merged as the data: the optimal FPFS
shape in the wide merge, plain ε in the deep one (as `deep_fields/merge_shape`). The compare
applies the default selection to both; only the data are dereddened (the
sim has no dust), and not in the deep fields, whose merge has no extinction columns.

| stage | wide | deep | status |
|---|---|---|---|
| measure | `u/xiangchl/anacal-v1/sim_flagship` (73,935 patches) | `u/xiangchl/anacal-v1/deep_fields/sim_flagship` (3,497 of 3,576 patches) | wide queued; deep done 2026-12-30 |
| merge | `u/xiangchl/anacal-v1/sim_flagship_merged` | `u/xiangchl/anacal-v1/deep_fields/sim_flagship_merged` (43 tracts) | wide not run; deep done |
| compare with data | `u/xiangchl/anacal-v1/sim_obs_compare` | `u/xiangchl/anacal-v1/deep_fields/sim_obs_compare` (43 tracts) | wide not run; deep done |

Needs xlens `c109465` or later (MeasureCoaddsPipe reads
`deep_coadd_systematics_noisecorr_6bands_tractavg`). The 79 missing deep
patches are tract edges (`Not enough valid pixels for noise estimation`); the
sim covers 3,457 of the 3,458 measured deep data patches.

### Deep fields: sim vs obs

43 tracts, default selection; obs solid, sim dashed. Means from the summed
histograms; plots by `DP2/scripts/plot_sim_obs.py`.

| quantity | sim | obs |
|---|---|---|
| resolution | 0.495 | 0.493 |
| shear response | 0.368 | 0.378 |
| r / i / z mag (gauss2) | 23.29 / 22.76 / 22.46 | 23.39 / 22.87 / 22.60 |
| \|e₁\| / \|e₂\| (= ε) | 0.077 / 0.078 | 0.080 / 0.081 |
| i S/N | 56.8 | 62.1 |
| selected objects | 1.169 M | 1.202 M |

![1-D distributions](./figures2_sim_deep/hist1d_all.png)
![magnitude vs resolution](./figures2_sim_deep/corner_mag_resolution.png)
![magnitude vs response](./figures2_sim_deep/corner_mag_response.png)
![colour-magnitude, r−i](./figures2_sim_deep/corner_cmd_i_rmi.png)
![colour-magnitude, i−z](./figures2_sim_deep/corner_cmd_i_imz.png)

## Shape catalog

Same columns as [v0](../dp2-v0/README.md#shape-catalog), with the shape
columns as below, plus the new ones:

| column | meaning |
|---|---|
| `fpfs1_e{1,2}` | **optimal FPFS shape** e = w_opt ε (below) |
| `fpfs1_de{i}_dg{j}` | its response ∂e/∂g = w_opt ∂ε/∂g + ε ∂w_opt/∂g |
| `esq`, `desq_dg{1,2}` | \|ε\|² of the FPFS ellipticity (input to w_opt) and its response |
| `wsel`, `dwsel_dg{1,2}` | detection/selection weight and its response, as in v0 |
| `fpfs1_s2n`, `fpfs1_ds2n_dg{1,2}` | band-combined FPFS S/N and its response |
| `a_lsst_{r,i,z}` | Galactic extinction [mag]; subtract from `*_mag_gauss2` |
| `zmode/zbest/z025/…` × `_0/_1p/_1m/_2p/_2m` | FlexZBoost point estimates, 5 shear versions |
| `<b>_n_inputs` | per-band visit count |

## Optimal FPFS shape

We define the optimal FPFS shape as e = w_opt ε, where ε is the FPFS
ellipticity and w_opt = f1(`fpfs1_s2n`) · f2(`esq`), with
f1 = A (s/50)^β / (1 + (s₀/s)^α) and f2 = exp(−esq / esq_scale),
parameters [A, α, s₀, β, esq_scale] = [2.0729, 1.5216, 20.037, −0.0018244,
0.048917] fitted on the wide merge. `fpfs1_e` stores e and `fpfs1_de_dg`
its response w_opt ∂ε/∂g + ε ∂w_opt/∂g; `esq` stays |ε|² and `wsel` is
unchanged. **Use `fpfs1_e` as is; do not multiply by w_opt again.**

## Per-object shear

As in [v0](../dp2-v0/README.md#per-object-shear), with the optimal FPFS
shape e = `fpfs1_e` in place of ε and w = `wsel`: R = w ∂e/∂g + e ∂w/∂g,
g = w e / ⟨R⟩ with the ensemble mean. The response of the hard cuts below is
**not** included.

## Selection (diagnostics2)

| group | cut | keeps alone |
|---|---|---|
| basic | `lsst_i_mag_gauss2` (dereddened) < 24 | 75.87% |
| basic | `lsst_i_s2n_fpfs1` > 10 | 41.90% |
| basic | `fpfs1_s2n` < 800 | 99.88% |
| basic | `n_mask_base` < 0.035 | 80.62% |
| basic | trace (m00+m20)/m00 > 0.15 | 62.65% |
| colour | \|r−i\| < 2 / \|i−z\| < 2 | 98.89% / 98.52% |
| PSF ellipticity | \|e1\|, \|e2\| < 0.10 in **all** of r,i,z | 94.47% |
| PSF 4th order | \|e4_1\|, \|e4_2\| < 0.025 in all of r,i,z | 86.50% |
| flux error | `flux_gauss2_err` < 200 (r) / 270 (i) / 600 (z) nJy | 89.31% / 82.95% / 93.56% |
| | **all combined** | **14.90%** (20.43 M of 137.07 M) |

No |ε| cut: f2 already suppresses large |ε| in the optimal shape. The S/N < 800 cut removes
stars, bright galaxies and blends: 0.12% of the merged catalog, 0.5% of
the sample passing the other cuts, carrying ⟨γ⟩ ≈ (−0.005, +0.007).

## Number and shape noise vs v0

Each version under its own current diagnostics2 selection, all tracts;
σ = std(w e)/⟨R⟩ per component (e = ε in v0, the optimal FPFS shape in v1),
averaged over the two; jackknife over tracts.

| | tracts | N | σ | N / σ² |
|---|---|---|---|---|
| v0 (ε) | 820 | 20.73 M | 0.346 ± 0.003 | 1.73 × 10⁸ |
| v1 (optimal FPFS shape) | 757 | 20.43 M | 0.290 ± 0.001 | 2.43 × 10⁸ (×1.40) |

## Footprint

Galaxy number density under the default selection (773 deg²: pixels with
fracdet ≥ 0.5 in the shear mask, b < −25°). Density varies across the field (lower
towards the Galactic plane at RA ≈ 295–305°); no cosmic-variance model is
applied yet.

![galaxy number density](./figures2/footprint/ngal_cut.png)

Whole merged catalog, and the mean response ∂ε/∂g of the FPFS ellipticity
(w_opt divided out of the optimal shape) under the selection:

![galaxy number density, all](./figures2/footprint/ngal_all.png)
![mean shape response](./figures2/footprint/response_cut.png)

## Open issues

* ⟨γ₁⟩ = (−0.36 ± 0.87) × 10⁻⁴, ⟨γ₂⟩ = (+2.91 ± 0.84) × 10⁻⁴ over the
  whole sample; ⟨γ₂⟩ shows no trend with magnitude, S/N or PSF FWHM
  (χ² p ≥ 0.15).
* γ₁ vs r-band PSF e4_1 slope −0.043 ± 0.010; needs a 4th-order leakage term.
* Trends with dec (γ₁), z PSF e1 (γ₁), z PSF e4_2 (γ₂) and r `n_inputs`
  (γ₁) at p < 0.01, without cosmic variance from simulations and without
  the correlation between bins (see [null tests](null_tests.md)).
