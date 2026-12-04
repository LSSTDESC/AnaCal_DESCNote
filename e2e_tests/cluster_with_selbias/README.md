# cluster_with_selbias

Test of the selection-bias correction: the two cluster-lensing cases of
[`../cluster_same_z`](../cluster_same_z/README.md) (tangential shear g_T)
and [`../cluster_z_true`](../cluster_z_true/README.md) (excess surface
density ΔΣ_T), with a magnitude cut on the sources. The cut biases the
profile by about −1%; adding the selection response to the shear response
removes the bias.

The tract, bands, truth detection, measurement and merge are those of the
[top-level README](../README.md). Two things differ.

- **Galaxies keep their catalog shapes** (`force_isotropic = False`). A
  magnitude cut biases the shear only through the intrinsic shapes: the
  measured flux of a galaxy depends on how its shape is aligned with the
  shear (here dmag/dg ≈ 2 e), so a cut keeps slightly more galaxies of
  one alignment. Round galaxies show no selection bias.
- **Rotated pairs, many realisations.** Every realisation is drawn twice,
  the second time with each galaxy rotated in place by 90° under the same
  lensing (truth `angles` + π/2, set by the run script; positions and
  shear do not change). The two copies have opposite intrinsic
  ellipticities, so shape noise cancels in their sum, except for pairs
  the selection splits, which is the selection bias itself. 100
  realisations with different galaxies are stacked (952,200 rows per
  case), because only the few galaxies close to the cut constrain the
  selection response: about three per tract and shear component.

## Selection

The sample is cut at `mag < 25.5`, where `mag` is the i-band magnitude
from the FPFS flux (`lsst_i_mag_fpfs1`). The run script also writes the
magnitude each galaxy would have under a small extra shear, Δg = 0.02:

    mag_1p = mag + Δg * dmag/dg1        mag_1m = mag − Δg * dmag/dg1
    mag_2p = mag + Δg * dmag/dg2        mag_2m = mag − Δg * dmag/dg2

with `dmag/dg` from the catalog (`lsst_i_dmag_fpfs1_dg1`, `..._dg2`).
Cutting on these gives the sheared samples S₁₊, S₁₋, S₂₊, S₂₋.

## Estimator

Per galaxy, as in the other tests,

    e_i  = wsel * fpfs1_e_i
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i
    R    = (R_11 + R_22) / 2
    u    = 1 / Σcrit     (true z;  u = 1 for same z)

For a radial bin, with S the selected sample:

    uncorrected = sum_S(u * eT) / sum_S(u² * R)
    corrected   = sum_S(u * eT) / [ sum_S(u² * R) + N_bin * R_sel ]

    R_sel    = (R_sel,11 + R_sel,22) / 2
    R_sel,ii = [ sum_{S_i+}(u² * e_i) − sum_{S_i−}(u² * e_i) ] / (2 Δg N)

N is the number of galaxies in S and N_bin the number in the bin. With
u = 1 this is the correction of g_T; with u = 1/Σcrit it is the
Σcrit⁻²-weighted selection response of ΔΣ_T. R_sel is one number for the
whole catalog (all radii), not one per bin.

The truth and the bias are

    truth = sum_S(u * R * gT_true) / sum_S(u² * R)        m = estimate / truth − 1

with gT_true the true reduced shear. "No selection" is the same estimate
on all galaxies, without a selection response. Errors are jackknife
errors over the 100 realisations, with R_sel recomputed each time.

## Scripts

| Script | What it does |
| --- | --- |
| `run_selection_sims.py` | for each seed: builds the lensed truth catalog, simulates, measures and merges the tract for both rotations, and writes `catalog/seed_<seed>.fits` |
| `measure_selection_bias.py` | stacks the catalogs, applies the cut, estimates the three profiles and draws the figure |
| `build_txpipe_inputs.py` | writes the TXPipe AnaCal shear catalog and a one-cluster catalog of a case to `<case>/txpipe/`; `--nclusters 5` splits the realisations in five clusters 5° apart, to `<case>/txpipe_5cl/` |
| `measure_txpipe_bias.py` | the bias of the TXPipe profiles (g_T or ΔΣ), and of TXPipe's CLMM stack, shared by the two TXPipe folders |
| `planck18_cosmology.yml` | Planck18 in TXPipe's fiducial-cosmology format, the cosmology of the two TXPipe folders |
| [`txpipe_samez/`](txpipe_samez/README.md) | the same_z catalogs through the TXPipe AnaCal cluster stages, and their bias per radial bin and for all radii |
| [`txpipe_ztrue/`](txpipe_ztrue/README.md) | the z_true catalogs through the TXPipe AnaCal cluster stages (ΔΣ, Σcrit⁻² weights), and their bias |

```bash
python run_selection_sims.py --case same_z|z_true [--seed-start 0] [--nseed 100]
python measure_selection_bias.py --case same_z|z_true [--mag-cut 25.5]
```

One tract (both rotations) takes about 45 s on one core. Seeds already on
disk are skipped, so several processes with different seed ranges can
fill the same folder; `../run_all.sh` runs three.

## Files

| File | Content |
| --- | --- |
| `<case>/catalog/seed_<seed>.fits` | both rotations of one realisation: shapes, responses, `mag`, `mag_1p` … `mag_2m`, and the truth shear, redshift and offsets of each row |
| `<case>/config.json` | run settings |
| `<case>/summary.json` | per-bin results with and without the cut |
| `selection_same_z.png`, `selection_z_true.png` | the figures below |

No images and no full merged catalogs are kept.

## Result

In both figures: green triangles, no selection; orange squares, selected
without the correction; blue circles, selected with it. Each is compared
with the truth of its own sample (the line is the truth of the selected
sample). The bottom panel shows the cross component of all three.

213,506 (same z) and 213,383 (true z) of the 952,200 rows pass the cut.

| | same z | true z |
| --- | --- | --- |
| R_sel / mean shear response | −0.82% ± 0.05% | −1.04% ± 0.08% |
| m, no selection | −0.5×10⁻³ ± 0.2×10⁻³ | −0.6×10⁻³ ± 0.2×10⁻³ |
| m, selected, uncorrected | −8.3×10⁻³ ± 0.7×10⁻³ | −10.8×10⁻³ ± 1.0×10⁻³ |
| m, selected, corrected | −0.1×10⁻³ ± 0.6×10⁻³ | −0.4×10⁻³ ± 1.1×10⁻³ |

(all radii, 60–408″; the no-selection value is the small bias of the
round-galaxy tests.)

### Same redshift: g_T

![Tangential shear without selection, with selection, and corrected](selection_same_z.png)

| Radius (arcsec) | Selected | m uncorrected (10⁻³) | m corrected (10⁻³) |
| --- | --- | --- | --- |
| 60–83 | 3,584 | −15.7 ± 4.4 | −7.8 ± 4.4 |
| 83–114 | 6,713 | −4.6 ± 2.3 | +3.4 ± 2.4 |
| 114–157 | 11,713 | −6.7 ± 1.9 | +1.5 ± 1.9 |
| 157–215 | 21,218 | −6.7 ± 2.0 | +1.5 ± 1.9 |
| 215–297 | 40,247 | −8.1 ± 1.4 | +0.1 ± 1.3 |
| 297–408 | 75,921 | −9.7 ± 1.4 | −1.5 ± 1.3 |
| all | 159,396 | −8.3 ± 0.7 | −0.1 ± 0.6 |

### True redshifts: ΔΣ_T

![Excess surface density without selection, with selection, and corrected](selection_z_true.png)

| Radius (arcsec) | Selected | m uncorrected (10⁻³) | m corrected (10⁻³) |
| --- | --- | --- | --- |
| 60–83 | 3,597 | −18.1 ± 5.6 | −8.7 ± 5.7 |
| 83–114 | 6,708 | −5.9 ± 2.8 | +4.0 ± 3.0 |
| 114–157 | 11,676 | −7.8 ± 2.4 | +2.5 ± 2.5 |
| 157–215 | 21,209 | −9.5 ± 2.4 | +1.0 ± 2.5 |
| 215–297 | 40,226 | −11.1 ± 2.2 | −0.6 ± 2.2 |
| 297–408 | 75,900 | −12.4 ± 1.8 | −1.9 ± 1.7 |
| all | 159,316 | −10.8 ± 1.0 | −0.4 ± 1.1 |

The correction removes the bias in both cases. The innermost bin stays
1.5–1.8σ low after the correction in both; the two cases use the same
galaxies, so this is one fluctuation, not two, and that bin has the
fewest galaxies.
