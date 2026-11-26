# cluster_z_true

Cluster-lensing test with sources at their true redshifts: the same NFW
halo as in [`../cluster_same_z`](../cluster_same_z/README.md), but every
galaxy keeps its catalog redshift, so the shears differ by the lensing
efficiency. The measurement is the excess surface density ΔΣ in radial
bins.

The shared setup (tract, galaxies, images, truth detection, measurement
and merge) is described in the [top-level README](../README.md). This test
is not run through TXPipe.

## Lens and sources

| Parameter | Value |
| --- | --- |
| profile | NFW, at the tract centre (RA = Dec = 0) |
| mass | 4×10¹⁴ M☉ |
| concentration | 3.8 |
| lens redshift | 0.25 |
| source redshift | each galaxy's catalog redshift (`z_source` not fixed) |

Galaxies at or below the lens redshift are not lensed. In this run 85 of
the 4761 merged galaxies are in that group.

## Scripts

| Script | What it does |
| --- | --- |
| `run_cluster_lensing.py` | builds the lensed truth catalog, then simulates, measures and merges the tract |
| `measure_delta_sigma.py` | reads the merged catalog and estimates ΔΣ per radial bin |

```bash
python run_cluster_lensing.py [--npix 1400] [--outdir DIR]
python measure_delta_sigma.py [OUTDIR] [--rmin 60] [--nbins 6]
```

## Estimator

For every galaxy in the merged catalog,

    e_i  = wsel * fpfs1_e_i
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i
    R    = (R_11 + R_22) / 2

(eT, eX) are the tangential and cross components about the halo. Each
source's shear is multiplied by its critical surface density Σcrit and the
sources are combined with the weight w = Σcrit⁻²:

    ΔΣ = sum(w * Σcrit * eT) / sum(w * R)
       = sum(eT / Σcrit) / sum(R / Σcrit²)

Both sums run over the galaxies of one radial bin. Sources at or below the
lens redshift have w = 0 and drop out. The truth is built the same way
from the true reduced shear g = γ / (1 − κ) of the same galaxies:

    ΔΣ_true = sum(R * gT_true / Σcrit) / sum(R / Σcrit²)
    m       = ΔΣ / ΔΣ_true − 1

Σcrit = c² / (4πG) · D_s / (D_l D_ls), physical, in M☉/pc², in the
Planck18 cosmology the simulation lenses with. The redshift comes from the
merged catalog's `zmode_0` column (the truth redshift) and the lens
redshift from `config.json`.

## Files

| File | Content |
| --- | --- |
| `truth.fits` | truth catalog of the tract (shear, convergence, redshift, lensed positions) |
| `detection.fits` | truth-based detection catalog |
| `merged.fits` | merged, band-combined tract catalog |
| `image/` | simulated exposures, one per patch and band |
| `config.json` | run settings |
| `summary.json` | per-bin ΔΣ, cross component and m |
| `delta_sigma.png` | the profile figure below, written by `measure_delta_sigma.py` |

## Result

![Tangential and cross excess surface density against radius](delta_sigma.png)

Top: the measurement (points) on the truth (line). Middle: their fractional
difference, in units of 10⁻³. Bottom: the cross component, which should be
zero. Error bars come from the scatter of the per-galaxy residuals; where
none is visible it is smaller than the point.

ΔΣ in M☉/pc². 4761 galaxies are merged, out of 5625 detections; the
other 864 are off the tract or in the edge margin.

| Radius (arcsec) | Radius (Mpc) | Sources | True ΔΣ | Measured ΔΣ | m | m error |
| --- | --- | --- | --- | --- | --- | --- |
| 60–83 | 0.24–0.33 | 71 | 211.51 | 211.12 | −1.8×10⁻³ | 3.0×10⁻⁴ |
| 83–114 | 0.33–0.46 | 138 | 170.10 | 169.43 | −3.9×10⁻³ | 2.8×10⁻³ |
| 114–157 | 0.46–0.63 | 246 | 133.63 | 133.93 | +2.3×10⁻³ | 3.4×10⁻³ |
| 157–215 | 0.63–0.87 | 460 | 101.96 | 101.91 | −5.0×10⁻⁴ | 4.7×10⁻⁵ |
| 215–297 | 0.87–1.20 | 895 | 75.02 | 75.00 | −2.6×10⁻⁴ | 1.2×10⁻⁵ |
| 297–408 | 1.20–1.65 | 1686 | 53.21 | 53.20 | −1.4×10⁻⁴ | 4.5×10⁻⁶ |
| all | 0.24–1.65 | 3496 | 79.56 | 79.53 | −4.2×10⁻⁴ | 4.8×10⁻⁴ |

The pattern matches the fixed-redshift test: a small negative bias that
grows towards the centre. The two bins between 83″ and 157″ are noisier
for the same reason as there: a bright, extended galaxy near pixel
(2000, 2700) spills light onto its grid neighbours (see
[`../cluster_same_z`](../cluster_same_z/README.md)). The cross component
is 0.2 M☉/pc² in the second bin and below 0.1 elsewhere.
