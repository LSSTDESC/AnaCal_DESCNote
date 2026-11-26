# cluster_same_z

Cluster-lensing test with every source at the same redshift: the tract is
lensed by an NFW halo at its centre and the tangential shear is measured in
radial bins.

The shared setup (tract, galaxies, images, truth detection, measurement
and merge) is described in the [top-level README](../README.md).

## Lens

| Parameter | Value |
| --- | --- |
| profile | NFW, at the tract centre (RA = Dec = 0) |
| mass | 4×10¹⁴ M☉ |
| concentration | 3.8 |
| lens redshift | 0.25 |
| source redshift | 1.0 for every galaxy |

The truth catalog is built with `CatalogHaloTask`; it stores each galaxy's
shear and convergence and its lensed position, which is what the detection
catalog uses.

## Scripts

| Script | What it does |
| --- | --- |
| `run_cluster_lensing.py` | builds the lensed truth catalog, then simulates, measures and merges the tract |
| `measure_tangential_shear.py` | reads the merged catalog and estimates the tangential and cross shear per radial bin |

```bash
python run_cluster_lensing.py [--npix 1400] [--outdir DIR]
python measure_tangential_shear.py [OUTDIR] [--rmin 60] [--nbins 6]
```

## Estimator

For every galaxy in the merged catalog,

    e_i  = wsel * fpfs1_e_i
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i
    R    = (R_11 + R_22) / 2

(eT, eX) are the tangential and cross components of (e_1, e_2) about the
halo. Each radial bin uses the response of its own galaxies:

    gT = sum(eT) / sum(R)        gX = sum(eX) / sum(R)

The truth is the reduced shear g = γ / (1 − κ) of the same galaxies,
weighted by the same response:

    m = sum(eT) / sum(R * gT_true) − 1

The error of m comes from the scatter of the per-galaxy residual
eT − R gT_true. The merged `object_id` is each galaxy's row in the truth
catalog; the radius and angle come from the truth offsets from the tract
centre.

## Files

| File | Content |
| --- | --- |
| `truth.fits` | truth catalog of the tract (shear, convergence, lensed positions) |
| `detection.fits` | truth-based detection catalog |
| `merged.fits` | merged, band-combined tract catalog |
| `image/` | simulated exposures, one per patch and band |
| `config.json` | run settings |
| `summary.json` | per-bin gT, gX, m |
| `tangential_shear.png` | the profile figure below, written by `measure_tangential_shear.py` |
| [`txpipe/`](txpipe/README.md) | this catalog taken through TXPipe: ingest, selection, calibration and gamma_t |

## Result

![Tangential and cross shear against radius](tangential_shear.png)

Top: the measurement (points) on the truth (line). Middle: their fractional
difference, in units of 10⁻³. Bottom: the cross component, which should be
zero. Error bars come from the scatter of the per-galaxy residuals; where
none is visible it is smaller than the point.

4761 galaxies are merged, out of 5625 detections; the other 864 are off
the tract or in the edge margin.

| Radius (arcsec) | Galaxies | True gT | Measured gT | m | m error | gX |
| --- | --- | --- | --- | --- | --- | --- |
| 60–83 | 71 | 0.07218 | 0.07205 | −1.7×10⁻³ | 2.3×10⁻⁴ | +7.5×10⁻⁹ |
| 83–114 | 140 | 0.05834 | 0.05828 | −1.1×10⁻³ | 1.1×10⁻⁴ | −2.3×10⁻⁹ |
| 114–157 | 251 | 0.04639 | 0.04636 | −6.0×10⁻⁴ | 4.7×10⁻⁵ | −4.0×10⁻¹¹ |
| 157–215 | 469 | 0.03543 | 0.03542 | −4.1×10⁻⁴ | 2.4×10⁻⁵ | −2.2×10⁻⁸ |
| 215–297 | 912 | 0.02592 | 0.02591 | −2.0×10⁻⁴ | 8.7×10⁻⁶ | −2.5×10⁻⁹ |
| 297–408 | 1710 | 0.01845 | 0.01845 | −1.0×10⁻⁴ | 3.4×10⁻⁶ | +1.9×10⁻⁷ |
| all | 3553 | 0.02718 | 0.02717 | −4.1×10⁻⁴ | 1.7×10⁻⁵ | +8.9×10⁻⁸ |

The bias is small and negative and grows smoothly towards the centre,
where the shear is largest: the response is linear in the shear, and the
residual scales roughly as g². The cross shear is below 2×10⁻⁷ in every
bin.

The galaxy cuts (disk semi-major half-light radius at most 2″, i fainter
than 20; see the top-level README) matter for this smoothness. Without
them a single i = 19.6 galaxy 3.8″ across, placed 122″ from the centre,
spilled light onto its grid neighbours 12″ away and raised the errors of
the two bins around it by a factor of 25–45.
