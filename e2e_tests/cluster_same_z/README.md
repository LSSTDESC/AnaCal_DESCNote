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

| Radius (arcsec) | Galaxies | True gT | Measured gT | m | m error |
| --- | --- | --- | --- | --- | --- |
| 60–83 | 71 | 0.07275 | 0.07265 | −1.4×10⁻³ | 2.2×10⁻⁴ |
| 83–114 | 140 | 0.05865 | 0.05846 | −3.3×10⁻³ | 2.3×10⁻³ |
| 114–157 | 251 | 0.04604 | 0.04616 | +2.4×10⁻³ | 3.4×10⁻³ |
| 157–215 | 469 | 0.03534 | 0.03533 | −3.8×10⁻⁴ | 2.4×10⁻⁵ |
| 215–297 | 912 | 0.02601 | 0.02600 | −2.0×10⁻⁴ | 8.9×10⁻⁶ |
| 297–408 | 1710 | 0.01853 | 0.01853 | −1.1×10⁻⁴ | 3.4×10⁻⁶ |
| all | 3553 | 0.02772 | 0.02772 | −2.7×10⁻⁴ | 4.7×10⁻⁴ |

The bias is small and negative and grows towards the centre, where the
shear is largest: the response is linear in the shear, and the residual
scales roughly as g². The cross shear is below 5×10⁻⁵ in every bin.

The two bins between 83″ and 157″ have errors of 2–3×10⁻³, a hundred
times those of the outer bins. They contain four neighbouring galaxies
around pixel (2000, 2700), 110–135″ from the centre, with residuals a
thousand times the median: a bright, extended galaxy there spills light
onto its grid neighbours 12″ away. This is blending in the galaxy draw,
not an effect of the edge cut.
