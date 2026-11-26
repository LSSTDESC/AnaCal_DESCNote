# constant_shear

Constant-shear test: the whole tract is sheared by g1 = −0.02 in one
simulation and by g1 = +0.02 in another, and the multiplicative bias m and
additive bias c are estimated from the two merged catalogs.

The shared setup (tract, galaxies, images, truth detection, measurement
and merge) is described in the [top-level README](../README.md).

## Scripts

| Script | What it does |
| --- | --- |
| `run_constant_shear.py` | builds the truth catalog with `CatalogShearTask` (grid layout, `mode 0` = −g, `mode 1` = +g), then simulates, measures and merges each sign |
| `measure_constant_shear.py` | reads the two merged catalogs and estimates m and c |

```bash
python run_constant_shear.py [--target g1|g2] [--npix 1400] [--outdir DIR]
python measure_constant_shear.py [OUTDIR] [--target g1|g2]
```

## Estimator

For every galaxy in the merged catalog,

    e_i  = wsel * fpfs1_e_i
    R_ii = wsel * fpfs1_de_i/dg_i + dwsel/dg_i * fpfs1_e_i

and, summed over the galaxies measured in both signs,

    m = (sum e(+) − sum e(−)) / (sum R(+) + sum R(−)) / g − 1
    c = (sum e(+) + sum e(−)) / (sum R(+) + sum R(−))

The input shear g is read from the truth catalog. The component without
input shear gives a second additive bias.

## Files

| File | Content |
| --- | --- |
| `truth_g1_mode<0\|1>.fits` | truth catalog of the tract |
| `detection_g1_mode<0\|1>.fits` | truth-based detection catalog |
| `merged_g1_mode<0\|1>.fits` | merged, band-combined tract catalog |
| `image/` | simulated exposures, one per patch and band |
| `config_g1.json` | run settings |
| `summary_g1.json` | m, c and the recovered shears |

## Result

Each sign has 5625 detections and 4757 merged galaxies (the other 868 are
off the tract or in the edge margin); 4489 galaxies are measured in both
signs and enter the estimate. r, i and z are combined by the merge.

| Quantity | Value |
| --- | --- |
| recovered g1, input −0.02 | −0.020003 |
| recovered g1, input +0.02 | +0.020003 |
| m | +1.7×10⁻⁴ |
| c (g1) | −8.6×10⁻⁸ |
| c (g2, no input shear) | −3.0×10⁻¹³ |

Why only the common galaxies: the edge cut acts on the lensed positions,
which the shear moves by up to about 40 pixels across the tract, so 268
galaxies near the edge are kept in one sign and not in the other. Summing
over all rows of each sign would leave those unpaired and give an apparent
additive bias of order 10⁻⁵ that is not a measurement bias.
