# Null tests — DP2 v1

[← back to README](README.md) · [histograms](histograms.md)

Mean shear against PSF, photometry, survey properties and shape, under the
[default selection](README.md#selection-diagnostics2), wide field (757
tracts). Per-tract sums are stacked and the errors are jackknife over
tracts. The p-value in each panel is per component against zero, with the
bins treated as independent. Because ⟨γ₂⟩ is non-zero overall, most γ₂
p-values are ≈ 0 for that reason alone. The grey histogram is the sample
fraction per bin.

Whole sample: **20.43 M objects**, ⟨γ₁⟩ = (−0.36 ± 0.87) × 10⁻⁴,
⟨γ₂⟩ = (+2.91 ± 0.84) × 10⁻⁴.

Trends checked with χ² against a constant (not against zero) that give
p < 0.01:

| property | component | p |
|---|---|---|
| dec | γ₁ | 0.001 |
| PSF e1 (z) | γ₁ | 0.005 |
| PSF e4_2 (z) | γ₂ | 0.009 |
| `n_inputs` (r) | γ₁ | 0.001 |

These p-values are indicative only. The errors do not include cosmic
variance from simulations, and the correlation between bins is not
estimated (bins are treated as independent), so the significance of
these trends is likely overstated.

### Mean shear vs PSF

![mean shear vs PSF ellipticity](./figures2/meanshear_psf_shape.png)
![mean shear vs PSF FWHM](./figures2/meanshear_psf_size.png)

4th-order PSF ellipticity, e4_1 = M40 − M04 and e4_2 = 2 (M31 + M13).
γ₁ falls with r-band e4_1 with slope −0.043 ± 0.010 (4.3σ). Tightening
the cut from 0.03 to 0.02 does not remove it, so it looks like 4th-order
PSF leakage rather than an outlier population.

![mean shear vs PSF e4](./figures2/meanshear_psf_shape4.png)
![mean shear vs PSF 4th-order size](./figures2/meanshear_psf_size4.png)

### Mean shear vs photometry

![mean shear vs magnitude](./figures2/meanshear_mag.png)
![mean shear vs S/N](./figures2/meanshear_snr.png)
![mean shear vs colour](./figures2/meanshear_photometry.png)

### Mean shear vs depth and survey properties

v1 carries a per-band `n_inputs` (visit count) for the wide field too.

![mean shear vs flux error](./figures2/meanshear_fluxerr.png)
![mean shear vs coverage](./figures2/meanshear_coverage.png)
![mean shear vs mask fractions](./figures2/meanshear_survey.png)
![mean shear vs background](./figures2/meanshear_bkg.png)

### Mean shear vs shape and position

![mean shear vs trace and |ε|](./figures2/meanshear_shape.png)
![mean shear vs position](./figures2/meanshear_position.png)

### Clusters (positive control)

As in v0: 49 SZ/X-ray clusters (M200m > 4×10¹⁴ M☉, 0.08 < z < 0.20)
around the default-selection sources (20.43 M), bootstrap over tracts
(`pipelines/submit_cluster_v1.sh`). Tangential amplitude blinded;
cross shear χ²/dof = 15.1/14 (p = 0.37).

![$\gamma$](./figures2/cluster_shear_gamma.png)
![$\theta \gamma$](./figures2/cluster_shear.png)
