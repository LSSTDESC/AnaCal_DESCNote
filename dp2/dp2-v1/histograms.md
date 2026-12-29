# Histograms — DP2 v1

[← back to README](README.md) · [null tests](null_tests.md)

Distributions under the [default selection](README.md#selection-diagnostics2),
stacked over the 757 wide tracts. Unlike v0, the ellipticity and response
panels show the **unweighted** |ε| and the shape response
(∂ε₁/∂g₁ + ∂ε₂/∂g₂)/2, without the optimal weight: the merged shapes carry
w_opt, and `hist_shape_weighted: false` divides it out (set it to `true` for
the w_opt-weighted shape).

![1-D distributions](./figures2/hist_1d.png)
![2-D distributions](./figures2/hist_2d.png)
