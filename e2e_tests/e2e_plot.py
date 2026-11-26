"""Radial-profile figure shared by the cluster measurement scripts.

Three stacked panels on a common log radius axis:

1. the tangential signal, measured (points) against the truth (line);
2. the fractional difference, measured / truth - 1, with its error;
3. the cross component, which should vanish, with its error.

Written as a 300 dpi PNG in a style meant for a paper: a full frame,
inward ticks on all four sides, serif fonts.

Needs only numpy and matplotlib.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import AutoMinorLocator, NullFormatter  # noqa: E402

MEASURED = "#1f5fa8"  # the measurement
RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 11,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "xtick.minor.size": 2.8,
    "ytick.minor.size": 2.8,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "lines.linewidth": 1.4,
    "savefig.dpi": 300,
}
POINT = dict(fmt="o", color=MEASURED, markersize=5.5, markeredgecolor="black",
             markeredgewidth=0.6, elinewidth=1.2, capsize=2.5, capthick=1.0,
             zorder=3)


def plot_profile(filename, r, tangential, tangential_true, frac, frac_err,
                 cross, cross_err, tangential_label, frac_label, cross_label,
                 cross_unit="", r_label=r"$\theta$ [arcsec]", top_axis=None):
    """Write the three-panel profile figure to ``filename``.

    The cross component is drawn in units of a power of ten chosen from the
    data; that factor and ``cross_unit`` go on a second line of its label.

    ``top_axis`` is an optional ``(scale, label)``: a second radius axis on top with
    values ``scale * r`` (e.g. Mpc per arcsec).
    """
    # start from matplotlib's own defaults, whatever the user's rc file
    with plt.style.context("default"), plt.rc_context(RC):
        _draw(filename, np.asarray(r, dtype=float), tangential,
              tangential_true, frac, frac_err, cross, cross_err,
              tangential_label, frac_label, cross_label, cross_unit, r_label,
              top_axis)


def _draw(filename, r, tangential, tangential_true, frac, frac_err, cross,
          cross_err, tangential_label, frac_label, cross_label, cross_unit,
          r_label, top_axis):
    fig, axes = plt.subplots(
        3, 1, figsize=(4.8, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.15, 1.15], "hspace": 0.0},
    )
    # cross component in units of a power of ten, written into the label
    cross, cross_err = np.asarray(cross), np.asarray(cross_err)
    power = int(np.floor(np.log10(np.max(np.abs(cross) + cross_err))))
    cross, cross_err = cross / 10.0 ** power, cross_err / 10.0 ** power
    cross_label = f"{cross_label}\n[$10^{{{power}}}$" + (
        rf"$\,${cross_unit}]" if cross_unit else "]")
    xlim = (r.min() * 0.86, r.max() * 1.16)
    ticks = [t for t in (60, 80, 100, 150, 200, 300, 400)
             if xlim[0] <= t <= xlim[1]]
    minor = [t for t in (70, 90, 250, 350) if xlim[0] <= t <= xlim[1]]

    ax = axes[0]
    ax.plot(r, tangential_true, color="black", label="truth", zorder=2)
    ax.plot(r, tangential, "o", color=MEASURED, markersize=5.5,
            markeredgecolor="black", markeredgewidth=0.6, label="measured",
            zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel(tangential_label)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    ax = axes[1]
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", zorder=1)
    ax.errorbar(r, 1e3 * np.asarray(frac), yerr=1e3 * np.asarray(frac_err),
                **POINT)
    ax.set_ylabel(frac_label)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax = axes[2]
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", zorder=1)
    ax.errorbar(r, cross, yerr=cross_err, **POINT)
    ax.set_ylabel(cross_label)
    ax.set_xlabel(r_label)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xticks(minor, minor=True)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[2].set_xticklabels([str(t) for t in ticks])
    # symmetric limits about zero for the two difference panels, with room
    # so their tick labels do not touch across the shared edges
    for ax, vals, errs in ((axes[1], 1e3 * np.asarray(frac),
                            1e3 * np.asarray(frac_err)),
                           (axes[2], np.asarray(cross),
                            np.asarray(cross_err))):
        top = 1.25 * np.max(np.abs(vals) + errs)
        ax.set_ylim(-top, top)

    if top_axis is not None:
        scale, label = top_axis
        axes[0].tick_params(axis="x", which="both", top=False)
        top = axes[0].secondary_xaxis(
            "top", functions=(lambda x: x * scale, lambda x: x / scale))
        top.set_xlabel(label, labelpad=6)
        top_ticks = [t for t in (0.3, 0.4, 0.5, 0.7, 1.0, 1.5)
                     if xlim[0] * scale <= t <= xlim[1] * scale]
        top.set_xticks(top_ticks)
        top.set_xticklabels([f"{t:g}" for t in top_ticks])
        top.set_xticks([], minor=True)

    fig.align_ylabels(axes)
    fig.savefig(filename, bbox_inches="tight", pad_inches=0.04,
                facecolor="white")
    plt.close(fig)
