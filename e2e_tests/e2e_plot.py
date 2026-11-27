"""Radial-profile figure shared by the cluster measurement scripts.

Three stacked panels on a common log radius axis:

1. the tangential signal, measured (points) against the truth (line);
   optionally two measurements, e.g. before and after a correction;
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
REFERENCE = "#3a8f5c"  # a reference measurement (e.g. no selection)
UNCORRECTED = "#d1622b"  # a measurement before a correction
POINT = dict(fmt="o", color=MEASURED, markersize=5.5, markeredgecolor="black",
             markeredgewidth=0.6, elinewidth=1.2, capsize=2.5, capthick=1.0,
             zorder=3)
# marker and colour of each series; a second series is drawn first, as
# squares, and the two are shifted apart a little in radius
STYLES = {
    1: [dict(POINT)],
    2: [dict(POINT, fmt="s", color=UNCORRECTED, markersize=5.0, zorder=3),
        dict(POINT, zorder=4)],
}
STYLES[3] = [dict(POINT, fmt="^", color=REFERENCE, markersize=5.5,
                  zorder=3)] + [dict(st) for st in STYLES[2]]
SHIFTS = {1: [1.0], 2: [0.98, 1.02], 3: [0.97, 1.0, 1.03]}


def plot_profile(filename, r, tangential, tangential_true, frac, frac_err,
                 cross, cross_err, tangential_label, frac_label, cross_label,
                 cross_unit="", r_label=r"$\theta$ [arcsec]", top_axis=None):
    """Write the three-panel profile figure to ``filename``.

    The cross component is drawn in units of a power of ten chosen from the
    data; that factor and ``cross_unit`` go on a second line of its label.

    ``top_axis`` is an optional ``(scale, label)``: a second radius axis on top with
    values ``scale * r`` (e.g. Mpc per arcsec).
    """
    plot_profiles(filename, r, tangential_true,
                  [("measured", tangential, frac, frac_err)],
                  cross, cross_err, tangential_label, frac_label, cross_label,
                  cross_unit, r_label, top_axis)


def plot_profiles(filename, r, tangential_true, series, cross, cross_err,
                  tangential_label, frac_label, cross_label, cross_unit="",
                  r_label=r"$\theta$ [arcsec]", top_axis=None):
    """As :func:`plot_profile`, for up to three measurements.

    ``series`` is a list of ``(label, tangential, frac, frac_err)``.  With
    two entries the first is drawn as orange squares (e.g. before a
    correction) and the second as blue circles (after it); with three, a
    reference (green triangles) comes first.  With more than one series
    the points of each are joined in the fractional-difference panel.
    ``cross`` and ``cross_err`` are one profile, or one per series.
    """
    # start from matplotlib's own defaults, whatever the user's rc file
    with plt.style.context("default"), plt.rc_context(RC):
        _draw(filename, np.asarray(r, dtype=float), tangential_true, series,
              cross, cross_err, tangential_label, frac_label, cross_label,
              cross_unit, r_label, top_axis)


def _draw(filename, r, tangential_true, series, cross, cross_err,
          tangential_label, frac_label, cross_label, cross_unit, r_label,
          top_axis):
    fig, axes = plt.subplots(
        3, 1, figsize=(4.8, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.15, 1.15], "hspace": 0.0},
    )
    styles, shifts = STYLES[len(series)], SHIFTS[len(series)]
    # cross component in units of a power of ten, written into the label
    # one cross profile, or one per series
    cross = np.atleast_2d(np.asarray(cross, dtype=float))
    cross_err = np.atleast_2d(np.asarray(cross_err, dtype=float))
    power = int(np.floor(np.log10(np.max(np.abs(cross) + cross_err))))
    cross, cross_err = cross / 10.0 ** power, cross_err / 10.0 ** power
    if power == 0 and cross_unit:
        cross_label = f"{cross_label}\n[{cross_unit}]"
    else:
        cross_label = f"{cross_label}\n[$10^{{{power}}}$" + (
            rf"$\,${cross_unit}]" if cross_unit else "]")
    xlim = (r.min() * 0.86, r.max() * 1.16)
    ticks = [t for t in (60, 80, 100, 150, 200, 300, 400)
             if xlim[0] <= t <= xlim[1]]
    minor = [t for t in (70, 90, 250, 350) if xlim[0] <= t <= xlim[1]]

    ax = axes[0]
    ax.plot(r, tangential_true, color="black", label="truth", zorder=2)
    for (label, values, _, _), style, shift in zip(series, styles, shifts):
        ax.plot(r * shift, values, style["fmt"], color=style["color"],
                markersize=style["markersize"], markeredgecolor="black",
                markeredgewidth=0.6, label=label, zorder=style["zorder"])
    ax.set_yscale("log")
    ax.set_ylabel(tangential_label)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    ax = axes[1]
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", zorder=1)
    for (_, _, frac, frac_err), style, shift in zip(series, styles, shifts):
        ax.errorbar(r * shift, 1e3 * np.asarray(frac),
                    yerr=1e3 * np.asarray(frac_err), **style)
        if len(series) > 1:  # join the points of each series
            ax.plot(r * shift, 1e3 * np.asarray(frac), color=style["color"],
                    linewidth=1.0, zorder=2)
    ax.set_ylabel(frac_label)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax = axes[2]
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", zorder=1)
    if len(cross) == 1:
        ax.errorbar(r, cross[0], yerr=cross_err[0], **POINT)
    else:
        for values, errors, style, shift in zip(cross, cross_err, styles,
                                                shifts):
            ax.errorbar(r * shift, values, yerr=errors, **style)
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
    frac = np.concatenate([np.asarray(s[2]) for s in series])
    frac_err = np.concatenate([np.asarray(s[3]) for s in series])
    for ax, vals, errs in ((axes[1], 1e3 * frac, 1e3 * frac_err),
                           (axes[2], cross.ravel(), cross_err.ravel())):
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
