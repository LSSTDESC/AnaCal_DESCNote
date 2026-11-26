"""Radial-profile figure shared by the cluster measurement scripts.

Three stacked panels on a common log radius axis:

1. the tangential signal, measured (points) against the truth (line);
2. the fractional difference, measured / truth - 1, with its error;
3. the cross component, which should vanish, with its error.

Needs only numpy and matplotlib.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2933"       # text, axes
MUTED = "#7b8794"     # truth line, grid, zero lines
MEASURED = "#1f6fb2"  # the measurement
RC = {
    "font.family": "sans-serif", "font.size": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
    "xtick.top": False, "ytick.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "mathtext.fontset": "dejavusans",
}


def plot_profile(filename, r, tangential, tangential_true, frac, frac_err,
                 cross, cross_err, tangential_label, cross_label, title,
                 r_label="radius [arcsec]", top_axis=None):
    """Write the three-panel profile figure.

    ``top_axis`` is an optional ``(scale, label)``: a second radius axis on
    top with values ``scale * r`` (e.g. Mpc per arcsec).
    """
    # start from matplotlib's own defaults, whatever the user's rc file
    with plt.style.context("default"), plt.rc_context(RC):
        _draw(filename, np.asarray(r), tangential, tangential_true, frac,
              frac_err, cross, cross_err, tangential_label, cross_label,
              title, r_label, top_axis)


def _draw(filename, r, tangential, tangential_true, frac, frac_err, cross,
          cross_err, tangential_label, cross_label, title, r_label, top_axis):
    fig, axes = plt.subplots(
        3, 1, figsize=(6.4, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.3, 1.3], "hspace": 0.10},
    )
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(True, which="major", color=MUTED, alpha=0.25, linewidth=0.6)
        ax.tick_params(colors=INK, which="both")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)

    ax = axes[0]
    ax.plot(r, tangential_true, color=MUTED, linewidth=2, label="truth",
            zorder=1)
    ax.plot(r, tangential, "o", color=MEASURED, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="measured",
            zorder=2)
    ax.set_yscale("log")
    ax.set_ylabel(tangential_label, color=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="upper right")
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)

    ax = axes[1]
    ax.axhline(0.0, color=MUTED, linewidth=1)
    ax.errorbar(r, 1e3 * np.asarray(frac), yerr=1e3 * np.asarray(frac_err),
                fmt="o", color=MEASURED, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, elinewidth=2,
                capsize=0)
    ax.set_ylabel("measured / truth $-$ 1\n[$10^{-3}$]", color=INK)

    ax = axes[2]
    ax.axhline(0.0, color=MUTED, linewidth=1)
    ax.errorbar(r, cross, yerr=cross_err, fmt="o", color=MEASURED,
                markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                elinewidth=2, capsize=0)
    ax.set_ylabel(cross_label, color=INK)
    ax.set_xlabel(r_label, color=INK)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    ticks = [t for t in (60, 80, 100, 150, 200, 300, 400)
             if r.min() * 0.85 <= t <= r.max() * 1.15]
    axes[2].set_xticks(ticks)
    axes[2].set_xticklabels([str(t) for t in ticks])
    axes[2].minorticks_off()
    axes[2].set_xlim(r.min() * 0.85, r.max() * 1.15)

    if top_axis is not None:
        scale, label = top_axis
        top = axes[0].secondary_xaxis(
            "top", functions=(lambda x: x * scale, lambda x: x / scale))
        top.set_xlabel(label, color=INK)
        top.tick_params(colors=INK, which="both")
        top.set_xticks([0.3, 0.5, 1.0, 1.5])
        top.set_xticklabels(["0.3", "0.5", "1.0", "1.5"])
        top.minorticks_off()
        axes[0].set_title(title, color=INK, fontsize=11, loc="left", pad=44)

    fig.align_ylabels(axes)
    fig.savefig(filename, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
