"""Shared paper plot style, palette, and figure saving."""

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from cmcrameri import cm as crameri

# Okabe-Ito categorical palette (Wong, Nature Methods 8:441, 2011): every pair used below
# stays apart under deuteranopia and protanopia. One hue per entity across figures.
OKABE_ITO = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00",
    "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000",
}
PRIMARY = OKABE_ITO["blue"]         # ours
ACCENT = OKABE_ITO["vermillion"]    # signed "worse", theorem bound
NEUTRAL = "#999999"
METHOD_COLORS = {
    "ours": PRIMARY,
    "mppi": PRIMARY,
    "hedac": OKABE_ITO["orange"],
    "sves": OKABE_ITO["green"],
    "fmec": OKABE_ITO["vermillion"],
    "smc": OKABE_ITO["sky"],
}
#: Target modes 1, 2, 3 on every planar mechanism figure.
MODE_COLORS = (OKABE_ITO["vermillion"], OKABE_ITO["sky"], OKABE_ITO["green"])

# Categorical palette (Tableau 10 subset). A scenario keeps its color across figures.
SCENARIO_COLORS = {
    "unimodal": "#4E79A7",
    "bimodal": "#F28E2B",
    "trimodal": "#59A14F",
    "four_mode": "#E15759",
    "multiscale": "#B07AA1",
}
SCENARIO_LINESTYLES = {
    "unimodal": "-",
    "bimodal": "--",
    "trimodal": "-.",
    "four_mode": ":",
    "multiscale": (0, (3, 1, 1, 1)),
}

TABLEAU = [OKABE_ITO[k] for k in ("blue", "orange", "green", "vermillion", "sky", "purple",
                                   "yellow", "black")]  # the default line cycle

# `paper_style` already puts ticks outside, on the scaled axes only; this keeps the y minors
# some figures read against.
OUTSIDE_TICKS = {
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False,
    "xtick.minor.visible": False, "ytick.minor.visible": True,
}

SURFACE = "#FFFFFF"  # axes.facecolor; every ramp below is validated against it


def sequential(hue: str = "Blues", low: float = 0.55, high: float = 0.95) -> LinearSegmentedColormap:
    """Single-hue ramp clipped so its light end still reads against SURFACE."""
    base = plt.get_cmap(hue)
    return LinearSegmentedColormap.from_list(
        f"{hue}_{low:g}_{high:g}", base(np.linspace(low, high, 256))
    )


# Diverging map for "% change vs the shipped default": blue = better (negative),
# white = default, red = worse. Its near-surface midpoint is deliberate -- on a
# diverging scale zero should read as nothing.
DIVERGING_CMAP = crameri.roma
# The paper's two poles, blue low and vermillion high. Signed quantities meet at a light
# grey, so the neutral value still reads as a line on the white panel (1.9:1) without
# outweighing the two ends; the potential is a filled field, so it passes through a lighter
# neutral instead.
SIGNED_CMAP = LinearSegmentedColormap.from_list(
    "signed", ["#0072B2", "#7FAED0", "#BDBDBD", "#E3A47F", "#D55E00"]
)
POTENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "potential", ["#0072B2", "#8DB8D6", "#F2F1EF", "#EBA77E", "#D55E00"]
)
# Ordered one-way quantities (speed): one hue, a pale but still visible tint to dark, so the
# two ends differ as much as a line on white allows.
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed", ["#F9D5B9", "#E69A5E", "#D55E00", "#A33A00"]
)
# Discrete counts (revisits): the blue family, light to dark.
COUNT_CMAP = LinearSegmentedColormap.from_list(
    "count", ["#BFE0F2", "#56B4E9", "#0072B2", "#003A5C"]
)
SEQUENTIAL_CMAP = sequential("Blues")   # magnitude: recency, generic scalars
EXCESS_CMAP = sequential("Reds")        # magnitude: over-coverage / error

# Neutral occupancy shading at the same peak luminance as Blues@0.60.
OCCUPANCY_CMAP = sequential("Greys", 0.0, 0.53)

# Pillar height ramp for the deployment render: a strong blue at the base, through cyan and
# turquoise, to a bright spring green at the cap. Saturated at both ends rather than fading
# out -- the page behind the render is white, and a pale cap dissolves the top of every
# pillar into the background. The trail crosses this ramp in a pale blue-grey, so path and
# pillars separate by lightness wherever they overlap.
PILLAR_CMAP = LinearSegmentedColormap.from_list(
    "pillar", ["#0078FF", "#0095F0", "#00B2DC", "#00CFBE", "#00E89D"]
)

# Target density on the floor of the deployment render. `Greys` reads correctly but bottoms
# out at pure black, which at these contour levels turns each mode centre into a hard blob
# that outweighs everything standing on it. This runs white to a soft warm black instead, so
# the modes stay clearly the darkest thing on the plane without becoming holes in it. The
# steps carry #424140's warmth the whole way up rather than cooling to a blue-grey, which on
# a plane this pale reads as a colour cast rather than as a neutral.
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "carbon", ["#FFFFFF", "#F1F0EF", "#DAD8D6", "#B6B3B1", "#8A8785", "#615F5D", "#424140"]
)

# Executed trail: soft old positions -> near-black newest positions.
TRAIL_CMAP = LinearSegmentedColormap.from_list(
    "trail", ["#D5DAE0", "#73808C", "#101820"]
)

# Deployment render, recast so the result is the salient thing in the scene.
#
# The pillars are context and their height is a depth cue, not a measurement, so they get one
# neutral hue running light at the base to mid-slate at the cap -- enough to read as volumes,
# not enough to compete. `PILLAR_CMAP` above is the earlier blue-through-green ramp; it is
# multi-hue for an axis that carries no quantity, which is the case a single hue exists to
# avoid, and it out-shouted the trail it was drawn behind.
PILLAR_NEUTRAL_CMAP = LinearSegmentedColormap.from_list(
    "pillar_neutral", ["#CDD2D9", "#AEB5BF", "#8C95A2"]
)

# The trail is the measurement, and elapsed time along it is what shows the tour structure a
# coverage controller is judged on. One hue, light (early) to dark (late), so it survives
# greyscale printing and every form of colour-vision deficiency: against the neutral scene it
# is the only chroma on the page, and against itself it separates by lightness alone.
TRAIL_TIME_CMAP = LinearSegmentedColormap.from_list(
    "trail_time", ["#B9D4E8", "#6A9EC6", "#4E79A7", "#2C4F72", "#16304A"]
)

# Figure widths in inches, measured off the class rather than guessed: IEEEtran journal
# reports \columnwidth = 252pt and \textwidth = 516pt (72.27 TeX points/inch). Rendering at
# exactly those widths makes `\includegraphics[width=\linewidth]` a no-op, which is what
# keeps the numbers below honest -- a figure drawn narrower is scaled up on the page and
# every point size in it grows by the same factor.
FIGSIZES = {
    "column": (252 / 72.27, 2.4),
    "double": (516 / 72.27, 2.6),
    "poster": (9.2, 5.4),
}

# Point sizes as they land on the page, given the widths above. One typeface and one set of
# sizes across every graphic, as IEEE asks
# (https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/):
# every label, tick and legend is 7 pt, titles 8 pt -- the caption size -- which is also the
# top of Nature's 5-7 pt range.
TEXT_PT, TITLE_PT = 7.0, 8.0
_FONT_SIZES = {
    "column": {"title": TITLE_PT, "label": TEXT_PT, "tick": TEXT_PT, "legend": TEXT_PT},
    "double": {"title": TITLE_PT, "label": TEXT_PT, "tick": TEXT_PT, "legend": TEXT_PT},
    "poster": {"title": 16.0, "label": 16.0, "tick": 16.0, "legend": 16.0},
}

#: Helvetica, on IEEE's list and Nature's. It does not ship on Linux; Nimbus Sans is its
#: metric clone and typesets identically.
SANS = ["Helvetica", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"]


def paper_style(size: str = "column") -> dict[str, Any]:
    """
    Return rcParams for ``plt.rc_context``: IEEE type rules with a Nature-style layout.

    Args:
            size: ``"column"`` (single-column figure), ``"double"`` (full width), or
                ``"poster"`` (the large sizes the literature figures already use).
    Raises:
            ValueError: If ``size`` is not a known preset.
    """
    if size not in _FONT_SIZES:
        raise ValueError(f"size must be one of {sorted(_FONT_SIZES)}, got {size!r}")
    fonts = _FONT_SIZES[size]
    return {
        # Helvetica text and numbers; maths symbols in Computer Modern, the face of the
        # manuscript's equations (IEEEtran with `times` changes the text font only), so a
        # symbol in a figure reads as the same symbol in the text. Upright maths -- digits,
        # log, units -- stays in the text face.
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Nimbus Sans",
        "mathtext.sf": "Nimbus Sans",
        "mathtext.it": "cmmi10",
        "mathtext.bf": "cmb10",
        "mathtext.cal": "cmsy10",
        "mathtext.fallback": "cm",
        "text.usetex": False,
        # Nature layout: white panel, no grid, open box, ticks out on the scaled axes only.
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 4.0,
        "legend.frameon": False,
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.6,
        "axes.prop_cycle": mpl.cycler(color=TABLEAU),
        "figure.figsize": FIGSIZES[size],
        "axes.titlesize": fonts["title"],
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": fonts["label"],
        "xtick.labelsize": fonts["tick"],
        "ytick.labelsize": fonts["tick"],
        "legend.fontsize": fonts["legend"],
        "legend.title_fontsize": fonts["legend"],
        "font.size": fonts["label"],
        "figure.titlesize": fonts["title"],
        "figure.titleweight": "bold",
        # Glyphs stay text and are embedded (IEEE: embed fonts or outline them).
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }


#: Figure widths in millimetres: the IEEEtran column and text widths (252 pt, 516 pt), which
#: are also Nature's single (89 mm) and double (183 mm) columns to within 1.5 mm.
NATURE_WIDTH_MM = {"single": 252 / 72.27 * 25.4, "double": 516 / 72.27 * 25.4}
NATURE_MAX_HEIGHT_MM = 170.0


def nature_style(width: str = "double", height_mm: float = 60.0) -> dict[str, Any]:
    """
    :func:`paper_style` at a width and height given in millimetres.

    Args:
            width: ``"single"`` (one column) or ``"double"`` (full text width).
            height_mm: Figure height; must not exceed :data:`NATURE_MAX_HEIGHT_MM`.
    Returns:
            rcParams for ``plt.rc_context``.
    Raises:
            ValueError: If ``width`` is unknown or the height exceeds the page allowance.
    """
    if width not in NATURE_WIDTH_MM:
        raise ValueError(f"width must be one of {sorted(NATURE_WIDTH_MM)}, got {width!r}")
    if height_mm > NATURE_MAX_HEIGHT_MM:
        raise ValueError(
            f"height {height_mm} mm exceeds the {NATURE_MAX_HEIGHT_MM} mm page allowance"
        )
    return paper_style("column" if width == "single" else "double") | {
        "figure.figsize": (NATURE_WIDTH_MM[width] / 25.4, height_mm / 25.4),
    }


def figure_title(figure, text: str, pinned: bool = False):
    """Put a figure's title flush with its left edge, the one place every figure titles.

    Args:
            figure: The figure.
            text: Title text.
            pinned: Pin it to the top edge, for figures whose panels are placed by hand below
                a reserved band; otherwise ``layout="constrained"`` reserves the room.
    """
    if pinned:
        return figure.suptitle(text, x=0.0, y=1.0, ha="left", va="top")
    return figure.suptitle(text, x=0.0, ha="left")


def save(figure, path: str | Path, dpi: int = 300, crop: bool = True) -> Path:
    """Write ``figure`` to ``path``, creating parent directories.

    Args:
            figure: The figure.
            path: Destination.
            dpi: Raster resolution.
            crop: Crop to the drawn content; ``False`` keeps the whole page, so panels laid out
                symmetrically stay centred under a left-aligned title.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, **({} if crop else {"bbox_inches": figure.bbox_inches}))
    return output
