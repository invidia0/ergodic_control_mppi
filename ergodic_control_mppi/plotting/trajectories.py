"""Flat trajectory panels: the executed path against the target modes it is meant to serve.

The question these answer is not "how good is the number" but "what shape does the
controller draw". A grid of panels over one axis -- bandwidth, or method -- makes the
dwell/transit trade visible in a way the metrics table cannot: the same controller at
h=0.94 fills two basins and crosses once between them, and at h=5.0 shuttles.

Mode boundaries are drawn at the 2-sigma Mahalanobis ellipse because that is the boundary
``metrics/modes.py`` actually uses for ``in_mode_fraction`` (``enter_sigma=2.0``), so a
reader counting time inside an ellipse is counting the reported statistic and not a
decorative contour.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from ergodic_control_mppi.plotting import style

# The 2-sigma level of a 2-D Gaussian: chi2 with 2 dof, so the Mahalanobis radius is the
# sigma multiple itself rather than a quantile lookup.
_ENTER_SIGMA = 2.0


def _ellipse_points(mean: np.ndarray, covariance: np.ndarray, sigma: float,
                    count: int = 181) -> np.ndarray:
    """Return the ``sigma``-Mahalanobis ellipse of a 2-D Gaussian as a closed polyline."""
    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=float))
    # eigh can return a tiny negative eigenvalue on a near-singular covariance; clipping
    # keeps the square root real without silently reshaping a well-conditioned one.
    radii = sigma * np.sqrt(np.clip(values, 0.0, None))
    angle = np.linspace(0.0, 2.0 * np.pi, count)
    unit = np.stack([np.cos(angle), np.sin(angle)], axis=0)
    return (np.asarray(mean, dtype=float)[:, None] + vectors @ (radii[:, None] * unit)).T


def _draw_panel(axes, positions, means, covariances, occupancy=None, origin=None,
                resolution: float = 0.15, title: str | None = None,
                limits: tuple[float, float, float, float] | None = None) -> None:
    """Draw one trajectory panel: obstacles, path coloured by time, mode ellipses."""
    if occupancy is not None:
        occupied = np.asarray(occupancy, dtype=bool)
        rows, columns = np.nonzero(occupied)
        if rows.size:
            x = origin[0] + (columns + 0.5) * resolution
            y = origin[1] + (rows + 0.5) * resolution
            axes.scatter(x, y, s=(resolution * 72 / 0.15) ** 2 * 0.02,
                         c=style.NEUTRAL, marker="s", linewidths=0, zorder=1)

    path = np.asarray(positions, dtype=float)
    # One LineCollection rather than a scatter: a 20k-step path drawn as points is both
    # slower to render and heavier in the PDF than the same path as joined segments.
    from matplotlib.collections import LineCollection

    segments = np.stack([path[:-1], path[1:]], axis=1)
    # `rasterized` applies only to vector output, where it is the difference between a 20 000
    # -segment path stored as 20 000 path operators and one image. Four panels of it came to
    # 1.8 MB of PDF, 70% of the manuscript's weight in two figures. Text, axes and the mode
    # rings stay vector, so nothing that has to be read at print resolution is resampled.
    collection = LineCollection(segments, cmap=style.SEQUENTIAL_CMAP, linewidths=0.5,
                                array=np.linspace(0.0, 1.0, len(segments)), zorder=2,
                                rasterized=True)
    axes.add_collection(collection)

    for mean, covariance in zip(np.asarray(means), np.asarray(covariances)):
        ring = _ellipse_points(mean[:2], np.asarray(covariance)[:2, :2], _ENTER_SIGMA)
        axes.plot(ring[:, 0], ring[:, 1], color=style.ACCENT, linewidth=1.0,
                  linestyle=(0, (4, 2)), zorder=3)

    if limits is not None:
        axes.set_xlim(limits[0], limits[1])
        axes.set_ylim(limits[2], limits[3])
    else:
        axes.autoscale_view()
    axes.set_aspect("equal", adjustable="box")
    axes.set_xticks([])
    axes.set_yticks([])
    _frame_map(axes)
    if title:
        axes.set_title(title)


def panel_grid(captures, path: str | Path, columns: int = 2, size: str = "double"):
    """Draw a grid of trajectory panels and save it.

    Args:
        captures: Sequence of mappings with keys ``positions``, ``means``,
            ``covariances``, ``title``, and optionally ``occupancy``, ``grid_origin``,
            ``grid_resolution`` and ``limits`` -- the field names ``capture.py`` writes,
            so a saved ``.npz`` can be passed through unchanged.
        path: Destination for the rendered figure.
        columns: Panels per row.
        size: A key of :data:`style.FIGSIZES`.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt

    captures = list(captures)
    if not captures:
        raise ValueError("panel_grid needs at least one capture")
    rows = int(np.ceil(len(captures) / columns))

    with plt.rc_context(style.paper_style(size)):
        width, height = style.FIGSIZES[size]
        figure, grid = plt.subplots(rows, columns, squeeze=False,
                                    figsize=(width, height / 2.0 * rows))
        for axes, capture in zip(grid.ravel(), captures):
            _draw_panel(
                axes,
                capture["positions"],
                capture["means"],
                capture["covariances"],
                occupancy=capture.get("occupancy"),
                origin=capture.get("grid_origin"),
                resolution=float(capture.get("grid_resolution", 0.15)),
                title=capture.get("title"),
                limits=capture.get("limits"),
            )
        for axes in grid.ravel()[len(captures):]:
            axes.set_visible(False)
        figure.tight_layout()
        return style.save(figure, path)


def load_captures(paths, titles=None):
    """Load ``.npz`` captures written by the capture harness, in the given order."""
    loaded = []
    for index, item in enumerate(paths):
        data = np.load(item, allow_pickle=False)
        capture = {key: data[key] for key in data.files}
        capture["title"] = (titles[index] if titles is not None
                            else Path(item).stem.replace("_", " "))
        loaded.append(capture)
    return loaded


# --------------------------------------------------------------------------- mechanism


def _potential_grid(capture, resolution: int = 220):
    """Evaluate ``Phi`` on a workspace grid from one frozen step of a capture.

    Only possible because the field is a gradient: there is a scalar to draw. The memory,
    recency and plan point sets are the frozen ones, so the surface is the landscape the
    controller was ascending at that step and not a generic potential.
    """
    import jax.numpy as jnp

    from ergodic_control_mppi.mppi.field import potential
    from ergodic_control_mppi.parameters import FieldParams, GMMParams

    limits = np.asarray(capture["limits"], dtype=float)
    grid_x, grid_y = np.meshgrid(
        np.linspace(limits[0], limits[1], resolution),
        np.linspace(limits[2], limits[3], resolution),
    )
    points = jnp.asarray(
        np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1), dtype=jnp.float32
    )

    covariance = jnp.asarray(capture["covariances"], dtype=jnp.float32)
    gmm = GMMParams(
        means=jnp.asarray(capture["means"], dtype=jnp.float32),
        covariance=covariance,
        covariance_inverse=jnp.linalg.inv(covariance),
        log_weights=jnp.asarray(capture["log_weights"], dtype=jnp.float32),
        log_normalizers=-0.5 * (2 * jnp.log(2 * jnp.pi)
                                + jnp.linalg.slogdet(covariance)[1]),
    )
    # Only the fields `potential` reads; the rest carry their disabling values, so a
    # missing key in an older capture fails loudly rather than drawing a different surface.
    field = FieldParams(
        track_weight=0.0,
        fine_bandwidth=float(capture["fine_bandwidth"]),
        memory_decay=0.0,
        reference_speed=0.0,
        memory_gain=float(capture["memory_gain"]),
        memory_balance=float(capture["memory_balance"]),
        plan_gain=float(capture["plan_gain"]),
        transit_speedup=1.0,
        dwell_slowdown=1.0,
        service_floor=0.0,
        service_decay=0.0,
        deficit_ceiling=float(capture["deficit_ceiling"]),
        release_ratio=float(capture["release_ratio"]),
    )
    workspace_area = (limits[1] - limits[0]) * (limits[3] - limits[2])
    values = potential(
        points,
        jnp.asarray(capture["memory"], dtype=jnp.float32),
        jnp.asarray(capture["recency"], dtype=jnp.float32),
        jnp.asarray(capture["plan"], dtype=jnp.float32),
        gmm, field,
        jnp.asarray(1.0 / workspace_area, dtype=jnp.float32),
        jnp.asarray(capture["service_mass"], dtype=jnp.float32),
    )
    return grid_x, grid_y, np.asarray(values, dtype=float).reshape(grid_x.shape)


#: Millimetres reserved under the mechanism map panels for the colour key:
#: ticks + label under a 1.6 mm bar.
KEYS_MM = 9.5
#: Height a panel title takes above its map, millimetres.
TITLE_MM = 4.0
#: Height of the figure title band above everything, millimetres.
FIGURE_TITLE_MM = 4.5
#: Gap between the bottom panel spine and the key bar, millimetres.
KEY_GAP_MM = 1.8
#: Figure fractions the panels and the keys share, so both blocks line up on the page.
KEYS_LEFT, KEYS_RIGHT = 0.055, 0.945
#: Level spacing exponent for the potential: 1 is uniform, larger weights the levels towards
#: the top of the range. 2.2 puts the median of the surface near the middle of the ramp on
#: every capture in the sweep.
LEVEL_GAMMA = 2.2
#: Executed path ink when the figure is about the landscape rather than the tour.
PATH_INK = "#252525"
#: Path alpha on the Phi landscape, so the fill reads through the tour.
PATH_ALPHA = 0.5
#: Path stroke on the Phi landscape. Figs 3--5 use 0.75 opaque; 1.2 at PATH_ALPHA
#: recovers a comparable visual weight so the tour still reads over the fill.
PATH_PHI_WIDTH = 1.2
#: Neighbourhood disk for :func:`neighboring_pass_count`, in units of ``fine_bandwidth``.
#: Half a kernel keeps stacked revisits inside and spread windings out.
WINDING_NEIGHBORHOOD_BANDWIDTHS = 0.5
#: Shared colour-scale cap for :func:`figure_plan_gain`, one key step per count up to it.
#: Five saturates a stacked coil without compressing the g=10 panels into the dark end.
WINDING_COUNT_VMAX = 5
#: Multi-hue rather than one hue, so each of the five count steps reads as its own colour
#: and not as a shade of its neighbour. Clipped lower than `style.sequential`'s default
#: because this panel is white, not SURFACE.
WINDING_CMAP = style.COUNT_CMAP
#: Path segments outside every 2-sigma ring in :func:`figure_service_gate`.
TRANSIT_INK = "#B5BBC4"
#: Compact time-series strip under the service-gate maps, millimetres.
SERIES_MM = 14.0
SERIES_GAP_MM = 2.5
SERIES_LABEL_MM = 6.0
CBAR_MM = 5.0

#: Instantaneous service ratio (coolwarm: red = under-served, blue = over-served).
#: TwoSlopeNorm pins fair share at the midpoint.
SERVICE_GATE_CMAP = style.SIGNED_CMAP
SERVICE_GATE_NORM = TwoSlopeNorm(vcenter=1.0, vmin=0.2, vmax=2.8)
#: Occupied-mode service ratio that selects the hold / release snapshots.
HOLD_SIGMA = 0.8
RELEASE_SIGMA = 1.2
# Same ramp as Fig. 3: blue at v0 (loiter), red at beta v0 (transit).
SPEED_CMAP = style.SPEED_CMAP


def trail_pass_ids(labels) -> np.ndarray:
    """Pass index: one contiguous run of the same mode label, including transit.

    Args:
        labels: Per-sample mode index, or ``-1`` outside every ring. Shape ``(N,)``.

    Returns:
        Integer pass ids, shape ``(N,)``. Empty input returns an empty int array.
    """
    labels = np.asarray(labels)
    if labels.size == 0:
        return np.zeros(0, dtype=int)
    return np.cumsum(np.diff(labels, prepend=labels[0] - 1) != 0) - 1


def neighboring_pass_count(xy, pass_ids, radius: float) -> np.ndarray:
    """Count other visits that fall in a disk of radius ``radius``.

    The current pass -- this stroke and its own continuation -- is ignored.
    Each other pass with at least one sample in the disk counts once, so stacked
    revisits read as overlap and a single nearby visit reads as room.

    Args:
        xy: Path samples, shape ``(N, 2)``.
        pass_ids: Visit index per sample, shape ``(N,)``.
        radius: Neighbourhood disk, metres.

    Returns:
        Integer counts, shape ``(N,)``.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(xy, dtype=float)[:, :2]
    ids = np.asarray(pass_ids)
    n = len(points)
    if n < 2:
        return np.zeros(n, dtype=int)
    neighbors = cKDTree(points).query_ball_point(points, r=radius, workers=-1)
    counts = np.zeros(n, dtype=int)
    for i, js in enumerate(neighbors):
        js = np.asarray(js, dtype=int)
        other = ids[js] != ids[i]
        if np.any(other):
            counts[i] = np.unique(ids[js[other]]).size
    return counts


def _draw_mode_rings(axes, means, covariances, color: str | None = None,
                     linewidth: float = 1.0) -> None:
    """2-sigma mode ellipses, in ``style.MODE_COLORS`` unless ``color`` is set."""
    for mode, (mean, covariance) in enumerate(zip(means, covariances)):
        ring = _ellipse_points(mean[:2], np.asarray(covariance)[:2, :2], _ENTER_SIGMA)
        axes.plot(ring[:, 0], ring[:, 1],
                  color=style.MODE_COLORS[mode] if color is None else color, linewidth=linewidth,
                  linestyle=(0, (3, 1.6)), zorder=4)


def _frame_map(axes) -> None:
    """Close the box around a map panel; only axes that carry a scale stay open."""
    for spine in axes.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)


def _draw_robot(axes, track) -> None:
    """Filled end marker used on every mechanism map."""
    if not len(track):
        return
    axes.plot(track[-1, 0], track[-1, 1], marker="o", markersize=3.5,
              markerfacecolor=PATH_INK, markeredgecolor=PATH_INK,
              markeredgewidth=0.7, zorder=5)


def _map_key(figure, panels, height_mm: float, mappable, ticks, ticklabels, label):
    """Horizontal colour bar flush under equal-aspect map panels."""
    figure.canvas.draw()
    panel_bottom = min(axes.get_position().y0 for axes in panels)
    bar_h = 1.6 / height_mm
    key = figure.add_axes([KEYS_LEFT,
                           panel_bottom - KEY_GAP_MM / height_mm - bar_h,
                           KEYS_RIGHT - KEYS_LEFT, bar_h])
    bar = figure.colorbar(mappable, cax=key, orientation="horizontal",
                          spacing="uniform")
    bar.set_ticks(ticks)
    bar.set_ticklabels(ticklabels)
    bar.set_label(label, labelpad=1.0)
    bar.outline.set_visible(True)
    bar.outline.set_linewidth(0.5)
    bar.outline.set_edgecolor("#222222")
    key.tick_params(length=1.5, pad=1.0)
    labels = key.get_xticklabels()
    labels[0].set_ha("left")
    labels[-1].set_ha("right")
    return bar


def figure_plan_gain(captures, path: str | Path, columns: int = 2):
    """Sec. III-C -- what the plan self-repulsion does, over ``g``.

    Each panel: the executed path over black dashed 2-sigma ellipses, with its final
    position marked by a white-filled circle. The path is coloured by how many other
    visits fall within half a bandwidth ``h`` of each point, one red step per count
    (dark = stacked revisits, light = room). The current stroke is ignored, so a smooth
    curve is not charged for its own continuation; distinct passes through the same
    neighbourhood count once each. No density fill.

    Built to the Nature research-figure specification (``style.nature_style``): sans-serif,
    white ground, one colour ramp keyed on the page. Single column width, because that is
    the width it is placed at -- a 183 mm figure dropped into a 89 mm column is scaled by
    0.49 on the page and every point size in it with it, which is what made the type
    unreadable and no rcParam can fix.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import BoundaryNorm, ListedColormap

    captures = list(captures)
    if not captures:
        raise ValueError("figure_plan_gain needs at least one capture")
    rows = int(np.ceil(len(captures) / columns))

    limits = np.asarray(captures[0]["limits"], dtype=float)
    aspect = (limits[3] - limits[2]) / (limits[1] - limits[0])
    panel_mm = style.NATURE_WIDTH_MM["single"] * (KEYS_RIGHT - KEYS_LEFT) / columns - 1.2
    map_mm = panel_mm * aspect
    height_mm = rows * (map_mm + TITLE_MM) + KEYS_MM + FIGURE_TITLE_MM + 1.0

    counts = []
    for capture in captures:
        track = np.asarray(capture["positions"], dtype=float)[:, :2]
        h = float(capture["fine_bandwidth"])
        labels = _mode_labels(track, capture["means"], capture["covariances"])
        counts.append(neighboring_pass_count(
            track, trail_pass_ids(labels),
            radius=WINDING_NEIGHBORHOOD_BANDWIDTHS * h,
        ))
    # The count is an integer, so one colour per value rather than a ramp between them.
    steps = np.arange(WINDING_COUNT_VMAX + 1)
    cmap = ListedColormap(WINDING_CMAP(np.linspace(0.0, 1.0, steps.size)))
    norm = BoundaryNorm(np.append(steps, steps[-1] + 1) - 0.5, cmap.N)

    with plt.rc_context(_column_nature(height_mm)):
        figure = plt.figure()
        grid = figure.add_gridspec(rows, columns, hspace=TITLE_MM / map_mm, wspace=0.06,
                                   left=KEYS_LEFT, right=KEYS_RIGHT,
                                   top=1.0 - (FIGURE_TITLE_MM + TITLE_MM + 1.0) / height_mm,
                                   bottom=KEYS_MM / height_mm)
        panels = []
        for index, (capture, count) in enumerate(zip(captures, counts)):
            axes = figure.add_subplot(grid[index // columns, index % columns])
            limits = np.asarray(capture["limits"], dtype=float)
            track = np.asarray(capture["positions"], dtype=float)[:, :2]
            if len(track) >= 2:
                segments = np.stack([track[:-1], track[1:]], axis=1)
                axes.add_collection(LineCollection(
                    segments, cmap=cmap, norm=norm, linewidths=0.75,
                    array=np.minimum(count, WINDING_COUNT_VMAX)[:-1], zorder=3,
                    capstyle="round", joinstyle="round", rasterized=True,
                ))
            _draw_robot(axes, track)
            _draw_mode_rings(axes, np.asarray(capture["means"]),
                             np.asarray(capture["covariances"]),
                             color="#000000", linewidth=0.7)
            axes.set_xlim(limits[0], limits[1])
            axes.set_ylim(limits[2], limits[3])
            axes.set_aspect("equal", adjustable="box")
            axes.set_xticks([])
            axes.set_yticks([])
            _frame_map(axes)
            title = capture.get("title")
            if title:
                axes.set_title(title, pad=2.0, fontweight="normal")
            panels.append(axes)

        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array([])
        bar = _map_key(figure, panels, height_mm, mappable, steps,
                       [*map(str, steps[:-1]), f"{steps[-1]}+"],
                       r"Other visits within $h/2$")
        # Ticks sit on swatch centres, not the bar ends `_map_key` aligns them to.
        for label in bar.ax.get_xticklabels():
            label.set_ha("center")
        style.figure_title(figure, r"Plan self-repulsion over gain $g$", pinned=True)
        # 600 dpi, not 300: the path changes colour every few millimetres, and at 300 dpi a
        # 0.75 pt stroke is three pixels wide, so each step blurs into a mottle.
        return style.save(figure, path, dpi=600, crop=False)


def figure_potential(capture, path: str | Path, levels: int = 36, resolution: int = 220):
    """Sec. III-D -- the scalar ``Phi`` at one frozen step of the deployed controller.

    One panel: the executed path, slightly transparent so the landscape reads, over
    ``Phi`` shaded continuously. The claim is that
    the field is a gradient, so it can be drawn as a landscape rather than a field of
    arrows. Built to the same Nature single-column geometry as :func:`figure_plan_gain`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import FuncNorm

    del levels  # continuous shading; kept for callers that still pass it
    limits = np.asarray(capture["limits"], dtype=float)
    aspect = (limits[3] - limits[2]) / (limits[1] - limits[0])
    panel_mm = style.NATURE_WIDTH_MM["single"] * (KEYS_RIGHT - KEYS_LEFT) - 1.2
    height_mm = panel_mm * aspect + KEYS_MM + FIGURE_TITLE_MM + 2.5
    field_cmap = style.POTENTIAL_CMAP

    grid_x, grid_y, phi = _potential_grid(capture, resolution=resolution)
    low, high = float(phi.min()), float(phi.max())
    # The colour scale is stretched towards the top of the range, where the modes and the
    # saddles between them sit; the inverse of the old level spacing 1 - (1 - x)^gamma.
    norm = FuncNorm((lambda v: 1.0 - np.clip(1.0 - (v - low) / (high - low), 0.0, 1.0)
                     ** (1.0 / LEVEL_GAMMA),
                     lambda u: low + (high - low) * (1.0 - (1.0 - u) ** LEVEL_GAMMA)),
                    vmin=low, vmax=high)

    with plt.rc_context(_column_nature(height_mm)):
        figure = plt.figure()
        grid = figure.add_gridspec(1, 1, left=KEYS_LEFT, right=KEYS_RIGHT,
                                   top=1.0 - (FIGURE_TITLE_MM + 1.0) / height_mm,
                                   bottom=KEYS_MM / height_mm)
        axes = figure.add_subplot(grid[0, 0])
        field = axes.pcolormesh(grid_x, grid_y, phi, cmap=field_cmap, norm=norm,
                                shading="gouraud", zorder=0, rasterized=True)
        track = np.asarray(capture["positions"], dtype=float)
        axes.plot(track[:, 0], track[:, 1], color=PATH_INK, linewidth=PATH_PHI_WIDTH,
                  solid_capstyle="round", solid_joinstyle="round", alpha=PATH_ALPHA,
                  zorder=3, rasterized=True)
        _draw_robot(axes, track)
        _draw_mode_rings(axes, np.asarray(capture["means"]),
                         np.asarray(capture["covariances"]),
                         color="#000000", linewidth=0.7)
        axes.set_xlim(limits[0], limits[1])
        axes.set_ylim(limits[2], limits[3])
        axes.set_aspect("equal", adjustable="box")
        axes.set_xticks([])
        axes.set_yticks([])
        _frame_map(axes)
        title = capture.get("title")
        if title:
            axes.set_title(title, pad=2.0, fontweight="normal")
        _map_key(figure, [axes], height_mm, field, [low, high],
                 ["Repelled", "Attracted"],
                 r"Potential $\Phi$ at the frozen step")
        style.figure_title(figure, "Reference potential, deployed controller", pinned=True)
        return style.save(figure, path, crop=False)


def service_series(capture):
    """Return ``(time, sigma, log_weight)`` per mode from a capture's service mass.

    ``sigma_j = (mass_j / sum mass) / w_j`` is the per-mode service ratio the gate reads,
    and ``log_weight`` is the bent log-weight the attraction actually follows -- promotion
    from the deficit ceiling, demotion from the release ratio. Both are pure functions of
    the recorded mass, so nothing had to be instrumented into the control loop to get them.
    """
    import jax.numpy as jnp

    from ergodic_control_mppi.mppi.field import deficit_weighted, per_mode_weighted
    from ergodic_control_mppi.parameters import GMMParams

    mass = np.asarray(capture["service_mass_history"], dtype=float)
    weights = np.exp(np.asarray(capture["log_weights"], dtype=float))
    share = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-12)
    sigma = share / np.maximum(weights, 1e-12)

    covariance = jnp.asarray(capture["covariances"], dtype=jnp.float32)
    gmm = GMMParams(
        means=jnp.asarray(capture["means"], dtype=jnp.float32),
        covariance=covariance,
        covariance_inverse=jnp.linalg.inv(covariance),
        log_weights=jnp.asarray(capture["log_weights"], dtype=jnp.float32),
        log_normalizers=-0.5 * (2 * jnp.log(2 * jnp.pi)
                                + jnp.linalg.slogdet(covariance)[1]),
    )
    ceiling = jnp.asarray(max(float(capture["deficit_ceiling"]), 1e-12), jnp.float32)
    release = float(capture["release_ratio"])
    bent = np.stack([
        np.asarray(
            per_mode_weighted(jnp.asarray(row, jnp.float32), gmm, ceiling, release)
            .log_weights if release > 0 else
            deficit_weighted(jnp.asarray(row, jnp.float32), gmm, ceiling).log_weights,
            dtype=float,
        )
        for row in mass
    ])
    time = (np.arange(len(mass)) * float(capture["stride"])
            * float(capture["delta_t"]))
    return time, sigma, bent


def _mode_labels(positions, means, covariances, sigma: float = _ENTER_SIGMA):
    """Assign each sample to the nearest mode, or ``-1`` outside every ``sigma`` ring.

    The rings drawn on the panel *are* those ellipses, so a sample is coloured as a dwell
    exactly when it sits inside the ring the reader is looking at -- the same 2-sigma
    boundary ``metrics/modes.py`` scores ``in_mode_fraction`` against.
    """
    track = np.asarray(positions, dtype=float)[:, :2]
    centres = np.asarray(means, dtype=float)[:, :2]
    inverses = np.linalg.inv(np.asarray(covariances, dtype=float)[:, :2, :2])
    delta = track[:, None, :] - centres[None, :, :]
    distance = np.sqrt(np.maximum(np.einsum("nmi,mij,nmj->nm", delta, inverses, delta), 0.0))
    nearest = distance.argmin(axis=1)
    inside = distance[np.arange(len(track)), nearest] <= sigma
    return np.where(inside, nearest, -1)


def _column_nature(height_mm: float) -> dict:
    """The shared paper style at one column width and ``height_mm`` tall."""
    return style.nature_style("single", height_mm=height_mm)


def _release_descriptor(release_ratio: float) -> str:
    """Short description of the release ratio regime."""
    if np.isclose(release_ratio, 0.0):
        return "no release"
    if release_ratio <= 1.8:
        return "early"
    if np.isclose(release_ratio, 2.24, atol=0.1):
        return "deployed"
    return "late"


def _trajectory_service_ratio(capture: dict) -> np.ndarray | None:
    """Evaluate instantaneous service ratio sigma(x(t)) along the trajectory."""
    if "service_mass_history" not in capture or "log_weights" not in capture:
        return None
    pos = np.asarray(capture["positions"], dtype=float)[:, :2]
    mass_hist = np.asarray(capture["service_mass_history"], dtype=float)
    if mass_hist.size == 0 or len(pos) == 0:
        return None
    stride = int(capture.get("stride", 20))
    weights = np.exp(np.asarray(capture["log_weights"], dtype=float))
    steps = np.arange(len(pos))
    sample_steps = np.arange(len(mass_hist)) * stride
    mass_interp = np.zeros((len(pos), len(weights)))
    for j in range(len(weights)):
        mass_interp[:, j] = np.interp(steps, sample_steps, mass_hist[:, j])
    share = mass_interp / np.maximum(mass_interp.sum(axis=1, keepdims=True), 1e-12)
    sigma_mode = share / np.maximum(weights[None, :], 1e-12)

    cov = np.asarray(capture["covariances"], dtype=float)
    means = np.asarray(capture["means"], dtype=float)[:, :2]
    diff = pos[:, None, :] - means[None, :, :]
    invs = np.linalg.inv(cov[:, :2, :2])
    mahal = np.einsum("nmi,mij,nmj->nm", diff, invs, diff)
    log_norm = -0.5 * (2 * np.log(2 * np.pi) + np.linalg.slogdet(cov[:, :2, :2])[1])
    log_probs = np.asarray(capture["log_weights"], dtype=float)[None, :] + log_norm[None, :] - 0.5 * mahal
    max_log = log_probs.max(axis=1, keepdims=True)
    probs = np.exp(log_probs - max_log)
    r = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return np.sum(r * sigma_mode, axis=1)


def _draw_service_panel(axes, capture, gate_cmap, gate_norm) -> None:
    """One sigma* panel: path colored by local service ratio sigma(t).

    The catch is that without the release gate (sigma* = off), the vehicle gets
    trapped in over-served basins (deep crimson ink reaching sigma = 2.83) and
    manages only 2 completed tours. At the deployed setting (sigma* = 2.24),
    it releases at sigma = 1.85 before over-servicing, achieving 5 balanced tours.
    """
    from matplotlib.collections import LineCollection

    limits = np.asarray(capture["limits"], dtype=float)
    track = np.asarray(capture["positions"], dtype=float)[:, :2]
    # 0.74, not the 0.7 of Figs. 3, 5 and 6: this figure crops wider, so the page scales it
    # by 1.04 rather than 1.10, and 0.74 is what prints at their 0.77 pt.
    _draw_mode_rings(axes, np.asarray(capture["means"]),
                     np.asarray(capture["covariances"]), linewidth=0.74)

    local_sigma = _trajectory_service_ratio(capture)
    if len(track) >= 2:
        segments = np.stack([track[:-1], track[1:]], axis=1)
        if local_sigma is not None and len(local_sigma) == len(track):
            collection = LineCollection(
                segments, cmap=gate_cmap, norm=gate_norm, linewidths=0.75,
                array=local_sigma[:-1], zorder=3,
                capstyle="round", joinstyle="round", rasterized=True,
            )
        else:
            collection = LineCollection(
                segments, colors=PATH_INK, linewidths=0.75, zorder=3, rasterized=True,
                capstyle="round", joinstyle="round",
            )
        axes.add_collection(collection)

    if len(track):
        axes.plot(track[-1, 0], track[-1, 1], marker="o", markersize=3.0,
                  markerfacecolor=PATH_INK, markeredgecolor=PATH_INK,
                  markeredgewidth=0.6, zorder=5)

    rel = float(capture.get("release_ratio", 0.0))
    axes.set_xlim(limits[0], limits[1])
    axes.set_ylim(limits[2], limits[3])
    axes.set_aspect("equal", adjustable="box")
    axes.set_xticks([])
    axes.set_yticks([])
    _frame_map(axes)

    base_title = capture.get("title", "")
    descriptor = _release_descriptor(rel)
    title = f"{base_title} ({descriptor})" if base_title and descriptor not in base_title else base_title
    axes.set_title(title, pad=2.0, fontweight="normal")


def figure_service_gate(captures, path: str | Path, deployed_release_ratio: float = 2.24,
                        columns: int = 2):
    """Sec. III-E -- the release, and why it happens when it happens.

    Top row: 2x2 of executed paths over sigma*. Path ink is the instantaneous service
    ratio sigma(t) (coolwarm: red = under-served, blue = over-served). Mode rings match
    the time-series legend. Without the gate (sigma* = off), the vehicle gets trapped.
    At the deployed ratio (sigma* = 2.24), it releases before over-servicing.

    Bottom: for the deployed arm, compact sigma_j(t) and bent log w_j(t) with
    light grey ground and grid matching the rest of the manuscript.
    Single-column Nature geometry (89 mm).
    """
    import matplotlib.pyplot as plt

    captures = list(captures)
    if not captures:
        raise ValueError("figure_service_gate needs at least one capture")
    rows = int(np.ceil(len(captures) / columns))
    limits = np.asarray(captures[0]["limits"], dtype=float)
    aspect = (limits[3] - limits[2]) / (limits[1] - limits[0])
    left, right = 0.13, 0.965
    panel_mm = style.NATURE_WIDTH_MM["single"] * (right - left) / columns
    # Millimetres per band, top to bottom: maps (with titles), colour key, mode legend, strips.
    bands = [rows * (panel_mm * aspect + TITLE_MM), 13.5, 6.0, 2 * SERIES_MM + SERIES_GAP_MM + 5.0]
    height_mm = sum(bands) + FIGURE_TITLE_MM + TITLE_MM + 4.0

    with plt.rc_context(_column_nature(height_mm)):
        figure = plt.figure()
        outer = figure.add_gridspec(4, 1, height_ratios=bands, hspace=0.0, left=left,
                                    right=right,
                                    top=1.0 - (FIGURE_TITLE_MM + TITLE_MM) / height_mm,
                                    bottom=9.5 / height_mm)
        maps = outer[0].subgridspec(rows, columns, hspace=0.25, wspace=0.06)
        series = outer[3].subgridspec(2, 1, hspace=0.18)

        for index, capture in enumerate(captures):
            axes = figure.add_subplot(maps[index // columns, index % columns])
            _draw_service_panel(axes, capture, SERVICE_GATE_CMAP, SERVICE_GATE_NORM)
        for index in range(len(captures), rows * columns):
            figure.add_subplot(maps[index // columns, index % columns]).set_visible(False)

        key = outer[1].subgridspec(3, 1, height_ratios=[2.2, 0.8, 2.6], hspace=0.0)
        bar_ax = figure.add_subplot(key[1])
        sm = plt.cm.ScalarMappable(cmap=SERVICE_GATE_CMAP, norm=SERVICE_GATE_NORM)
        cbar = figure.colorbar(sm, cax=bar_ax, orientation="horizontal")
        if cbar.solids is not None:
            cbar.solids.set_edgecolor("face")
        cbar.set_ticks([0.5, 1.0, 1.5, 2.0, 2.5])
        cbar.set_ticklabels(["0.5", "1", "1.5", "2", r"$\geq$2.5"])
        cbar.ax.tick_params(length=2.0, pad=1.0)
        cbar.set_label(r"Instantaneous $\sigma_j$ (1 = fair share)", labelpad=1.5)
        cbar.outline.set_linewidth(0.5)
        for x, text, align in ((0.0, "Early leave", "left"), (1.0, "Trapped", "right")):
            bar_ax.text(x, 1.35, text, transform=bar_ax.transAxes, ha=align, va="bottom",
                        color="#555555")

        chosen = next(c for c in captures
                      if np.isclose(float(c["release_ratio"]), deployed_release_ratio))
        time, sigma, bent = service_series(chosen)
        release = float(chosen["release_ratio"])
        colours = style.MODE_COLORS[:sigma.shape[1]]

        axis_sigma = figure.add_subplot(series[0])
        axis_w = figure.add_subplot(series[1], sharex=axis_sigma)
        for mode in range(sigma.shape[1]):
            axis_sigma.plot(time, sigma[:, mode], color=colours[mode], linewidth=1.2,
                            label=rf"Mode {mode + 1}")
            axis_w.plot(time, bent[:, mode], color=colours[mode], linewidth=1.2)
        if release > 0:
            axis_sigma.axhline(release, color=PATH_INK, linewidth=0.8, linestyle=(0, (3, 1.6)))
            axis_sigma.text(1.0, release + 0.08, rf"$\sigma^\star={release:g}$",
                            transform=axis_sigma.get_yaxis_transform(), ha="right",
                            va="bottom", color=PATH_INK)
        axis_sigma.set_ylabel(r"$\sigma_j$")
        axis_sigma.tick_params(labelbottom=False)
        axis_sigma.set_ylim(0.0, 2.9)
        axis_w.set_ylabel(r"$\log\hat w_j$")
        axis_w.set_xlabel("Time [s]")
        axis_w.set_xlim(time[0], time[-1])
        figure.align_ylabels([axis_sigma, axis_w])

        legend_ax = figure.add_subplot(outer[2])
        legend_ax.set_axis_off()
        legend = legend_ax.legend(*axis_sigma.get_legend_handles_labels(), loc="center",
                                  ncol=sigma.shape[1], handlelength=1.4, columnspacing=1.5,
                                  borderaxespad=0.0)
        for handle in legend.legend_handles:
            handle.set_linewidth(2.0)

        style.figure_title(figure, r"Service gate over release ratio $\sigma^\star$", pinned=True)
        return style.save(figure, path, crop=False)


def speed_snapshots(capture, hold: float = HOLD_SIGMA,
                    release: float = RELEASE_SIGMA) -> tuple[int, int]:
    """Return trajectory indices of the hold and release snapshots.

    After ``t > 3 tau_s``, the first in-mode sample with occupied-mode ``sigma_j < hold``,
    then the first later sample in that same mode with ``sigma_j > release`` (falling
    back to any later over-served in-mode sample if the occupied mode never returns).

    Args:
        capture: Mechanism capture with ``positions`` and ``service_mass_history``.
        hold: Occupied-mode service-ratio ceiling for the hold snapshot.
        release: Occupied-mode service-ratio floor for the release snapshot.

    Returns:
        ``(hold_index, release_index)`` into ``capture["positions"]``.

    Raises:
        ValueError: If the capture has no such pair.
    """
    positions = np.asarray(capture["positions"], dtype=float)[:, :2]
    mass = np.asarray(capture["service_mass_history"], dtype=float)
    stride = int(capture.get("stride", 1))
    dt = float(capture["delta_t"])
    decay = float(_speed_knobs(capture)["service_decay"])
    warmup = 0
    if 0.0 < decay < 1.0:
        tau_s = -dt / np.log(decay)
        warmup = int(np.ceil(3.0 * tau_s / dt))
    labels = _mode_labels(positions, capture["means"], capture["covariances"])
    weights = np.exp(np.asarray(capture["log_weights"], dtype=float))
    share = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-12)
    sigma = share / np.maximum(weights[None, :], 1e-12)
    hold_index = hold_mode = None
    same_mode_release = any_release = None
    for sample, row in enumerate(sigma):
        step = min(sample * stride, len(positions) - 1)
        if step < warmup:
            continue
        mode = int(labels[step])
        if mode < 0:
            continue
        value = float(row[mode])
        if hold_index is None and value < hold:
            hold_index = step
            hold_mode = mode
            continue
        if hold_index is None or step <= hold_index or value <= release:
            continue
        if any_release is None:
            any_release = step
        if mode == hold_mode:
            same_mode_release = step
            break
    release_index = same_mode_release if same_mode_release is not None else any_release
    if hold_index is None or release_index is None:
        raise ValueError("capture has no hold/release snapshot pair")
    return hold_index, release_index


def _capture_gmm(capture):
    """Rebuild ``GMMParams`` from a mechanism capture."""
    import jax.numpy as jnp

    from ergodic_control_mppi.parameters import GMMParams

    covariance = jnp.asarray(capture["covariances"], dtype=jnp.float32)
    return GMMParams(
        means=jnp.asarray(capture["means"], dtype=jnp.float32),
        covariance=covariance,
        covariance_inverse=jnp.linalg.inv(covariance),
        log_weights=jnp.asarray(capture["log_weights"], dtype=jnp.float32),
        log_normalizers=-0.5 * (2 * jnp.log(2 * jnp.pi)
                                + jnp.linalg.slogdet(covariance)[1]),
    )


def _speed_knobs(capture) -> dict[str, float]:
    """Speed-schedule knobs from the capture, falling back to the profile it was flown with."""
    names = ("reference_speed", "transit_speedup", "dwell_slowdown", "service_floor",
             "service_decay")
    if all(name in capture for name in names):
        return {name: float(capture[name]) for name in names}
    from ergodic_control_mppi.config import load_config

    field = load_config("configs/uav_profile.yaml").controller.field
    return {name: float(capture[name]) if name in capture else float(getattr(field, name))
            for name in names}


def _speed_field_params(capture):
    """The speed-schedule knobs recorded on a mechanism capture."""
    from ergodic_control_mppi.parameters import FieldParams

    knobs = _speed_knobs(capture)
    return FieldParams(
        track_weight=0.0,
        fine_bandwidth=float(capture.get("fine_bandwidth", 0.94)),
        memory_decay=0.0,
        reference_speed=knobs["reference_speed"],
        memory_gain=0.0,
        memory_balance=0.0,
        plan_gain=0.0,
        transit_speedup=knobs["transit_speedup"],
        dwell_slowdown=knobs["dwell_slowdown"],
        service_floor=knobs["service_floor"],
        service_decay=knobs["service_decay"],
        deficit_ceiling=float(capture.get("deficit_ceiling", 0.05)),
        release_ratio=float(capture.get("release_ratio", 0.0)),
    )


def _trajectory_scheduled_speed(capture):
    """Scheduled speed ``v(z(t), s(t))`` along the executed path, shape ``(N,)``."""
    import jax.numpy as jnp

    from ergodic_control_mppi.mppi.field import scheduled_speed

    sigma = _trajectory_service_ratio(capture)
    if sigma is None:
        return None
    pos = np.asarray(capture["positions"], dtype=float)[:, :2]
    return np.asarray(
        scheduled_speed(
            jnp.asarray(pos, dtype=jnp.float32),
            _capture_gmm(capture),
            _speed_field_params(capture),
            jnp.asarray(sigma, dtype=jnp.float32),
        ),
        dtype=float,
    )


def figure_service_speed(capture, path: str | Path):
    """Sec. III-E -- scheduled speed ``v(z, s)`` at a hold and a release snapshot.

    One closed-loop trial, two instants. White workspace, black dashed 2-sigma mode
    rings, path coloured by ``v(z(t), s(t))`` (light at loiter, dark at transit). The
    left panel is still owed; the right panel has overshot and the vehicle is leaving.

    Args:
        capture: Deployed-arm mechanism capture.
        path: Destination for the rendered figure.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    hold_i, release_i = speed_snapshots(capture)
    knobs = _speed_knobs(capture)
    dt = float(capture["delta_t"])
    snapshots = (
        (hold_i, rf"Hold ($t={hold_i * dt:.0f}$ s)"),
        (release_i, rf"Release ($t={release_i * dt:.0f}$ s)"),
    )
    v0 = knobs["reference_speed"]
    vmax = v0 * knobs["transit_speedup"]
    norm = Normalize(vmin=v0, vmax=vmax)
    limits = np.asarray(capture["limits"], dtype=float)
    aspect = (limits[3] - limits[2]) / (limits[1] - limits[0])
    panel_mm = style.NATURE_WIDTH_MM["single"] * (KEYS_RIGHT - KEYS_LEFT) / 2 - 1.2
    keys_mm = KEYS_MM + 3.0  # tick labels and an axis label sit under this colorbar
    height_mm = panel_mm * aspect + keys_mm + FIGURE_TITLE_MM + 2.5
    track = np.asarray(capture["positions"], dtype=float)[:, :2]
    means = np.asarray(capture["means"], dtype=float)
    covariances = np.asarray(capture["covariances"], dtype=float)
    trail_speed = _trajectory_scheduled_speed(capture)

    with plt.rc_context(_column_nature(height_mm)):
        figure = plt.figure()
        grid = figure.add_gridspec(1, 2, hspace=0.0, wspace=0.06,
                                   left=KEYS_LEFT, right=KEYS_RIGHT,
                                   top=1.0 - (FIGURE_TITLE_MM + TITLE_MM) / height_mm,
                                   bottom=keys_mm / height_mm)
        panels = []
        trail_mappable = None
        for column, (step, title) in enumerate(snapshots):
            axes = figure.add_subplot(grid[0, column])
            drawn = track[: step + 1]
            if len(drawn) >= 2:
                segments = np.stack([drawn[:-1], drawn[1:]], axis=1)
                values = (trail_speed[: step] if trail_speed is not None
                          and len(trail_speed) >= len(drawn) else None)
                if values is not None:
                    trail_mappable = LineCollection(
                        segments, cmap=SPEED_CMAP, norm=norm, linewidths=0.75,
                        array=values[:-1], zorder=3,
                        capstyle="round", joinstyle="round", rasterized=True,
                    )
                    axes.add_collection(trail_mappable)
                else:
                    axes.plot(drawn[:, 0], drawn[:, 1], color=PATH_INK, linewidth=0.75,
                              solid_capstyle="round", solid_joinstyle="round", zorder=3,
                              rasterized=True)
            axes.plot(drawn[-1, 0], drawn[-1, 1], marker="o", markersize=3.5,
                      markerfacecolor=PATH_INK, markeredgecolor=PATH_INK,
                      markeredgewidth=0.7, zorder=5)
            _draw_mode_rings(axes, means, covariances, color="#000000", linewidth=0.7)
            axes.set_xlim(limits[0], limits[1])
            axes.set_ylim(limits[2], limits[3])
            axes.set_aspect("equal", adjustable="box")
            axes.set_xticks([])
            axes.set_yticks([])
            _frame_map(axes)
            axes.set_title(title, pad=2.0, fontweight="normal")
            panels.append(axes)

        figure.canvas.draw()
        panel_bottom = min(axes.get_position().y0 for axes in panels)
        bar_h = 1.6 / height_mm
        key = figure.add_axes([KEYS_LEFT,
                               panel_bottom - KEY_GAP_MM / height_mm - bar_h,
                               KEYS_RIGHT - KEYS_LEFT, bar_h])
        sm = trail_mappable if trail_mappable is not None else plt.cm.ScalarMappable(
            cmap=SPEED_CMAP, norm=norm)
        bar = figure.colorbar(sm, cax=key, orientation="horizontal")
        bar.set_ticks([v0, vmax])
        bar.set_ticklabels([r"$v_0$ (Slower)", r"$\beta v_0$ (Faster)"])
        bar.set_label(r"Scheduled speed $v(\mathbf{z},\mathbf{s})$", labelpad=1.5)
        bar.outline.set_visible(True)
        bar.outline.set_linewidth(0.5)
        bar.outline.set_edgecolor("#222222")
        key.tick_params(length=1.5, pad=1.0)
        labels = key.get_xticklabels()
        labels[0].set_ha("left")
        labels[-1].set_ha("right")
        style.figure_title(figure, "Scheduled speed at hold and release", pinned=True)
        return style.save(figure, path, crop=False)

