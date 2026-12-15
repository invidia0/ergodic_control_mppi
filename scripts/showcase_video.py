"""Showcase videos of randomised volumetric runs in the pillar (Fig. 1) and Perlin (Fig. 9) fields.

Every run draws a fresh map and a fresh three-mode target and flies the deployed profile for
400 s. Each run renders to its own spinning clip; run 0 also gets a certificate-vs-bound clip,
and `assemble` builds the hero (run 0 plus the certificate inset) and the 3x3 grid of runs 1-9.

uv run python scripts/showcase_video.py run --map {pillars,perlin} [--runs 10]
uv run python scripts/showcase_video.py render --map {pillars,perlin} --run 0 [--certificate]
uv run python scripts/showcase_video.py assemble --map {pillars,perlin}
"""

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MAPS = ("pillars", "perlin")
SEED = 2026               # every run's map seed and target derive from (SEED, map, run)
PILLARS = 20              # as Fig. 1
FPS = 30
SPEEDUP = 10.0            # simulated seconds per video second
TURN = 20.0               # video seconds per camera revolution
AZIMUTH, ELEVATION = -75.0, 30.0  # the paper's view, where every clip starts
FRAME = (16.0, 9.0)       # inches at DPI: 1920x1080
DPI = 120
ZOOM = {"pillars": 1.45, "perlin": 1.7}  # the box's scale in the frame, clear of the edges at every azimuth
INSET = (6.4, 3.6)        # inches at DPI_INSET: 960x540
DPI_INSET = 150
# Runs whose first target left one mode isolated (its nearest neighbour 19-30 m off, never
# visited) or a shell through the floor. They redraw, on the same map, until `chained` holds.
REDRAWN = {"pillars": (4, 5, 9)}
# Metres from each mode to its nearest neighbour. At 16 (the paper's target has 15.6) run 9's
# redraw still left one mode unvisited, 15.8 m from a pair 9.8 m apart that held the vehicle.
CHAIN = 12.0
FIELDS = ["run", "map_seed", "mmd_final", "mmd_bound", "mmd_trivial", "mmd_prefix_holds",
          "collided", "contact_fraction", "bundle_hash"]


def random_target(rng: np.random.Generator, clear, chained: bool = False
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three equal-weight modes with random centre, heading, mild tilt and size.

    Args:
            rng: Source of every draw.
            clear: Whether a ``(3,)`` centre is far enough from the obstacles.
            chained: Redraw until `chained_target` holds; the first draw is the unchained one.
    Returns:
            Means ``(3, 3)``, covariances ``(3, 3, 3)`` and weights ``(3,)``.
    """
    from scipy.spatial.transform import Rotation

    from ergodic_control_mppi.experiments.dimension import START_3D

    while True:
        means: list[np.ndarray] = []
        while len(means) < 3:
            mean = rng.uniform([-15.0, -7.0, 2.0], [15.0, 7.0, 5.0])
            if (np.hypot(*(mean[:2] - START_3D[:2])) >= 3.0 and clear(mean)
                    and all(np.hypot(*(mean[:2] - m[:2])) >= 8.0 for m in means)):
                means.append(mean)
        covariances = []
        for _ in means:
            tilt = rng.uniform(-20.0, 20.0, 2)
            rotation = Rotation.from_euler(
                "ZYX", [np.rad2deg(rng.uniform(0.0, np.pi)), *tilt], degrees=True).as_matrix()
            spread = np.diag([rng.uniform(2.0, 12.0), rng.uniform(1.5, 4.0),
                              rng.uniform(0.3, 0.8)])
            covariances.append(rotation @ spread @ rotation.T)
        target = np.asarray(means), np.asarray(covariances), np.full(3, 1.0 / 3.0)
        if not chained or chained_target(*target[:2]):
            return target


def chained_target(means: np.ndarray, covariances: np.ndarray) -> bool:
    """Whether every drawn shell lies in the workspace and every mode has a near neighbour.

    Args:
            means: Mode centres, ``(J, 3)``.
            covariances: Mode covariances, ``(J, 3, 3)``.
    Returns:
            True when each ``SHELL_SIGMA`` shell's axis-aligned extent is inside ``LIMITS_3D``
            and each centre is within ``CHAIN`` metres (horizontally) of another.
    """
    from ergodic_control_mppi.experiments.dimension import LIMITS_3D
    from ergodic_control_mppi.plotting.dimension import SHELL_SIGMA

    limits = np.asarray(LIMITS_3D)
    extent = SHELL_SIGMA * np.sqrt(np.einsum("jii->ji", covariances))
    inside = np.all((means - extent >= limits[:, 0]) & (means + extent <= limits[:, 1]))
    gaps = np.linalg.norm(means[:, None, :2] - means[None, :, :2], axis=-1)
    np.fill_diagonal(gaps, np.inf)
    return bool(inside and gaps.min(axis=1).max() <= CHAIN)


def scene(kind: str, run: int) -> dict:
    """The map, target, lifted controller, certificate support and contact test of one run."""
    from dataclasses import replace

    import jax.numpy as jnp

    from ergodic_control_mppi.config import load_config
    from ergodic_control_mppi.experiments import perlin
    from ergodic_control_mppi.experiments.bunny import VOXEL, _cells
    from ergodic_control_mppi.experiments.dimension import (
        LIMITS_3D,
        PROFILE,
        ROBOT_RADIUS,
        _inside,
        lift,
        pillar_field,
        support_3d,
    )

    rng = np.random.default_rng([SEED, MAPS.index(kind), run])
    chained = run in REDRAWN.get(kind, ())
    map_seed = int(rng.integers(2 ** 31))
    params = load_config(PROFILE).controller
    if kind == "pillars":
        pillars = pillar_field(PILLARS, map_seed)
        target = random_target(rng, lambda m: not _inside(m[None], pillars, 1.0)[0], chained)
        lifted = lift(params, *target, LIMITS_3D, pillars)
        support, weights = support_3d(*target, pillars)
        return {"map_seed": map_seed, "pillars": pillars, "target": target, "params": lifted,
                "support": support, "weights": weights,
                "contact": lambda path: _inside(path, pillars, ROBOT_RADIUS)}
    world = perlin.world(map_seed)

    def clear(mean):
        cell = _cells(mean[None], perlin.LOWER, perlin.SHAPE)
        return bool(world["reachable"][cell][0]) and world["clearance"][cell][0] > 1.0

    target = random_target(rng, clear, chained)
    lifted = lift(params, *target, LIMITS_3D)
    lifted = replace(lifted, workspace=replace(  # as `perlin.run`
        lifted.workspace, grid=jnp.asarray(world["blocked"], jnp.float32),
        grid_origin=jnp.asarray(perlin.LOWER, jnp.float32), grid_resolution=VOXEL))
    support, weights, _ = perlin.support(world["reachable"], *target)
    return {"map_seed": map_seed, "pillars": np.zeros((0, 4)), "target": target,
            "params": lifted, "support": support, "weights": weights,
            "contact": lambda path: world["clearance"][
                _cells(path, perlin.LOWER, perlin.SHAPE)] < ROBOT_RADIUS}


def run(kind: str, output: Path, runs: int, steps: int, overwrite: bool) -> None:
    """Fly every run not yet recorded, storing its path and certificate series."""
    import jax

    from ergodic_control_mppi.config import load_config
    from ergodic_control_mppi.experiments.baselines import CERTIFICATE_STRIDE
    from ergodic_control_mppi.experiments.common import (
        append_csv,
        ensure_bundle,
        execution_record,
        verified_rows,
    )
    from ergodic_control_mppi.experiments.dimension import (
        LIMITS_3D,
        PATH_STRIDE,
        PROFILE,
        START_3D,
        fly_ours,
        start_state,
    )
    from ergodic_control_mppi.metrics.discrepancy import walk

    table = output / "runs.csv"
    params = load_config(PROFILE).controller
    bundle = ensure_bundle(table, {
        "profile": params, "map": kind, "seed": SEED, "runs": runs, "steps": steps,
        "execution": execution_record("scripts/showcase_video.py", jax.default_backend())},
        overwrite)
    done = {r["run"] for r in verified_rows(table, ("run",))}
    bandwidth = float(params.field.fine_bandwidth)
    for index in range(runs):
        if str(index) in done:
            continue
        cell = scene(kind, index)
        print(f"{kind} run={index} map_seed={cell['map_seed']} flying {steps} steps", flush=True)
        path = fly_ours(cell["params"], [start_state(START_3D, index, LIMITS_3D)], [index],
                        steps)[0].astype(np.float64)
        series = walk(path[::CERTIFICATE_STRIDE], cell["support"], cell["weights"], bandwidth)
        contact = cell["contact"](path)
        means, covariances, weights = cell["target"]
        np.savez_compressed(output / f"run_{index}.npz", path=path[::PATH_STRIDE],
                            pillars=cell["pillars"], map_seed=cell["map_seed"], means=means,
                            covariances=covariances, weights=weights, n=series["n"],
                            error=series["error"], bound=series["bound"],
                            trivial=series["trivial"],
                            audit_seconds=CERTIFICATE_STRIDE * float(params.model.delta_t))
        row = {"run": index, "map_seed": cell["map_seed"],
               "mmd_final": float(series["error"][-1]), "mmd_bound": float(series["bound"][-1]),
               "mmd_trivial": float(series["trivial"]),
               "mmd_prefix_holds": int(np.all(series["error"] <= series["bound"] + 1e-9)),
               "collided": int(contact.any()), "contact_fraction": float(contact.mean()),
               "bundle_hash": bundle}
        append_csv(table, row, FIELDS)
        print(f"{kind} run={index} mmd={row['mmd_final']:.4g} bound={row['mmd_bound']:.4g} "
              f"collided={row['collided']}", flush=True)


@lru_cache(maxsize=1)
def _stored(file: Path) -> dict:
    with np.load(file) as data:
        return dict(data)


@lru_cache(maxsize=1)
def _cloud(map_seed: int) -> tuple[np.ndarray, np.ndarray]:
    from ergodic_control_mppi.experiments import perlin

    solid = perlin.world(map_seed)["solid"]
    return solid, perlin.cloud(solid)


def scene_frame(kind: str, file: Path, sample_seconds: float, index: int, png: Path) -> None:
    """Draw frame ``index`` of one run: the path so far under a camera turning about it."""
    from PIL import Image

    from ergodic_control_mppi.experiments import perlin
    from ergodic_control_mppi.experiments.dimension import LIMITS_3D
    from ergodic_control_mppi.plotting.dimension import perlin_snapshot, volumetric_snapshot

    data = _stored(file)
    seconds = index * SPEEDUP / FPS
    path = data["path"][: max(int(round(seconds / sample_seconds)) + 1, 2)]
    view = {"azimuth": AZIMUTH + 360.0 * index / FPS / TURN, "elevation": ELEVATION,
            "dpi": DPI, "figsize": FRAME, "crop": False, "zoom": ZOOM[kind]}
    if kind == "pillars":
        volumetric_snapshot(path, data["pillars"], data["means"], data["covariances"], LIMITS_3D,
                            png, **view)
    else:
        solid, cloud = _cloud(int(data["map_seed"]))
        perlin_snapshot(path, cloud, data["means"], data["covariances"], LIMITS_3D, solid,
                        perlin.LOWER, perlin.VOXEL, png, **view)
    # The snapshot leaves the background transparent, and H.264 drops alpha: unflattened, a
    # translucent shell off the floor would encode at its full colour.
    with Image.open(png) as frame:
        white = Image.new("RGBA", frame.size, "white")
        Image.alpha_composite(white, frame.convert("RGBA")).convert("RGB").save(png)


def certificate_frame(file: Path, index: int, png: Path) -> None:
    """Draw frame ``index`` of the certificate clip: E_n and the running bound so far."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ergodic_control_mppi.plotting import style

    data = _stored(file)
    seconds = data["n"] * float(data["audit_seconds"])
    shown = max(int(index * SPEEDUP / FPS / float(data["audit_seconds"])), 1)
    trivial = float(data["trivial"])
    with plt.rc_context(style.paper_style("poster")):
        figure, axes = plt.subplots(figsize=INSET, layout="constrained")
        for values, colour, label in ((data["bound"], style.ACCENT, "Theorem bound"),
                                      (data["error"], style.PRIMARY, r"Observed $\mathcal{D}_n$")):
            axes.loglog(seconds[:shown], values[:shown], color=colour, lw=2.2, label=label)
            axes.plot(seconds[shown - 1], values[shown - 1], "o", color=colour, ms=6)
        axes.axhline(trivial, color="#73808C", lw=1.4, ls=":", label="Trivial bound")
        axes.set_xlim(seconds[0], seconds[-1])
        axes.set_ylim(0.5 * min(data["error"].min(), data["bound"].min()), 2.0 * trivial)
        axes.set_xlabel("Flight time [s]")
        axes.set_ylabel(r"Squared MMD $\mathcal{D}_n$")
        axes.set_title("Finite-trajectory certificate", loc="left")
        axes.legend(loc="lower left", frameon=False)
        style.save(figure, png, dpi=DPI_INSET, crop=False)
        plt.close(figure)


def _encode(frames: Path, output: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", str(frames / "%05d.png"), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)], check=True)
    shutil.rmtree(frames)
    print(f"wrote {output}", flush=True)


def render(kind: str, output: Path, index: int, certificate: bool, workers: int) -> None:
    """Render one run's clip, and its certificate clip when asked, to MP4."""
    from ergodic_control_mppi.config import load_config
    from ergodic_control_mppi.experiments.dimension import PATH_STRIDE, PROFILE

    file = output / f"run_{index}.npz"
    data = _stored(file)
    sample_seconds = PATH_STRIDE * float(load_config(PROFILE).controller.model.delta_t)
    count = int(len(data["path"]) * sample_seconds / SPEEDUP * FPS)
    clips = {f"run_{index}": partial(scene_frame, kind, file, sample_seconds)}
    if certificate:
        clips[f"certificate_{index}"] = partial(certificate_frame, file)
    for name, draw in clips.items():
        frames = output / f"frames_{name}"
        frames.mkdir(exist_ok=True)
        # Frames already on disk are kept, so an interrupted render resumes.
        todo = [k for k in range(count) if not (frames / f"{k:05d}.png").exists()]
        print(f"{kind} {name}: {len(todo)} of {count} frames to draw", flush=True)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for done, _ in enumerate(pool.map(draw, todo, [frames / f"{k:05d}.png" for k in todo],
                                              chunksize=4), 1):
                if done % 100 == 0:
                    print(f"{kind} {name}: {done}/{len(todo)}", flush=True)
        _encode(frames, output / f"{name}.mp4")


def assemble(output: Path) -> None:
    """Build ``hero.mp4`` (run 0 with the certificate inset) and ``grid.mp4`` (runs 1-9)."""
    encode = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(output / "run_0.mp4"),
                    "-i", str(output / "certificate_0.mp4"), "-filter_complex",
                    "[1]scale=640:-2,drawbox=c=0x73808C:t=2[c];[0][c]overlay=W-w-40:H-h-40", *encode,
                    str(output / "hero.mp4")], check=True)
    tiles = [f"[{k}]scale=640:360[v{k}]" for k in range(9)]
    layout = "|".join(f"{640 * (k % 3)}_{360 * (k // 3)}" for k in range(9))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                    *[a for k in range(1, 10) for a in ("-i", str(output / f"run_{k}.mp4"))],
                    "-filter_complex", ";".join(tiles) + ";" + "".join(f"[v{k}]" for k in range(9))
                    + f"xstack=inputs=9:layout={layout}", *encode, str(output / "grid.mp4")],
                   check=True)
    print(f"wrote {output / 'hero.mp4'} and {output / 'grid.mp4'}", flush=True)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "render", "assemble"):
        command = commands.add_parser(name)
        command.add_argument("--map", choices=MAPS, required=True)
        command.add_argument("--output", type=Path, default=None,
                             help="default: results/video/<map>")
    commands.choices["run"].add_argument("--runs", type=int, default=10)
    commands.choices["run"].add_argument("--steps", type=int, default=20_000)
    commands.choices["run"].add_argument("--overwrite", action="store_true")
    commands.choices["render"].add_argument("--run", type=int, required=True)
    commands.choices["render"].add_argument("--certificate", action="store_true")
    commands.choices["render"].add_argument("--workers", type=int,
                                            default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    output = args.output or Path("results/video") / args.map
    output.mkdir(parents=True, exist_ok=True)
    if args.command != "run":
        # Drawing needs no GPU; set before any JAX import, and inherited by the frame workers,
        # so a render never contends with a flight for device memory.
        os.environ["JAX_PLATFORMS"] = "cpu"
    if args.command == "run":
        run(args.map, output, args.runs, args.steps, args.overwrite)
    elif args.command == "render":
        render(args.map, output, args.run, args.certificate, args.workers)
    else:
        assemble(output)


if __name__ == "__main__":
    main()
