"""Write the RAS manuscript tables from the existing T150 campaign CSVs.

Reads only recorded results; runs no simulation.

Usage: python scripts/ras_tables.py OUTPUT_DIR
"""

import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "uav" / "T150"
METHODS = [("ours", "Ours"), ("smc", "SMC"), ("hedac", "HEDAC"), ("sves", "SVES"),
           ("fmec", "FMEC")]
METRICS = [("fourier_ergodic", 1e-3), ("occupancy_mse", 1e-8), ("mmd_final", 1e-3)]
KNOCKOUTS = [
    ("memory_off", r"Trail repulsion off ($k_m{=}0$)"),
    ("plan_off", r"Plan self-repulsion off ($g{=}0$)"),
    ("transit_1", r"Constant speed ($\beta{=}1$)"),
    ("release_off", r"Release off (no lowering)"),
    ("ceiling_0", r"Raising at full strength ($c{=}0$)"),
    ("alpha_0.9", r"Temperature coupling ($\alpha{=}0.9$)"),
]

SENSITIVITY = [  # (factor, nominal value, [(arm, tested value)])
    (r"Kernel scale $h$ [m$^2$]", "0.94", [("h_0.47", "0.47"), ("h_2.35", "2.35"),
                                                ("h_5.0", "5.0")]),
    (r"Horizon $T$", "150", [("T_75", "75"), ("T_100", "100"), ("T_250", "250"),
                             ("T_350", "350"), ("T_500", "500")]),
    (r"Rollouts $N$", "250", [("K_125", "125"), ("K_500", "500"), ("K_1000", "1000")]),
    (r"Trail gain $k_m$ [m$^{-1}$]", "60", [("gain_30", "30"), ("gain_120", "120")]),
    (r"Trail time $\tau_m$ [s]", "5.5", [("tau_3", "3"), ("tau_11", "11")]),
    (r"Excess share $a$", "0.85", [("balance_0.5", "0.5")]),
    (r"Plan gain $g$ [m$^{-1}$]", "6", [("plan_3", "3"), ("plan_10", "10")]),
    (r"Tracking weight $\gamma$", "3000", [("gamma_1500", "1500"), ("gamma_6000", "6000")]),
    (r"Speed $v_0$ [m\,s$^{-1}$]", "1.8", [("refspeed_2.5", "2.5"), ("refspeed_3.0", "3.0")]),
    (r"Speed ratio $\beta$", "4", [("transit_8", "8")]),
    (r"Release ratio $\sigma^\star$", "2.24", [("release_1.75", "1.75"), ("release_3.0", "3.0")]),
    (r"Raising floor $c$", "0.05", [("ceiling_0.5", "0.5")]),
    (r"Counter time $\tau_s$ [s]", "45", [("service_20", "20"), ("service_90", "90")]),
    (r"Speed release $\varepsilon_s$", "0.3", [("floor_1.0", "1.0")]),
    (r"Temperature cap $\lambda_{\max}$", "$10^3$", [("lam_max_1e4", "$10^4$")]),
    (r"Exploration share", "0.1", [("explore_0", "0")]),
    (r"Obstacle cost scale", "1", [("penalty_0.1", "0.1")]),
    (r"Wall cost scale", "1", [("boundary_0.1", "0.1")]),
]


def rows(path: Path) -> list[dict]:
    """Read one CSV into a list of dicts."""
    with path.open() as handle:
        return list(csv.DictReader(handle))


def sci(value: float, unit: float) -> str:
    """Format ``value`` in multiples of ``unit`` with three significant digits."""
    return f"{value / unit:.3g}"


def baseline_table(tier: str) -> list[str]:
    """Median metrics per method on one tier, with paired win counts for ours."""
    data = rows(ROOT / tier / "baselines.csv")
    by = defaultdict(dict)
    for r in data:
        by[r["method"]][(r["map"], r["seed"])] = r
    ours = by["ours"]
    lines = []
    for key, name in METHODS:
        cells = by[key]
        out = [name]
        for metric, unit in METRICS:
            value = st.median(float(r[metric]) for r in cells.values())
            text = sci(value, unit)
            if key != "ours":
                shared = sorted(set(cells) & set(ours))
                wins = sum(float(ours[c][metric]) < float(cells[c][metric]) for c in shared)
                text += f" ({wins}/{len(shared)})"
            out.append(text)
        hits = sum(float(r["collisions"]) > 0 for r in cells.values())
        clearance = st.median(float(r["min_clearance_m"]) for r in cells.values())
        step_ms = st.median(1e3 * float(r["wall_seconds"]) / float(r["steps"])
                            for r in cells.values())
        out += [f"{hits}/{len(cells)}",
                f"{clearance:.2f}" if math.isfinite(clearance) else "---", f"{step_ms:.2f}"]
        lines.append(" & ".join(out) + r" \\")
    return lines


def paired_changes(data: list[dict]) -> dict[str, dict]:
    """Per arm: paired median log2 change of MSE and Fourier, and runs reaching every mode.

    Each cell is compared with the median of its nominal replicates.
    """
    nominal = defaultdict(list)
    for r in data:
        if r["arm"] == "baseline":
            nominal[(r["map_seed"], r["obs_num"], r["seed"])].append(r)
    per_arm = defaultdict(lambda: {"occupancy_mse": [], "fourier_ergodic": [], "reached": 0,
                                   "total": 0})
    for r in data:
        if r["arm"] == "baseline":
            continue
        refs = nominal[(r["map_seed"], r["obs_num"], r["seed"])]
        entry = per_arm[r["arm"]]
        for metric in ("occupancy_mse", "fourier_ergodic"):
            ref = st.median(float(b[metric]) for b in refs)
            entry[metric].append(math.log2(float(r[metric]) / ref))
        entry["reached"] += r["all_modes_reached"] in ("1", "True", "true")
        entry["total"] += 1
    return {arm: {"mse": st.median(e["occupancy_mse"]), "fourier": st.median(e["fourier_ergodic"]),
                  "reached": f"{e['reached']}/{e['total']}"} for arm, e in per_arm.items()}


def knockout_table(changes: dict[str, dict]) -> list[str]:
    """One row per mechanism knockout."""
    return [f"{label} & {changes[arm]['mse']:+.2f} & {changes[arm]['fourier']:+.2f} & "
            f"{changes[arm]['reached']} \\\\" for arm, label in KNOCKOUTS]


def sensitivity_table(changes: dict[str, dict]) -> list[str]:
    """One row per graded factor: tested values and their paired changes."""
    lines = []
    for label, nominal, arms in SENSITIVITY:
        values = " / ".join(value for _, value in arms)
        mse = " / ".join(f"{changes[arm]['mse']:+.2f}" for arm, _ in arms)
        fourier = " / ".join(f"{changes[arm]['fourier']:+.2f}" for arm, _ in arms)
        lines.append(f"{label} & {nominal} & {values} & {mse} & {fourier} \\\\")
    return lines


def unreachable_mass() -> list[str]:
    """Share of target mass outside the reachable free space, per pillar field."""
    lines = []
    for path in sorted((ROOT / "maps").glob("density_[1-9]*/arrays.npz")):
        arrays = np.load(path)
        target = arrays["target_grid"]
        reachable = arrays["reachable_mask"].astype(bool)
        share = 1.0 - target[reachable].sum() / target.sum()
        lines.append(f"% {path.parent.name}: reachable {reachable.mean():.3f}, "
                     f"unreachable target mass {share:.3f}")
    return lines


def main() -> None:
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    for tier in ("open", "clutter"):
        (output / f"tab_baselines_{tier}.tex").write_text("\n".join(baseline_table(tier)) + "\n")
    changes = paired_changes(rows(ROOT / "clutter" / "ablation.csv"))
    (output / "tab_knockouts.tex").write_text("\n".join(knockout_table(changes)) + "\n")
    (output / "tab_sensitivity.tex").write_text("\n".join(sensitivity_table(changes)) + "\n")
    (output / "unreachable_mass.tex").write_text("\n".join(unreachable_mass()) + "\n")


if __name__ == "__main__":
    main()
