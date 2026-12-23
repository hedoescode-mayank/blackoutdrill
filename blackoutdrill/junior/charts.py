"""JUNIOR TASK J1. Charts from results/results.json and results/standin.json, with matplotlib."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blackoutdrill.bank import SYSTEMS


def keep_alive_chart(results: dict, out: Path) -> Path:
    # JUNIOR: two panels, "Large bank" and "Small bank". x = results[bank]["keep_alive"]["minutes"] (log axis),
    #         one line per system from "saved" (columns: login, fraud, ledger), y log axis.
    #         Dashed vertical line at each entry of "crossings" (its first value is minutes).
    #         Title "Money saved by keeping one system alive". PNG, dpi=160, return `out`.
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"login": "#1f77b4", "fraud": "#d62728", "ledger": "#2ca02c"}

    for ax, (key, title) in zip(axes, (("large", "Large bank"), ("small", "Small bank"))):
        ka = results[key]["keep_alive"]
        minutes = np.asarray(ka["minutes"], dtype=float)
        saved = np.asarray(ka["saved"], dtype=float)
        has_nonpos = False
        for i, system in enumerate(SYSTEMS):
            y = saved[:, i]
            if np.any(y <= 0):
                has_nonpos = True
            y_pos = np.where(y > 0, y, np.nan)
            ax.plot(minutes, y_pos, label=system, color=colors[system], linewidth=2)
        for crossing in ka.get("crossings", []):
            x_cross = float(crossing[0])
            label = f"crossing: {x_cross:.0f} min"
            if len(crossing) >= 3:
                label = f"{crossing[1]} \u2192 {crossing[2]} ({x_cross / 60:.1f} h)"
            ax.axvline(x_cross, color="#444444", linestyle="--", linewidth=1.3, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Outage length (minutes, log scale)")
        ax.set_ylabel("Money saved (currency units, log scale)")
        ax.grid(True, which="major", alpha=0.3)
        ax.grid(True, which="minor", alpha=0.12)
        ax.legend(fontsize=8, loc="best")
        if has_nonpos:
            ax.text(
                0.98,
                0.03,
                "Values <= 0 omitted on log y-axis",
                transform=ax.transAxes,
                fontsize=7,
                color="#555555",
                ha="right",
            )

    fig.suptitle("Money saved by keeping one system alive", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def standin_chart(standin: dict, out: Path) -> Path:
    # JUNIOR: x = age in days (keys of standin["by_age_days"]), one line per rule, y = cost_per_payment,
    #         shaded band = cost_min_max. Title "Cost of deciding on an old balance". PNG, dpi=160, return `out`.
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_age = standin["by_age_days"]
    age_keys = sorted(by_age.keys(), key=int)
    ages = np.array([int(k) for k in age_keys], dtype=int)
    rules = list(by_age[age_keys[0]].keys())

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for rule in rules:
        costs = np.array([by_age[k][rule]["cost_per_payment"] for k in age_keys], dtype=float)
        lows = np.array([by_age[k][rule]["cost_min_max"][0] for k in age_keys], dtype=float)
        highs = np.array([by_age[k][rule]["cost_min_max"][1] for k in age_keys], dtype=float)
        label = rule.replace("_", " ")
        (line,) = ax.plot(ages, costs, marker="o", linewidth=2, label=label)
        ax.fill_between(ages, lows, highs, color=line.get_color(), alpha=0.16)

    ax.set_xticks(ages)
    ax.set_xlabel("Age of last known balance (days)")
    ax.set_ylabel("Cost per payment (currency units, lower is better)")
    ax.set_title("Cost of deciding on an old balance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
