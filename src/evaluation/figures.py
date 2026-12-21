"""Draw main-paper Figures 3 and 6 from saved simulation inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from benchmarks.manifests import input_file_identity, load_frozen_tables
from historical_settings import RBO_P, paper_settings
from paths import OUTPUT_ROOT, default_device, resolve_config
from selection.ranking import ranking_summary


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 220,
        }
    )


def plot_figure3_sim_rankings(output_dir: Path, device: torch.device) -> list[Path]:
    """Generate Main Paper Figure 3: cross-benchmark disagreement & 4-benchmark QH Align scatter."""
    _configure_style()
    frozen = load_frozen_tables()
    shared = frozen["table_s23_shared_dojo_twin_7"]

    by_pool: dict[str, list[dict]] = {}
    for rec in frozen["candidate_scores_69"]:
        by_pool.setdefault(rec["setting"], []).append(rec)

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.2))

    # Panel (a): Cross-benchmark Dojo vs Twin Clean disagreement (7 shared base models)
    ax = axes[0]
    dojo_x = [r["dojo_progress"] for r in shared]
    twin_y = [r["twin_standard"] for r in shared]
    ax.scatter(dojo_x, twin_y, color="#c65b3d", s=45, zorder=3)
    for r in shared:
        ax.annotate(r["name"], (r["dojo_progress"], r["twin_standard"]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    ax.set_title("Dojo vs. Twin Clean (N=7)")
    ax.set_xlabel("Dojo Progress (%)")
    ax.set_ylabel("Twin Clean Success (%)")
    ax.grid(True, alpha=0.25)

    # Panels (b-e): Mixed-observation U vs downstream score on the 4 simulation benchmarks
    panels = [
        ("Dojo (N=22)", "Dojo", "downstream_score", "Dojo Progress (%)", "#1f77b4"),
        ("Twin Clean (N=11)", "Twin", "downstream_score", "Twin Clean (%)", "#2ca02c"),
        ("Casa365 (N=7)", "Casa365", "downstream_score", "Casa365 Score (%)", "#9467bd"),
        ("Coliseum-M (N=7)", "Coliseum M", "downstream_score", "Coliseum-M Progress (%)", "#e57b21"),
    ]
    for ax, (title, key, y_field, y_label, color) in zip(axes[1:], panels):
        pool = by_pool[key]
        xs = [r["U_0pct"] for r in pool]
        ys = [r[y_field] for r in pool]
        ux = torch.tensor(xs, device=device, dtype=torch.float64)
        uy = torch.tensor(ys, device=device, dtype=torch.float64)
        stat = ranking_summary(ux, uy, p=RBO_P)
        ax.scatter(xs, ys, color=color, s=42, alpha=0.88, zorder=3)
        top_idx = int(ux.argmax().item())
        ax.scatter([xs[top_idx]], [ys[top_idx]], color="#d62728", s=70, marker="*", zorder=4, label="Top U")
        ax.set_title(f"{title}\nrho={stat['spearman_rho']:.3f}, RBO={stat['rbo_p05']:.3f}")
        ax.set_xlabel("QH Align (U)")
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    saved: list[Path] = []
    for ext in ("pdf", "png"):
        path = output_dir / f"fig3_sim_rankings.{ext}"
        fig.savefig(path, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def plot_figure6_early_readout(output_dir: Path, device: torch.device) -> list[Path]:
    """Generate Main Paper Figure 6(a-f): Early-readout ablations across simulation benchmarks."""
    _configure_style()
    frozen = load_frozen_tables()
    by_pool: dict[str, list[dict]] = {}
    for rec in frozen["candidate_scores_69"]:
        by_pool.setdefault(rec["setting"], []).append(rec)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))

    # (a) Native call position A..E (0..100%) Spearman rho trajectories
    ax = axes[0, 0]
    positions = [int(100*p) for p in paper_settings("fig6")["fig6_call_positions"]["positions"]]
    pos_fields = [f"U_{p}pct" for p in positions]
    for label, key, target_field, col in (
        ("Dojo", "Dojo", "downstream_score", "#1f77b4"),
        ("Twin Clean", "Twin", "downstream_score", "#2ca02c"),
        ("Twin Rand", "Twin", "twin_randomized", "#17becf"),
        ("Coliseum-M", "Coliseum M", "downstream_score", "#e57b21"),
    ):
        pool = by_pool[key]
        y = torch.tensor([r[target_field] for r in pool], device=device, dtype=torch.float64)
        rhos = [
            ranking_summary(torch.tensor([r[f] for r in pool], device=device, dtype=torch.float64), y)["spearman_rho"]
            for f in pos_fields
        ]
        ax.plot(positions, rhos, marker="o", label=label, color=col, linewidth=1.8)
    ax.set_title("(a) Sampling Call Position (A-E)")
    ax.set_xlabel("Relative Native Call Position (%)")
    ax.set_ylabel("Spearman rho")
    ax.set_xticks(positions)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.25)

    # (b) Main Fig. 6 uses the median paired difference and its central quartiles.
    ax = axes[0, 1]
    taskwise = frozen["table_s15_taskwise_first_vs_last"]
    labels = [r["condition"] for r in taskwise]
    vals = [r["median_diff"] for r in taskwise]
    lower = [r["median_diff"] - r["iqr"][0] for r in taskwise]
    upper = [r["iqr"][1] - r["median_diff"] for r in taskwise]
    x = list(range(len(taskwise)))
    ax.errorbar(x, vals, yerr=[lower, upper], fmt="^", capsize=4, color="#1f77b4")
    for i, r in enumerate(taskwise):
        ax.annotate(r["win_tie_loss"], (i, r["iqr"][1]), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7)
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.set_title("(b) Task-Wise First Minus Last Call")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Median paired Spearman difference")
    ax.grid(True, axis="y", alpha=0.25)

    # (c) First-call action-block depth B0 (Table S16)
    ax = axes[0, 2]
    depth_labels = ["25%", "50%", "75%", "Last blk", "Head in"]
    depth_keys = ["depth_A", "depth_B", "depth_C", "last_action_block", "action_head_input"]
    for entry, col in zip(frozen["table_s16_action_block_depth"], ("#1f77b4", "#2ca02c", "#9467bd")):
        ax.plot(range(5), [entry[k][0] for k in depth_keys], marker="o", label=entry["condition"], color=col, linewidth=1.8)
    ax.set_title("(c) Action-Block Depth (Panel B0)")
    ax.set_xticks(range(5), depth_labels)
    ax.set_ylabel("Spearman rho")
    ax.legend()
    ax.grid(True, alpha=0.25)

    # (d) First-call action-block depth B1 (Table S16)
    ax = axes[1, 0]
    for entry, col in zip(frozen["table_s16_action_block_depth"], ("#1f77b4", "#2ca02c", "#9467bd")):
        ax.plot(range(5), [entry[k][1] for k in depth_keys], marker="s", label=entry["condition"], color=col, linewidth=1.8)
    ax.set_title("(d) Action-Block Depth (Panel B1)")
    ax.set_xticks(range(5), depth_labels)
    ax.set_ylabel("Spearman rho")
    ax.legend()
    ax.grid(True, alpha=0.25)

    # (e) Same-call 4-tensor readout comparison (Table S17, macro-averaged RBO across 4 core benchmarks)
    ax = axes[1, 1]
    s17 = frozen["table_s17_same_call_readouts"]
    readouts = ["Last action block", "Action-head input", "Native prediction", "Clean-action estimate"]
    conds_e = ["Dojo progress", "Twin standard", "Casa365", "Coliseum M"]
    mean_rbo = []
    mean_rho = []
    for ro in readouts:
        vals_rbo = [r["rbo"] for r in s17 if r["readout"] == ro and r["condition"] in conds_e]
        vals_rho = [r["rho"] for r in s17 if r["readout"] == ro and r["condition"] in conds_e]
        mean_rbo.append(sum(vals_rbo) / len(vals_rbo))
        mean_rho.append(sum(vals_rho) / len(vals_rho))
    xi = list(range(len(readouts)))
    ax.bar([i - 0.18 for i in xi], mean_rho, width=0.35, label="Mean rho", color="#1f77b4")
    ax.bar([i + 0.18 for i in xi], mean_rbo, width=0.35, label="Mean RBO", color="#e57b21")
    ax.set_title("(e) Same-Call 4-Tensor Readout")
    ax.set_xticks(xi, ["Last blk", "Head in", "Pred Y", "Clean U"], rotation=12)
    ax.set_ylabel("Mean Score")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)

    # (f) Alignment metric ablation (Table S18, mean RBO & mean Direct Regret across 8 settings)
    ax = axes[1, 2]
    s18 = frozen["table_s18_alignment_metrics"]
    metric_names = ["Linear CKA", "mNN", "Code-based CKNNA", "Paper-form CKNNA"]
    m_keys = ["linear_cka", "mnn", "code_cknna", "paper_cknna"]
    rbo_means = [sum(r[k]["rbo"] for r in s18) / len(s18) for k in m_keys]
    reg_means = [sum(r[k]["regret"] for r in s18) / len(s18) for k in m_keys]
    xi = list(range(len(metric_names)))
    ax.bar([i - 0.18 for i in xi], rbo_means, width=0.35, label="Mean RBO", color="#2ca02c")
    ax.bar([i + 0.18 for i in xi], [v / 15.0 for v in reg_means], width=0.35, label="Mean R(1,0)/15", color="#d62728")
    ax.set_title("(f) Alignment Metric Ablation")
    ax.set_xticks(xi, ["Linear CKA", "mNN (k=4)", "Code CKNNA", "Paper CKNNA"], rotation=12)
    ax.set_ylabel("Score / Scaled Regret")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    saved: list[Path] = []
    for ext in ("pdf", "png"):
        path = output_dir / f"fig6_early_readout_ablations.{ext}"
        fig.savefig(path, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def generate_all_figures(
    output_dir: Path | None = None,
    figure: str = "all",
    device: str | None = None,
) -> list[Path]:
    """Generate requested Main Paper simulation figures."""
    paper_settings("main" if figure == "all" else figure)
    dev = default_device(device)
    out = output_dir or (OUTPUT_ROOT / "reproduced_figures")
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if figure in ("all", "fig3"):
        saved.extend(plot_figure3_sim_rankings(out, dev))
    if figure in ("all", "fig6"):
        saved.extend(plot_figure6_early_readout(out, dev))
    return saved


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Plot QH Align simulation figures (Main Fig. 3 and Fig. 6).")
    parser.add_argument("--figure", default="all", choices=("all", "fig3", "fig6"))
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available else cpu)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--inspect-settings", action="store_true")
    parser.add_argument("--inspect-inputs", action="store_true", help="List resolved plotting inputs without generating figures")
    parser.add_argument("--require-complete-history", action="store_true")
    args = parser.parse_args()
    profile = "main" if args.figure == "all" else args.figure
    try:
        if args.figure == "all":
            settings = {**paper_settings("fig3", args.require_complete_history),
                        **paper_settings("fig6", args.require_complete_history)}
        else:
            settings = paper_settings(profile, args.require_complete_history)
    except ValueError as exc:
        parser.error(str(exc))
    if args.inspect_inputs:
        try:
            source = input_file_identity(resolve_config("frozen_simulation_tables.json"))
        except OSError as exc:
            parser.error(str(exc))
        print(json.dumps({"figure": args.figure, "files": [source]}, indent=2))
        return
    if args.inspect_settings:
        print(json.dumps(settings, indent=2))
        return
    saved = generate_all_figures(output_dir=args.output_dir, figure=args.figure, device=args.device)
    for path in saved:
        print(f"Saved figure: {path}")
