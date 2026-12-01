"""Publication-ready matplotlib/seaborn figures for the README and notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

SECTOR_PALETTE = {
    "Financials": "#1f77b4",
    "Energy & Petrochemicals": "#d62728",
    "Mining & Materials": "#8c564b",
    "Utilities": "#2ca02c",
    "Consumer & Retail": "#ff7f0e",
    "Industrials & Transport": "#9467bd",
    "Real Estate": "#e377c2",
    "Telecom & Tech": "#17becf",
    "Healthcare & Agribusiness": "#bcbd22",
    "Unknown": "#7f7f7f",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def _save_or_return(fig: plt.Figure, save_path: Path | str | None) -> plt.Figure:
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=180, bbox_inches="tight")
    return fig


def plot_discretization_example(
    excess_returns: pd.DataFrame,
    z_scores: pd.DataFrame,
    legacy_summary: pd.DataFrame,
    symbol: str = "PETR4",
    threshold: float = 1.0,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Visualize standardized UP/DOWN encoding vs. the legacy 2020 5-bucket scheme."""
    _configure_style()
    chosen = symbol if symbol in z_scores.columns else str(z_scores.columns[0])
    series = z_scores[chosen].dropna()

    down_pct = float((series <= -threshold).mean() * 100.0)
    neutral_pct = float(((series > -threshold) & (series < threshold)).mean() * 100.0)
    up_pct = float((series >= threshold).mean() * 100.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left panel: standardized z-score distribution
    ax0 = axes[0]
    clipped = series.clip(-4.0, 4.0)
    sns.histplot(clipped, bins=55, stat="density", color="#6c757d", alpha=0.35, edgecolor="white", ax=ax0)
    sns.kdeplot(clipped, color="#212529", lw=1.6, ax=ax0)

    ax0.axvspan(-4.2, -threshold, color="#d62728", alpha=0.14, label=f"{chosen}_DOWN (z <= -{threshold:.1f}): {down_pct:.1f}%")
    ax0.axvspan(threshold, 4.2, color="#2ca02c", alpha=0.14, label=f"{chosen}_UP (z >= +{threshold:.1f}): {up_pct:.1f}%")
    ax0.axvline(-threshold, color="#d62728", linestyle="--", lw=1.4)
    ax0.axvline(threshold, color="#2ca02c", linestyle="--", lw=1.4)
    ax0.set_xlim(-4.2, 4.2)
    y_top = ax0.get_ylim()[1]
    ax0.set_ylim(0, y_top * 1.18)
    ax0.set_title(f"{chosen}: Standardized Daily Excess Return (1 Row = 1 Day)", fontweight="bold")
    ax0.set_xlabel("Excess Return Z-Score vs. BOVA11 (clipped at ±4σ)")
    ax0.set_ylabel("Density")
    ax0.text(
        0.0,
        y_top * 0.40,
        f"Neutral\n({neutral_pct:.1f}%\nomitted)",
        ha="center",
        va="center",
        fontsize=9,
        color="#343a40",
        bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": "#adb5bd", "alpha": 0.94},
    )
    ax0.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right panel: legacy 5-bucket share diagnostic
    ax1 = axes[1]
    colors = ["#2ca02c", "#74c476", "#adb5bd", "#fc9272", "#d62728"]
    bars = ax1.barh(legacy_summary["bucket"], legacy_summary["share_pct"], color=colors, edgecolor="white")
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(legacy_summary["share_pct"].max() * 1.22, 60.0))
    ax1.set_title("Legacy 2020 Discretization Share (All Stock-Days)", fontweight="bold")
    ax1.set_xlabel("Share of Valid Stock-Day Observations (%)")
    for bar, (_, row) in zip(bars, legacy_summary.iterrows(), strict=False):
        ax1.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['share_pct']:.2f}%  ({row['condition']})",
            va="center",
            fontsize=8.5,
            color="#212529",
        )

    fig.suptitle(
        "Fixing the 2020 Discretization Bug: Tail-Focused Z-Score Transactions vs. Legacy Thresholds",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def _separate_overlapping_nodes(
    pos: dict[str, np.ndarray],
    min_dist: float = 0.16,
    iterations: int = 50,
) -> dict[str, np.ndarray]:
    nodes = list(pos.keys())
    coords = np.array([pos[n] for n in nodes], dtype=float)
    for _ in range(iterations):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                delta = coords[i] - coords[j]
                dist = float(np.hypot(delta[0], delta[1]))
                if dist < min_dist:
                    direction = np.array([1.0, 0.0]) if dist < 1e-8 else delta / dist
                    push = 0.5 * (min_dist - dist) * direction
                    coords[i] += push
                    coords[j] -= push
                    moved = True
        if not moved:
            break
    coords -= coords.mean(axis=0)
    max_abs = float(np.abs(coords).max())
    if max_abs > 0:
        coords /= max_abs
    return {node: coords[idx] for idx, node in enumerate(nodes)}


def plot_co_down_network(
    pairwise_down: pd.DataFrame,
    metadata: pd.DataFrame,
    top_n_edges: int = 45,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Render the co-down dependency network colored by economic sector."""
    _configure_style()
    edges_df = pairwise_down.sort_values("lift", ascending=False).head(top_n_edges).copy()
    if edges_df.empty:
        raise ValueError("pairwise_down is empty; cannot plot co-down network.")

    sector_map = dict(zip(metadata["symbol"], metadata["sector"], strict=False))
    graph = nx.Graph()
    for _, row in edges_df.iterrows():
        a, b = row["stock_a"], row["stock_b"]
        graph.add_node(a, sector=sector_map.get(a, "Unknown"))
        graph.add_node(b, sector=sector_map.get(b, "Unknown"))
        graph.add_edge(
            a,
            b,
            lift=float(row["lift"]),
            same_sector=bool(row.get("same_sector", sector_map.get(a) == sector_map.get(b))),
        )

    fig, ax = plt.subplots(figsize=(13.2, 8.6))
    raw_pos = nx.spring_layout(graph, k=1.45, iterations=250, seed=42)
    pos = _separate_overlapping_nodes(raw_pos, min_dist=0.17, iterations=60)

    same_edges = [(u, v) for u, v, d in graph.edges(data=True) if d["same_sector"]]
    cross_edges = [(u, v) for u, v, d in graph.edges(data=True) if not d["same_sector"]]

    min_lift = edges_df["lift"].min()
    max_lift = max(edges_df["lift"].max(), min_lift + 1e-6)

    def _edge_widths(edge_list: list[tuple[str, str]]) -> list[float]:
        return [
            1.0 + 3.2 * (graph[u][v]["lift"] - min_lift) / (max_lift - min_lift)
            for u, v in edge_list
        ]

    if same_edges:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=same_edges,
            width=_edge_widths(same_edges),
            edge_color="#495057",
            alpha=0.52,
            ax=ax,
        )
    if cross_edges:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=cross_edges,
            width=_edge_widths(cross_edges),
            edge_color="#d62728",
            style="dashed",
            alpha=0.75,
            ax=ax,
        )

    present_sectors = sorted({graph.nodes[n]["sector"] for n in graph.nodes})
    for sector in present_sectors:
        nodelist = [n for n in graph.nodes if graph.nodes[n]["sector"] == sector]
        sizes = [210 + 60 * graph.degree(n) for n in nodelist]
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodelist,
            node_size=sizes,
            node_color=SECTOR_PALETTE.get(sector, "#7f7f7f"),
            edgecolors="white",
            linewidths=1.4,
            label=sector,
            ax=ax,
        )

    for node, (x, y) in pos.items():
        ax.text(
            x,
            y,
            node,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.84},
        )

    # Legend entries for edge types
    ax.plot([], [], color="#495057", lw=2.0, label="Same-sector co-down link")
    ax.plot([], [], color="#d62728", lw=2.0, linestyle="--", label="Cross-sector co-down link")

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_title(
        f"B3 Excess Co-Down Dependency Network (Top {len(edges_df)} Mined Pairs by Lift)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.axis("off")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        fontsize=8.8,
        title="Sector & Link Type",
        title_fontsize=9.5,
    )
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_lift_vs_correlation(
    comparison_df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Compare pairwise Pearson correlation of excess returns against co-down Lift."""
    _configure_style()
    df = comparison_df.dropna(subset=["pearson_excess", "lift"]).copy()

    fig, ax = plt.subplots(figsize=(10.5, 6.8))

    bg = df.loc[~df["is_mined_rule"]]
    mined_same = df.loc[df["is_mined_rule"] & df.get("same_sector", False)]
    mined_cross = df.loc[df["is_mined_rule"] & ~df.get("same_sector", False)]

    ax.scatter(
        bg["pearson_excess"],
        bg["lift"],
        s=18,
        alpha=0.28,
        color="#868e96",
        edgecolors="none",
        label=f"Non-mined pairs ({len(bg):,})",
    )
    if not mined_same.empty:
        ax.scatter(
            mined_same["pearson_excess"],
            mined_same["lift"],
            s=46,
            alpha=0.85,
            color="#1f77b4",
            marker="o",
            edgecolors="white",
            linewidths=0.6,
            label=f"Mined co-down rules — Same sector ({len(mined_same)})",
        )
    if not mined_cross.empty:
        ax.scatter(
            mined_cross["pearson_excess"],
            mined_cross["lift"],
            s=62,
            alpha=0.92,
            color="#d62728",
            marker="D",
            edgecolors="white",
            linewidths=0.6,
            label=f"Mined co-down rules — Cross sector ({len(mined_cross)})",
        )

    ax.axhline(1.0, color="#495057", linestyle=":", lw=1.2, label="Independence (Lift = 1.0)")
    ax.axhline(1.5, color="#d62728", linestyle="--", lw=1.1, alpha=0.7, label="Mining threshold (Lift = 1.5)")

    # Annotate top pairs in clean whitespace so no scatter markers are obscured
    top_overall = df.sort_values("lift", ascending=False).head(3)
    top_cross = (
        mined_cross.sort_values("lift", ascending=False).head(2)
        if not mined_cross.empty
        else df.iloc[0:0]
    )
    top_to_annotate = pd.concat([top_overall, top_cross]).drop_duplicates(subset=["stock_a", "stock_b"])

    offsets = [(-95, -6), (-98, 12), (-98, -28), (-118, 48), (-58, 72)]
    for idx, (_, row) in enumerate(top_to_annotate.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{row['stock_a']}–{row['stock_b']}\n(lift {row['lift']:.2f})",
            xy=(row["pearson_excess"], row["lift"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#212529",
            arrowprops={"arrowstyle": "-", "color": "#495057", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#adb5bd", "alpha": 0.94},
        )

    spearman_corr = df["pearson_excess"].corr(df["lift"], method="spearman")
    ax.set_title(
        f"Co-Down Lift vs. Linear Excess-Return Correlation (Spearman ρ = {spearman_corr:.3f})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Pearson Correlation of Daily Excess Returns (vs. BOVA11)")
    ax.set_ylabel("Co-Down Association Lift (z <= -1.0)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_temporal_stability(
    stability_result: dict[str, Any],
    portfolio_summary: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot out-of-sample lift persistence and illustrative portfolio risk comparison."""
    _configure_style()
    pairs_df = stability_result["pairs_df"].dropna(subset=["lift_train", "lift_test"]).copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: Train vs Test Lift
    ax0 = axes[0]
    bg = pairs_df.loc[~pairs_df["is_mined_train"]]
    mined = pairs_df.loc[pairs_df["is_mined_train"]]

    ax0.scatter(bg["lift_train"], bg["lift_test"], s=16, alpha=0.25, color="#868e96", label="Other pairs")
    if not mined.empty:
        ax0.scatter(
            mined["lift_train"],
            mined["lift_test"],
            s=46,
            alpha=0.88,
            color="#d62728",
            edgecolors="white",
            linewidths=0.6,
            label=f"Mined in Train (n={len(mined)})",
        )

    lim_max = max(pairs_df["lift_train"].max(), pairs_df["lift_test"].max()) * 1.05
    ax0.plot([0, lim_max], [0, lim_max], color="#adb5bd", linestyle=":", lw=1.2, label="y = x")
    ax0.axhline(1.0, color="#343a40", linestyle="--", lw=1.1)
    ax0.axvline(1.5, color="#d62728", linestyle="--", lw=1.0, alpha=0.6)

    train_start, train_end = stability_result["train_range"]
    test_start, test_end = stability_result["test_range"]
    ax0.set_title(
        f"Out-of-Sample Lift Persistence\n"
        f"({stability_result['pct_persist_gt_1']:.1f}% of train rules stay > 1.0; "
        f"ρ = {stability_result['spearman_train_test_lift']:.3f})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax0.set_xlabel(f"Train Co-Down Lift ({train_start} to {train_end})")
    ax0.set_ylabel(f"Test Co-Down Lift ({test_start} to {test_end})")
    ax0.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Right: Total Annualized Volatility vs. Active (Excess) Volatility vs. BOVA11
    ax1 = axes[1]
    labels = [
        label.replace(" (Ibovespa ETF Benchmark)", "\n(Benchmark)")
        .replace(" (mean of 500)", "\n(mean of 500)")
        .replace(" (Min-Lift, ", "\n(Min-Lift, ")
        .replace(" (High-Lift Cluster, ", "\n(High-Lift, ")
        for label in portfolio_summary["portfolio"]
    ]
    x = np.arange(len(labels))
    width = 0.36

    bars1 = ax1.bar(
        x - width / 2,
        portfolio_summary["ann_volatility_pct"],
        width=width,
        color="#1f77b4",
        label="Total Ann. Volatility (%)",
    )
    bars2 = ax1.bar(
        x + width / 2,
        portfolio_summary["excess_volatility_pct"].fillna(0.0),
        width=width,
        color="#ff7f0e",
        alpha=0.90,
        label="Active Vol vs. BOVA11 (%)",
    )

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)

    max_y = max(
        portfolio_summary["ann_volatility_pct"].max(),
        portfolio_summary["excess_volatility_pct"].fillna(0.0).max(),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, max_y * 1.20)
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.set_title(
        f"Out-of-Sample Total vs. Active Volatility\n({test_start} to {test_end}, Equal-Weight)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    return _save_or_return(fig, save_path)
