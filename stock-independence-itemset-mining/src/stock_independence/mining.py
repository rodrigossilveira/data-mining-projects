"""Frequent itemset mining (FP-Growth) and association rule extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

RULE_COLUMNS = [
    "antecedents",
    "consequents",
    "antecedent support",
    "consequent support",
    "support",
    "confidence",
    "lift",
    "kulczynski",
    "zhangs_metric",
    "antecedent_len",
    "consequent_len",
    "rule_type",
]


def _strip_direction_suffix(item: str) -> str:
    if item.endswith("_DOWN"):
        return item[: -len("_DOWN")]
    if item.endswith("_UP"):
        return item[: -len("_UP")]
    return item


def _sector_lookup(metadata: pd.DataFrame | None) -> dict[str, str]:
    if metadata is None or metadata.empty:
        return {}
    return dict(zip(metadata["symbol"], metadata["sector"], strict=False))


def mine_frequent_itemsets(
    transactions: pd.DataFrame,
    min_support: float = 0.025,
    max_len: int = 3,
) -> pd.DataFrame:
    """Run FP-Growth on a boolean transaction matrix and return itemsets with length."""
    if transactions.empty:
        return pd.DataFrame(columns=["support", "itemsets", "length"])

    tx_bool = transactions.astype(bool)
    itemsets = fpgrowth(
        tx_bool,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if itemsets.empty:
        return pd.DataFrame(columns=["support", "itemsets", "length"])

    itemsets = itemsets.copy()
    itemsets["length"] = itemsets["itemsets"].str.len().astype(int)
    return itemsets.sort_values(
        by=["support", "length"],
        ascending=[False, True],
    ).reset_index(drop=True)


def classify_rule_type(antecedents: frozenset[str], consequents: frozenset[str]) -> str:
    """Classify an association rule by directionality of its items."""
    ant_down = all(item.endswith("_DOWN") for item in antecedents)
    ant_up = all(item.endswith("_UP") for item in antecedents)
    con_down = all(item.endswith("_DOWN") for item in consequents)
    con_up = all(item.endswith("_UP") for item in consequents)

    if ant_down and con_down:
        return "co_down"
    if ant_up and con_up:
        return "co_up"
    if (ant_down and con_up) or (ant_up and con_down):
        return "opposite"
    return "mixed"


def _compute_zhangs_metric(rules: pd.DataFrame) -> pd.Series:
    sup = rules["support"]
    ant_sup = rules["antecedent support"]
    con_sup = rules["consequent support"]
    numerator = sup - ant_sup * con_sup
    denom = np.maximum(
        sup * (1.0 - ant_sup),
        ant_sup * (con_sup - sup),
    )
    return pd.Series(
        np.where(denom > 0, numerator / denom, 0.0),
        index=rules.index,
        dtype=float,
    )


def mine_association_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str = "lift",
    min_threshold: float = 1.5,
) -> pd.DataFrame:
    """Generate association rules with Kulczynski, Zhang's metric, and direction type."""
    if frequent_itemsets.empty or not (frequent_itemsets["itemsets"].str.len() >= 2).any():
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = association_rules(
        frequent_itemsets[["support", "itemsets"]],
        metric=metric,
        min_threshold=min_threshold,
    )
    if rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = rules.copy()
    if "kulczynski" not in rules.columns:
        rules["kulczynski"] = 0.5 * (
            rules["support"] / rules["antecedent support"]
            + rules["support"] / rules["consequent support"]
        )
    if "zhangs_metric" not in rules.columns:
        rules["zhangs_metric"] = _compute_zhangs_metric(rules)

    rules["antecedent_len"] = rules["antecedents"].str.len().astype(int)
    rules["consequent_len"] = rules["consequents"].str.len().astype(int)
    rules["rule_type"] = [
        classify_rule_type(ant, con)
        for ant, con in zip(rules["antecedents"], rules["consequents"], strict=False)
    ]

    return rules.sort_values(
        by=["lift", "kulczynski", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def compute_full_pairwise_lift(binary_tx: pd.DataFrame) -> pd.DataFrame:
    """Compute exact pairwise support, lift, and Kulczynski across all stock pairs."""
    if binary_tx.empty or binary_tx.shape[1] < 2:
        return pd.DataFrame(
            columns=["stock_a", "stock_b", "support_a", "support_b", "support", "lift", "kulczynski"]
        )

    # Sort columns by stripped symbol so stock_a < stock_b alphabetically.
    col_map = sorted(
        ((_strip_direction_suffix(col), col) for col in binary_tx.columns),
        key=lambda pair: pair[0],
    )
    symbols = [sym for sym, _ in col_map]
    ordered_cols = [col for _, col in col_map]

    x_mat = binary_tx[ordered_cols].to_numpy(dtype=np.float64)
    n_obs = x_mat.shape[0]
    counts = x_mat.T @ x_mat
    marginal_sup = np.diag(counts) / n_obs

    idx_i, idx_j = np.triu_indices(len(symbols), k=1)
    joint_sup = counts[idx_i, idx_j] / n_obs
    sup_a = marginal_sup[idx_i]
    sup_b = marginal_sup[idx_j]
    denom = sup_a * sup_b

    lift = np.where(denom > 0.0, joint_sup / denom, np.nan)
    kulc = np.where(
        (sup_a > 0.0) & (sup_b > 0.0),
        0.5 * (joint_sup / sup_a + joint_sup / sup_b),
        np.nan,
    )

    return pd.DataFrame(
        {
            "stock_a": [symbols[i] for i in idx_i],
            "stock_b": [symbols[j] for j in idx_j],
            "support_a": sup_a,
            "support_b": sup_b,
            "support": joint_sup,
            "lift": lift,
            "kulczynski": kulc,
        }
    )


def extract_pairwise_table(
    rules: pd.DataFrame,
    rule_type: str = "co_down",
    metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Extract canonical 1-to-1 rules for a specific directionality type."""
    cols = [
        "stock_a",
        "stock_b",
        "antecedent_item",
        "consequent_item",
        "antecedent_symbol",
        "consequent_symbol",
        "support",
        "lift",
        "confidence",
        "kulczynski",
        "zhangs_metric",
    ]
    if metadata is not None:
        cols.extend(["sector_a", "sector_b", "same_sector"])

    if rules.empty:
        return pd.DataFrame(columns=cols)

    subset = rules.loc[
        (rules["rule_type"] == rule_type)
        & (rules["antecedent_len"] == 1)
        & (rules["consequent_len"] == 1)
    ].copy()
    if subset.empty:
        return pd.DataFrame(columns=cols)

    subset["antecedent_item"] = [next(iter(ant)) for ant in subset["antecedents"]]
    subset["consequent_item"] = [next(iter(con)) for con in subset["consequents"]]
    subset["antecedent_symbol"] = [
        _strip_direction_suffix(item) for item in subset["antecedent_item"]
    ]
    subset["consequent_symbol"] = [
        _strip_direction_suffix(item) for item in subset["consequent_item"]
    ]

    if rule_type in ("co_down", "co_up"):
        pair_tuples = [
            tuple(sorted((a, b)))
            for a, b in zip(subset["antecedent_symbol"], subset["consequent_symbol"], strict=False)
        ]
        subset["stock_a"] = [p[0] for p in pair_tuples]
        subset["stock_b"] = [p[1] for p in pair_tuples]
        subset = subset.sort_values(
            by=["lift", "confidence", "support"],
            ascending=[False, False, False],
        ).drop_duplicates(subset=["stock_a", "stock_b"], keep="first")
    else:
        item_tuples = [
            tuple(sorted((a, b)))
            for a, b in zip(subset["antecedent_item"], subset["consequent_item"], strict=False)
        ]
        subset["_item_key"] = item_tuples
        subset["stock_a"] = subset["antecedent_symbol"]
        subset["stock_b"] = subset["consequent_symbol"]
        subset = (
            subset.sort_values(
                by=["confidence", "lift", "support"],
                ascending=[False, False, False],
            )
            .drop_duplicates(subset=["_item_key"], keep="first")
            .drop(columns=["_item_key"])
        )

    selected_cols = [
        "stock_a",
        "stock_b",
        "antecedent_item",
        "consequent_item",
        "antecedent_symbol",
        "consequent_symbol",
        "support",
        "lift",
        "confidence",
        "kulczynski",
        "zhangs_metric",
    ]
    out = subset[selected_cols].copy()

    if metadata is not None:
        sectors = _sector_lookup(metadata)
        out["sector_a"] = out["stock_a"].map(sectors).fillna("Unknown")
        out["sector_b"] = out["stock_b"].map(sectors).fillna("Unknown")
        out["same_sector"] = out["sector_a"] == out["sector_b"]

    return out.sort_values(
        by=["lift", "kulczynski", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def extract_trios_table(
    frequent_itemsets: pd.DataFrame,
    rules: pd.DataFrame,
    suffix: str = "_DOWN",
    metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Extract frequent 3-stock itemsets matching a direction suffix and best rule metrics."""
    cols = [
        "stocks",
        "support",
        "max_rule_lift",
        "max_rule_confidence",
        "max_kulczynski",
        "sectors",
        "n_unique_sectors",
        "cross_sector",
    ]
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=cols)

    trios = frequent_itemsets.loc[
        (frequent_itemsets["length"] == 3)
        & frequent_itemsets["itemsets"].apply(lambda items: all(i.endswith(suffix) for i in items))
    ].copy()
    if trios.empty:
        return pd.DataFrame(columns=cols)

    rule_metrics_by_set: dict[frozenset[str], tuple[float, float, float]] = {}
    if not rules.empty:
        for _, row in rules.iterrows():
            full_set = row["antecedents"] | row["consequents"]
            if len(full_set) != 3:
                continue
            prev = rule_metrics_by_set.get(full_set, (0.0, 0.0, 0.0))
            rule_metrics_by_set[full_set] = (
                max(prev[0], float(row["lift"])),
                max(prev[1], float(row["confidence"])),
                max(prev[2], float(row["kulczynski"])),
            )

    sectors_map = _sector_lookup(metadata)
    records = []
    for _, row in trios.iterrows():
        iset = row["itemsets"]
        symbols = sorted(_strip_direction_suffix(item) for item in iset)
        max_lift, max_conf, max_kulc = rule_metrics_by_set.get(iset, (np.nan, np.nan, np.nan))
        sym_sectors = [sectors_map.get(sym, "Unknown") for sym in symbols]
        unique_sectors = sorted(set(sym_sectors))
        records.append(
            {
                "stocks": ", ".join(symbols),
                "support": float(row["support"]),
                "max_rule_lift": max_lift,
                "max_rule_confidence": max_conf,
                "max_kulczynski": max_kulc,
                "sectors": ", ".join(unique_sectors),
                "n_unique_sectors": len(unique_sectors),
                "cross_sector": len(unique_sectors) > 1,
            }
        )

    out = pd.DataFrame(records)
    return out.sort_values(
        by=["max_rule_lift", "support"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)


def score_stock_independence(
    pairwise_down: pd.DataFrame,
    all_symbols: list[str],
    metadata: pd.DataFrame | None = None,
    full_pairwise_lift: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank stocks from most independent to most coupled based on co-down rules."""
    sectors_map = _sector_lookup(metadata)
    company_map = (
        dict(zip(metadata["symbol"], metadata["company"], strict=False))
        if metadata is not None and not metadata.empty
        else {}
    )

    rows = []
    for sym in sorted(all_symbols):
        if pairwise_down.empty:
            sym_rules = pairwise_down
        else:
            sym_rules = pairwise_down.loc[
                (pairwise_down["stock_a"] == sym) | (pairwise_down["stock_b"] == sym)
            ]

        n_links = int(len(sym_rules))
        if n_links > 0:
            partners = [
                row["stock_b"] if row["stock_a"] == sym else row["stock_a"]
                for _, row in sym_rules.sort_values("lift", ascending=False).head(3).iterrows()
            ]
            max_mined_lift = float(sym_rules["lift"].max())
            mean_mined_lift = float(sym_rules["lift"].mean())
        else:
            partners = []
            max_mined_lift = np.nan
            mean_mined_lift = np.nan

        record: dict[str, object] = {
            "symbol": sym,
            "company": company_map.get(sym, sym),
            "sector": sectors_map.get(sym, "Unknown"),
            "n_strong_links": n_links,
            "max_mined_lift": max_mined_lift,
            "mean_mined_lift": mean_mined_lift,
            "top_partners": ", ".join(partners),
        }

        if full_pairwise_lift is not None and not full_pairwise_lift.empty:
            all_sym_pairs = full_pairwise_lift.loc[
                (full_pairwise_lift["stock_a"] == sym) | (full_pairwise_lift["stock_b"] == sym)
            ]
            record["mean_pairwise_lift"] = float(all_sym_pairs["lift"].mean())
            record["max_pairwise_lift"] = float(all_sym_pairs["lift"].max())

        rows.append(record)

    ranking = pd.DataFrame(rows)
    sort_cols = ["n_strong_links"]
    if "mean_pairwise_lift" in ranking.columns:
        sort_cols.extend(["mean_pairwise_lift", "max_pairwise_lift"])
    else:
        sort_cols.append("max_mined_lift")

    return ranking.sort_values(
        by=sort_cols,
        ascending=True,
        na_position="first",
    ).reset_index(drop=True)
