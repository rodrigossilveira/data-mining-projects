"""Unit tests for FP-Growth frequent itemsets and association rules."""

import pandas as pd
import pytest

from stock_independence.mining import (
    classify_rule_type,
    extract_pairwise_table,
    extract_trios_table,
    mine_association_rules,
    mine_frequent_itemsets,
    score_stock_independence,
)


def _synthetic_transactions() -> pd.DataFrame:
    n_days = 100
    data = {
        "AAA_DOWN": [False] * n_days,
        "BBB_DOWN": [False] * n_days,
        "CCC_DOWN": [False] * n_days,
        "DDD_DOWN": [False] * n_days,
        "EEE_UP": [False] * n_days,
        "IND_DOWN": [False] * n_days,
    }
    # Strong co-down trio on days 0..14 (support = 0.15) + scattered solo days -> marginal 0.20
    for i in range(15):
        data["AAA_DOWN"][i] = True
        data["BBB_DOWN"][i] = True
        data["CCC_DOWN"][i] = True
    for i in range(15, 20):
        data["AAA_DOWN"][i] = True
    for i in range(20, 25):
        data["BBB_DOWN"][i] = True
    for i in range(25, 30):
        data["CCC_DOWN"][i] = True

    # Opposite pair DDD_DOWN + EEE_UP on days 40..51 (support = 0.12, marginal = 0.16)
    for i in range(40, 52):
        data["DDD_DOWN"][i] = True
        data["EEE_UP"][i] = True
    for i in range(52, 56):
        data["DDD_DOWN"][i] = True
    for i in range(56, 60):
        data["EEE_UP"][i] = True

    # Independent stock never co-moves with AAA/BBB/CCC/DDD
    for i in range(70, 90):
        data["IND_DOWN"][i] = True

    return pd.DataFrame(data, dtype=bool)


def test_classify_rule_type() -> None:
    assert classify_rule_type(frozenset({"A_DOWN"}), frozenset({"B_DOWN"})) == "co_down"
    assert classify_rule_type(frozenset({"A_UP"}), frozenset({"B_UP"})) == "co_up"
    assert classify_rule_type(frozenset({"A_DOWN"}), frozenset({"B_UP"})) == "opposite"
    assert classify_rule_type(frozenset({"A_DOWN", "B_UP"}), frozenset({"C_DOWN"})) == "mixed"


def test_fpgrowth_recovers_pairs_trios_opposite_and_independence() -> None:
    tx = _synthetic_transactions()
    metadata = pd.DataFrame(
        {
            "ticker": [f"{s}.SA" for s in ["AAA", "BBB", "CCC", "DDD", "EEE", "IND"]],
            "symbol": ["AAA", "BBB", "CCC", "DDD", "EEE", "IND"],
            "company": ["A", "B", "C", "D", "E", "I"],
            "sector": ["Mining", "Mining", "Utilities", "Energy", "Consumer", "Telecom"],
        }
    )

    itemsets = mine_frequent_itemsets(tx, min_support=0.10, max_len=3)
    rules = mine_association_rules(itemsets, metric="lift", min_threshold=1.5)

    assert "kulczynski" in rules.columns
    assert "zhangs_metric" in rules.columns

    pairwise_down = extract_pairwise_table(rules, rule_type="co_down", metadata=metadata)
    assert len(pairwise_down) == 3  # (AAA,BBB), (AAA,CCC), (BBB,CCC)
    assert pytest.approx(pairwise_down["lift"].iloc[0], rel=1e-6) == 0.15 / (0.20 * 0.20)
    assert pytest.approx(pairwise_down["kulczynski"].iloc[0], rel=1e-6) == 0.15 / 0.20

    pairwise_opp = extract_pairwise_table(rules, rule_type="opposite", metadata=metadata)
    assert len(pairwise_opp) == 1
    assert {
        pairwise_opp.loc[0, "antecedent_item"],
        pairwise_opp.loc[0, "consequent_item"],
    } == {"DDD_DOWN", "EEE_UP"}

    trios = extract_trios_table(itemsets, rules, suffix="_DOWN", metadata=metadata)
    assert len(trios) == 1
    assert trios.loc[0, "stocks"] == "AAA, BBB, CCC"
    assert bool(trios.loc[0, "cross_sector"]) is True

    ranking = score_stock_independence(
        pairwise_down,
        all_symbols=["AAA", "BBB", "CCC", "DDD", "IND"],
        metadata=metadata,
    )
    assert set(ranking.loc[ranking["n_strong_links"] == 0, "symbol"]) == {"DDD", "IND"}
