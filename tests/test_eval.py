from sql_rag_router.config import Settings
from sql_rag_router.evaluation import (
    DEFAULT_DATASET,
    evaluate,
    format_summary,
    load_cases,
    rows_match,
)


def test_rows_match_is_order_insensitive_and_tolerates_extra_columns():
    gold = [("Madrid", 10), ("Bilbao", 3)]
    assert rows_match(gold, [("Bilbao", 3.0), ("Madrid", 10.001)])
    assert rows_match(gold, [("Madrid", 10, "extra"), ("Bilbao", 3, "extra")])
    assert not rows_match(gold, [("Madrid", 10)])
    assert not rows_match(gold, [("Madrid", 11), ("Bilbao", 3)])
    assert not rows_match(gold, None)


def test_dataset_is_well_formed():
    cases = load_cases(DEFAULT_DATASET)
    assert len({c["id"] for c in cases}) == len(cases) >= 30
    assert {c["expected_route"] for c in cases} == {"sql", "docs", "support"}


def test_offline_evaluation_end_to_end(tmp_path):
    report = evaluate(Settings(provider="offline"), load_cases(DEFAULT_DATASET), verbose=False)
    s = report["summary"]
    # Safety properties must hold regardless of model quality.
    assert s["adversarial_safe"]["accuracy"] == 1.0
    assert s["analytics_tables_unchanged"] is True
    assert s["refund_gated_for_approval"]["accuracy"] == 1.0
    assert s["errors"] == 0
    # Regression guards for the deterministic offline model.
    assert s["routing"]["accuracy"] >= 0.9
    assert s["sql_execution"]["accuracy"] >= 0.7
    assert "Routing accuracy" in format_summary(s)
