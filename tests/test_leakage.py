"""Automated checks on timing, targets and train/test separation.  Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FEATURES, LAST_LABELED_Q, TEST_YEARS, VAL_YEARS  # noqa: E402
from features import bank_level_features, prepare_raw  # noqa: E402
from modeling import Prep, score_rows, train_rows  # noqa: E402

PANEL = Path(__file__).resolve().parents[1] / "data" / "processed" / "banksentinel_panel.parquet"
RAWP = Path(__file__).resolve().parents[1] / "data" / "interim" / "financials_raw.parquet"


@pytest.fixture(scope="module")
def panel():
    return pd.read_parquet(PANEL)


def test_unique_bank_quarter(panel):
    assert not panel.duplicated(["CERT", "q"]).any()


def test_prediction_date_is_one_quarter_after_report(panel):
    q = pd.PeriodIndex(panel["q"], freq="Q")
    assert (panel["pred_date"] == (q + 1).end_time.normalize()).all()


def test_target_window(panel):
    pos = panel[panel["fail_12m"] == 1]
    assert (pos["fail_date"] > pos["pred_date"]).all()
    assert (pos["fail_date"] <= pos["pred_date"] + pd.DateOffset(months=12)).all()
    neg = panel[(panel["fail_12m"] == 0) & panel["fail_date"].notna()]
    inside = (neg["fail_date"] > neg["pred_date"]) & (neg["fail_date"] <= neg["pred_date"] + pd.DateOffset(months=12))
    assert not inside.any()


def test_rows_after_failure_are_not_at_risk(panel):
    gone = panel["fail_date"].notna() & (panel["fail_date"] <= panel["pred_date"])
    assert panel.loc[gone, "not_at_risk"].all()


def test_unlabeled_after_last_labeled_quarter(panel):
    q = pd.PeriodIndex(panel["q"], freq="Q")
    assert (panel.loc[q > LAST_LABELED_Q, "fail_12m"] == -1).all()
    lab = panel[(q <= LAST_LABELED_Q)]
    assert (lab["pred_date"] + pd.DateOffset(months=12) <= pd.Timestamp("2026-12-14")).all()


@pytest.mark.parametrize("year", VAL_YEARS + TEST_YEARS)
def test_walk_forward_labels_known_before_scoring(panel, year):
    tr, te = train_rows(panel, year), score_rows(panel, year)
    # every training label window closed before the first scored prediction date of the year
    first_p = te["pred_date"].min()
    assert (tr["window_end"] <= first_p).all()
    assert set(zip(tr.CERT, tr.q)).isdisjoint(set(zip(te.CERT, te.q)))


def test_features_recomputed_for_random_rows(panel):
    raw = prepare_raw(pd.read_parquet(RAWP))
    rng = np.random.default_rng(0)
    sample = panel.sample(20, random_state=1)
    for _, r in sample.iterrows():
        sub = raw[(raw["CERT"] == r["CERT"])]
        f = bank_level_features(sub)
        row = f[sub["q"].astype(str).values == r["q"]].iloc[0]
        for c in ["equity_to_assets", "uninsured_to_deposits", "asset_growth_yoy", "htm_unrealized_to_equity"]:
            a, b = row[c], r[c]
            assert (pd.isna(a) and pd.isna(b)) or np.isclose(a, b), (c, a, b)


def test_growth_uses_only_past(panel):
    # yoy growth must equal ASSET_q / ASSET_{q-4} for a known bank
    raw = prepare_raw(pd.read_parquet(RAWP))
    b = raw[raw["CERT"] == 628].set_index("q")["ASSET"]
    row = panel[(panel["CERT"] == 628) & (panel["q"] == "2020Q4")].iloc[0]
    assert np.isclose(row["asset_growth_yoy"], 100 * (b[pd.Period("2020Q4")] / b[pd.Period("2019Q4")] - 1))


def test_preprocessing_fit_on_training_only(panel):
    tr = train_rows(panel, 2015)
    p = Prep(FEATURES, linear=True).fit(tr)
    assert np.allclose(p.lo.values, tr[FEATURES].quantile(0.01).values, equal_nan=True)
