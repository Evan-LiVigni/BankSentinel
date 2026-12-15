"""Fit the locked primary model on every labeled quarter and package it for the app.

Also scores the latest quarter in the pull (2026Q3) to give the app a peer
distribution and an offline fallback. Run after evaluate.py.
"""
import json

import joblib
import numpy as np
import pandas as pd

from build_panel import load_financials
from config import FEATURES, LAST_LABELED_Q, LIVE_Q, MODELS, PROCESSED, TAB
from features import RAW_FIELDS, prepare_raw
from labels import LABELS
from modeling import fit_predict

APP_ART = MODELS.parents[1] / "app" / "artifacts"


def band_of(p, cuts):
    return "Critical" if p >= cuts["critical"] else "High" if p >= cuts["high"] else "Watch" if p >= cuts["watch"] else "Low"


def main():
    APP_ART.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((MODELS / "locked_config.json").read_text())
    prim = cfg["primary"]
    panel = pd.read_parquet(PROCESSED / "banksentinel_panel.parquet")
    q = pd.PeriodIndex(panel["q"], freq="Q")
    train = panel[(q <= LAST_LABELED_Q) & (panel["fail_12m"] >= 0) & ~panel["not_at_risk"]]
    live = panel[(q == LIVE_Q) & ~panel["not_at_risk"]].copy()
    pred, obj = fit_predict(train, live, prim["model"], prim["params"], return_model=True)
    live["pred"] = pred
    cuts = cfg["risk_bands_probability_cutoffs"]
    live["band"] = [band_of(p, cuts) for p in pred]
    test = pd.read_csv(TAB / "test_metrics.csv")
    t = test[test.model == prim["model"]].iloc[0]
    meta = {"model": prim["model"], "params": prim["params"], "features": FEATURES, "labels": LABELS,
            "band_cutoffs": cuts, "trained_on_quarters": f"2000Q1-{LAST_LABELED_Q}",
            "training_rows": int(len(train)), "training_failures": int(train["fail_12m"].sum()),
            "latest_quarter_in_bundle": str(LIVE_Q),
            "test_metrics_2015_2025": {k: (None if pd.isna(t[k]) else float(t[k])) for k in
                                       ["ROC_AUC", "PR_AUC", "recall_top2pct", "banks_caught_top2pct",
                                        "median_lead_days_top2pct"]},
            "test_failing_banks": int(t["failing_banks"])}
    joblib.dump({"model": obj["model"], "prep": obj["prep"], "meta": meta}, APP_ART / "model.joblib")
    (APP_ART / "model_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(APP_ART / "live_score_distribution.npy", np.sort(live["pred"].to_numpy()))

    # environment table (state stress) for the most recent quarters, used for live scoring
    env = pd.read_parquet(PROCESSED / "environment_by_state_quarter.parquet")
    env["q"] = env["q"].astype(str)
    env[env["q"] >= "2025Q1"].to_csv(APP_ART / "environment_recent.csv", index=False)

    # peer medians of every feature at the latest quarter (for the comparison table)
    live[FEATURES].median().rename("peer_median").to_csv(APP_ART / "peer_medians_latest.csv")

    # offline fallback: last 6 quarters of raw call-report fields for banks active in the latest quarter
    raw = prepare_raw(load_financials())
    keep = raw[raw["q"] >= LIVE_Q - 5]
    keep = keep[keep["CERT"].isin(live["CERT"])]
    keep[RAW_FIELDS].to_parquet(APP_ART / "offline_raw_last6q.parquet", index=False)
    names = live[["CERT", "NAME", "CITY", "STALP", "ASSET"]].copy()
    names.to_csv(APP_ART / "offline_bank_names.csv", index=False)

    # out-of-sample backtest cases (test-period failures) for the app's backtest tab
    cases = pd.read_csv(TAB / "test_failed_bank_case_studies.csv")
    cases = cases[["NAME", "STALP", "fail_date", "best_rank_pct", "flagged_top2pct", "lead_days_first_top2pct"]]
    (APP_ART / "backtest_cases.json").write_text(cases.to_json(orient="records"))

    # aggregate view only (no named list in reports)
    summary = live.groupby("band").agg(banks=("CERT", "size"), assets_bn=("ASSET", lambda s: s.sum() / 1e6))
    summary.to_csv(TAB / "latest_quarter_band_summary.csv")
    print(summary)
    print(json.dumps(meta["test_metrics_2015_2025"], indent=2))


if __name__ == "__main__":
    main()
