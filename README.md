# BankSentinel: bank failure early warning for cash sweep programs

**FINA 4390, Applied Machine Learning in Finance · Northeastern University · Fall 2026**

BankSentinel estimates the chance that a US bank fails within the next 12 months from its public FDIC call report, and shows why. It is built for wealth managers and broker-dealers that sweep client cash into deposit accounts at partner banks, and for fintechs that rely on a sponsor bank.

* **Data:** FDIC BankFind Suite API: 765,951 quarterly call reports (1999Q4-2026Q3) for 11,799 banks, 4,120 FDIC failure records, 27,839 institution records.
* **Target:** does the bank fail in the 12 months after its call report becomes usable (one quarter after the report date)?
* **Models:** Logistic regression, Random Forest, XGBoost, against two examiner-style benchmarks (a 3-ratio CAMEL-lite logistic and the Texas ratio).
* **Result:** on the locked 2015-2025 test, XGBoost flagged 32 of the 39 failed banks among the riskiest 2% of banks, a median of about 10 months ahead (ROC-AUC 0.945). A 3-ratio CAMEL-lite benchmark flagged 30; the PR-AUC gap is not statistically significant.
* **Validation:** chronological. Train 2000-2010, tune 2011-2014, locked test 2015-2025 (39 failed banks, including Silicon Valley Bank, Signature Bank and First Republic).
* **App:** Flask web app that pulls a bank's latest call report live from the FDIC API, scores it and explains the score.

See `reports/BankSentinel_Professor_Proposal.md` (two-page summary) and `reports/BankSentinel_Technical_Report.md` (full results).

## Quick start

```
git clone https://github.com/Evan-LiVigni/BankSentinel.git
cd BankSentinel
pip install -r requirements.txt
python app/app.py                 # open http://127.0.0.1:5000
```

The app works without the raw data: the trained model and a snapshot of the latest quarter live in `app/artifacts/`. If the FDIC API cannot be reached, it falls back to that snapshot and labels the result "Offline snapshot".

The app tests run straight after cloning (`python -m pytest -q tests/test_app.py`). The leakage tests need the modeling panel, so run `python src/build_panel.py` once first (it rejoins the raw archive and builds the panel).

To rebuild everything from the raw FDIC pull:

```
python run_pipeline.py            # slow on a laptop (Random Forest is the slow part); reuses cached steps
python -m pytest -q tests         # 28 tests: 23 leakage and timing, 5 app
```

## Layout

| Path | Contents |
|---|---|
| `data/raw/parts/` | Original FDIC API pull (CSV pages), split into 45 MB parts because GitHub caps files at 100 MB. `src/build_panel.py` rejoins them and checks the SHA-256 automatically |
| `data/raw/fdic_raw_fix_20261214.tar.gz` | Clean re-pull of institutions and the five quarters with more than 10,000 banks, plus API test fixtures |
| `data/processed/banksentinel_panel.parquet` | Modeling panel: 755,607 bank-quarters, 58 features, target, partitions (272 MB, so rebuilt from the raw archives by `python src/build_panel.py` rather than shipped) |
| `data/processed/data_dictionary.md` | Every column, formula and missing rate |
| `src/features.py` | Feature engineering, shared by the research pipeline and the app |
| `src/build_panel.py` | Raw pull to panel, target with publication lag |
| `src/train.py` | Validation 2011-2014 and the locked configuration |
| `src/evaluate.py` | Locked test 2015-2025, confidence intervals, case studies, figures |
| `src/final_model.py` | Production model and app artifacts |
| `app/` | Flask app (`app.py`), FDIC API client, scoring, web page |
| `results/` | Tables, figures, predictions, `models/locked_config.json` |
| `tests/test_leakage.py` | Timing and leakage tests |
| `tests/test_app.py` | App tests that replay real FDIC API responses, including the offline fallback |
| `reports/` | Technical report and professor proposal |

## Data notes

* All data are public: FDIC BankFind Suite API (https://api.fdic.gov/banks/docs/), no key required.
* Call-report values are the FDIC's current (as-amended) figures, not the first-published versions.
* The cloud sandbox could not reach api.fdic.gov, so the pull ran in a browser on the project computer (JavaScript `fetch` against the API, bundled into a tar.gz). `data/raw/*/manifest.json` lists every request and row count.

## Disclaimer

Educational project. Scores are statistical estimates from public data, not credit ratings, investment advice or a statement that any bank will fail.
