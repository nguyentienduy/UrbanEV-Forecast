# Day-Ahead EV Charging Demand with Honest Prediction Intervals (UrbanEV)

Forecasting electric vehicle charging demand 24 hours ahead for each urban zone in Shenzhen, with 80% prediction intervals that remain honest during Chinese New Year and rainy weather. The project also covers zones unseen during training and the cost of quantile-based allocation.

- **Course:** ADY201m, FPT University Ho Chi Minh City, Fall 2026 semester (On-going Assessment 2)
- **Target conference:** ICIDST 2026 (Istanbul, 25-26 November 2026), Springer LNNS
- **Research track / SDG:** Trustworthy AI; SDG 11 Sustainable Cities and Communities
- **Mentor:** Thu Le (thulvm@fpt.edu.vn)
- **Team:** Student A: `...........` | Student B: `...........`

---

## 1. Overview

The **UrbanEV** dataset (Li et al., 2025, *Scientific Data*, CC0) contains 1,194,600 zone-hour rows covering 275 traffic zones from 1 September 2022 to 28 February 2023. The forecasting target is a zone's charging energy (kWh) 24 hours ahead.

Three research questions:

| Question | Description |
|---|---|
| **RQ1** | How does charging demand vary by hour, zone, holiday and rain? (SQL + descriptive statistics) |
| **RQ2** | Among ten models from four families, which one forecasts best compared with the "same hour today" baseline? |
| **RQ3** | Do 80% prediction intervals keep their coverage during Chinese New Year and rain, and can they be fixed if not? How much worse is performance on unseen zones, and how much does quantile-based allocation save? |

## 2. Data split

| Set | Time period | Notes |
|---|---|---|
| Training | target hours before 15 December 2022 | seen zones only |
| Calibration | 15 December 2022 to 5 January 2023 | parameter selection, early stopping, interval calibration |
| Test | from 5 January 2023 | includes the whole Chinese New Year period, 21-27 January 2023 |
| Unseen zones | 82/275 zones (30%, `RandomState(0)`) | fully held out, scored only in Step 6c |

- This leaves 193 seen zones, with 453,936 training rows, 92,640 calibration rows and 250,128 test rows.
- Electricity prices and calendar information for the target hour are assumed to be known in advance; for weather, only current values are used.
- Leakage is checked with `assert` statements and a test that replaces all actual values after a cutoff with meaningless numbers.

## 3. Folder structure

```
.
├── README.md
├── requirements.txt
├── Notebook_A_..._UrbanEV_HolidayIntervals.ipynb   # data, cleaning, EDA, SQL, RQ1 figures
├── Notebook_B_..._UrbanEV_HolidayIntervals.ipynb   # data split, models, RQ3, C1-C5, LOHO
├── Notebook_C_DeepLearning_Colab.ipynb             # deep learning baselines (GRU, DLinear, GCN-GRU)
├── Proposal_..._UrbanEV_HolidayIntervals.docx      # research proposal
├── data/
│   ├── raw/                  # 6 original CSV files (downloaded automatically, not committed)
│   └── processed/
│       ├── urbanev.parquet   # cleaned long-format table
│       └── manifest.json     # row count, column count, md5 hash for the A -> B handoff
├── sql/queries.sql           # Q1-Q4, creates the feat table (features and target)
├── src/evalkit.py            # online_correct, run_loho, metrics, mase_scale, HOLIDAYS
└── report/                   # all CSV tables, PNG figures, parquet predictions
```

> `src/evalkit.py` is the library shared by Notebook B (Step 7) and Notebook C; it must be present in the project folder.

## 4. Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install optuna                 # Notebook B, Step 6e (not yet in requirements.txt)
```

Notebook C runs on **Google Colab with a GPU (T4)** and also needs `torch` (preinstalled on Colab), `duckdb` and `pyarrow`.

## 5. Run order

1. **Notebook A (Student A):** download the data, clean it with a log, run EDA (section 2b), SQL and the RQ1 figures. Produces `urbanev.parquet`, `manifest.json` and `sql/queries.sql`.
2. **Notebook B (Student B):** verify the manifest (hash), split the data, run 10 models x 5 seeds, RQ3, corrections C1 to C5 and LOHO. Notebook C requires `pred_E_ml_raw.parquet` (cell 7.6).
3. **Notebook C:** copy the whole project folder to Google Drive, edit `PROJECT`, and set `QUICK = False` for the run that produces the reported numbers. `QUICK = True` is only for trial runs.

The two students rerun each other's notebooks and record the outcome in the **Cross-check** cell at the end of each notebook.

## 6. Methodology

**Models (RQ2):** the "same hour today" baseline; Ridge, Elastic Net, k-NN, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, LightGBM, XGBoost and Small MLP; five seeds.

**Main contributions:**

| Code | Component | Idea |
|---|---|---|
| **C1** | Online correction | Look at the known errors from the last few hours (city-wide first, then per zone) and correct the forecast by half of the observed offset; blend of 50% Extra Trees, 35% LightGBM and 15% baseline. |
| **C2** | Hyperparameter tuning | Optuna tunes LightGBM on the calibration set, scored on the whole corrected blend. |
| **C3** | Mondrian conformal | 80% intervals with a separate quantile for each zone-size group (small, medium, large). |
| **C4** | ACI | Adaptively adjusts the error level α with a 24-hour delay; γ is selected on a simulated segment within the calibration set. |
| **C5** | Quantile-based allocation | Newsvendor rule: quantile τ = C_short / (C_short + C_idle) = 0.75 at a 3 : 1 ratio (an assumption, with a sensitivity table). |

**Metrics:** MAE, RMSE, R2, WAPE, MASE, bias (%), coverage, Winkler interval score and allocation cost; day-block bootstrap for confidence intervals.

**LOHO (leave-one-holiday-out):** Mid-Autumn Festival, National Day, New Year's Day and Chinese New Year, with an 8-day buffer to prevent leakage.

## 7. Key results (full-data run)

**RQ2, test period (seen zones):**

| Method | MAE | WAPE (%) | CNY WAPE (%) |
|---|---|---|---|
| Same hour today | 49.10 | 25.65 | 31.14 |
| Extra Trees (best of the 10 models) | 47.27 | 24.71 | 38.81 |
| LightGBM | 48.50 | 25.33 | 39.65 |
| Raw blend | 46.35 | 24.21 | 36.77 |
| **C1** (blend + correction) | 44.65 | 23.32 | 32.09 |
| **C2** (average of 5 seeds) | 44.21 | 23.09 | 31.53 |

- The best single model beats the baseline by only about **3.7%** in MAE, so the main contribution shifts to prediction intervals and cost.
- Online correction cuts WAPE during Chinese New Year (CNY) from 36.77% to about 32%. The "baseline + correction" control does not improve, so the gain comes from fixing the model's bias.

**RQ3, 80% intervals (test set):**

| Interval method | Overall coverage | Small | Medium | Large | Zones with coverage below 60% |
|---|---|---|---|---|---|
| Split conformal (constant kWh) | 0.806 | 0.995 | 0.936 | 0.483 | 40 |
| Scaled by zone size | 0.826 | 0.681 | 0.880 | 0.919 | 22 |
| **C3 Mondrian** | 0.819 | 0.835 | 0.823 | 0.800 | 15 |
| C4 ACI (zone level, hourly) | 0.817 | 0.829 | 0.813 | 0.809 | 0 |

- Coverage above 0.80 during Chinese New Year means the intervals are *wider than necessary*, not too narrow.
- **C5:** allocating by Mondrian quantiles saves about **11.4%** in cost compared with point forecasts at a 3 : 1 ratio (bootstrap confidence interval: 9.3% to 13.5%). The benefit changes with the actual cost ratio (see `report/table_c5_*.csv`) and comes with more surplus energy.
- Unseen zones are no worse than seen zones for the main models (WAPE differences range from -3.6 to +0.6 points).

**Deep learning baselines (Notebook C, 5 seeds):** DLinear performs best (WAPE 24.92%; 23.86% after correction). Under the 13 October gate rule, deep learning does **not clearly beat** LightGBM, so it is moved to a supplementary baseline (appendix).

> Every number in the paper must come from the files in `report/` (no manual copying), along with the row count for each mode. Chinese New Year lasts only 7 days, so confidence intervals for this slice are wide.

## 8. Key output files in `report/`

| File | Contents |
|---|---|
| `table_cleaning_log.csv` | cleaning log |
| `table_q1..q8.csv`, `fig_rq1.png` | SQL results, RQ1 |
| `table_rq2.csv`, `fig_rq2_models.png` | RQ2, ten models |
| `table_rq3_*.csv`, `params_best.json` | prediction intervals, unseen zones, parameters |
| `table_c1*.csv`, `table_c2*.csv`, `pred_c1_test.parquet`, `pred_c2_test.parquet` | C1, C2 |
| `table_c3_*.csv`, `table_c4_*.csv`, `table_c5_*.csv` | C3, C4, C5 |
| `table_loho*.csv`, `fig_loho_ablation.png` | LOHO and ablation |
| `table_dl*.csv`, `table_dl_vs_ml.csv`, `pred_dl_test.parquet` | deep learning baselines |

## 9. Reproducibility and notes

- Seeds are fixed (`RandomState(0)` for the zone split, `range(5)` for the models); `optuna` still needs to be added to `requirements.txt`.
- `data/raw/`, `data/processed/` and `*.parquet` are listed in `.gitignore`; the data can be downloaded again from the UrbanEV authors' GitHub repository.
- The 3 : 1 cost ratio is an **assumption** and must be stated clearly in the paper.
- The trial run in the proposal used samples of 60,000 / 40,000 rows; the final numbers use the full dataset (sampling has been removed from Notebook B). If `report/table_rq2.csv` comes from a sampled run, Notebook C will report `MISMATCH`.
- AI Audit Log: record the prompts that changed the work, with a Human Delta column.

## 10. Data and references

- Data: https://github.com/IntelligentSystemsLab/UrbanEV (CC0); Dryad: https://doi.org/10.5061/dryad.np5hqc04z
- Li et al. (2025), *Scientific Data* 12, 523, https://doi.org/10.1038/s41597-025-04874-4
- Romano et al. (2019), Conformalized quantile regression, NeurIPS; Angelopoulos & Bates (2023); Gibbs & Candès (2021), Adaptive conformal inference; Hyndman & Koehler (2006), MASE.
- The full list is in the `reference` file (BibTeX) and in the References section of the proposal.

## 11. License

The UrbanEV data is released under CC0. Team source code: state the license here before making the repository public (e.g. MIT).
