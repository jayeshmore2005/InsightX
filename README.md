# InsightX Pro — Lavender Mist
**Local-first AI-powered data analytics and business intelligence workbench**

Release: Lavender Mist — Advanced AI BI Agent

InsightX Pro is a standalone, modular final-year / portfolio project. It is built for analyst workflows: import → profile → clean → analyze → predict → ask → investigate → report. It does not require a default dataset. The optional demo is synthetic.

## Upgrading from the previous package

Export your current dataset and save a workspace snapshot before stopping the old process. Extract this release separately. Start the launcher from the directory containing app.py. You can also run on a different port using the new environment and --server.port 8502. Old sessions do not transfer automatically. See previews/ for earlier Lavender Mist sample screenshots and Example_Report.pdf for the updated report generated from synthetic data.

## Run on Windows

1. Extract the ZIP into a **new directory**, e.g. `D:\InsightX_Lavender`. Do not overwrite an existing InsightX folder.
2. Open the extracted folder (the one containing `app.py`).
3. Double-click **run_windows.bat**. It creates a virtual environment, installs dependencies, and starts Streamlit.
4. Open the Local URL printed in the terminal (usually http://localhost:8501).

Alternatively, from PowerShell in that exact folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If `py -3.12` is unavailable, install Python 3.12 (recommended) or use `python -m venv .venv` with a compatible Python installation. First setup requires internet; no paid API is required for core features. Stop the server with Ctrl+C.

## Recommended first demonstration

1. Click **Load synthetic demo**.
2. In **Cleaning studio**, choose Automatic and Run cleaning preview. It checks exact duplicates before normalization, trims recognized category fields, aligns spelling case, converts unambiguous currency, compatible units, numbers, ISO dates and Booleans, detects exported indexes and reports post-conversion IQR flags. Missing-value estimation is optional. Review, then Commit reviewed changes. Use Manual for precise settings, fill choices, custom bounds, dates, units and key rules. Undo last commit returns to the previous checkpoint.
3. Inspect **Data quality** raw/current comparison.
4. In **Analytics & BI**, select Revenue and Category. Lavender Mist is the default light theme. The sidebar also offers Sky Glass, Peach & Sage and three adapted chart palettes on light backgrounds. Use Customize charts for top-N, histogram detail, chart size, trend style, ranking layout and the underlying data export. Every chart toolbar allows zoom, reset and PNG download. Turn on Show advanced analysis for one focused view at a time. The first dashboard defaults to sum for recognized additive business measures and mean otherwise (prices, engine sizes, and similar measures). Change Aggregation on the dashboard to use another summary. Share charts are used only for sums/counts. When the first and last month are partial, compare cautiously.
5. In **Prediction lab**, choose regression target revenue, features units, unit_price and category (after cleaning parses unit_price). Train and compare baseline, Ridge and Random Forest. Do not include profit if it is calculated from revenue.
6. Try classification target returned, monthly forecasting and numeric segmentation separately.
7. In **AI chatbot**, ask `sum revenue by region`, `total revenue in 2025`, `average unit_price` or `unique order_id`. Inspect the query plan.
8. In **AI BI agent**, click **Run AI Business Analysis**. Recommended fields are preselected; open Investigation settings to customize. Review the evidence register, risk/opportunity findings, hypotheses, chronological baseline forecast (when eligible), interactive chart explorer and action priorities. Download the PDF directly or open Reports.
9. In **Reports**, export Markdown, PDF, CSV or Excel quality report.
10. In **Data workspace**, prepare/download a workspace ZIP to preserve your data and retained cleaning checkpoints across restarts. Restore it later through the same page.

## Features

| Module | Implementation |
| --- | --- |
| Data workspace | Multi-file CSV, TSV, TXT, XLS/XLSX (sheet selector), JSON/JSONL, Parquet and read-only uploaded SQLite (table selector); bounded append and cardinality-validated joins; original byte download |
| Validation | Data types, inferred roles, null/blank/token counts, duplicates, distinct values, memory, source metadata, SHA-256, optional key and date-order checks |
| Cleaning | Ten-step workflow, immutable raw bytes/frame, conservative numeric/ISO dates/Boolean inference, explicit unit/date/Boolean parsing, failed-parse logs, text normalization, duplicate handling, median/mean/mode/zero and mode/Unknown fills, IQR/Z-score/custom domain bounds, report/flag/cap/remove, reviewed commit, three retained checkpoints, undo/reset, export round-trip shape/header check |
| Analytics | Dynamic KPI cards, field/date filters, grouped aggregation, histogram, box plot, donut, scatter, numeric correlation, monthly trends, CSV export |
| Prediction | Regression and classification vs baselines, train-only preprocessing, grouped holdout for identical feature rows, otherwise random/stratified holdout, metrics, permutation importance, confusion matrix, out-of-sample record input, monthly chronological holdout with selectable aggregation, K-means |
| Chatbot | Offline queries plus conversational Gemini online chat, follow-up context, server-managed or optional session-scoped key, model listing, validated local data calculations |
| Agent | One-click business briefing, evidence IDs, risk and opportunity indicators, association hypotheses, chronological holdout baseline forecast, segment evidence charts and prioritized actions; optional Gemini extra validated queries |
| Reporting | Executive-style paginated PDF, structured on-screen report and Markdown, styled Excel workbook with findings and model scores, spreadsheet-safe CSV |
| Workspace | Session-scoped datasets; explicit portable snapshot export/restore (raw data plus up to three revisions and cleaning logs) |

## Intelligent automatic cleaning

Automatic mode uses strict, full-column validation. All nonmissing values must parse safely and have compatible units before the column is replaced. The source copy is unchanged; review the individual conversion audit, before/after values, and quality score before committing.

| Source example | Numeric result |
| --- | ---: |
| ₹1,23,456.50 | 123456.50 INR |
| Rs. 2.5 lakh | 250000 INR |
| 1.2 crore (INR-labelled column) | 12000000 INR |
| 86,226 kms | 86226 km |
| 1200 m | 1.2 km |
| 500 g | 0.5 kg |
| 1.2 L / 1200 cc | 1200 cc |
| 5 Seats | 5 seats |
| 15% | 0.15 |

- Supports validated Indian and Western grouping, lakh/lac and crore scales, INR/Rs/₹, USD/EUR/GBP symbols and codes, common distance, mass, displacement, seat and percent units. No exchange-rate conversion. A unitless lakh/crore field is interpreted as base units unless the header indicates currency.
- Original column headers are retained. The per-column cleaning log identifies normalized units; export and retain that audit alongside the CSV. No persistent unit schema is inferred for previously numeric columns.
- A named exported index (e.g. Unnamed: 0) is removable only if its complete sequence begins at 0 or 1 and increases by 1. The checkbox is on by default; disable it to retain the column. Nonmatching sequences and business identifiers remain.
- Leading-zero values, named identifiers and long digit strings are protected. Malformed commas, unsupported units, currency conflicts, ambiguous bare/labelled mixtures and failed values remain unchanged for manual review. Numeric identifiers with no recognizable label or leading zeros cannot always be inferred.
- The automatic mode reports conversion counts and reasons for declined conversions. Ownership ordinals are retained as categories, not coerced to measurements.
- Only exact duplicates present in the input may be removed automatically. New matches after dropping an index, converting values or normalizing text are reviewed rather than removed; use Manual to remove verified duplicates.
- After conversion, IQR flags are reported (1.5× IQR, finite numeric values, year/index columns excluded). Zero-IQR fields have no automatic flags. Flags are not proof of errors and no values are removed or capped automatically. Manual mode retains its explicit handling options.
- Quality scoring recognizes unit-labelled numeric text, failed parses, incompatible units and likely exported indexes, as well as the existing completeness, uniqueness, validity, consistency and text checks. A high score means the configured checks passed, not that the dataset is correct in every business sense.

## Central Gemini setup (optional; administrator only)

Core cleaning, analytics, prediction, offline chatbot and one-click BI agent work without a key.

1. In the extracted project, open the hidden `.streamlit` folder. Copy `secrets.example.toml` to `secrets.toml`.
2. Edit the new file privately and enter your Gemini API key in `GEMINI_API_KEY`. Set `GEMINI_MODEL` to a model enabled for your account. The inherited default is `gemini-3.5-flash-lite`, not live verified.
3. Restart InsightX. In AI chatbot, select Gemini online chat (default when a central key is configured) and grant the data-sharing consent. All users of that running server share the server credential; no personal key field is displayed. Check API connection if needed. AI BI agent can also use the configured connection with separate consent.
4. Keep the real secrets file private. It is gitignored and excluded from distributions. Never paste it into a chat or include it in a shared project ZIP. Environment variables are also supported and take precedence. The example .env is documentation only.
5. The default request budget is 10 requests per rolling minute and 300 per rolling day, across sessions in one server process. Calls, including model-list checks and failures, consume budget. Adjust the settings in the secrets file. This is an in-memory limit, resets on restart, and does not replace provider quota, billing alerts, authentication or a distributed limiter.

If a central key is not configured, users may use their own optional session-only key in AI chatbot and choose a model. A central key is never placed in a widget or dataset export. Consent is required before sending a question/goal, recent conversation questions/plans, and column names/dtypes to Google Gemini. No raw dataset rows or calculated results are automatically sent. Avoid including private information in typed questions. Model responses are validated and calculations run locally; no arbitrary generated code is executed.

The supplied server binds to localhost by default. For sharing with other people, host one instance behind authenticated HTTPS access and set its central secrets there (or use an authenticated managed deployment). Giving someone a copy of the ZIP does not give them the administrator's API key. Do not expose the local development server directly to the internet; configure access controls, persistent rate limiting and provider spending limits before production deployment.

The live Gemini API was not called with a real key during tests; mocked API responses verify connection routing and local planning. Provider model availability, quota, terms and possible charges apply.

## Cleaned data workflow

After a reviewed cleaning commit, the current cleaned revision is automatically activated. The sidebar indicates Raw or Cleaned, with the original kept intact. Use **Use Cleaned Data**, **Continue to Analytics**, or **Analyze with AI BI Agent** to switch and navigate immediately. Analytics, predictions, chat and reports are scoped to the selected dataset, revision and view.

## Advanced agent interpretation

- Evidence IDs link findings to calculations and action priorities. Segment comparisons exclude groups with fewer than five observed numeric values. High or low metrics are descriptive and may not be good or bad in your business.
- Risk flags use configured quality checks, concentration screening (50% of a nonnegative additive metric) and 1.5-IQR bounds. No automatic business actions or deletion.
- Association hypotheses use up to 20 candidate numeric fields with at least 30 complete pairs; absolute Spearman correlation of 0.35 or higher is a screening threshold, not statistical significance or causation. Shared formulas and confounding can explain associations.
- The agent predicts with a naive monthly baseline only when there are eight or more consecutive interior monthly observations; earliest/latest observed months are excluded as potentially partial, gaps are not fabricated, and MAE is measured on a chronological holdout. This is not a guarantee; use Prediction lab to compare models.
- Evidence views are bounded for readability; downloadable agent PDF, Markdown and evidence CSV are available. The main Reports page also exports an Excel workbook with the evidence register, hypotheses, forecast notes and action plan.

## Code architecture

```text
InsightX_Lavender/
  app.py                     # Streamlit interface and session orchestration
  insightx/
    dashboard.py             # Simple interactive chart views and palettes
    intelligence.py          # Automatic cleaning and quality checks
    datesafe.py              # Shared safe date/year interpretation
    numeric.py               # Strict number/unit inference and index detection
    data.py                  # Bounded ingestion, immutable raw, versions, demo
    cleaning.py              # Profiling, safe parsers, ten-step cleaning and checks
    analytics.py             # Grouped/trend calculations, bounded local queries, agent
    prediction.py            # Holdout ML, forecasting and segmentation
    ai.py                    # Offline/Gemini planning; no generated code execution
    reporting.py             # Structured PDF/Markdown report
    briefing.py              # Quality conclusion and local business briefing
    workspace.py             # Portable snapshot
  tests/
    test_glass.py            # Modes, undo, themes and scoring
    test_numeric_upgrade.py  # Conversion, safeguards, optional private CSV checks
    test_complete_audit.py   # Cross-module reliability regressions
    test_studio_upgrade.py   # Online chat, agent, report and actual-data UI tests
    test_core.py             # Core unit + flow tests
    test_ui.py               # Streamlit AppTest across all nine pages
  .streamlit/config.toml
  requirements.txt
  run_windows.bat
  Dockerfile
  .gitignore
  .env.example
  README.md
  TEST_RESULTS.md
```

## Testing

From project directory, after installing dependencies:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or `python -m unittest discover -s tests -v` in an active environment. Default tests use synthetic fixtures/local calculations and mocked Gemini; four optional integration tests run against the private uploaded car dataset if INSIGHTX_TEST_CSV points to it. The original uploaded file is not bundled. Docker is provided as an optional packaging target; it was not built/tested here.

## Data handling and limitations

- Local single-user workbench, not an enterprise-certified cloud service. No account authentication, role-based access, organization multi-tenancy, distributed workers, cloud storage, production monitoring, external SQL server connector, live dashboard sharing or scheduled automation. Do not expose the local server publicly without proper security and deployment review.
- Data lives in memory during a session; explicitly export before closing. Portable workspace snapshots are private files containing original data. Import only trusted files and snapshots. Limits: 50 MB/upload, 500k rows, 250 columns and 300 MB expanded per dataset; six session datasets; three cleaned checkpoints; 100k rows for model training. These are guardrails rather than guarantees against malicious/compressed files or every memory pressure scenario.
- CSV inputs preserve identifier strings and leading zeros where present. Excel numeric cells may already have dropped leading zeros if the workbook stored numbers with display-only formatting. Safe spreadsheet CSV exports prefix formula-like strings with an apostrophe; use original-byte/snapshot exports if exact preservation is required. CSV export cannot guarantee round-trip data types.
- Quality score weights are 20% completeness, 15% exact-row uniqueness, 15% type accuracy, 20% validity, 20% chronological/unit consistency, and 10% standardization (including numeric values stored as text and probable exported row indexes). Weights are renormalized when checks do not apply. Rules are heuristic and use recognized English column names. Ratings assume 1–5, ages 1–120, units positive integers. Date audit recognizes ISO and unambiguous slash dates; ambiguous day/month values are not guessed. Parse these manually. The dashboard uses the default missing tokens. It does not prove factual accuracy or enforce every business rule. "NA" could be a legitimate category; configure tokens. Never remove or cap valid business extremes merely because they are unusual. Outlier domain rules require user-entered bounds.
- Numeric parsing supports explicitly selected units. Percentage numbers become fractions; lakh/crore become base counts. No currency exchange conversion. Review mixed units before parsing.
- Raw/current comparison is based on the selected dataset. Cleaning actions are explicitly selected and applied to a reviewed working copy. Inference is conservative, not universal.
- ML uses a grouped holdout if identical selected-feature rows repeat, otherwise a random (stratified for classification) holdout. This does not automatically detect repeated customers or related entities with different features. Use a domain-specific or chronological split before deployment. The holdout is used to compare and select candidates, so an independent final test is needed before production. No tuned/calibrated confidence interval for simple forecast. Forecast excludes first and last calendar months as potentially partial and refuses missing monthly coverage. Model results are kept only for the active session; export predictions. K-means labels are descriptive, not business truth.
- Agent recommendations are analytical leads, not causal claims or autonomous business actions. Chatbot offline mode supports a limited set of explicit questions; it is not a full natural-language model. Gemini may make an incorrect interpretation; always inspect the actual plan.
- This is an industry-oriented **working portfolio MVP**, not fully production-hardened software. Future stages: FastAPI service layer, PostgreSQL metadata repository + object storage, central audit and access control, CI/CD, model registry, more time-aware validation, jobs/queues, security tests, and operational monitoring.

## License
Project source is supplied for your personal learning, portfolio, and adaptation. Third-party package licenses apply.
