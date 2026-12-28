# Complete audit and reliability update — Lavender Mist

This release includes the preceding intelligent-cleaning upgrade and the additional fixes below. The original Lavender Mist stylesheet, theme selection, nine modules and manual/automatic workflows remain.

| Area | Issue found | Change |
| --- | --- | --- |
| Numeric inference | Single-letter unit abbreviations can be ambiguous | Retain standalone m/g/l in unlabelled fields until reviewed; support the same strict parser in Manual mode, including INR/lakh/crore, seats and compatible physical units. |
| Date checks | Mixed-date parsing could interpret the same text differently in cleaning and analysis | Shared ISO/unambiguous slash-date parser; ambiguous values must be explicitly parsed in Manual mode. Numeric year fields support year filtering directly. |
| Dashboard | Summing prices, sizes and rates produced misleading KPIs | Simple aggregation selector, mean by default for nonadditive/unknown measures; sums for known additive amounts; share charts restricted to additive sums/counts; separate trace colors. |
| Chatbot | Unsupported conditions could be omitted and numeric equality was compared as text | Exact-field parsing, rejection of unsupported/ambiguous questions and malformed plan fields, numeric comparisons, year filtering, column-level missing counts, clearer grouped counts. |
| Agent | Default total was applied to every metric, even nonadditive ones | Selectable aggregation, nonadditive share/decomposition disabled, earlier boundary month excluded, current settings checked before displaying results. |
| Prediction | Repeated identical feature vectors could appear in both train and holdout | Grouped split for repeated feature vectors, class coverage checks, protected ID exclusion, degenerate clustering validation; stale settings no longer show an unrelated experiment. |
| Workspace | Missing-token join keys and CSV reloading of combined frames could distort results | Reject placeholder keys, retain typed combined frame and check bounds; validate exported snapshot restore limits. |
| Reports and export | CSV re-reading before Excel export could re-infer some text values, and multiple forecast lines shared a color | Direct spreadsheet-safe frame export, separate line colors, cached report invalidation after new analysis or cleaning. |
| Session | Revision-specific results could accumulate and become misleading | Clear stale analysis caches after commit, undo or restore; require re-run after changes to model and agent selections. |

## Verification

The previous 26 tests are retained. Seven additional cross-module tests cover date semantics, year filters, chatbot and grouping, nonadditive agent behavior, duplicated-feature group split, manual parsers and safe export, actual car data analysis/training/segmentation/snapshot, and UI settings invalidation (some tests cover multiple areas).

The supplied car file is private and not included in the ZIP. Regression and classification were trained and compared on the actual converted dataset, and segmentation, filtered queries, grouped averages, BI agent and snapshot round-trip were exercised. These are exploratory models, not deployable accuracy guarantees.

## Intentionally unchanged

- Same light Lavender Mist visual design and all theme choices.
- Raw data and current dataset are separate; commit and undo remain explicit.
- The automatic engine retains the 76 newly revealed duplicate-like rows and only reports unusual values. Review before deletion or capping.
- Gemini remains optional and requires an actual valid model/key. Offline mode does not need an API.
- Deployment-level security, throughput, real Gemini requests and Windows launcher execution are not certified by these tests.
