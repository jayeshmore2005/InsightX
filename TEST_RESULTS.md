# Advanced release regression results
Executed on 27 December 2026 in the Linux Python 3.12 build environment.

- Final suite: **42 tests passed**, zero failures, zero skips.
- Command: `INSIGHTX_TEST_CSV=/path/to/insightx_cleaned.csv python -m unittest discover -s tests`
- Included previous 37 tests and 5 new advanced tests: evidence/forecast calculation and report, text-only/forecast eligibility, central quota, server-managed chat and one-click UI, cleaned-data navigation.
- The supplied private insightx_cleaned.csv was used by the existing optional full workflow tests (not bundled in the distribution).
- Gemini API calls were mocked; no live credential or external service call was used.
- Windows launcher is retained and not executed on Linux. Streamlit UI tests ran with AppTest; no manual visual browser QA was performed for the new agent view.
- Quota is process-local; genuine production hosting requires external access controls and provider billing limits.
