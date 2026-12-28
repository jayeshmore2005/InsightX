import os
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest
from insightx.advanced_agent import advanced_brief
from insightx.central import reserve, _requests
from insightx.data import demo
from insightx.reporting import build_report, structured_pdf, report_markdown

ROOT=Path(__file__).resolve().parents[1]

class AdvancedTests(unittest.TestCase):
    def test_evidence_and_forecast(self):
        ds=demo()
        r=advanced_brief(ds.current,"revenue","region","date","sum")
        self.assertFalse(r["evidence"].empty)
        t=r["tables"]["Segment evidence: region"]
        self.assertAlmostEqual(t["sum"].iloc[0],ds.current.groupby("region").revenue.sum().max())
        self.assertEqual(r["tables"]["Forecast evidence"].forecast.notna().sum(),3)
        self.assertIn("holdout",r["forecast_note"])
        self.assertTrue(all("not causation" in h for h in r["hypotheses"]))
        self.assertTrue(all("E" in a for a in r["action_plan"]))
        model=build_report(ds,ds.current,"Current",r)
        self.assertIn("Evidence register",report_markdown(model))
        self.assertTrue(structured_pdf(model).startswith(b"%PDF"))
    def test_missing_dates_and_text_only(self):
        r=advanced_brief(pd.DataFrame({"category":["a","b","a"]}))
        self.assertIn("No eligible",r["forecast_note"])
        self.assertTrue(r["action_plan"])
    def test_central_quota(self):
        _requests.clear()
        try:
            with patch.dict(os.environ,{"GEMINI_API_KEY":"test-central","GEMINI_REQUESTS_PER_MINUTE":"1","GEMINI_REQUESTS_PER_DAY":"2"}):
                reserve("personal"); reserve("test-central")
                with self.assertRaisesRegex(RuntimeError,"limit reached"): reserve("test-central")
        finally: _requests.clear()
    def test_central_ui_and_one_click(self):
        with patch.dict(os.environ,{"GEMINI_API_KEY":"test-central-private","GEMINI_MODEL":"gemini-test"}):
            a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
            a.radio(key="navigation").set_value("AI chatbot").run()
            self.assertFalse(any(t.label=="Gemini API key" for t in a.text_input))
            self.assertNotIn("test-central-private",str(a.session_state["gemini_config"]))
            next(c for c in a.checkbox if c.label.startswith("Allow sending questions")).check().run()
            with patch("insightx.ai.gemini",return_value={"kind":"answer","answer":"Mocked central chat"}) as call:
                a.chat_input[0].set_value("hello").run()
                self.assertEqual(call.call_args.args[1],"test-central-private")
            next(b for b in a.button if b.label=="Load synthetic demo").click().run()
            a.radio(key="navigation").set_value("AI BI agent").run()
            next(b for b in a.button if b.label=="Run AI Business Analysis").click().run()
            self.assertFalse(a.exception)
            self.assertFalse(a.error)
            self.assertTrue(any(s.value=="Evidence-linked action plan" for s in a.subheader))
    def test_cleaned_navigation(self):
        ds=demo()
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        a.session_state["datasets"]={ds.name:ds};a.run()
        a.radio(key="navigation").set_value("Cleaning studio").run()
        # Existing cleaning flow tested separately. Inject a reviewed revision to test controls.
        ds=a.session_state["datasets"][ds.name]
        ds.commit(ds.current,[{"step":"test","detail":"checked"}])
        a.run()
        a.radio(key="data_view").set_value("Raw").run()
        next(b for b in a.button if b.label=="Continue to Analytics").click().run()
        self.assertEqual(a.radio(key="data_view").value,"Current")
        self.assertEqual(a.radio(key="navigation").value,"Analytics & BI")
        self.assertFalse(a.exception)

if __name__=="__main__": unittest.main()
