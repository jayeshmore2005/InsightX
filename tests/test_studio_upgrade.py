"""Workflow and presentation regression tests for the user-requested studio upgrade."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from insightx.ai import online_chat, available_models
from insightx.data import demo, load, Dataset
from insightx.briefing import quality_conclusion, business_brief
from insightx.intelligence import automatic
from insightx.reporting import build_report, structured_pdf, report_markdown
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

class StudioTests(unittest.TestCase):
    def test_online_conversation_and_local_calculation(self):
        df=pd.DataFrame({"price":[42,100],"region":["SECRET_RAW_VALUE","B"]})
        with patch("insightx.ai.gemini",return_value={"kind":"query","plan":{"op":"mean","column":"price"}}) as g:
            plan,result=online_chat(df,"average price","secret-key","gemini-test")
            self.assertEqual(result["value"],71)
            prompt=g.call_args.args[0]
            self.assertNotIn("SECRET_RAW_VALUE",prompt)
            self.assertNotIn("secret-key",prompt)
            self.assertIn("price",prompt)
        with patch("insightx.ai.gemini",return_value={"kind":"answer","answer":"Hello, how can I help?"}) as g:
            plan,result=online_chat(pd.DataFrame(),"hello","secret-key","gemini-test",[("average price",plan,result)])
            self.assertIn("Hello",result["summary"])
            self.assertIn("recent_context",g.call_args.args[0])
        with patch("insightx.ai.gemini",return_value={"kind":"query","plan":{"op":"rows"}}):
            with self.assertRaises(ValueError): online_chat(pd.DataFrame(),"how many rows","key","gemini-test")
        with patch("insightx.ai.gemini",return_value={"kind":"query","plan":{"op":"exec","code":"bad"}}):
            with self.assertRaises(ValueError): online_chat(df,"bad","key","gemini-test")
        with patch("insightx.ai.requests.get") as get:
            get.return_value.status_code=200
            get.return_value.json.return_value={"models":[{"name":"models/gemini-test","supportedGenerationMethods":["generateContent"]},{"name":"models/embedding","supportedGenerationMethods":["embedContent"]}]}
            self.assertEqual(available_models("k"),["gemini-test"])

    def test_quality_conclusion_and_report(self):
        ds=demo()
        cleaned,log,_=automatic(ds.raw,{"tokens":True})
        ds.commit(cleaned,log)
        c=quality_conclusion(ds.current,ds.raw)
        self.assertTrue(any("Compared with raw" in x for x in c["details"]))
        brief=business_brief(ds.current,focus="Data quality")
        self.assertTrue(brief["actions"])
        self.assertTrue(brief["kpis"])
        report=build_report(ds,ds.current,"Current",brief)
        md=report_markdown(report)
        self.assertIn("Executive summary",md)
        self.assertIn("Business findings",md)
        self.assertNotIn("Raw: {'",md)
        self.assertTrue(structured_pdf(report).startswith(b"%PDF"))
        no_numeric=business_brief(pd.DataFrame({"city":["A","B"]}))
        self.assertTrue(no_numeric["actions"])

    def test_online_chat_ui_session(self):
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        a.radio(key="navigation").set_value("AI chatbot").run()
        next(r for r in a.radio if r.label=="Chat mode").set_value("Gemini online chat").run()
        next(t for t in a.text_input if t.label=="Gemini API key").set_value("mock-key").run()
        next(c for c in a.checkbox if c.label.startswith("Allow sending questions")).check().run()
        with patch("insightx.ai.gemini",return_value={"kind":"answer","answer":"Hello from the mocked API"}):
            a.chat_input[0].set_value("Hello").run()
        self.assertFalse(a.exception)
        self.assertTrue(any("Hello from the mocked API" in x.value for x in a.markdown))
        a.radio(key="navigation").set_value("Overview").run()
        a.radio(key="navigation").set_value("AI chatbot").run()
        self.assertEqual(a.session_state["gemini_config"]["key"],"mock-key")
        self.assertTrue(any("Hello from the mocked API" in x.value for x in a.markdown))

    @unittest.skipUnless(os.environ.get("INSIGHTX_TEST_CSV"),"Optional private data test")
    def test_actual_data_full_ui(self):
        p=Path(os.environ["INSIGHTX_TEST_CSV"]);raw=p.read_bytes();f,meta=load(p.name,raw)
        ds=Dataset(p.name,raw,f,meta);d,log,_=automatic(f,{"tokens":True});ds.commit(d,log)
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        a.session_state["datasets"]={p.name:ds};a.run()
        a.radio(key="navigation").set_value("Data quality").run()
        self.assertTrue(any("Quality conclusion" in x.value for x in a.subheader))
        a.radio(key="navigation").set_value("Analytics & BI").run()
        next(s for s in a.slider if s.label=="Top segments").set_value(12).run()
        self.assertEqual(len(a.get("plotly_chart")),4)
        a.radio(key="navigation").set_value("Prediction lab").run()
        next(b for b in a.button if b.label=="Train & compare models").click().run(timeout=60)
        self.assertFalse(a.exception)
        self.assertTrue(any(m.label=="Best model" for m in a.metric))
        self.assertGreaterEqual(len(a.get("plotly_chart")),2)
        a.radio(key="navigation").set_value("AI BI agent").run()
        next(b for b in a.button if b.label=="Run investigation").click().run()
        self.assertFalse(a.exception)
        self.assertTrue(any("Recommended next actions" in x.value for x in a.subheader))
        a.radio(key="navigation").set_value("Reports").run()
        next(b for b in a.button if b.label=="Prepare Excel quality workbook").click().run()
        self.assertFalse(a.exception)
        self.assertFalse(a.error)
        from openpyxl import load_workbook
        import io
        workbook=load_workbook(io.BytesIO(next(iter(a.session_state["reports"].values()))))
        self.assertIn("Executive summary",workbook.sheetnames)
        self.assertIn("Model scores",workbook.sheetnames)
        self.assertEqual(workbook["Quality"].freeze_panes,"A2")

if __name__=="__main__": unittest.main()
