"""Focused cross-module regressions for the complete release."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from insightx.analytics import query, local_plan, group_summary, monthly, investigate, default_aggregation
from insightx.ai import ask
from insightx.datesafe import parse_dates
from insightx.cleaning import parse_measure, integrity
from insightx.intelligence import automatic, assess
from insightx.data import load, spreadsheet_safe_frame, safe_csv, Dataset
from insightx.workspace import pack, unpack
from insightx.prediction import train, segment

class CompleteAuditTests(unittest.TestCase):
    def test_dates_and_numeric_year_filter(self):
        f=pd.DataFrame({"date":["2025-01-02","04/05/2025","13/05/2025","05/14/2025"],"amount":[1,10,100,1000]})
        self.assertEqual(parse_dates(f.date).notna().tolist(),[True,False,True,True])
        self.assertEqual(monthly(f,"date","amount").value.dropna().tolist(),[1,1100])
        self.assertEqual(query(f,{"op":"sum","column":"amount","filters":[{"column":"date","op":"year","value":2025}]})["value"],1101)
        scoring=assess(f)[2]
        self.assertTrue(any("date" in x for x in scoring.check))
        f=pd.DataFrame({"manufacture":[2020,2021,2020],"price":[100,200,300]})
        self.assertEqual(ask(f,"average price in 2020")[1]["value"],200)
        with self.assertRaises(ValueError):
            query(f,{"op":"rows","filters":[{"column":"price","op":"year","value":2020}]})

    def test_chatbot_group_scope_and_unsupported_filters(self):
        df=pd.DataFrame({"fuel_type":["Petrol","Diesel","Petrol"],"car_prices_in_rupee":[10,20,30],"code":["01","02","01"],"note":["",None,"OK"]})
        _,answer=ask(df,"average car prices in rupee by fuel type")
        self.assertEqual(answer["table"].result.tolist(),[20,20])
        self.assertEqual(ask(df,"count rows by fuel_type")[1]["table"].result.sum(),3)
        self.assertEqual(ask(df,"unique code by fuel_type")[1]["table"].result.tolist(),[1,1])
        self.assertEqual(ask(df,"missing note")[1]["value"],2)
        for q in ["average car_prices_in_rupee Diesel","average car_prices_in_rupee 2020","average car_prices_in_rupee by fuel_type Diesel","average car_prices_in_rupee where fuel_type Diesel"]:
            with self.assertRaises(ValueError,msg=q): ask(df,q)
        with self.assertRaises(ValueError): query(df,{"op":"rows","filter":"ignore"})
        self.assertEqual(query(df,{"op":"rows","filters":[{"column":"car_prices_in_rupee","op":"eq","value":"10.0"}]})["value"],1)

    def test_nonadditive_agent_and_group_header(self):
        f=pd.DataFrame({"result":["A","B","A"],"price":[100,300,200],"code":["x","x","y"]})
        self.assertEqual(default_aggregation("car_prices_in_rupee"),"mean")
        self.assertEqual(group_summary(f,"result","code","nunique").columns.tolist(),["result (group)","result"])
        r=investigate(f,"price","result")
        self.assertIn("Mean price: 200.00",r["findings"][1])
        self.assertFalse(any("accounts for" in t for t in r["findings"]))
        with self.assertRaises(ValueError): investigate(pd.DataFrame({"price":pd.Series([float("nan")],dtype=float),"group":["a"]}),"price","group")

    def test_grouped_holdout(self):
        # Repeated identical feature rows may not cross the split.
        f=pd.DataFrame({"feature":np.repeat(np.arange(40),3),"target":np.repeat(np.arange(40)*2,3)})
        result=train(f,"target",["feature"],"Regression")
        self.assertEqual(result["split_method"],"Grouped identical feature rows")
        self.assertTrue(all(v==3 for v in result["predictions"].actual.value_counts()))
        self.assertEqual(result["training"]+result["testing"],len(f))
        with self.assertRaises(ValueError): segment(pd.DataFrame({"x":[1]*15}),["x"],3)

    def test_manual_parsers_and_safe_exports(self):
        self.assertEqual(parse_measure(pd.Series(["₹2 Lakh","Rs. 20,000","3 crore"]),"INR").tolist(),[200000,20000,30000000])
        self.assertEqual(parse_measure(pd.Series(["100 kms","1200 m"]),"km").tolist(),[100,1.2])
        self.assertEqual(parse_measure(pd.Series(["5 seats"]),"seats").iloc[0],5)
        self.assertTrue(pd.isna(parse_measure(pd.Series(["USD 1"]),"INR").iloc[0]))
        f=pd.DataFrame({"id":["001","\tX","=A1","-3"],"amount":[1,2,3,4]})
        safe=spreadsheet_safe_frame(f)
        self.assertEqual(safe.id.tolist(),["001","'\tX","'=A1","'-3"])
        self.assertEqual(safe.amount.tolist(),f.amount.tolist())
        self.assertIn("001",safe_csv(f).decode("utf-8-sig"))
        self.assertEqual(integrity(pd.DataFrame({"id":["","",None,"1","1"]}),["id"])[1]["issues"],1)
        out,_,checks=automatic(pd.DataFrame({"unknown":["2 m","5 m"]}),{})
        self.assertEqual(out.unknown.tolist(),["2 m","5 m"])
        self.assertTrue(any("Ambiguous" in item["rule"] for item in checks))

    @unittest.skipUnless(os.environ.get("INSIGHTX_TEST_CSV"),"Optional private dataset not bundled")
    def test_car_analysis_prediction_agent_snapshot(self):
        path=Path(os.environ["INSIGHTX_TEST_CSV"])
        raw=path.read_bytes()
        f,meta=load(path.name,raw)
        d,log,_=automatic(f,{"tokens":True})
        plan,r=ask(d,"average car_prices_in_rupee")
        self.assertAlmostEqual(r["value"],d.car_prices_in_rupee.mean())
        _,r=ask(d,"how many rows in 2020")
        self.assertEqual(r["value"],int(d.manufacture.eq(2020).sum()))
        _,r=ask(d,"average car_prices_in_rupee by fuel_type")
        expected=d.groupby("fuel_type").car_prices_in_rupee.mean().sort_values(ascending=False)
        self.assertEqual(r["table"].fuel_type.tolist(),expected.index.tolist())
        np.testing.assert_allclose(r["table"].result.to_numpy(dtype=float),expected.to_numpy(dtype=float))
        agent=investigate(d,"car_prices_in_rupee","fuel_type")
        self.assertIn("Mean car_prices_in_rupee",agent["findings"][1])
        regression=train(d,"car_prices_in_rupee",["kms_driven","engine","manufacture","fuel_type","transmission","ownership"],"Regression")
        self.assertEqual(len(regression["scores"]),3)
        self.assertTrue(np.isfinite(regression["scores"].MAE).all())
        classification=train(d,"transmission",["kms_driven","engine","manufacture","fuel_type"],"Classification")
        self.assertEqual(len(classification["scores"]),3)
        self.assertTrue(classification["scores"]["Accuracy"].between(0,1).all())
        seg,center,_=segment(d,["car_prices_in_rupee","kms_driven","engine"],3)
        self.assertEqual(len(seg),5512)
        self.assertEqual(len(center),3)
        ds=Dataset(path.name,raw,f,meta);ds.commit(d,log)
        restored=unpack(pack(ds))
        pd.testing.assert_frame_equal(restored.current,d)
        pd.testing.assert_frame_equal(restored.raw,f)
        self.assertEqual(path.read_bytes(),raw)

    def test_ui_default_aggregation_and_stale_results(self):
        from streamlit.testing.v1 import AppTest
        a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
        next(x for x in a.button if x.label=="Load synthetic demo").click().run()
        a.radio(key="navigation").set_value("Cleaning studio").run()
        next(x for x in a.button if x.label=="Run cleaning preview").click().run()
        next(x for x in a.button if x.label=="Commit reviewed changes").click().run()
        a.radio(key="navigation").set_value("Analytics & BI").run()
        a.selectbox(key="dash_measure").set_value("unit_price").run()
        self.assertEqual(next(x for x in a.selectbox if x.label=="Aggregation").value,"mean")
        a.radio(key="navigation").set_value("AI BI agent").run()
        next(x for x in a.button if x.label=="Run investigation").click().run()
        self.assertFalse(a.exception)
        next(x for x in a.selectbox if x.label=="Metric aggregation").set_value("median").run()
        self.assertTrue(any("Settings changed" in x.value for x in a.info))
        self.assertFalse(a.exception)

if __name__=="__main__": unittest.main()
