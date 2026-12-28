"""Regression cases for the conservative automatic conversion pipeline."""
import os
import re
import unittest
from pathlib import Path
import pandas as pd
from insightx.data import load, safe_csv
from insightx.intelligence import automatic, assess
from insightx.numeric import parse_one, index_candidates

class NumericUpgradeTests(unittest.TestCase):
    def test_currency_and_grouping(self):
        for v, expected in [
            ("₹1,23,456.50",123456.5), ("Rs. 2.5 lakh",250000),
            ("1.2 Crore",12000000), ("INR 50,000",50000),
            ("1.25 lac rupees",125000), ("500 INR",500), ("(₹1,000)",-1000),
            ("12,345,678",12345678), ("12,34,567",1234567)
        ]:
            self.assertEqual(parse_one(v)[0], expected, v)
        for invalid in ["1,23", "1.234,56", "USD 1 lakh", "₹ 5 kg", "2 crore lakh",
                        "99999999999999999", "00123", "12 km kg", "1st Owner"]:
            self.assertIsNone(parse_one(invalid), invalid)

    def test_safe_conversion_and_review(self):
        f=pd.DataFrame({
            "car_prices_in_rupee":["2 Lakh","₹1,23,456","1.5 crore","90000"],
            "kms_driven":["1,200 kms","1200 m","500 km","4500"],
            "weight":["1 kg","500 g","2 kg","100 g"],
            "engine":["1.2 L","800 cc","1500 cc","2 L"],
            "Seats":["5 Seats","4 seat","7 seats","5 Seats"],
            "discount":["5%","20%","0%","50%"],
            "ownership":["1st Owner","2nd Owner","3rd Owner","4th Owner"],
            "price":["₹1","USD 2","₹3","USD 4"],
            "distance":["1 km","2 kg","3 km","4 km"],
            "salary":["100","broken","300","400"],
            "code":["001","002","003","004"],
            "unknown":["0001","0002","0003","0004"],
            "serial":["99999999999999999","99999999999999998","99999999999999997","99999999999999996"],
            "date":["2025-01-01","2025-12-31","2025-02-01","2025-03-01"],
            "active":["true","false","true","false"],
            "Unnamed: 0":[0,1,2,3],
        })
        raw=f.copy(deep=True)
        out,log,checks=automatic(f,{"tokens":True})
        self.assertNotIn("Unnamed: 0",out)
        self.assertEqual(out.car_prices_in_rupee.tolist(),[200000,123456,15000000,90000])
        self.assertEqual(out.kms_driven.tolist(),[1200,1.2,500,4500])
        self.assertEqual(out.weight.tolist(),[1,0.5,2,0.1])
        self.assertEqual(out.engine.tolist(),[1200,800,1500,2000])
        self.assertEqual(out.Seats.tolist(),[5,4,7,5])
        self.assertEqual(out.discount.tolist(),[0.05,0.2,0,0.5])
        for c in ["ownership","price","distance","salary","code","unknown","serial"]:
            self.assertEqual(out[c].tolist(),f[c].tolist(),c)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(out.date))
        self.assertTrue(pd.api.types.is_bool_dtype(out.active))
        self.assertTrue(any("Mixed incompatible" in x["rule"] for x in checks))
        self.assertTrue(any("salary" in x["rule"] for x in checks))
        pd.testing.assert_frame_equal(raw,f)
        self.assertIn("Unnamed: 0",automatic(f,{"drop_index":False})[0])
        self.assertEqual(index_candidates(pd.DataFrame({"index":[0,2,3],"id":[0,1,2],"amount":[0,1,2]})),[])

    def test_quality_and_outliers(self):
        f=pd.DataFrame({"price_in_rupees":["₹10","₹11","₹12","₹13","₹1000"],"Unnamed: 0":range(5)})
        before=assess(f)[0]
        out,log,checks=automatic(f,{})
        self.assertGreater(assess(out)[0],before)
        self.assertTrue(any("post-conversion IQR" in x["rule"] for x in checks))
        self.assertEqual(out.price_in_rupees.max(),1000)
        self.assertEqual(len(out),5)

    def test_loader_long_digits(self):
        f,_=load("x.csv",b"reference,number_text,amount\n123456789012345678,999999999999999999,12\n")
        self.assertEqual(f.reference.iloc[0],"123456789012345678")
        self.assertEqual(f.number_text.iloc[0],"999999999999999999")

    @unittest.skipUnless(os.environ.get("INSIGHTX_TEST_CSV"),"Optional private dataset not bundled")
    def test_uploaded_csv(self):
        path=Path(os.environ["INSIGHTX_TEST_CSV"])
        data=path.read_bytes()
        f,_=load(path.name,data)
        copy=f.copy(deep=True)
        d,log,checks=automatic(f,{"tokens":True})
        self.assertEqual(f.shape,(5512,10))
        self.assertEqual(d.shape,(5512,9))
        for c in ["car_prices_in_rupee","kms_driven","engine","Seats"]:
            self.assertTrue(pd.api.types.is_numeric_dtype(d[c]),c)
            self.assertFalse(d[c].isna().any(),c)
        # Independent checks of every row against source values.
        from decimal import Decimal
        for old,new in zip(f.car_prices_in_rupee,d.car_prices_in_rupee):
            t=old.replace(",","").strip().lower()
            factor=100000 if t.endswith("lakh") else 10000000 if t.endswith("crore") else 1
            value=Decimal(re.sub(r"\s*(lakh|crore)$","",t))*factor
            self.assertEqual(value,Decimal(int(new)))
        for c in ["kms_driven","engine","Seats"]:
            expected=f[c].str.replace(",","",regex=False).str.extract(r"^(\d+)")[0].astype("int64")
            self.assertEqual(expected.tolist(),d[c].tolist())
        for c in ["car_name","fuel_type","transmission","ownership","manufacture"]:
            self.assertEqual(d[c].tolist(),f[c].tolist())
        self.assertEqual(int(d.duplicated().sum()),76)
        self.assertEqual(assess(f)[0],90)
        self.assertAlmostEqual(assess(d)[0],99.74)
        for c,n in [("car_prices_in_rupee",678),("kms_driven",111),("engine",66)]:
            self.assertTrue(any(x["rule"].startswith(c+": post-conversion IQR") and x["issues"]==n for x in checks))
        # Confirm export can be loaded again with numeric measures.
        back,_=load("export.csv",safe_csv(d))
        self.assertEqual(back.shape,d.shape)
        self.assertEqual(back.car_prices_in_rupee.tolist(),d.car_prices_in_rupee.tolist())
        pd.testing.assert_frame_equal(copy,f)
        self.assertEqual(path.read_bytes(),data)

    @unittest.skipUnless(os.environ.get("INSIGHTX_TEST_CSV"),"Optional private dataset not bundled")
    def test_uploaded_csv_ui(self):
        from streamlit.testing.v1 import AppTest
        from insightx.data import Dataset
        path=Path(os.environ["INSIGHTX_TEST_CSV"])
        raw=path.read_bytes()
        f,meta=load(path.name,raw)
        a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
        a.session_state["datasets"]={path.name:Dataset(path.name,raw,f,meta)}
        a.run()
        a.radio(key="navigation").set_value("Cleaning studio").run()
        next(b for b in a.button if b.label=="Run cleaning preview").click().run()
        self.assertFalse(a.exception)
        next(b for b in a.button if b.label=="Commit reviewed changes").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.session_state["datasets"][path.name].current.shape,(5512,9))
        for page in ["Data quality","Analytics & BI","Prediction lab","AI chatbot","AI BI agent","Reports"]:
            a.radio(key="navigation").set_value(page).run()
            self.assertFalse(a.exception,page)
        a.radio(key="navigation").set_value("Cleaning studio").run()
        next(b for b in a.button if b.label=="Undo last commit").click().run()
        pd.testing.assert_frame_equal(a.session_state["datasets"][path.name].current,f)

if __name__=="__main__":
    unittest.main()
