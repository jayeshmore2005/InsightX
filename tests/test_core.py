import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from insightx.data import load, sources, demo, safe_csv
from insightx.cleaning import clean, quality, parse_measure, protected
from insightx.analytics import query, local_plan, investigate, monthly
from insightx.ai import ask, ai_investigate
from insightx.prediction import train, forecast, segment
from insightx.reporting import pdf_report
from insightx.workspace import pack, unpack


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.ds = demo()

    def test_csv_identifier_and_quality(self):
        df, m = load(
            "sample.csv",
            b"customer_id,ref,amount,city\n00123,0008,20,NA\n00456,0009,30,\n",
        )
        self.assertEqual(df.customer_id.iloc[0], "00123")
        self.assertTrue(protected(df, "ref"))
        self.assertEqual(quality(df)["missing"], 2)

    def test_delimiter_and_json(self):
        df, meta = load("test.tsv", b"id\tamount\n0001\t5\n0002\t6")
        self.assertEqual(df.amount.sum(), 11)
        df, _ = load(
            "sample.json", b'[{"code":"001","amount":2},{"code":"002","amount":3}]'
        )
        self.assertEqual(df.code.iloc[0], "001")

    def test_excel_sheets(self):
        b = io.BytesIO()
        with pd.ExcelWriter(b, engine="openpyxl") as w:
            pd.DataFrame({"id": ["001"], "x": [2]}).to_excel(
                w, sheet_name="A", index=False
            )
            pd.DataFrame({"id": ["009"], "x": [3]}).to_excel(
                w, sheet_name="B", index=False
            )
        self.assertEqual(sources("x.xlsx", b.getvalue()), ["A", "B"])
        f, _ = load("x.xlsx", b.getvalue(), "B")
        self.assertEqual(f.id.iloc[0], "009")

    def test_parquet(self):
        b = io.BytesIO()
        pd.DataFrame({"id": ["007"], "amount": [5]}).to_parquet(b)
        f, _ = load("x.parquet", b.getvalue())
        self.assertEqual(f.id.iloc[0], "007")

    def test_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.db"
            with sqlite3.connect(p) as c:
                c.execute("create table sales (id text, amount real)")
                c.execute("insert into sales values ('001', 8)")
            raw = p.read_bytes()
        self.assertEqual(sources("x.db", raw), ["sales"])
        f, _ = load("x.db", raw, "sales")
        self.assertEqual(f.id.iloc[0], "001")

    def test_cleaning_immutable(self):
        raw = self.ds.raw.copy(deep=True)
        out, log, _ = clean(
            raw,
            {
                "normalize": True,
                "auto_infer": True,
                "numeric_fill": "Median",
                "text_fill": "Mode",
                "exact_duplicates": True,
                "outlier_cols": ["units"],
                "outlier_action": "Flag",
            },
        )
        self.assertEqual(quality(out)["missing"], 0)
        self.assertEqual(len(out), 720)
        self.assertEqual(len({str(r["step"]).split(".")[0] for r in log}), 10)
        self.ds.commit(out, log)
        self.ds.undo()
        pd.testing.assert_frame_equal(self.ds.current, raw)
        pd.testing.assert_frame_equal(self.ds.raw, raw)

    def test_parse_failures_and_units(self):
        s = pd.Series(["₹1,20,000", "₹500", "USD 5"])
        p = parse_measure(s, "INR")
        self.assertEqual(p.iloc[0], 120000)
        self.assertTrue(pd.isna(p.iloc[2]))
        f = pd.DataFrame({"price": ["5", "invalid"], "code": ["001", "002"]})
        o, _, _ = clean(f, {"numeric_parse": {"price": "Plain", "code": "Plain"}})
        self.assertEqual(o.price.iloc[1], "invalid")
        self.assertEqual(o.code.iloc[0], "001")

    def test_key_dedup_does_not_merge_missing(self):
        f = pd.DataFrame({"id": ["001", "001", "", ""], "v": [1, 2, 3, 4]})
        o, _, _ = clean(f, {"key_duplicates": ["id"]})
        self.assertEqual(len(o), 3)

    def test_domain_bounds(self):
        f = pd.DataFrame({"amount": [1, 5, 15]})
        o, _, _ = clean(
            f,
            {
                "outlier_cols": ["amount"],
                "outlier_method": "Domain",
                "bounds": {"amount": (0, 10)},
                "outlier_action": "Cap",
            },
        )
        self.assertEqual(o.amount.max(), 10)

    def test_queries(self):
        f = self.ds.raw
        p, r = ask(f, "total revenue in 2025")
        n = pd.to_datetime(f.date).dt.year.eq(2025)
        self.assertAlmostEqual(r["value"], f.loc[n, "revenue"].sum())
        self.assertAlmostEqual(
            query(
                f, {"op": "group", "column": "revenue", "group": "region", "agg": "sum"}
            )["table"].result.sum(),
            f.revenue.sum(),
        )
        with self.assertRaises(ValueError):
            query(f, {"op": "exec", "code": "x"})
        with self.assertRaises(ValueError):
            local_plan("total revenue in West", f)

    def test_mock_ai(self):
        f = self.ds.raw
        with patch(
            "insightx.ai.gemini", return_value={"op": "sum", "column": "revenue"}
        ):
            _, r = ask(f, "made up query", "fake", "gemini-test", True)
            self.assertAlmostEqual(r["value"], f.revenue.sum())
        with patch(
            "insightx.ai.gemini",
            return_value={"queries": [{"op": "rows"}, {"op": "exec"}]},
        ):
            r = ai_investigate(f, "revenue", "region", "date", "test", "fake")
            self.assertTrue(any("rejected" in x for x in r["findings"]))

    def test_agent_and_forecast(self):
        f = self.ds.raw
        r = investigate(f, "revenue", "region", "date")
        self.assertIn("Segment ranking", r["tables"])
        self.assertIn("Monthly trend", r["tables"])
        fc = forecast(f, "date", "revenue", 3)
        self.assertEqual(len(fc["forecast"]), 3)
        self.assertEqual(len(fc["scores"]), 2)

    def test_supervised_and_cluster(self):
        f = self.ds.raw
        r = train(f, "revenue", ["units", "category"], "Regression")
        self.assertEqual(len(r["scores"]), 3)
        self.assertEqual(len(r["predictions"]), r["testing"])
        r = train(f, "returned", ["units", "category"], "Classification")
        self.assertEqual(r["confusion"].values.sum(), r["testing"])
        o, c, label = segment(f, ["units", "revenue"], 3)
        self.assertEqual(o[label].nunique(), 3)

    def test_workspace_roundtrip(self):
        out, log, _ = clean(
            self.ds.raw,
            {"normalize": True, "auto_infer": True, "exact_duplicates": True},
        )
        self.ds.commit(out, log)
        restored = unpack(pack(self.ds))
        pd.testing.assert_frame_equal(restored.raw, self.ds.raw)
        pd.testing.assert_frame_equal(restored.current, self.ds.current)
        self.assertEqual(restored.raw_bytes, self.ds.raw_bytes)

    def test_export(self):
        b = safe_csv(pd.DataFrame({"=danger": ["=1+1", "normal"]}))
        self.assertIn("'=1+1", b.decode("utf-8-sig"))
        self.assertIn("'=danger", b.decode("utf-8-sig"))
        self.assertTrue(
            pdf_report("# Test\n## Report\nBody & data").startswith(b"%PDF")
        )


if __name__ == "__main__":
    unittest.main()
