import unittest
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from insightx.data import demo
from insightx.intelligence import automatic, assess


class GlassTests(unittest.TestCase):
    def test_automatic(self):
        f = pd.DataFrame(
            dict(
                order_id=["0001", "0002", "0003", "0003"],
                city=["Pune", " pune ", "Pune", "Pune"],
                quantity=["1", "2", "3", "3"],
                discount=["5%", "10%", "20%", "20%"],
                unit_price=["₹100", "invalid", "₹200", "₹200"],
                order_date=["2025-02-30", "2025-02-05", "2025-02-06", "2025-02-06"],
                delivery_date=["2025-03-01", "2025-02-04", "2025-02-10", "2025-02-10"],
            )
        )
        copy = f.copy(deep=True)
        x, log, checks = automatic(f, {"tokens": True})
        self.assertEqual(len(x), 3)
        self.assertEqual(x.city.nunique(), 1)
        self.assertEqual(x.order_id.iloc[0], "0001")
        self.assertAlmostEqual(x.discount.iloc[1], 0.1)
        self.assertEqual(x.unit_price.iloc[1], "invalid")
        self.assertTrue(any("before" in t["rule"] for t in checks))
        self.assertEqual(
            set(int(r["step"].split(".")[0]) for r in log), set(range(1, 11))
        )
        pd.testing.assert_frame_equal(f, copy)

    def test_score(self):
        f = pd.DataFrame(
            dict(age=[34, 145], review_score=[6, 4], city=["Nagpur", " Nagpur "])
        )
        score, tab, errors = assess(f)
        self.assertLess(score, 100)
        self.assertEqual(tab.loc[tab.dimension == "Validity", "issues"].iloc[0], 2)
        self.assertEqual(assess(pd.DataFrame({"x": [1, 2, 3]}))[0], 100)

    def test_fill_opt_in(self):
        ds = demo()
        x, _, _ = automatic(ds.raw, {"fill": False})
        y, _, _ = automatic(ds.raw, {"fill": True})
        self.assertTrue(x.unit_price.isna().any())
        self.assertFalse(y.unit_price.isna().any())
        self.assertEqual(y.units.max(), 200)
        self.assertEqual(len(y), 720)

    def test_manual_and_themes(self):
        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
        ).run()

        def click(label):
            next(b for b in a.button if b.label == label).click().run()

        click("Explore sample sales")
        a.radio(key="navigation").set_value("Cleaning studio").run()
        a.radio(key="mode").set_value("Manual").run()
        self.assertFalse(a.exception)
        next(
            c for c in a.checkbox if c.label == "Remove exact duplicate rows"
        ).check().run()
        click("Run cleaning preview")
        self.assertFalse(a.exception)
        click("Commit reviewed changes")
        self.assertEqual(
            len(a.session_state["datasets"]["Demo sales (synthetic)"].current), 720
        )
        click("Undo last commit")
        self.assertEqual(
            len(a.session_state["datasets"]["Demo sales (synthetic)"].current), 723
        )
        a.radio(key="navigation").set_value("Analytics & BI").run()
        self.assertEqual(a.selectbox(key="palette").value,"Lavender Mist")
        for name in ["Lavender Mist","Sky Glass","Peach & Sage","Cosmic Violet", "Sunset Coral", "Aurora Mint"]:
            a.selectbox(key="palette").select(name).run()
            self.assertFalse(a.exception)
            self.assertEqual(len(a.get("plotly_chart")), 4)
        a.toggle(key="more_charts").set_value(True).run()
        self.assertFalse(a.exception)
