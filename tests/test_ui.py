"""Run every page via Streamlit's server-side test harness."""

import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class UITests(unittest.TestCase):
    def test_pages_and_cleaning_agent(self):
        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
        ).run()
        self.assertFalse(a.exception)
        next(b for b in a.button if b.label == "Load synthetic demo").click().run()
        self.assertFalse(a.exception)
        pages = [
            "Overview",
            "Data workspace",
            "Cleaning studio",
            "Data quality",
            "Analytics & BI",
            "Prediction lab",
            "AI chatbot",
            "AI BI agent",
            "Reports",
        ]
        for page in pages:
            a.radio(key="navigation").set_value(page).run()
            self.assertFalse(a.exception, page)
        a.radio(key="navigation").set_value(pages[2]).run()
        next(b for b in a.button if b.label == "Run cleaning preview").click().run()
        self.assertFalse(a.exception)
        next(b for b in a.button if b.label == "Commit reviewed changes").click().run()
        self.assertFalse(a.exception)
        a.radio(key="navigation").set_value(pages[7]).run()
        next(b for b in a.button if b.label == "Run investigation").click().run()
        self.assertFalse(a.exception)
        a.radio(key="navigation").set_value(pages[8]).run()
        next(
            b for b in a.button if b.label == "Prepare Excel quality workbook"
        ).click().run()
        self.assertFalse(a.exception)


if __name__ == "__main__":
    unittest.main()
