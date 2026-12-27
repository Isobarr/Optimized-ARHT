import re
import struct
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from arhtmodelviewer import geo, lsr
from arhtmodelviewer.warnings_auto import WarningCenter

PROJ = geo.Lambert(35.2, -97.6)
X, Y = (float(np.ravel(v)[0]) for v in PROJ.fwd(np.array([35.30]), np.array([-97.55])))      # southwest of Moore, OK


def run_with_reports():
    tor = {"tid": 1, "reports": [{"id": 1, "t": 600.0, "x": X + 3000, "y": Y - 2000, "tx": X, "ty": Y, "who": "Storm chaser",
                                  "name": "Jake Moreno", "desc": "cone tornado producing possible EF2 damage", "off_mi": 2.2,
                                  "toward": "northwest", "town": "Moore, OK"}]}
    storm = [{"id": 2, "kind": "hail", "hail": 1.75, "t": 700.0, "x": X + 9000, "y": Y + 4000, "who": "Trained spotter",
              "name": "Dana Ng", "desc": "golf ball size hail (1.75 in)", "town": "Norman, OK"},
             {"id": 3, "kind": "funnel", "t": 650.0, "x": X - 4000, "y": Y + 1000, "who": "Storm chaser", "name": "Cole Hale",
              "desc": "funnel cloud, not on the ground", "town": "Moore, OK"}]
    sim = SimpleNamespace(proj=PROJ, start_ms=1779300000000.0, engine=SimpleNamespace(t=800.0, note=lambda *a: None),
                          settings={"seed": 1}, reports=SimpleNamespace(to_json=lambda: [tor], storm_json=lambda: storm))
    sim.warnings = WarningCenter(sim)
    return sim


class LocalStormReportTests(unittest.TestCase):
    def test_every_report_is_an_icon_with_an_lsr_hover(self):
        text = lsr.placefile(run_with_reports(), "http://host/poll/report-tiles-2.png")
        self.assertIn('IconFile: 1, 32, 32, 16, 16, "http://host/poll/report-tiles-2.png"', text)
        icons = re.findall(r'^Icon: 0,0,000,1,(\d+),"([^"]*)"$', text, re.M)
        self.assertEqual([i for i, _ in icons], ["1", "2", "7"])                 # oldest first: tornado, funnel, hail
        tor = icons[0][1]
        for part in ("TORNADO  1:10 PM CDT", "5 miles southwest of Moore", "Cleveland County, OK", "Source: Storm chaser (Jake Moreno)",
                     "Cone tornado producing possible EF2 damage. Tornado 2.2 mi northwest of the reporter."):
            self.assertIn(part, tor)
        self.assertIn("HAIL", icons[2][1])
        self.assertIn('Text: 0, -9, 1, "1.75"', text)               # the size in the tile's foot
        self.assertEqual(text.count("\nEnd:"), 3)

    def test_every_text_uses_a_font_the_file_defines(self):
        """GR2Analyst rejects the whole placefile otherwise (its line in the placefile manager goes red)."""
        from arhtmodelviewer.survey import Survey
        s = Survey.__new__(Survey)
        s.run_id, s.rows = "x", [dict(name="T1", ef=2, wind_mph=120, miles=3.0, start_utc="18:10Z", path=[(35.2, -97.6), (35.3, -97.5)])]
        s.segments = lambda r: [(2, r["path"])]
        for text in (lsr.placefile(run_with_reports(), "http://host/i.png"), s.placefile()):
            used = {m[1] for m in re.finditer(r"^Text: [^,]+,[^,]+, *(\d+),", text, re.M)}
            self.assertTrue(used)
            self.assertLessEqual(used, set(re.findall(r"^Font: (\d+),", text, re.M)))

    def test_icon_sheet_and_the_polling_feed(self):
        sheet = lsr.icon_sheet()
        self.assertEqual(sheet[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", sheet[16:24]), (lsr.SHEET_ICONS * lsr.ICON, lsr.ICON))
        from arhtmodelviewer import server
        http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=lambda: http.serve_forever(poll_interval=.01), daemon=True)
        with patch.object(server.APP, "sim", run_with_reports()):
            thread.start()
            try:
                base = f"http://127.0.0.1:{http.server_port}/poll/"
                with urllib.request.urlopen(base + "reports.txt", timeout=5) as r:
                    text = r.read().decode()
                self.assertIn(f"/poll/report-tiles-2.png", text)
                self.assertEqual(text.count("Icon: "), 3)
                with urllib.request.urlopen(base + "report-tiles-2.png", timeout=5) as r:
                    self.assertEqual(r.read(), sheet)
            finally:
                http.shutdown(); http.server_close(); thread.join(2)

    def test_no_run_gives_a_valid_empty_file(self):
        text = lsr.placefile(None, "http://host/poll/report-tiles-2.png")
        self.assertIn("Title: Storm Reports", text)
        self.assertNotIn("Icon:", text)


if __name__ == "__main__":
    unittest.main()
