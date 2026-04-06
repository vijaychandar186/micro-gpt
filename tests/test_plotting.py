import pathlib
import tempfile
import unittest

from src.microgpt.plotting import HtmlLossPlotter, LossPlotter


class TestPlotting(unittest.TestCase):
    def test_disabled_plotter(self):
        plotter = LossPlotter(enabled=False)
        self.assertFalse(plotter.available)
        plotter.update(1, 3.0)
        plotter.close()

    def test_file_snapshot_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "loss.png"
            plotter = LossPlotter(
                enabled=True,
                show_window=False,
                output_path=str(out),
                update_every=1,
            )
            if not plotter.available:
                self.skipTest("matplotlib unavailable in test environment")
            plotter.update(1, 3.0)
            plotter.update(2, 2.5)
            plotter.close()
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)

    def test_html_plot_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "loss.html"
            data = pathlib.Path(tmp) / "loss.data.json"
            plotter = HtmlLossPlotter(
                enabled=True,
                output_path=str(out),
                update_every=1,
                refresh_seconds=1,
            )
            plotter.update(1, 3.0)
            plotter.update(2, 2.5)
            plotter.close()
            self.assertTrue(out.exists())
            html = out.read_text(encoding="utf-8")
            self.assertIn("<canvas id=\"lossChart\"", html)
            self.assertIn("loss_plot.js", html)
            self.assertIn("loss_plot.css", html)
            self.assertIn("data-loss-url=\"loss.data.json\"", html)
            self.assertTrue(data.exists())
            json_text = data.read_text(encoding="utf-8")
            self.assertIn("\"latest_loss\": 2.5", json_text)


if __name__ == "__main__":
    unittest.main()
