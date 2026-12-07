import importlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.components.chart_studio import build_chart_panels
from dashboard.components.eda_gallery import load_plotly_figure
from dashboard.components.plotly_helpers import bar_chart
from dashboard.theme.cyberpunk import BRAND


class DashboardChartTests(unittest.TestCase):
    def test_chart_studio_builds_sixteen_types_with_full_population_pie_counts(self):
        rng = np.random.default_rng(42)
        families = ["benign", "ddos", "botnet"]
        rows = []
        for index, family in enumerate(families):
            x_values = rng.normal(index, 1, 40)
            rows.extend(
                {
                    "family": family,
                    "feature": value,
                    "x": value,
                    "y": value * 0.5 + rng.normal(0, 0.2),
                    "z": rng.normal(index, 1),
                }
                for value in x_values
            )
        balanced_sample = pd.DataFrame(rows)
        population_sample = balanced_sample.sample(n=90, random_state=5)
        family_counts = pd.DataFrame(
            {"family": families, "count": [1000, 200, 50]}
        )

        panels = build_chart_panels(
            balanced_sample,
            population_sample,
            family_counts,
            "feature",
            "x",
            "y",
            "z",
            ["feature", "x", "y", "z"],
        )
        panel_by_key = {panel.key: panel for panel in panels}

        self.assertEqual(len(panels), 16)
        self.assertEqual(panel_by_key["pie"].figure.data[0].hole, 0)
        self.assertEqual(panel_by_key["donut"].figure.data[0].hole, 0.58)
        self.assertEqual(
            sum(panel_by_key["pie"].figure.data[0].values),
            1250,
        )
        self.assertEqual(len(panel_by_key["correlation"].figure.data), 1)

        constant_x = balanced_sample.assign(x=1.0)
        constant_panels = build_chart_panels(
            constant_x,
            population_sample.assign(x=1.0),
            family_counts,
            "feature",
            "x",
            "y",
            "z",
            ["feature", "x", "y", "z"],
        )
        trend = next(panel for panel in constant_panels if panel.key == "trend")
        self.assertIn(
            "at least two distinct X values",
            trend.figure.layout.annotations[0].text,
        )

    def test_horizontal_bar_chart_uses_categories_for_colours_and_values_for_labels(self):
        fig = bar_chart(
            [
                {"family": "benign", "count": 10},
                {"family": "ddos", "count": 2},
            ],
            x="count",
            y="family",
            horizontal=True,
            colour_map={"benign": "#21805A", "ddos": "#B42318"},
            show_values=True,
        )

        trace = fig.data[0]
        self.assertEqual(trace.orientation, "h")
        self.assertEqual(list(trace.y), ["benign", "ddos"])
        self.assertEqual(list(trace.x), [10, 2])
        self.assertEqual(list(trace.marker.color), ["#21805A", "#B42318"])
        self.assertEqual(list(trace.text), ["10", "2"])

    def test_saved_eda_figure_json_loads_as_an_interactive_plotly_figure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "figure.json"
            path.write_text(
                go.Figure(
                    go.Scatter(x=[1, 2], y=[2, 1], mode="lines", name="benign")
                ).to_json(),
                encoding="utf-8",
            )

            figure = load_plotly_figure(path)

        self.assertEqual(len(figure.data), 1)
        self.assertEqual(list(figure.data[0].x), [1, 2])
        self.assertEqual(figure.data[0].line.color, BRAND.family_color("benign"))

    def test_distribution_summary_reports_skew_direction_and_small_samples(self):
        page = importlib.import_module("dashboard.pages.03_Univariate_Bivariate")
        right_skewed = page._summarize_values([0] * 99 + [100])
        left_skewed = page._summarize_values([0] * 99 + [-100])
        small_sample = page._summarize_values([1, 2, 3, 4, 5])

        self.assertEqual(right_skewed["shape"], "Right-skewed")
        self.assertGreater(right_skewed["skewness"], 0)
        self.assertEqual(left_skewed["shape"], "Left-skewed")
        self.assertLess(left_skewed["skewness"], 0)
        self.assertEqual(small_sample["shape"], "Small sample")
