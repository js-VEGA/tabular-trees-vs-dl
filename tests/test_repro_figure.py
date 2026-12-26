"""그림에 들어가는 값이 집계 CSV와 같은지 확인한다. 수치는 손으로 만든 예시다."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.repro_figure import draw, panels

TABLE = pd.DataFrame({"트리-FT_base": [0.01, -0.02], "하락_트리": [0.05, 0.1],
                      "하락_FT-Transformer": [0.02, 0.03], "하락_MLP": [0.0, 0.01]},
                     index=pd.Index(["d1", "d2"], name="dataset"))
VERDICT = pd.Series({"기본": "재현하지 못함", "회전": "트리가 회전에 더 약한 방향 재현"})


class FigureTest(unittest.TestCase):
    def test_values_are_the_table_in_percentage_points(self):
        diff, drop = panels(TABLE)
        self.assertEqual(diff.round(9).to_dict(), {"d1": 1.0, "d2": -2.0})
        self.assertEqual(drop.loc["d2"].round(9).to_dict(), {"트리": 10.0, "FT-Transformer": 3.0, "MLP": 1.0})

    def test_missing_value_is_an_error_not_an_empty_bar(self):
        with self.assertRaises(ValueError):
            panels(TABLE.assign(하락_MLP=[0.0, None]))

    def test_titles_carry_both_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "figures" / "main.png"
            fig = draw(TABLE, VERDICT, path)
            self.assertTrue(path.stat().st_size > 0)
        titles = " ".join(ax.get_title(loc="left") for ax in fig.axes)
        for verdict in VERDICT:
            self.assertIn(verdict, titles)


if __name__ == "__main__":
    unittest.main()
