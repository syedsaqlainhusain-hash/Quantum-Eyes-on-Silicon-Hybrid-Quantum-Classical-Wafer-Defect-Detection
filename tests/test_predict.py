import json

import numpy as np
import pytest

from predict import MODEL_FILE, predict, read_map
from wafer.tasks import ROOT

DEMO = ROOT / "ui" / "data" / "demo.json"
pytestmark = pytest.mark.skipif(not (MODEL_FILE.exists() and DEMO.exists()), reason="run scripts/export_ui.py first")


def test_matches_exported_predictions():
    model = json.loads(MODEL_FILE.read_text())
    for w in json.loads(DEMO.read_text())["wafers"][::9]:
        grid = np.array([list(map(int, r)) for r in w["map"]])
        out = predict(grid, model)
        assert abs(out["defect_probability"] - w["detection"][1]) < 1e-3
        assert np.allclose(list(out["defect_type_probabilities"].values()), w["determination"], atol=1e-3)


def test_reads_csv_text_and_json(tmp_path):
    rows = ["0111110", "1122111", "0111110"]
    (tmp_path / "a.csv").write_text("\n".join(",".join(r) for r in rows))
    (tmp_path / "b.txt").write_text("\n".join(rows))
    (tmp_path / "c.json").write_text(json.dumps({"map": rows}))
    grids = [read_map(tmp_path / n) for n in ("a.csv", "b.txt", "c.json")]
    assert all((g == grids[0]).all() for g in grids) and grids[0].shape == (3, 7)


def test_rejects_bad_values(tmp_path):
    (tmp_path / "bad.txt").write_text("0130\n0110")
    with pytest.raises(ValueError):
        read_map(tmp_path / "bad.txt")
