from pathlib import Path
import csv

def test_initial_matrix():
    root = Path(__file__).resolve().parents[1]
    with (root / "data/p1.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == [f"A{i}" for i in range(1, 6)]
    assert list(rows[0]) == ["id", "Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]
