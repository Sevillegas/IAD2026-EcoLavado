import shutil

import pytest

from ecolavado.data import ROOT
from ecolavado.p1_outputs import generate_app_mockup


def _copy(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    shutil.copytree(ROOT / "outputs", tmp_path / "outputs")


def test_mockup_is_generated(tmp_path):
    _copy(tmp_path)
    (tmp_path / "outputs/p1/app_mockup.png").unlink(missing_ok=True)
    generate_app_mockup(tmp_path)
    png = tmp_path / "outputs/p1/app_mockup.png"
    assert png.exists() and png.stat().st_size > 10_000


def test_mockup_requires_results(tmp_path):
    _copy(tmp_path)
    (tmp_path / "outputs/p4/wins.csv").unlink()
    with pytest.raises(FileNotFoundError):
        generate_app_mockup(tmp_path)
