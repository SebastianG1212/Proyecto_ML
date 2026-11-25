import json
import shutil
from pathlib import Path

import pytest

from quito_scraper.common import ROOT, config
from quito_scraper.storage import connect

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def project(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    c = config(tmp_path)
    c["scraping"].update(request_interval=0.001, minimum_interval=0, concurrency=1)
    db = connect(c, True)
    yield c, db
    db.close()


@pytest.fixture
def real_html():
    manifest = json.loads((FIX / "origins.json").read_text("utf-8"))
    return {k: (v["url"], (FIX / k).read_bytes()) for k, v in manifest.items()}
