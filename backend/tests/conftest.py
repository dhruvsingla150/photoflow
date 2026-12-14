"""Shared pytest fixtures for PhotoFlow backend tests."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

TEST_DATA_ROOT = Path(tempfile.mkdtemp(prefix="photoflow_pytest_"))
os.environ["PHOTOFLOW_DATA_DIR"] = str(TEST_DATA_ROOT)

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _cleanup_session_dir():
    db.init_db()
    yield
    shutil.rmtree(TEST_DATA_ROOT, ignore_errors=True)


@pytest.fixture()
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def make_image():
    def _make(path: Path, color: tuple[int, int, int] = (180, 90, 60), size: tuple[int, int] = (160, 120), quality: int = 90) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", size, color)
        img.save(path, "JPEG", quality=quality)
        return path

    return _make


@pytest.fixture()
def make_library(tmp_path: Path):
    created_ids: list[int] = []
    pre_people = {int(r["id"]) for r in db.q("SELECT id FROM people")}

    def _create(name: str = "Test Lib", analyze: bool = False) -> tuple[int, Path, Path]:
        root = tmp_path / f"lib_{len(created_ids)}"
        out = tmp_path / f"out_{len(created_ids)}"
        root.mkdir(parents=True, exist_ok=True)
        lib_id = db.ex(
            "INSERT INTO libraries (name, root_path, output_dir, status, settings_json) VALUES (?,?,?,?,?)",
            (name, str(root), str(out), "ready", "{}"),
        )
        created_ids.append(lib_id)
        return lib_id, root, out

    yield _create
    for lid in created_ids:
        db.ex("DELETE FROM libraries WHERE id=?", (lid,))
    for row in db.q("SELECT id FROM people"):
        pid = int(row["id"])
        if pid not in pre_people:
            db.ex("DELETE FROM people WHERE id=?", (pid,))
            shutil.rmtree(Path(os.environ["PHOTOFLOW_DATA_DIR"]) / "cache" / "refs" / str(pid), ignore_errors=True)
