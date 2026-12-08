import io
from pathlib import Path

import cv2
import pytest

from app import app


@pytest.fixture
def client():
    return app.test_client()


def analyze(client, **form):
    return client.post("/api/analyze", data=form, content_type="multipart/form-data")


@pytest.mark.parametrize("preset, grade", [("cell0004", "Grade A"), ("cell0002", "Grade B"), ("cell0513", "Grade C")])
def test_bundled_samples_get_the_grade_shown_in_the_report(client, preset, grade):
    data = analyze(client, preset=preset).get_json()
    assert data["metrics"]["status_grade"].startswith(grade)
    assert data["metrics"]["active_pixels"] > 0
    assert len(data["stages"]) == 5


def test_empty_upload_returns_json_400(client):
    resp = analyze(client, image=(io.BytesIO(b""), "x.png"))
    assert resp.status_code == 400 and "error" in resp.get_json()


def test_non_image_upload_returns_json_400(client):
    resp = analyze(client, image=(io.BytesIO(b"not an image"), "x.png"))
    assert resp.status_code == 400 and "error" in resp.get_json()


def test_oversized_upload_returns_json_413(client):
    resp = analyze(client, image=(io.BytesIO(b"0" * (11 * 1024 * 1024)), "big.png"))
    assert resp.status_code == 413 and "error" in resp.get_json()


def test_high_resolution_upload_matches_native_result(client):
    gray = cv2.imread(str(Path(__file__).parent / "samples/cell0513.png"), cv2.IMREAD_GRAYSCALE)
    big = cv2.resize(gray, (1200, 1200), interpolation=cv2.INTER_CUBIC)
    png = cv2.imencode(".png", big)[1].tobytes()
    native = analyze(client, preset="cell0513").get_json()["metrics"]
    upscaled = analyze(client, image=(io.BytesIO(png), "big.png")).get_json()["metrics"]
    assert upscaled["status_grade"] == native["status_grade"]
    assert abs(upscaled["dar_percent"] - native["dar_percent"]) < 1.0
