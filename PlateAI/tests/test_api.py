from io import BytesIO
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app
from backend.app import services
from backend.app.ai_pipeline import PipelineItem, cv2
import numpy as np


def image_bytes() -> bytes:
    image = Image.new("RGB", (800, 450), "#4a4a4a")
    draw = ImageDraw.Draw(image)
    draw.rectangle((270, 270, 570, 365), fill="white", outline="black", width=6)
    draw.text((330, 305), "30G12345", fill="black")
    stream = BytesIO()
    image.save(stream, format="JPEG")
    return stream.getvalue()


def test_login_upload_history_and_evaluation():
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"username": "admin", "password": "Admin@123"})
        assert login.status_code == 200
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        upload = client.post(
            "/api/v1/jobs/images",
            headers=headers,
            files=[("files", ("sample.jpg", image_bytes(), "image/jpeg"))],
        )
        assert upload.status_code == 200, upload.text
        assert upload.json()["items"][0]["job"]["status"] == "completed"

        repeated_upload = client.post(
            "/api/v1/jobs/images",
            headers=headers,
            files=[("files", ("sample.jpg", image_bytes(), "image/jpeg"))],
        )
        assert repeated_upload.status_code == 200, repeated_upload.text
        assert repeated_upload.json()["items"][0]["job"]["status"] == "completed"

        result_id = upload.json()["items"][0]["results"][0]["id"]
        review = client.post(
            f"/api/v1/results/{result_id}/reviews",
            headers=headers,
            json={"status": "confirmed", "reason": "training label verified"},
        )
        assert review.status_code == 200, review.text

        bbox_revision = client.post(
            f"/api/v1/results/{result_id}/bbox-revisions",
            headers=headers,
            json={"x": 280, "y": 280, "width": 280, "height": 80, "reason": "verified training box", "row_version": review.json()["row_version"]},
        )
        assert bbox_revision.status_code == 200, bbox_revision.text
        assert bbox_revision.json()["bbox"] == {"x": 280, "y": 280, "width": 280, "height": 80}
        result_detail = client.get(f"/api/v1/results/{result_id}", headers=headers)
        assert result_detail.status_code == 200
        assert len(result_detail.json()["bbox_revisions"]) == 1

        training_status = client.get("/api/v1/training/status", headers=headers)
        assert training_status.status_code == 200
        assert training_status.json()["runtime"]["mode"] in {"onnx", "opencv_fallback"}
        assert training_status.json()["dataset"]["reviewed_samples"] >= 1

        dataset = client.get("/api/v1/training/dataset", headers=headers)
        assert dataset.status_code == 200, dataset.text
        with zipfile.ZipFile(BytesIO(dataset.content)) as archive:
            assert "dataset.yaml" in archive.namelist()
            assert "manifest.json" in archive.namelist()
            labels = [name for name in archive.namelist() if name.startswith("labels/train/")]
            assert labels
            assert any("0 0.525000 0.711111 0.350000 0.177778" in archive.read(name).decode().splitlines() for name in labels)

        history = client.get("/api/v1/results", headers=headers)
        assert history.status_code == 200
        assert history.json()["total"] >= 1

        evaluation = client.post(
            "/api/v1/evaluations",
            headers=headers,
            json={"name": "smoke", "pairs": [{"expected": "30G12345", "predicted": "30G12345", "condition": "clear"}]},
        )
        assert evaluation.status_code == 200
        assert evaluation.json()["exact_match_rate"] == 1.0


def test_only_winning_recognition_is_persisted(monkeypatch):
    def candidates(source, crop_dir, threshold):
        crop_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for plate, detector, ocr in (("30G12345", .97, .51), ("29A67890", .86, .91), ("51F99999", .68, .99)):
            crop = crop_dir / f"{plate}.jpg"
            crop.write_bytes(image_bytes())
            items.append(PipelineItem((1, 2, 3, 4), detector, str(crop), plate, plate, ocr,
                                      "white", "one_line", 0.8, "test", "test", 1))
        return items

    monkeypatch.setattr(services, "run_pipeline", candidates)
    monkeypatch.setattr(services, "run_pipeline_image", lambda image, crops, threshold, cache: candidates(None, crops, threshold))

    class FakeCapture:
        def __init__(self, path):
            self.position = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 2

        def read(self):
            self.position += 1
            frame = np.tile(np.arange(64) % 2 * 255, (48, 1)).astype("uint8")
            return self.position <= 2, np.repeat(frame[:, :, None], 3, axis=2)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    with TestClient(app) as client:
        token = client.post("/api/v1/auth/login", json={"username": "admin", "password": "Admin@123"}).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        fixtures = [("files", ("test.jpg", image_bytes(), "image/jpeg"))]
        before = client.get("/api/v1/stats/summary", headers=headers).json()["total_results"]
        image = client.post("/api/v1/jobs/images", headers=headers, files=fixtures)
        burst = client.post("/api/v1/jobs/camera-burst", headers=headers, files=fixtures * 3)
        video = client.post("/api/v1/jobs/videos?sample_every_n_frames=1", headers=headers,
                            files={"file": ("test.mp4", b"mock video", "video/mp4")})
        for response in (image, burst, video):
            assert response.status_code == 200, response.text
        groups = [image.json()["items"][0]["results"], burst.json()["results"], video.json()["results"]]
        for results in groups:
            assert [item["plate_final"] for item in results] == ["29A67890"]
            result = results[0]
            job_id = result["job_id"]
            assert len(client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()["results"]) == 1
            crop_dir = Path(services.settings.storage_dir) / "crops" / job_id
            assert [path.name for path in crop_dir.iterdir()] == ["crop-1.jpg"]
        video_frames = Path(services.settings.storage_dir) / "frames" / groups[-1][0]["job_id"]
        assert len(list(video_frames.iterdir())) == 1
        assert client.get("/api/v1/stats/summary", headers=headers).json()["total_results"] == before + 3


def test_video_budget_samples_the_end_of_the_file(monkeypatch):
    sampled = []

    class Capture:
        def __init__(self, path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 100

        def read(self):
            if self.index >= 100:
                return False, None
            gray = np.tile(np.arange(64) % 2 * 255, (48, 1)).astype("uint8")
            frame = np.repeat(gray[:, :, None], 3, axis=2)
            frame[0, 0] = self.index
            self.index += 1
            return True, frame

        def release(self):
            pass

    def pipeline(image, crop_dir, threshold, cache):
        index = image.getpixel((0, 0))[0]
        sampled.append(index)
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop = crop_dir / "candidate.jpg"
        crop.write_bytes(image_bytes())
        return [PipelineItem((0, 0, 10, 10), .6 + index / 500, str(crop), "30A12345",
                             "30A12345", .99, "white", "one_line", .8, "test", "test", 1)]

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(services, "run_pipeline_image", pipeline)
    with TestClient(app) as client:
        token = client.post("/api/v1/auth/login", json={"username": "admin", "password": "Admin@123"}).json()["access_token"]
        response = client.post("/api/v1/jobs/videos?sample_every_n_frames=5&max_sampled_frames=10",
                               headers={"Authorization": f"Bearer {token}"},
                               files={"file": ("budget.mp4", b"fake", "video/mp4")})
    assert response.status_code == 200, response.text
    assert sampled == list(range(0, 100, 10))
    assert response.json()["results"][0]["frame_index"] == 90

