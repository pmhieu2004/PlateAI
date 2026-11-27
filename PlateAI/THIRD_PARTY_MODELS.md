# Model sources and notices

- Detector: https://huggingface.co/morsetechlab/yolov11-license-plate-detection — AGPL-3.0.
  Static ONNX re-export of the upstream YOLOv11n weights for OpenCV compatibility.
- OCR: https://huggingface.co/anhone3/LiteALPR — AGPL-3.0.
  Upstream source code: https://github.com/anhone3/LiteALPR . SVTR26-Tiny CTC ONNX.
- Classifier: PlateAI Real Appearance v3, locally trained by this project.
  Training sources, evaluation scope and data-license limitations: docs/MODEL_CARD.md .
  This package does not assert a new redistribution license for the custom weights or application.

The AGPL-3.0 text accompanying the upstream LiteALPR source is preserved in licenses/AGPL-3.0.txt.
MODEL filenames, versions and SHA256 checksums are recorded in MODELS.json.
Third-party notices do not license all application code under a new license.
Source training scripts are included under training/; training data and checkpoints are excluded.
