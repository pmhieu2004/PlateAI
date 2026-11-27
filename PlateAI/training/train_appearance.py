"""Train a small plate appearance CNN and export a reviewable ONNX candidate.

Synthetic samples are explicitly separated from real evaluation crops. This
script never promotes a checkpoint to the application's active model path.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


APPEARANCES = ["blue_white", "red_white", "yellow_black", "white_black", "white_red_black"]
CLASSES = [f"{appearance}_{layout}" for appearance in APPEARANCES for layout in ("one_line", "two_line")]
PALETTES = [
    ((24, 73, 155), (238, 242, 245)),
    ((158, 22, 39), (239, 243, 239)),
    ((232, 193, 41), (20, 23, 19)),
    ((226, 229, 227), (20, 24, 25)),
    ((230, 234, 233), (19, 24, 25)),
]


class AppearanceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
            nn.Dropout(.15), nn.Linear(64 * 3 * 5, len(CLASSES)),
        )

    def forward(self, image):
        return self.features(image)


def preprocess(image):
    image = image.convert("RGB").resize((160, 96), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def synthetic_sample(label, rng, font_paths):
    appearance, two_line = label // 2, bool(label % 2)
    width, height = (280, 210) if two_line else (460, 130)
    background, foreground = PALETTES[appearance]
    background = tuple(max(0, min(255, c + rng.randint(-25, 25))) for c in background)
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((4, 4, width-5, height-5), radius=7, outline=foreground, width=rng.randint(2, 5))
    if appearance == 1:
        prefix = rng.choice(["AB", "KT", "QA", "TM", "TC", "TH"])
        serial = f"{rng.randrange(10000):04d}"
    elif appearance == 4:
        prefix = f"{rng.randrange(11, 99)}-{rng.randrange(100, 999)}"
        serial = f"{rng.choice(['NG', 'QT'])}-{rng.randrange(1, 99):02d}"
    else:
        code = rng.choice(["CV", "NN"]) if appearance == 3 and rng.random() < .25 else rng.choice("ABCDEFGHKLMNPTVXY")
        prefix = f"{rng.randrange(11, 99)}{code}"
        serial = f"{rng.randrange(100000):05d}"
    rows = [prefix, serial] if two_line else [prefix + "-" + serial]
    font_path = rng.choice(font_paths)
    for index, row in enumerate(rows):
        font_size = 61 if two_line else 68
        font = ImageFont.truetype(font_path, font_size)
        while draw.textbbox((0, 0), row, font=font)[2] > width * .88:
            font_size -= 1
            font = ImageFont.truetype(font_path, font_size)
        bbox = draw.textbbox((0, 0), row, font=font)
        x = (width - bbox[2]) / 2
        y = (height * (index + .5) / len(rows)) - (bbox[3] + bbox[1]) / 2
        draw.text((x, y), row, font=font, fill=foreground, stroke_width=rng.choice([0, 1]))
        if appearance == 4:
            match = re.search(r"NG|QT", row)
            if match:
                offset = draw.textlength(row[:match.start()], font=font)
                draw.text((x + offset, y), match.group(), font=font, fill=(174, 24, 30))
    # Independent lighting, white balance, blur, noise, framing and compression.
    image = image.rotate(rng.uniform(-9, 9), Image.Resampling.BICUBIC, fillcolor=background)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(.45, 1.35))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(.6, 1.3))
    if rng.random() < .6:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.1, 1.5)))
    image = image.resize((160, 96), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    channels = np.array([rng.uniform(.86, 1.12) for _ in range(3)])
    noise_rng = np.random.default_rng(rng.randrange(2**32))
    array = np.clip(array * channels + noise_rng.normal(0, rng.uniform(0, 5), array.shape), 0, 255).astype("uint8")
    image = Image.fromarray(array)
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=rng.randrange(45, 96))
    return Image.open(io.BytesIO(stream.getvalue())).convert("RGB")


def make_split(count, seed, fonts, output, name):
    rng = random.Random(seed)
    images, labels = [], []
    for index in range(count):
        label = index % len(CLASSES)
        image = synthetic_sample(label, rng, fonts)
        if index < 30:
            image.save(output / f"{name}-{index:02d}-{CLASSES[label]}.jpg")
        images.append(preprocess(image))
        labels.append(label)
        if (index + 1) % 500 == 0:
            print(f"Generated {name}: {index + 1}/{count}", flush=True)
    return TensorDataset(torch.tensor(np.stack(images)), torch.tensor(labels))


def evaluate(model, dataset):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    model.eval()
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=64):
            predicted = model(images).argmax(1).numpy()
            np.add.at(matrix, (labels.numpy(), predicted), 1)
    recalls = np.diag(matrix) / np.maximum(1, matrix.sum(1))
    return {"accuracy": float(np.trace(matrix) / matrix.sum()), "macro_recall": float(recalls.mean()),
            "class_recall": dict(zip(CLASSES, recalls.tolist())), "confusion_matrix": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fonts = [str(p) for p in [Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/ARIALNB.TTF")] if p.exists()]
    torch.manual_seed(731)
    np.random.seed(731)
    torch.set_num_threads(4)
    started = time.monotonic()
    print("Preparing independent synthetic train/validation/test splits", flush=True)
    train = make_split(args.count, 731, fonts, args.output, "train")
    validation = make_split(600, 1837, fonts, args.output, "validation")
    test = make_split(600, 2903, fonts, args.output, "test")
    torch.save({"train":train.tensors,"validation":validation.tensors,"test":test.tensors}, args.output / "dataset.pt")
    model = AppearanceCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.03)
    best_accuracy = -1
    history = []
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0
        for images, labels in DataLoader(train, batch_size=64, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        scores = evaluate(model, validation)
        row = {"epoch":epoch+1,"loss":loss_sum/len(train),"validation_accuracy":scores["accuracy"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        if scores["accuracy"] > best_accuracy:
            best_accuracy = scores["accuracy"]
            torch.save(model.state_dict(), args.output / "best.pt")
    model.load_state_dict(torch.load(args.output / "best.pt", weights_only=True))
    model.eval()
    report = {"synthetic_validation":evaluate(model,validation),"synthetic_test":evaluate(model,test)}
    real_rows = []
    if args.real:
        for record in json.loads((args.real / "manifest.json").read_text()):
            with Image.open(args.real / record["file"]) as image:
                with torch.inference_mode():
                    probabilities = model(torch.tensor(preprocess(image)[None])).softmax(1)[0]
            index = int(probabilities.argmax())
            predicted = CLASSES[index]
            real_rows.append({**record,"predicted":predicted,"confidence":float(probabilities[index]),
                              "color_correct":predicted.startswith(record["color"] + "_"),
                              "layout_correct":predicted.endswith(record["layout"])})
    report["real_holdout"] = {"count":len(real_rows), "color_accuracy":sum(x["color_correct"] for x in real_rows)/len(real_rows) if real_rows else None,
                             "layout_accuracy":sum(x["layout_correct"] for x in real_rows)/len(real_rows) if real_rows else None,"items":real_rows}
    onnx_path = args.output / "plate_appearance.onnx"
    torch.onnx.export(model, torch.zeros(1,3,96,160), str(onnx_path), input_names=["images"], output_names=["logits"], opset_version=12, dynamo=False)
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample = test.tensors[0][:1].numpy()
    onnx_logits = session.run(None, {"images":sample})[0]
    with torch.inference_mode():
        difference = float(np.abs(onnx_logits-model(torch.tensor(sample)).numpy()).max())
    report.update(onnx_max_absolute_error=difference,seconds=round(time.monotonic()-started,1),
                  deployment_decision="candidate_only_missing_real_test_classes")
    metadata = {"architecture":"plate-appearance-cnn-v1","name":"PlateAI appearance CNN","version":args.output.name,
                "input_shape":[1,3,96,160],"input_color":"RGB","normalization":"0..1","class_names":CLASSES,
                "training_source":"synthetic_only","train_count":len(train),"validation_count":600,"test_count":600,
                "seed":731,"epochs":args.epochs,"sha256":hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                "activation_status":"candidate_only","report":"report.json"}
    (args.output/"plate_appearance.json").write_text(json.dumps(metadata,indent=2))
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"finished":True,"synthetic_test_accuracy":report["synthetic_test"]["accuracy"],"real_count":len(real_rows),"seconds":report["seconds"]}),flush=True)


if __name__ == "__main__":
    main()
