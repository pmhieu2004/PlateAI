"""Prepare annotated real plate crops; do not infer color ground truth.

Layout comes from the upstream BSD (long)/BSV (square) annotation. Color
labels are a separate manual review file. Source images stay in the archive.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent


def contact(rows, output, columns=10):
    for page in range((len(rows) + 99) // 100):
        chunk = rows[page*100:(page+1)*100]
        canvas = Image.new("RGB", (columns*145, 10*93), "#222222")
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(chunk):
            image = Image.open(ROOT / "real-appearance-20261127" / row["file"])
            image.thumbnail((140, 69))
            x, y = i % columns*145, i//columns*93
            canvas.paste(image, (x, y))
            draw.text((x, y+70), str(row["id"]), fill="white")
        canvas.save(output.with_name(output.stem+f"-{page:02d}.jpg"), quality=92)


def main():
    output = ROOT / "real-appearance-20261127"
    (output / "crops").mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(ROOT / "sources/vietnam-segment.zip")
    records, seen = [], set()
    for name in archive.namelist():
        if not name.startswith("images/"):
            continue
        label_path = str(Path(name).with_suffix(".txt")).replace("\\", "/").replace("images/", "labels/")
        data = archive.read(name)
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        for box_index, line in enumerate(archive.read(label_path).decode().splitlines()):
            values = list(map(float, line.split()))
            if len(values) < 9:
                continue
            points = np.array(values[1:]).reshape(-1,2)*[image.width,image.height]
            x1,y1 = points.min(0); x2,y2=points.max(0)
            crop=image.crop((max(0,int(x1)),max(0,int(y1)),min(image.width,int(x2)+1),min(image.height,int(y2)+1)))
            if min(crop.size)<15:
                continue
            sha=hashlib.sha256(crop.tobytes()+str(crop.size).encode()).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            index=len(records)
            relative=f"crops/{index:05d}.jpg"
            crop.save(output/relative,quality=95)
            records.append({"id":index,"file":relative,"source":"hoanglvuit/Vietnam_License_Plate_Segment_Datasets",
                            "source_path":name,"source_sha256":hashlib.sha256(data).hexdigest(),"crop_sha256":sha,
                            "layout":"one_line" if int(values[0])==0 else "two_line", "color":None,
                            "layout_label_source":"upstream_manual_segmentation_BSD_BSV", "source_split":name.split('/')[1]})
    (output/"manifest.json").write_text(json.dumps(records,indent=2))
    print(json.dumps({"crops":len(records),"layout":dict(Counter(r['layout'] for r in records))}),flush=True)
    # Review a deterministic sample for color ground truth, independent of
    # predictions. The explicit review file is applied by the training script.
    import random
    sample=random.Random(814).sample(records,600)
    (output/"color-review-sample.json").write_text(json.dumps([r['id'] for r in sample]))
    contact(sample,output/"color-review.jpg")


if __name__ == "__main__":
    main()
