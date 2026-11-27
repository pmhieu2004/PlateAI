"""Fetch a bounded subset of the public VNLP archive using HTTP byte ranges.

Source: https://github.com/fict-labs/VNLP (authors' freely downloadable dataset).
No executable archive entries are extracted. Keep upstream paths in manifest.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from pathlib import Path

import requests

URL = "https://drive.usercontent.google.com/download?id=1sNmk3U15qkw2xIJ58BmvDrbqLohBmZZY&export=download&confirm=t"


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        response = self.session.head(url, timeout=60)
        response.raise_for_status()
        self.length = int(response.headers["Content-Length"])
        self.position = 0
        self.transferred = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.length + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = self.length - 1 if size < 0 else min(self.length - 1, self.position + size - 1)
        if end < self.position:
            return b""
        response = self.session.get(self.url, headers={"Range": f"bytes={self.position}-{end}"}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError("Server ignored byte range; refusing unbounded download")
        data = response.content
        self.position += len(data)
        self.transferred += len(data)
        return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    remote = RemoteZip(URL)
    with zipfile.ZipFile(remote) as archive:
        names = archive.namelist()
        (args.output / "archive-paths.json").write_text(json.dumps(names))
        print(json.dumps({"files": len(names), "examples": names[:30], "transferred": remote.transferred}), flush=True)
        if not args.count:
            return
        # Group by the original source basename; both image and label are needed.
        images = [name for name in names if name.lower().endswith((".jpg", ".png"))]
        random.Random(20261127).shuffle(images)
        records = []
        for name in images[:args.count]:
            image_path = args.output / "images" / Path(name).name
            image_path.parent.mkdir(exist_ok=True)
            image_path.write_bytes(archive.read(name))
            label_name = str(Path(name).with_suffix(".txt")).replace("\\", "/")
            if label_name not in names:
                label_name = label_name.replace("/images/", "/labels/")
            label = archive.read(label_name).decode("utf-8-sig") if label_name in names else ""
            records.append({"file": str(image_path.relative_to(args.output)), "source_path": name, "annotation": label})
            (args.output / "manifest.json").write_text(json.dumps(records, indent=2))
            if len(records) % 50 == 0:
                print(json.dumps({"downloaded": len(records), "bytes": remote.transferred}), flush=True)


if __name__ == "__main__":
    main()
