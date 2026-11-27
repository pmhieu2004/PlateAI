"""Group exact/near duplicates and readable registrations before splitting."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.yolo_models import SvtrSequenceRecognizer

ROOT = Path(__file__).resolve().parent / "real-appearance-20261127"


def main():
    rows=json.loads((ROOT/"manifest.json").read_text())
    model=SvtrSequenceRecognizer(Path("models/license_plate_characters.onnx"),640)
    parent=list(range(len(rows))); hashes=[]; by_text={}; by_source={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    for i,row in enumerate(rows):
        image=Image.open(ROOT/row['file']).convert('RGB')
        array=np.asarray(image.resize((32,32)).convert('L'),dtype=np.float32)
        dct=cv2.dct(array)[:8,:8].flatten(); bits=dct>np.median(dct[1:]); bits[0]=False
        signature=int.from_bytes(np.packbits(bits).tobytes(),'big')
        for j,previous in enumerate(hashes):
            if (signature^previous).bit_count()<=6: union(i,j)
        hashes.append(signature)
        source=row['source_sha256']
        if source in by_source: union(i,by_source[source])
        by_source[source]=i
        pieces=[image] if row['layout']=='one_line' else [image.crop((0,0,image.width,int(image.height*.52))),image.crop((0,int(image.height*.46),image.width,image.height))]
        recognized=[model.recognize(piece) for piece in pieces]
        text=''.join(r[0] for r in recognized)
        confidence=min(r[1] for r in recognized)
        row['group_ocr']=text; row['group_ocr_confidence']=round(confidence,4); row['phash']=f'{signature:016x}'
        if confidence>=.75 and 6<=len(text)<=11:
            if text in by_text: union(i,by_text[text])
            by_text[text]=i
        if (i+1)%500==0: print(f'Grouped {i+1}/{len(rows)}',flush=True)
    for i,row in enumerate(rows): row['group']=find(i)
    (ROOT/'grouped-manifest.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps({'samples':len(rows),'groups':len(set(r['group'] for r in rows)),'largest_groups':Counter(r['group'] for r in rows).most_common(6)}),flush=True)


if __name__=='__main__': main()
