"""Record visual review of contact sheets separately from model predictions.

Reviewed sheets: color-review-00..05 and color-candidates-00..01. Ambiguous,
tiny or strongly tinted examples have no color training/evaluation label.
This is an assistant visual review, not an independent human adjudication.
"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'real-appearance-20261127'
sample=json.loads((ROOT/'color-review-sample.json').read_text())
yellow={3960,4074,837,387,324,271,3916,304,3953,17,629,419,412,3929,4177,368,4055,277,182,328}
uncertain={645,815,425,740,1036,741,765,222,738,1052,215,469,333,743,227,781,4109,1094,695,707,804,926,942,1076,325,568,729,4066,4127,367,652,293,4224,4182,4087,365,839,4716,911,4138,4122,277,198,824,771,491,1049,3993,718,274,240,204,3929,1091,317,221,1025,575,119,4089,1073,717,742,22,613,461,1071,203,3914,961,430}
labels={str(i):'white_black' for i in sample if i not in uncertain}
labels.update({str(i):'yellow_black' for i in yellow if i not in uncertain})
labels['1']='blue_white'
candidates=json.loads((ROOT/'color-candidates.json').read_text())
exclude={258,276,281,320,355,363,375,436,547,558,559,600,641,649,651,654,656,659,675,768,867,923,985,1090,1661,3877,3886,3891,3924,3929,3954,3975,4017,4049,4081,4082,4094,4121,4169,4185}
for row in candidates:
    i=row['id']
    if i not in exclude:
        labels[str(i)]='blue_white' if i==0 else 'yellow_black'
    else:
        labels.pop(str(i),None)
(ROOT/'color-review.json').write_text(json.dumps({'reviewer':'assistant_visual_review','sheets':['color-review-00..05','color-candidates-00..01'],
    'note':'Not independent human adjudication; ambiguous colors excluded; predictions are not ground truth.','labels':labels},indent=2))
print('Reviewed color labels:',len(labels))
