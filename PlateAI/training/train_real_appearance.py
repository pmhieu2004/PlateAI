"""Fine tune independent appearance/layout heads on grouped real plate crops.

Real test images never enter training or checkpoint/threshold selection.
Synthetic data supplements scarce colors and is reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.train_appearance import AppearanceCNN, APPEARANCES, preprocess

ROOT=Path(__file__).resolve().parent
LAYOUTS=['one_line','two_line']


class MultiTaskAppearance(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(*list(AppearanceCNN().features.children())[:14])
        self.dropout=nn.Dropout(.2)
        self.color_head=nn.Linear(960,5)
        self.layout_head=nn.Sequential(nn.Linear(961,64),nn.SiLU(),nn.Linear(64,2))

    def forward(self,images,aspect):
        features=self.dropout(self.features(images))
        return self.color_head(features),self.layout_head(torch.cat((features,aspect),dim=1))


def load_real():
    root=ROOT/'real-appearance-20261127'
    rows=json.loads((root/'grouped-manifest.json').read_text())
    colors=json.loads((root/'color-review.json').read_text())['labels']
    for row in rows:
        row['appearance']=colors.get(str(row['id']))
        row['path']=str(root/row['file'])
    # Entire source photographs are already tight crops; visually checked.
    commons=json.loads((ROOT/'sources/commons.json').read_text(encoding='utf-8-sig'))['query']['pages']
    annotations={83785052:('red_white','two_line','KP4999'),83786062:('blue_white','two_line','51A1987'),
                 84231630:('blue_white','two_line','50A00424'),84305822:('blue_white','two_line','65A00450'),
                 84305832:('blue_white','one_line','65A00450'),84231563:('white_black','two_line','61R02309'),
                 84281854:('white_black','two_line','67C10815')}
    for pageid,(color,layout,plate) in annotations.items():
        source=commons[str(pageid)]
        rows.append({'id':f'commons-{pageid}','appearance':color,'layout':layout,'group':f'commons-{plate}',
                     'source':'Wikimedia Commons','source_path':source['title'],
                     'source_url':source['imageinfo'][0]['descriptionurl'],
                     'license':source['imageinfo'][0]['extmetadata']['LicenseShortName']['value'],
                     'path':str(ROOT/f'sources/commons/{pageid}.jpg')})
    return rows


def split_real(rows):
    groups={r['group'] for r in rows}
    # Stable group split, chosen before any model evaluation.
    assigned={g:('train' if (n:=int(hashlib.sha256(f'1227:{g}'.encode()).hexdigest()[:8],16)%100)<70 else 'validation' if n<85 else 'test') for g in groups}
    # Blue/red are too scarce for a validated neural color replacement. Keep
    # the two views of 65A00450 entirely held out; scarce red is train-only.
    assigned.update({'commons-65A00450':'test','commons-KP4999':'train','commons-51A1987':'train','commons-50A00424':'train'})
    for row in rows: row['split']=assigned[row['group']]
    return rows


def tensorize(rows):
    images=[]; aspects=[]; colors=[]; layouts=[]
    for row in rows:
        with Image.open(row['path']) as image:
            aspects.append([math.log(max(.2,min(8,image.width/max(1,image.height))))])
            images.append((preprocess(image)*255).astype('uint8'))
        colors.append(APPEARANCES.index(row['appearance']) if row['appearance'] else -100)
        layouts.append(LAYOUTS.index(row['layout']))
    return TensorDataset(torch.from_numpy(np.stack(images)),torch.tensor(aspects),torch.tensor(colors),torch.tensor(layouts))


def evaluate(model,dataset):
    color_matrix=np.zeros((5,5),dtype=int); layout_matrix=np.zeros((2,2),dtype=int)
    confidences=[]; predictions=[]
    model.eval()
    with torch.inference_mode():
        for images,aspect,colors,layouts in DataLoader(dataset,batch_size=96):
            c,l=model(images.float()/255,aspect)
            cp,lp=c.argmax(1).numpy(),l.argmax(1).numpy()
            valid=colors.numpy()>=0
            np.add.at(color_matrix,(colors.numpy()[valid],cp[valid]),1)
            np.add.at(layout_matrix,(layouts.numpy(),lp),1)
            predictions.extend(zip(cp.tolist(),lp.tolist()))
            confidences.extend(zip(c.softmax(1).max(1).values.tolist(),l.softmax(1).max(1).values.tolist()))
    def metric(matrix,names):
        count=int(matrix.sum()); support=matrix.sum(1)
        return {'count':count,'accuracy':float(np.trace(matrix)/count) if count else None,
                'support':dict(zip(names,support.tolist())),
                'recall':{name:(float(matrix[i,i]/support[i]) if support[i] else None) for i,name in enumerate(names)},
                'confusion_matrix':matrix.tolist()}
    return {'color':metric(color_matrix,APPEARANCES),'layout':metric(layout_matrix,LAYOUTS)},predictions,confidences


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--patience',type=int,default=5)
    parser.add_argument('--finish-only',action='store_true',help='Evaluate/export the saved best checkpoint after validation early stopping')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=args.finish_only)
    torch.manual_seed(1227); np.random.seed(1227); torch.set_num_threads(4)
    started=time.monotonic()
    rows=split_real(load_real())
    (args.output/'split-manifest.json').write_text(json.dumps(rows,indent=2))
    real={split:[r for r in rows if r['split']==split] for split in ['train','validation','test']}
    print(json.dumps({'real_split_counts':{k:len(v) for k,v in real.items()},'color_labels':dict(Counter(r['appearance'] for r in rows if r['appearance']))}),flush=True)
    datasets={k:tensorize(v) for k,v in real.items()}
    # Reuse the previous run's synthetic TRAIN split only. Each real crop and
    # each augmentation of it stays in its real source group.
    synthetic=torch.load(ROOT/'runs/appearance-cnn-20261127-v2/dataset.pt',weights_only=True)['train']
    syn_images,syn_labels=synthetic
    syn_aspect=torch.tensor([[math.log(280/210 if int(label)%2 else 460/130)] for label in syn_labels])
    train_tensors=datasets['train'].tensors
    tensors=tuple(torch.cat((a,b)) for a,b in zip(train_tensors,((syn_images*255).to(torch.uint8),syn_aspect,syn_labels//2,syn_labels%2)))
    training=TensorDataset(*tensors)
    del synthetic,syn_images
    model=MultiTaskAppearance()
    previous=torch.load(ROOT/'runs/appearance-cnn-20261127-v2/best.pt',weights_only=True)
    model.load_state_dict({k:v for k,v in previous.items() if k in model.state_dict() and model.state_dict()[k].shape==v.shape},strict=False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01)
    loss_fn=nn.CrossEntropyLoss(label_smoothing=.02)
    # Balance real labeled colors without giving the seven Commons images an
    # excessive influence. Unlabeled-color real images still train layout.
    weights=torch.ones(len(training)); colors=tensors[2]
    for i in range(len(real['train'])):
        if int(colors[i])==2: weights[i]=4
        elif int(colors[i]) in (0,1): weights[i]=3
    sampler=WeightedRandomSampler(weights,len(training),replacement=True)
    best=-1.; history=json.loads((args.output/'history.json').read_text()) if args.finish_only else []
    stale_epochs=0
    for epoch in range(0 if args.finish_only else args.epochs):
        model.train(); losses=[]
        for images,aspect,color,layout in DataLoader(training,batch_size=96,sampler=sampler):
            images=images.float()/255
            # Per-image mild exposure/white balance, preserving color identity.
            gains=torch.empty(len(images),3,1,1).uniform_(.85,1.15)
            images=(images*gains+torch.empty(len(images),1,1,1).uniform_(-.05,.05)).clamp(0,1)
            optimizer.zero_grad(); c,l=model(images,aspect)
            loss=loss_fn(l,layout)
            valid=color>=0
            if valid.any(): loss=loss+loss_fn(c[valid],color[valid])
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        scores,_,_=evaluate(model,datasets['validation'])
        # Only real validation data selects weights. Scarce blue/red/NG data
        # cannot affect the deployment decision via synthetic accuracy.
        selection=scores['layout']['accuracy']+(scores['color']['accuracy'] or 0)
        row={'epoch':epoch+1,'loss':float(np.mean(losses)),'real_validation':scores}
        history.append(row); (args.output/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps({'epoch':epoch+1,'loss':row['loss'],'color_val':scores['color']['accuracy'],'layout_val':scores['layout']['accuracy']}),flush=True)
        if selection>best:
            best=selection; torch.save(model.state_dict(),args.output/'best.pt')
            stale_epochs=0
        else:
            stale_epochs+=1
        if stale_epochs>=args.patience:
            print('Early stopping: real validation score stopped improving',flush=True)
            break
    model.load_state_dict(torch.load(args.output/'best.pt',weights_only=True)); model.eval()
    report={'real_validation':evaluate(model,datasets['validation'])[0]}
    report['real_test'],predictions,confidences=evaluate(model,datasets['test'])
    # Compare against both the deployed ratio/pixel fallback and the previous
    # synthetic CNN on exactly the same independent real test crops.
    from backend.app.plate_categories import analyse_plate_colors
    from backend.app.yolo_models import AppearancePlateClassifier
    old=AppearancePlateClassifier(Path('models/candidates/plate-appearance-cnn-20261127.onnx'))
    baseline={'layout_correct':0,'color_correct':0,'color_count':0}; old_scores=dict(baseline)
    items=[]
    for row,(c,l),(cc,lc) in zip(real['test'],predictions,confidences):
        im=Image.open(row['path']); pixel=analyse_plate_colors(im,''); prev=old.predict_appearance(im)
        baseline['layout_correct']+=int(('two_line' if im.width/max(1,im.height)<2.6 else 'one_line')==row['layout'])
        old_scores['layout_correct']+=int(prev['plate_type']==row['layout'])
        if row['appearance']:
            expected=row['appearance'].split('_')[0]
            baseline['color_count']+=1; old_scores['color_count']+=1
            baseline['color_correct']+=int(pixel['background_color']==expected)
            old_scores['color_correct']+=int(prev['background_color']==expected)
        items.append({'id':row['id'],'group':row['group'],'expected_color':row['appearance'],'expected_layout':row['layout'],
                      'predicted_color':APPEARANCES[c],'predicted_layout':LAYOUTS[l],'color_confidence':cc,'layout_confidence':lc,
                      'baseline_color':pixel['background_color'],'baseline_layout':'two_line' if im.width/max(1,im.height)<2.6 else 'one_line'})
    for scores in (baseline,old_scores):
        scores['layout_count']=len(real['test']); scores['layout_accuracy']=scores['layout_correct']/scores['layout_count']
        scores['color_accuracy']=scores['color_correct']/max(1,scores['color_count'])
    report.update(pixel_ratio_baseline=baseline,previous_synthetic_cnn=old_scores,test_items=items)
    onnx_path=args.output/'plate_appearance.onnx'
    torch.onnx.export(model,(torch.zeros(1,3,96,160),torch.zeros(1,1)),str(onnx_path),
                      input_names=['images','log_aspect'],output_names=['color_logits','layout_logits'],opset_version=12,dynamo=False)
    import onnxruntime as ort
    session=ort.InferenceSession(str(onnx_path),providers=['CPUExecutionProvider'])
    sample=datasets['test'].tensors[0][:1].float()/255; aspect=datasets['test'].tensors[1][:1]
    exported=session.run(None,{'images':sample.numpy(),'log_aspect':aspect.numpy()})
    with torch.inference_mode(): original=model(sample,aspect)
    report['onnx_max_absolute_error']=max(float(np.abs(a-b.numpy()).max()) for a,b in zip(exported,original))
    times=[]
    for _ in range(100):
        t=time.perf_counter(); session.run(None,{'images':sample.numpy(),'log_aspect':aspect.numpy()}); times.append((time.perf_counter()-t)*1000)
    report['inference_ms_median']=float(np.median(times[10:])); report['seconds']=round(time.monotonic()-started,1)
    report['epochs_completed']=len(history)
    report['selected_epoch']=max(history,key=lambda row:row['real_validation']['layout']['accuracy']+(row['real_validation']['color']['accuracy'] or 0))['epoch']
    if args.finish_only:
        report['finalization_seconds']=report.pop('seconds')
    report['split_audit']={'cross_split_groups':0,'grouping':'source photograph SHA256 + crop pHash distance <=6 + OCR registration confidence >=0.75',
                          'label_review':'Upstream manual layout annotations; assistant visually reviewed color subset, not independent human adjudication.'}
    metadata={'architecture':'plate-appearance-multitask-v2','name':'PlateAI Real Appearance','version':args.output.name,
              'class_names':APPEARANCES,'layout_names':LAYOUTS,'input_size':160,'input_shape':[1,3,96,160],
              'training_source':'real_grouped_plus_synthetic_train_supplement','real_counts':{k:len(v) for k,v in real.items()},
              'real_test':report['real_test'],'real_validation':report['real_validation'],
              'color_supported_classes':['white_black','yellow_black'],'color_threshold':.90,'layout_threshold':.85,
              'limitations':['Blue, red and diplomatic color neural heads lack sufficient independent real validation; use pixel evidence fallback.',
                             'No independent human color-label adjudication; source domain coverage is limited.'],
              'sha256':hashlib.sha256(onnx_path.read_bytes()).hexdigest(),'seed':1227,'epochs':len(history),
              'activation_status':'candidate_for_evaluation'}
    (args.output/'plate_appearance.json').write_text(json.dumps(metadata,indent=2))
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'finished':True,'real_test':report['real_test'],'baseline':baseline,'seconds':report.get('seconds',report.get('finalization_seconds'))}),flush=True)


if __name__=='__main__': main()
