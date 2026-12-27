"""Offline, opt-in classifier trained on manually labelled reveal patches."""
from pathlib import Path
import zlib

import cv2
import numpy as np

from . import config, vision

CLASSES = ('other','gold','heart')
WINDOW = (16,12)


def model_path():
    return Path(config.data_dir())/'loot-model.npz'


def features(patch):
    image = cv2.resize(patch,WINDOW,interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    hue,saturation,value = np.moveaxis(hsv.astype(np.float32),-1,0)
    angle = hue * (np.pi/90)
    chroma = saturation / 255
    return np.stack((np.cos(angle)*chroma,np.sin(angle)*chroma,chroma,value/255)).ravel()


class Model:
    def __init__(self, mean, scale, weights):
        self.mean,self.scale,self.weights = mean,scale,weights

    def predict(self, patch):
        x = np.r_[np.clip((features(patch)-self.mean)/self.scale,-6,6),1.]
        scores = np.clip(x @ self.weights,-35,35)
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        k = int(np.argmax(probabilities))
        return CLASSES[k], float(probabilities[k])


def load(path=None):
    path = path or model_path()
    try:
        with np.load(path,allow_pickle=False) as model:
            mean,scale,weights = (model[k] for k in ('mean','scale','weights'))
        n = WINDOW[0]*WINDOW[1]*4
        if (mean.shape==(n,) and scale.shape==(n,) and weights.shape==(n+1,3)
                and all(np.isfinite(v).all() for v in (mean,scale,weights)) and (scale>0).all()):
            return Model(mean,scale,weights)
    except (OSError,ValueError,KeyError):
        return None
    return None


def _baseline(patch, slot=None):
    anchor = vision.bag_anchor(slot) if slot is not None else None
    gold, _, red, _ = vision._patch_metrics_full(patch, anchor)
    hsv = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    if vision.HEART_MIN_AREA <= red <= vision.HEART_MAX_AREA and vision._heart_blob_valid_hsv(hsv):
        return 'heart'
    return 'gold' if gold >= vision.LootAccumulator.BIG_MIN else 'other'


def _exported_patches(path):
    """Use reveal-labelled slots and recorded full-frame board geometry only."""
    from .replays import load_json
    data = load_json(path)
    source = data.get('video_path') or data.get('video')
    if not isinstance(source,str):
        return
    video = Path(source)
    if not video.is_absolute():
        video = path.parent/video
    if not video.is_file():
        return
    predictions = data.get('predictions',{})
    cap = cv2.VideoCapture(str(video))
    try:
        for index,marks in data.get('marks',{}).items():
            predicted = predictions.get(index,{})
            corners = predicted.get('corners')
            if predicted.get('phase') != 'reveal' or not corners:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
            ok,frame = cap.read()
            if not ok:
                continue
            h,w = frame.shape[:2]
            grid = vision.Grid([(x*w,y*h) for x,y in corners],w,h)
            patches = vision.loot_patches(frame,grid)
            for mark in marks:
                slot = mark.get('slot')
                if isinstance(slot,int) and 0<=slot<24 and mark.get('type') in CLASSES:
                    yield patches[slot], mark['type'], str(video.resolve()), slot
    finally:
        cap.release()


def dataset(folder):
    rows = []
    for path in sorted(folder.glob('*.labels.json')):
        rows.extend(_exported_patches(path))
    for path in sorted(folder.glob('*.npz')):
        with np.load(path,allow_pickle=False) as bundle:
            if not all(k in bundle for k in ('patches','labels','groups')):
                continue
            rows.extend((p,str(l),str(g),None) for p,l,g in zip(bundle['patches'],bundle['labels'],bundle['groups'])
                        if p.ndim==3 and p.shape[-1]==3 and p.dtype==np.uint8 and str(l) in CLASSES)
    return rows


def _separate(rows):
    # Keep every frame from a source video on one side of the split.
    groups = sorted({g for _,_,g,_ in rows}, key=lambda g: zlib.crc32(g.encode()))
    if len(groups) < 2:
        raise ValueError('Нужна разметка как минимум двух разных записей')
    for offset in range(len(groups)):
        held = {groups[(offset+i)%len(groups)] for i in range(max(1,len(groups)//4))}
        a,b = ([r for r in rows if (r[2] in held) == test] for test in (False,True))
        if all(all(sum(r[1]==cl for r in split)>=n for cl in CLASSES) for split,n in ((a,6),(b,3))):
            return a,b
    raise ValueError('Мало примеров: нужны сердце, мешки и другие предметы в обучающих и проверочных видео')


def train(folder, output=None):
    import json
    a,b = _separate(dataset(Path(folder)))
    x = np.stack([features(p) for p,_,_,_ in a])
    y = np.array([CLASSES.index(c) for _,c,_,_ in a])
    mean,scale = x.mean(axis=0), np.maximum(x.std(axis=0),.05)
    x = np.column_stack((np.clip((x-mean)/scale,-6,6),np.ones(len(x)))).astype(np.float32)
    weights = np.zeros((x.shape[1],len(CLASSES)),np.float32)
    expected = np.eye(len(CLASSES),dtype=np.float32)[y]
    balancing = (len(y)/(len(CLASSES)*np.bincount(y)))[y,None]
    for _ in range(240):
        scores = x@weights
        probabilities = np.exp(scores-scores.max(axis=1,keepdims=True))
        probabilities /= probabilities.sum(axis=1,keepdims=True)
        weights -= .065*((x.T@((probabilities-expected)*balancing))/len(y)+.008*weights)
    model = Model(mean,scale,weights)
    baseline = [_baseline(p,k) for p,_,_,k in b]
    predicted = []
    for (p,_,_,_), prior in zip(b,baseline):
        guess, confidence = model.predict(p)
        predicted.append(guess if confidence>=.90 else prior)
    truth = [c for _,c,_,_ in b]
    per_class = lambda predictions: {c:sum(p==y==c for p,y in zip(predictions,truth))/truth.count(c)
                                     for c in CLASSES}
    old,new = per_class(baseline),per_class(predicted)
    old_score,new_score = sum(old.values())/3,sum(new.values())/3
    accepted = new_score > old_score and all(new[c]>=old[c] for c in CLASSES)
    report = dict(train=len(a),test=len(b),baseline=old_score,model=new_score,accepted=accepted,
                  baseline_classes=old,model_classes=new,test_groups=sorted({r[2] for r in b}))
    output = Path(output or model_path())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix('.report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    if accepted:
        temp = output.with_suffix('.tmp.npz')
        np.savez_compressed(temp,mean=mean,scale=scale,weights=weights)
        temp.replace(output)
    return report


def augment(model, acc, labels, confidence):
    """Only add corroborated valuables where the baseline is unsure; respect quotas."""
    labels, confidence = list(labels), list(confidence)
    proposals = []
    for k, label in enumerate(labels):
        if label not in (vision.BIG,vision.HEART) and confidence[k]<.6 and not acc.foreign[k]:
            choice,p = model.predict(acc.median[k])
            if p>=.90 and choice in ('gold','heart'):
                lab = vision.BIG if choice=='gold' else vision.HEART
                plausible = (acc.free_gold[k]>=.045 if lab==vision.BIG else acc.red_ok[k])
                if plausible:
                    proposals.append((p, k, lab))
    for p,k,label in sorted(proposals,reverse=True):
        if labels.count(label) < (acc.n_big if label==vision.BIG else acc.n_heart):
            labels[k],confidence[k] = label,min(.84,p)
    return labels, confidence
