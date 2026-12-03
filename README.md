"""Segment complete STAMP TIFF fields using provided model weights."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from skimage.filters import threshold_otsu
import tifffile

SIDE = 640
MIN_K17_SIDE = 48
MIN_DAPI_PIXELS = 64
CONNECT = np.ones((3,3),bool)
TIFF = {'.tif','.tiff'}
FIELD = re.compile(r'^(\d+(?:-\d+){2,})(?:\s|$)')


def sha256_file(path):
    digest = sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Field:
    source_key: str
    key: tuple[int,int,int]
    k17: Path
    dapi: Path | None
    dapi_status: str = ''
    explicit_pair: bool = False


def single_field(args):
    image = args.image.resolve(strict=True)
    if image.suffix.lower() not in TIFF or not image.is_file():
        raise ValueError('Select a full-field K17 .tif or .tiff image.')
    dapi = args.dapi.resolve(strict=True) if args.dapi is not None else None
    if dapi is not None and (dapi == image or dapi.suffix.lower() not in TIFF or not dapi.is_file()):
        raise ValueError('DAPI must be a separate corresponding .tif or .tiff field.')
    match = FIELD.match(image.stem)
    source_key = match[1] if match else image.stem
    digits = source_key.split('-') if match else []
    key = tuple(int(n) for n in digits) if len(digits)==3 else (0,1,1)
    return Field(source_key,key,image,dapi,explicit_pair=dapi is not None)


def field_keys(ids):
    keys = [tuple(map(int,v.split('-'))) for v in ids]
    result, used = {}, defaultdict(set)
    for key, parts in zip(ids,keys,strict=True):
        if len(parts)==3:
            if parts[2] in used[parts[:2]]:
                raise ValueError(f'Duplicate numeric field key: {key}')
            used[parts[:2]].add(parts[2])
            result[key] = parts
    for key, parts in sorted(zip(ids,keys,strict=True),key=lambda row:row[1]):
        if len(parts)>3:
            numbers = used[parts[:2]]
            n = max(numbers,default=0)+1
            numbers.add(n)
            result[key] = (*parts[:2],n)
    return result


def index_fields(folder):
    indexed = defaultdict(list)
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            match = FIELD.match(path.stem)
            if path.is_file() and path.suffix.lower() in TIFF and match:
                indexed[match[1]].append(path)
    return indexed


def field_inventory(args):
    if args.image is not None:
        return [single_field(args)]
    paths = []
    if args.fields_json is not None:
        rows = json.loads(args.fields_json.read_text(encoding='utf-8-sig'))
        ids = {r['id'] for r in rows}
        keys = field_keys(list(ids))
        for r in rows:
            if args.split and str(r.get('split'))!=args.split:
                continue
            if args.field and r['id'] not in args.field:
                continue
            paths.append(Field(r['id'],keys[r['id']],Path(r['k17']),Path(r['dapi']) if r.get('dapi') else None))
    else:
        group = args.images
        if group.is_file() or not (group/'zprojection').is_dir():
            raise ValueError('Select a source group containing zprojection and, when available, WF TIFF.')
        ks,ds = index_fields(group/'zprojection'),index_fields(group/'WF TIFF')
        keys = field_keys(list(ks))
        for key,k17 in ks.items():
            if args.field and key not in args.field:
                continue
            if len(k17)!=1:
                raise ValueError(f'K17 source field is ambiguous: {key}')
            dapi = ds.get(key,[])
            status = 'source_ambiguous' if len(dapi)>1 else 'source_missing' if not dapi else ''
            paths.append(Field(key,keys[key],k17[0],dapi[0] if len(dapi)==1 else None,status))
    actual = [f.source_key for f in paths]
    if not paths or len(set(f.key for f in paths))!=len(paths) or (args.field and set(args.field)!=set(actual)):
        raise ValueError('No fields, a duplicated field, or a requested field is missing')
    return sorted(paths,key=lambda v:v.key)


def read_field(path, channel):
    with tifffile.TiffFile(path) as raw:
        series = raw.series[0]
        if series.axes not in {'YX','YXS','SYX'} or len(raw.series)!=1:
            raise ValueError(f'{channel} source requires one XY field, got {series.axes}: {path}')
        if int(raw.pages[0].tags['Orientation'].value if 'Orientation' in raw.pages[0].tags else 1)!=1:
            raise ValueError(f'{channel} source orientation is not top-left: {path}')
        data = series.asarray()
        if series.axes=='SYX':
            data = np.moveaxis(data,0,-1)
    if data.ndim==3 and data.shape[-1]==3:
        if channel!='DAPI':
            raise ValueError(f'Unexpected RGB K17 field: {path}')
        return data, data[...,2]
    if data.ndim!=2:
        raise ValueError(f'Unsupported {channel} field layout: {path}')
    return data,data


def scaled_image(plane):
    scaled = cv2.resize(plane,(SIDE,SIDE),interpolation=cv2.INTER_AREA).astype(np.float32)
    low,high = np.percentile(scaled,[1,99.5])
    gray = np.rint(255*np.clip((scaled-low)/max(high-low,1e-8),0,1)).astype(np.uint8)
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)


def k17_candidates(result, plane, cutoff):
    h,w = plane.shape
    boxes = result.boxes.xyxy.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None
    candidates = []
    for i,(xyxy, conf) in enumerate(zip(boxes,confidence,strict=True)):
        x,y,X,Y = xyxy
        y0,x0 = max(0,math.floor(y*h/SIDE)),max(0,math.floor(x*w/SIDE))
        y1,x1 = min(h,math.ceil(Y*h/SIDE)),min(w,math.ceil(X*w/SIDE))
        box = (y0,x0,y1,x1)
        if conf<cutoff or min(y1-y0,x1-x0)<MIN_K17_SIDE:
            continue
        if masks is None:
            raise ValueError('Segmentation weight returned a box without a mask')
        whole = cv2.resize(masks[i].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
        mask = whole[y0:y1,x0:x1]
        source = plane[y0:y1,x0:x1]
        foreground = source[mask]
        reason = 'K17_invalid_mask' if not valid_mask(mask) or len(foreground)<10 or not np.ptp(foreground) else ''
        candidates.append((box,float(conf),mask,reason))
    return sorted(candidates,key=lambda item:(item[0],-item[1]))


def dapi_design(im):
    # Feature order is the archived local DAPI foreground model.
    im = im.astype(np.float32)/255
    h,w = im.shape
    y,x = np.meshgrid((np.arange(h)+.5)/h,(np.arange(w)+.5)/w,indexing='ij')
    center = (x-.5)**2+(y-.5)**2
    edge = np.minimum(np.minimum(x,1-x),np.minimum(y,1-y))
    smooth = [ndi.gaussian_filter(im,s) for s in (1.5,4,10,24)]
    level = threshold_otsu(im) if np.ptp(im) else im[0,0]
    lo,hi = np.percentile(im,[5,95])
    spread = max(.10,hi-lo)
    gradient = ndi.gaussian_gradient_magnitude(im,2.5)
    gy,gx = np.gradient(smooth[2])
    terms = [im,*smooth,*(im-v for v in smooth[1:]),(smooth[0]-level)/spread,(smooth[1]-level)/spread,
             (smooth[0]-lo)/spread,gradient,edge,center,center*im,(gx*(x-.5)+gy*(y-.5)),
             np.full(im.shape,level),np.full(im.shape,spread)]
    return np.stack(terms,axis=-1).reshape(-1,len(terms)).astype(np.float32)


def dapi_probability(plane, model):
    design = dapi_design(plane)
    x = (design-model['mean'])/model['scale']
    hidden = np.tanh(x@model['w1']+model['b1'])
    return expit(hidden@model['w2']+model['b2']).reshape(plane.shape)


def valid_mask(mask):
    return mask.size>0 and mask.sum()>=10 and .02<=mask.mean()<=.98


def dapi_candidate(dapi, box, shape, k17_mask, model, cutoff):
    y,x,Y,X = box
    oh,ow = dapi.shape
    kh,kw = shape
    if (kh,kw)!=(2*oh,2*ow) or dapi.dtype!=np.uint8:
        return None,None,'registration_or_encoding_unverified'
    y0,x0 = round(y/2),round(x/2)
    y1,x1 = round(Y/2),round(X/2)
    dy,dx = round((y1-y0)*.1),round((x1-x0)*.1)
    a,b,c,d = max(0,y0-dy),max(0,x0-dx),min(oh,y1+dy),min(ow,x1+dx)
    im = dapi[a:c,b:d]
    if min(im.shape)<8 or not np.ptp(im):
        return None,None,'segmentation_empty'
    probability = dapi_probability(im,model)
    labels,count = ndi.label(probability>=cutoff,CONNECT)
    support = np.zeros(im.shape,dtype=bool)
    support[y0-a:y1-a,x0-b:x1-b] = cv2.resize(k17_mask.astype(np.uint8),(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
    sizes = np.bincount(labels.ravel(),minlength=count+1)
    overlap = np.bincount(labels[support],minlength=count+1)
    ids = [i for i in range(1,count+1) if sizes[i]>=MIN_DAPI_PIXELS and overlap[i]>=.5*sizes[i]]
    if not ids:
        return None,None,'empty_or_no_unique_overlap'
    ids.sort(key=lambda i:(-overlap[i],-sizes[i],i))
    selected = ndi.binary_fill_holes(labels==ids[0])
    if len(ids)>1 and overlap[ids[1]]>=.20*overlap[ids[0]]:
        return (a,b,c,d),selected,'ambiguous_multiple_nuclei'
    if (selected[0].any() or selected[-1].any() or selected[:,0].any() or selected[:,-1].any()):
        return (a,b,c,d),selected,'nucleus_touches_window_edge'
    yy,xx = np.nonzero(selected)
    y0,x0,y1,x1 = max(0,int(yy.min())-4),max(0,int(xx.min())-4),min(len(im),int(yy.max())+5),min(im.shape[1],int(xx.max())+5)
    selected = selected[y0:y1,x0:x1]
    crop = im[y0:y1,x0:x1]
    if not valid_mask(selected) or not np.ptp(crop[selected]):
        return (a+y0,b+x0,a+y1,b+x1),selected,'dapi_invalid_mask'
    return (a+y0,b+x0,a+y1,b+x1),selected,''


def overlaps(a, b):
    box_a,mask_a = a
    box_b,mask_b = b
    y,x = max(box_a[0],box_b[0]),max(box_a[1],box_b[1])
    Y,X = min(box_a[2],box_b[2]),min(box_a[3],box_b[3])
    if Y<=y or X<=x:
        return False
    aa = mask_a[y-box_a[0]:Y-box_a[0],x-box_a[1]:X-box_a[1]]
    bb = mask_b[y-box_b[0]:Y-box_b[0],x-box_b[1]:X-box_b[1]]
    return (aa&bb).sum()>=.5*min(mask_a.sum(),mask_b.sum())


def save_crop(output, channel, basename, data, box, mask):
    y,x,Y,X = box
    crop = data[y:Y,x:X]
    mask_array = mask[...,None] if crop.ndim==3 else mask
    pixels = np.where(mask_array,crop,0)
    root = output/channel
    tiff, png = root/(basename+'.tif'),root/(basename+'.png')
    color = 'rgb' if pixels.ndim==3 else 'minisblack'
    tifffile.imwrite(tiff,pixels,photometric=color,metadata=None,compression='deflate')
    ok,encoded = cv2.imencode('.png',mask.astype(np.uint8)*255)
    if not ok:
        raise RuntimeError(f'Could not encode PNG mask for {basename}')
    png.write_bytes(encoded.tobytes())
    return str(tiff.relative_to(output)),str(png.relative_to(output))


def evaluate_field(field, result, k17, dapi_model, args, versions):
    paths = field_inventory_row(field)
    k17_planes = k17.shape[:2]
    candidates = k17_candidates(result,k17,args.confidence)
    if not candidates:
        return [{**paths,**versions,'k17_status':'no_cell','dapi_qc':'not_applicable'}]
    dapi = dapi_plane = None
    reason = field.dapi_status or ('source_missing' if field.dapi is None else '')
    if dapi_model is None:
        reason = 'candidate_dapi_disabled'
    elif field.dapi is not None:
        try:
            dapi,dapi_plane = read_field(field.dapi,'DAPI')
        except (OSError,ValueError) as error:
            reason = f'unreadable_source: {error}'
    evaluations = []
    for box,conf,mask,kstatus in candidates:
        dbox,dmask,dstatus = None,None,reason
        if not kstatus and dapi_plane is not None:
            dbox,dmask,dstatus = dapi_candidate(dapi_plane,box,k17_planes,mask,dapi_model,args.dapi_cutoff)
        evaluations.append([box,conf,mask,kstatus,dbox,dmask,dstatus])
    eligible = [i for i,r in enumerate(evaluations) if not r[3] and not r[6] and r[4] is not None]
    conflict = set()
    for i in eligible:
        for j in eligible:
            if j>i and overlaps(tuple(evaluations[i][4:6]),tuple(evaluations[j][4:6])):
                conflict.update((i,j))
    rows = []
    for roi,(box,conf,mask,kstatus,dbox,dmask,dstatus) in enumerate(evaluations):
        basename = f'{field.key[0]}-{field.key[1]}-{field.key[2]:02d}_3_{roi}'
        row = {**paths,**versions,'roi':roi,'cell_key':basename,'k17_box_yx':json.dumps(box),
               'confidence':conf,'k17_status':kstatus or 'candidate_pass','dapi_box_yx':json.dumps(dbox) if dbox else '',
               'dapi_qc':dstatus if dstatus else 'candidate_pass','pair_status':'k17_only'}
        if roi in conflict:
            row['dapi_qc'] = 'same_nucleus_claimed_by_multiple_k17'
        if kstatus:
            row.update(dapi_qc='not_applicable',pair_status='not_exported')
        else:
            row['k17_tiff'],row['k17_mask'] = save_crop(args.output,'K17',basename,k17,box,mask)
            if row['dapi_qc']=='candidate_pass':
                row['dapi_tiff'],row['dapi_mask'] = save_crop(args.output,'DAPI',basename,dapi,dbox,dmask)
                row['pair_status'] = 'candidate_pair'
            elif dbox is not None and valid_mask(dmask):
                row['review_dapi_tiff'],row['review_dapi_mask'] = save_crop(args.output,'review/DAPI',basename,dapi,dbox,dmask)
        rows.append(row)
    return rows


def field_inventory_row(field):
    patient,slide,fid = field.key
    if field.explicit_pair:
        match_mode = 'explicit_pair_and_nominal_2x_grid'
    elif field.dapi:
        match_mode = 'exact_field_name_and_nominal_2x_grid'
    else:
        match_mode = 'unmatched_or_missing_channel'
    return dict(patient=patient,slide=slide,field=fid,source_field=field.source_key,
                source_k17=str(field.k17),source_dapi=str(field.dapi or ''),
                field_match=match_mode)


def write_manifest(file,rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with file.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,columns)
        writer.writeheader()
        writer.writerows(rows)


def predict(args):
    fields = field_inventory(args)
    if args.output is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        stem = re.sub(r'[^\w-]+','_',fields[0].k17.stem)[:45] or 'field'
        args.output = Path('segmentation_runs')/f'{stem}_{stamp}'
    args.output = args.output.resolve()
    for path in (args.weights,args.dapi_model):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if args.dapi_model and args.registration!='nominal-2x':
        raise ValueError('DAPI candidate prediction requires the nominal 2x mapping to be explicitly selected')
    args.output.mkdir(parents=True,exist_ok=False)
    for path in ('K17','DAPI','review/K17','review/DAPI'):
        (args.output/path).mkdir(parents=True)
    os.environ['YOLO_CONFIG_DIR'] = str(args.output/'runtime')
    os.environ['MPLCONFIGDIR'] = str(args.output/'runtime/matplotlib')
    os.environ.setdefault('YOLO_OFFLINE','true')
    from ultralytics import YOLO, __version__, settings
    import torch

    settings.update({'sync':False})
    detector = YOLO(str(args.weights))
    if detector.task != 'segment' or len(detector.names)!=1:
        raise ValueError('Expected a one-target YOLO instance-segmentation model')
    dapi_model = None
    if args.dapi_model:
        with np.load(args.dapi_model,allow_pickle=False) as raw:
            dapi_model = {f:raw[f] for f in ('mean','scale','w1','b1','w2','b2')}
    versions = {'k17_weight_sha256':sha256_file(args.weights),
                'dapi_weight_sha256':sha256_file(args.dapi_model) if args.dapi_model else '',
                'k17_mask_source':'yolo_instance',
                'dapi_registration':args.registration if dapi_model else 'disabled'}
    configuration = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    configuration.update(versions,ultralytics=__version__,torch=torch.__version__,status='candidate_only')
    (args.output/'prediction_configuration.json').write_text(json.dumps(configuration,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rows = []
    cv2.setNumThreads(1)
    for start in range(0,len(fields),args.batch):
        batch,planes = [],[]
        for field in fields[start:start+args.batch]:
            try:
                raw,plane = read_field(field.k17,'K17')
            except (OSError,ValueError) as error:
                if args.image is not None:
                    raise ValueError(f'Cannot read full-field TIFF: {field.k17}: {error}') from error
                rows.append({**field_inventory_row(field),**versions,'k17_status':f'unreadable_source: {error}',
                             'dapi_qc':'not_applicable','pair_status':'not_exported'})
                continue
            batch.append(field)
            planes.append(raw)
        if not batch:
            continue
        results = detector.predict([scaled_image(p) for p in planes],imgsz=SIDE,
                                   conf=.01,iou=.5,max_det=40,device=args.device,
                                   batch=args.batch,verbose=False,save=False,retina_masks=True)
        for f,result,plane in zip(batch,results,planes,strict=True):
            rows.extend(evaluate_field(f,result,plane,dapi_model,args,versions))
        print(f'Predicted {min(start+args.batch,len(fields))}/{len(fields)} fields',flush=True)
    write_manifest(args.output/'manifest.csv',rows)
    print(f"Saved {sum(bool(r.get('k17_tiff')) for r in rows)} K17 crops, "
          f"{sum(bool(r.get('dapi_tiff')) for r in rows)} DAPI crops.\n{args.output}",flush=True)


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if arguments and arguments[0]=='predict':
        arguments = arguments[1:]
    elif arguments and not arguments[0].startswith('-') and Path(arguments[0]).suffix.lower() in TIFF:
        arguments = ['--image',*arguments]

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image',type=Path,help='One complete K17 TIFF field')
    source.add_argument('--images',type=Path,help='Source folder with zprojection and optional WF TIFF subfolders')
    source.add_argument('--fields-json',type=Path,help='Existing field inventory with id, k17, dapi and split')
    parser.add_argument('--dapi',type=Path,help='Optional corresponding DAPI TIFF for --image')
    parser.add_argument('--split',choices=('train','val','test','inference_only'))
    parser.add_argument('--field',action='append',help='Exact archived source field key, repeatable')
    parser.add_argument('--output',type=Path,help='New output directory. Optional for --image.')
    parser.add_argument('--weights',type=Path,required=True,help='Trained K17 YOLO checkpoint (.pt)')
    parser.add_argument('--dapi-model',type=Path,help='Trained DAPI foreground model (.npz)')
    parser.add_argument('--registration',choices=('nominal-2x',))
    parser.add_argument('--confidence',type=float,default=.325)
    parser.add_argument('--dapi-cutoff',type=float,default=.66)
    parser.add_argument('--device',default='cpu',help='CPU by default. Use 0 for the first CUDA GPU.')
    parser.add_argument('--batch',type=int,default=12)
    args = parser.parse_args(arguments)
    if args.batch<1:
        parser.error('--batch must be positive')
    if args.split and args.fields_json is None:
        parser.error('--split requires --fields-json')
    if args.image is None and args.output is None:
        parser.error('--output is required for multiple-field inputs')
    if args.image is not None and args.field:
        parser.error('--field is for multiple-field inputs')
    if args.dapi is not None:
        if args.image is None:
            parser.error('--dapi requires --image')
        if args.dapi_model is None:
            parser.error('--dapi requires --dapi-model')
        args.registration = args.registration or 'nominal-2x'
    if not .01<=args.confidence<=1 or not 0<args.dapi_cutoff<1:
        parser.error('Invalid confidence or DAPI threshold')
    predict(args)


if __name__=='__main__':
    main()
