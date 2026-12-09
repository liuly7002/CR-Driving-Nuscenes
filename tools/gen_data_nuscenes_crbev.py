#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将已生成的 nuScenes CR-BEV JSON、图像、位姿和轨迹打包。
对应 CR-Driving-Nuscenes: CRBEV/data.py, model.py, train.py。
不生成虚假的 Roach 监督；请配合 CRBEV/data.py 使用。
Python 3.8+; 不读点云。默认严格检查文件，不静默跳过。
"""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
import numpy as np

# ============ 顶部配置 ============
NUSCENES_ROOT = '/media/kemove/8T/ll/1/CR-Driving-Nuscenes/data/sets/nuscenes'
VERSION = 'v1.0-trainval'
TARGET_SPLIT = 'both'  # train / val / both
CRBEV_DIR_NAME = 'nuscenes_crbev_18x18'
CRBEV_LABEL_FOLDER = 'crbev_labels_18x18'
PACKED_DIR_NAME = 'nuscenes_crbev_packed'
CAM_NAME = 'CAM_FRONT'
POSE_CHANNEL = 'LIDAR_TOP'  # 与已验证的标签脚本一致，仅 metadata
INPUT_FRAMES = 1
FUTURE_FRAMES = 6
PACKED_IMAGE_FRAMES = 5  # 保留原 front_img_5 字段；网络只使用第0帧
ROUTE_HORIZON_M = 20.0
ROUTE_INTERVAL_M = 1.0
ROUTE_MAX_LEN = 20
TARGET_POINT_INDEX = 5
TURN_THRESH_DEG = 15.0
SPEED_MODE = 'previous'  # previous: 因果差分；next: 复现 PR-BEV（使用未来位置）
SAVE_PER_SCENE = True
SAVE_LEGACY_NAME = False  # 额外保存 packed_data.npy；主文件 packed_data_normal.npy
SKIP_MISSING = False
BLIND_PER_SIDE = (0,0,1,1,2,0,0,1,2,3,0,1,2,3,4,5,6,7)
BLIND = np.zeros((18,18), dtype=bool)
for r,n in enumerate(BLIND_PER_SIDE):
    if n:
        BLIND[r,:n] = BLIND[r,-n:] = True
ZONE = np.broadcast_to(np.array([3]*5+[2]*5+[1]*8)[:,None],(18,18))
FREE = np.full((18,18),4); FREE[:,7:11] = 5
KEYS = ('front_img_5','risk_map_18x18_6','input_x','input_y','input_theta',
        'future_x','future_y','future_theta','speed','x_target','y_target',
        'target_command','route_world','sample_token','scene_name','frame_tokens',
        'timestamp','future_timestamps','ego_yaw_global')


def wrap_to_pi(a):
    return (a+math.pi)%(2*math.pi)-math.pi


def packed_theta(yaw):
    # data.py: R(pi/2+theta).T @ [dy,dx] -> [right, -forward]
    return wrap_to_pi(math.pi/2-yaw)


def get_pose(nusc, sample):
    sd = nusc.get('sample_data',sample['data'][POSE_CHANNEL])
    p = nusc.get('ego_pose',sd['ego_pose_token'])
    q = np.asarray(p['rotation'],dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q)==0:
        raise ValueError('Invalid ego quaternion: '+sample['token'])
    w,x,y,z = q/np.linalg.norm(q)
    yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    xy = np.asarray(p['translation'][:2],dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError('Invalid ego translation: '+sample['token'])
    return xy,yaw,int(sd.get('timestamp',sample['timestamp']))


def get_scene_samples(nusc,scene):
    samples=[]; token=scene['first_sample_token']; seen=set()
    while token:
        if token in seen: raise ValueError('Cycle in scene '+scene['name'])
        seen.add(token)
        s=nusc.get('sample',token)
        if s['scene_token']!=scene['token']: raise ValueError('Cross-scene sample')
        samples.append(s); token=s['next']
    if len(samples)!=scene['nbr_samples']: raise ValueError('Scene length mismatch '+scene['name'])
    return samples


def validate_label(path):
    with Path(path).open(encoding='utf-8') as f: a=np.asarray(json.load(f))
    if a.shape!=(18,18) or a.dtype.kind not in 'iu' or np.any((a<0)|(a>5)):
        raise ValueError('Expected 18x18 integer classes 0..5: '+str(path))
    if not np.array_equal(a==0,BLIND): raise ValueError('Incorrect fixed blind mask: '+str(path))
    active=~BLIND
    if not np.all((a[active]==ZONE[active])|(a[active]==FREE[active])):
        raise ValueError('Incorrect zone or free-space class: '+str(path))
    return a


def relative_paths(nusc,s,split,args):
    sd=nusc.get('sample_data',s['data'][CAM_NAME])
    img='/' + sd['filename'].lstrip('/')
    label='/' + str(Path(args.labels)/split/CRBEV_LABEL_FOLDER/(s['token']+'.json'))
    # leading slash is the original data.py concatenation convention, not filesystem absolute path
    for p in (img,label):
        if not (args.root/p.lstrip('/')).is_file(): raise FileNotFoundError(str(args.root/p.lstrip('/')))
    validate_label(args.root/label.lstrip('/'))
    return img,label


def resample_route(points):
    # 与 PR-BEV 相同：从当前位姿开始，按累计弧长 1...20m 插值，末尾重复终点。
    p=np.asarray(points,dtype=np.float64)
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(d)>1e-8]
    d,p=d[keep],p[keep]
    wanted=np.arange(1,ROUTE_MAX_LEN+1)*ROUTE_INTERVAL_M
    wanted=np.minimum(wanted,ROUTE_HORIZON_M)
    return np.column_stack([np.interp(wanted,d,p[:,k]) for k in range(2)]).tolist()


def infer_command(yaw,route):
    p=np.asarray(route,dtype=float)
    v=p[min(TARGET_POINT_INDEX,len(p)-1)]-p[0]
    if np.linalg.norm(v)<1e-4: return 4
    delta=wrap_to_pi(math.atan2(v[1],v[0])-yaw)
    threshold=math.radians(TURN_THRESH_DEG)
    return 1 if delta>threshold else 2 if delta<-threshold else 3


def empty_data(): return {k:[] for k in KEYS}


def gen_single_scene(nusc,scene,split,args):
    samples=get_scene_samples(nusc,scene)
    poses=[get_pose(nusc,s) for s in samples]  # 位姿独立于图像/标签存在性，不以零坐标替代
    xy=np.array([p[0] for p in poses]); yaw=np.array([p[1] for p in poses]); ts=np.array([p[2] for p in poses])
    if len(ts)>1 and np.any(np.diff(ts)<=0): raise ValueError('Non-monotonic pose timestamps: '+scene['name'])
    theta=[packed_theta(y) for y in yaw]
    paths=[]; stats=Counter(); data=empty_data()
    for s in samples:
        try: paths.append(relative_paths(nusc,s,split,args))
        except (FileNotFoundError,KeyError) as e:
            if not args.skip_missing: raise
            print('[Missing]',s['token'],e); paths.append(None); stats['missing_frames']+=1
    stats['keyframes']=len(samples)
    stats['tail_excluded']=min(FUTURE_FRAMES,len(samples))
    for i in range(len(samples)-FUTURE_FRAMES):
        if args.speed_mode=='previous' and i==0:
            stats['no_previous_speed']+=1; continue
        idxs=list(range(i,i+PACKED_IMAGE_FRAMES))
        if any(paths[j] is None for j in idxs): stats['missing_window']+=1; continue
        a,b=(i-1,i) if args.speed_mode=='previous' else (i,i+1)
        speed=float(np.linalg.norm(xy[b]-xy[a])/((ts[b]-ts[a])/1e6))
        route=resample_route(xy[i:]); target=route[TARGET_POINT_INDEX]
        j=list(range(i+1,i+FUTURE_FRAMES+1))
        row={'front_img_5':[paths[k][0] for k in idxs], 'risk_map_18x18_6':[paths[k][1] for k in idxs],
             'input_x':[float(xy[i,0])],'input_y':[float(xy[i,1])],'input_theta':[theta[i]],
             'future_x':xy[j,0].tolist(),'future_y':xy[j,1].tolist(),'future_theta':[theta[k] for k in j],
             'speed':[speed],'x_target':target[0],'y_target':target[1],'target_command':infer_command(yaw[i],route),
             'route_world':[route],'sample_token':samples[i]['token'],'scene_name':scene['name'],
             'frame_tokens':[samples[k]['token'] for k in idxs],'timestamp':int(ts[i]),
             'future_timestamps':ts[j].tolist(),'ego_yaw_global':float(yaw[i])}
        for k in KEYS: data[k].append(row[k])
    stats['packed']=len(data['sample_token'])
    return data,stats


def validate_pack(data):
    n=len(data['sample_token'])
    if any(len(data[k])!=n for k in KEYS): raise ValueError('Inconsistent dictionary lengths')
    if len(set(data['sample_token']))!=n: raise ValueError('Duplicate current samples')
    for i in range(n):
        if len(data['front_img_5'][i])!=PACKED_IMAGE_FRAMES or len(data['risk_map_18x18_6'][i])!=PACKED_IMAGE_FRAMES: raise ValueError('Expected five frame paths')
        if data['frame_tokens'][i][0]!=data['sample_token'][i]: raise ValueError('Current frame index mismatch')
        for k in ('future_x','future_y','future_theta','future_timestamps'):
            if len(data[k][i])!=FUTURE_FRAMES: raise ValueError(k+' length mismatch')
        for k in ('input_x','input_y','input_theta','speed'):
            if len(data[k][i])!=1: raise ValueError(k+' length mismatch')
        if np.asarray(data['route_world'][i]).shape!=(1,20,2): raise ValueError('route_world shape mismatch')
        if data['target_command'][i] not in (1,2,3,4,5,6): raise ValueError('Invalid command')
        for t,p in zip(data['frame_tokens'][i],data['risk_map_18x18_6'][i]):
            if Path(p).stem!=t: raise ValueError('Label token mismatch')
    return n


def save_pack(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.npy.tmp')
    with tmp.open('wb') as f: np.save(f,data,allow_pickle=True)
    os.replace(tmp,path)


def process_split(nusc,split,args,scene_names):
    from tqdm import tqdm
    scenes=sorted((s for s in nusc.scene if s['name'] in scene_names),key=lambda s:s['name'])
    if len(scenes)!=len(scene_names): raise RuntimeError('Official split incomplete: '+split)
    if args.limit_scenes: scenes=scenes[:args.limit_scenes]
    out=args.output/split; merged=empty_data(); stats=Counter()
    for scene in tqdm(scenes,desc='Packing '+split):
        data,st=gen_single_scene(nusc,scene,split,args); stats.update(st)
        if not validate_pack(data): continue
        if SAVE_PER_SCENE: save_pack(out/scene['name']/'packed_data_normal.npy',data)
        # 仅合并本次实际处理的 scene，不读取旧目录，避免混入旧标签。
        for k in KEYS: merged[k].extend(data[k])
    if not validate_pack(merged): raise RuntimeError('No valid samples: '+split)
    save_pack(out/'packed_data_normal.npy',merged)
    if args.legacy_name: save_pack(out/'packed_data.npy',merged)
    summary=dict(stats); summary.update(split=split,scenes=len(scenes),speed_mode=args.speed_mode,
        labels=args.labels,pose_channel=POSE_CHANNEL,teacher_supervision=False,
        coordinate_convention='global x/y; packed theta=pi/2-yaw; local right,-forward',
        frame_order='current,next1,next2,next3,next4',future_frames=FUTURE_FRAMES,debug_limited=bool(args.limit_scenes))
    (out/'packing_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('[Saved]',out/'packed_data_normal.npy')


def self_test():
    for yaw in (0.,.7,-1.2,math.pi/2,math.pi):
        th=packed_theta(yaw); a=math.pi/2+th
        R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        for forward,right in ((5,0),(0,2),(3,-2)):
            d=np.array([math.cos(yaw)*forward+math.sin(yaw)*right,math.sin(yaw)*forward-math.cos(yaw)*right])
            assert np.allclose(R.T@d[::-1],[right,-forward])
    assert BLIND.sum()==76
    r=resample_route([[0,0],[10,0],[10,10]])
    assert np.allclose(r[0],[1,0]) and np.allclose(r[-1],[10,10])
    assert np.allclose(resample_route([[2,3],[2,3]]),np.tile([2,3],(20,1)))
    assert infer_command(0,resample_route([[0,0],[20,0]]))==3
    print('Self-test passed: coordinate convention, fixed blind mask, route resampling, command')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(NUSCENES_ROOT)); p.add_argument('--labels',default=CRBEV_DIR_NAME)
    p.add_argument('--output',type=Path,default=None); p.add_argument('--split',choices=['train','val','both'],default=TARGET_SPLIT)
    p.add_argument('--speed-mode',choices=['previous','next'],default=SPEED_MODE)
    p.add_argument('--skip-missing',action='store_true',default=SKIP_MISSING)
    p.add_argument('--legacy-name',action='store_true',default=SAVE_LEGACY_NAME)
    p.add_argument('--limit-scenes',type=int,default=0); p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.limit_scenes<0: p.error('--limit-scenes must be nonnegative')
    if Path(args.labels).is_absolute() or '..' in Path(args.labels).parts: p.error('--labels must be relative to --root')
    args.root=args.root.resolve()
    args.output=args.output or args.root/(PACKED_DIR_NAME+('_debug' if args.limit_scenes else ''))
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    nusc=NuScenes(version=VERSION,dataroot=str(args.root),verbose=True)
    for split in (['train','val'] if args.split=='both' else [args.split]):
        process_split(nusc,split,args,set(getattr(splits,split)))

if __name__=='__main__': main()
