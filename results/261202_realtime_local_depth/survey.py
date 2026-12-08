# 원본 좌우 동영상을 같은 프레임 번호로 열고(video_pair, next_pair), contours.npz에서
# 프레임별 윤곽 좌표와 시작 인덱스를 가져옵니다(masks_data). 보정 정보로 정렬 컨텍스트 CTX를 초기화합니다.

from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import pandas as pd
import realtime_depth as rt

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PREV=OUT.parent/'261201_triangulation_vs_fs'
sys.path.insert(0,str(PREV))
from contours import contour,rect_contour,filled
import geometry
CAL=ROOT/'results/instrument00_depth_b5p804/calibration_b5p804.json'
DYN=PREV/'task2_dynamic/100-mm'
RULES=['center_3','center_5','center_10pct','center_15pct']+[f'{direction}_{amount}' for amount in [10,15,20,'rim'] for direction in ['up','down','left','right']]
cv.setNumThreads(1)
CTX=rt.init_stereo_rectifier(CAL)
assert abs(CTX.fx-871.465703)<1e-6
def video_pair(start=0):
    caps=[cv.VideoCapture(str(ROOT/f'inputs/drive_followup/sphere/100-mm/{s}_0000.mp4'),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]) for s in ['left','right']]
    for cap in caps:
        assert cap.isOpened() and int(cap.get(cv.CAP_PROP_FRAME_COUNT))==1331
        if start:assert cap.set(cv.CAP_PROP_POS_FRAMES,start)
    return caps
def next_pair(caps):
    v=[cap.read() for cap in caps];assert all(ok for ok,_ in v)
    return [im for _,im in v]
def static_pair():
    raw=[cv.imread(str(ROOT/f'inputs/sphere/{s}_0050.png')) for s in ['left','right']]
    return raw,filled(rect_contour(contour(raw[0])))
def geom(mask):
    m=cv.moments(mask.astype(np.uint8),binaryImage=True)
    if m['m00']==0:return None
    return (m['m10']/m['m00'],m['m01']/m['m00']),np.sqrt(m['m00']/np.pi)
def masks_data():
    with np.load(DYN/'contours.npz') as c: return c['xy'],c['starts']
def metrics(pair,mask,frame,state):
    shape=mask.shape
    g=geom(mask)
    if g:
        l,r=rt.prepare_pair(*pair)
        d=rt._matcher(True).compute(l,r).astype(np.float32)/16
        reverse=rt._matcher(True,True).compute(r,l).astype(np.float32)/16
        rawgray=cv.cvtColor(pair[0],cv.COLOR_BGR2GRAY)
    rows=[]
    for rule in RULES:
        info=dict(frame=frame,state=state,rule=rule,roi_px=0,valid_px=0,lrc_px=0)
        if g:
            center,radius=rt.sphere_patch(rule,*g,mask)
            ys,xs=rt.disk_pixels(center,radius,shape,mask)
            vals=d[ys,xs];ok=(vals>0)&(vals<=xs)
            xr=np.rint(xs[ok]-vals[ok]).astype(int);rv=reverse[ys[ok],xr]
            consistent=(rv>=-191)&(rv<0)&(xr-rv<=shape[1]-1)&(abs(vals[ok]+rv)<=1)
            dep=CTX.fx*CTX.B/vals[ok]
            info.update(x=center[0],y=center[1],radius_px=radius,roi_px=len(xs),valid_px=ok.sum(),lrc_px=consistent.sum(),
                        z_mm=CTX.fx*CTX.B/np.median(vals[ok]) if dep.size else np.nan,
                        spatial_sd_mm=dep.std() if dep.size else np.nan,
                        bright245_pct=100*(rawgray[ys,xs]>=245).mean() if len(xs) else np.nan,
                        gray_mean=rawgray[ys,xs].mean() if len(xs) else np.nan)
        rows.append(info)
    return rows
def survey_chunk(start):
    pts,idx=masks_data()
    caps=video_pair(start)
    states=pd.read_csv(DYN/'motion.csv').state
    rows=[]
    for i in range(start,min(start+56,1331)):
        pair=CTX.rectify(*next_pair(caps))
        mask=filled(pts[idx[i]:idx[i+1]])
        rows+=metrics(pair,mask,i,states.iat[i])
    for cap in caps:cap.release()
    return rows
def main():
    raw,mask=static_pair();pair=CTX.rectify(*raw)
    for i in range(2):assert np.array_equal(geometry.rectify(raw[i],i),pair[i])
    static=pd.DataFrame(metrics(pair,mask,0,'static50'))
    static['abs_error_mm']=(static.z_mm-50).abs()
    static.to_csv(OUT/'static50_candidates.csv',index=False)
    print(static[['rule','valid_px','abs_error_mm']].to_string(index=False),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for chunk in pool.map(survey_chunk,range(0,1331,56)):
            rows.extend(chunk)
            print(len(rows)//len(RULES),flush=True)
    t=pd.DataFrame(rows)
    assert len(t)==1331*len(RULES)
    t['abs_delta_mm']=t.groupby('rule').z_mm.diff().abs()
    t['jump_over10_mm']=t.abs_delta_mm.gt(10).where(t.abs_delta_mm.notna()).astype('boolean')
    t['valid_pct']=100*t.valid_px/t.roi_px.replace(0,np.nan)
    t['lrc_valid_pct']=100*t.lrc_px/t.valid_px.replace(0,np.nan)
    t.to_csv(OUT/'dynamic100_candidates.csv',index=False)
if __name__=='__main__':main()
