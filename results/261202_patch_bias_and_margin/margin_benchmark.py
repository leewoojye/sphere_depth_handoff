# 측정 패치 왼쪽에 추가 여백을 둔 SGBM과 기존 방식을 비교한 모듈입니다.
# make_visuals.py가 이 모듈을 통해 관련 함수들을 불러옵니다. 영상의 박스 전체를 처리하는 코드는 make_visuals.py의 box_depth()입니다.

from pathlib import Path
from time import perf_counter
import json,sys
import numpy as np
import pandas as pd
import cv2 as cv
OUT=Path(__file__).resolve().parent
PREV=OUT.parent/'261202_tool_sphere_joint_eval'
sys.path.insert(0,str(PREV))
import architectures as old
from quadrants import CTX,rt,video_pair,next_pair,masks_data,filled,geom,point
from survey import CAL,ROOT
cv.setNumThreads(2)
def margin(raw,patches):
    result={}
    for name,coords in patches.items():
        if coords is None:continue
        yy,xx=coords
        l,r=rt.prepare_pair(*CTX.rectify(*raw))
        x0=max(0,int(xx.min())-208);y0=max(0,int(yy.min())-24)
        x1=min(l.shape[1],int(xx.max())+1+24);y1=min(l.shape[0],int(yy.max())+1+24)
        if xx.max()-x0<192 or x1-x0<=192:
            result[name]=(np.nan,0,len(xx));continue
        raw_disp=rt._matcher(True).compute(l[y0:y1,x0:x1],r[y0:y1,x0:x1])
        vals=raw_disp[yy-y0,xx-x0].astype(np.float32)/16
        vals=vals[(vals>0)&(vals<=xx)]
        result[name]=(CTX.fx*CTX.B/float(np.median(vals)) if len(vals) else np.nan,len(vals),len(xx))
    return result
def measure(raw,patches,ds,frame,index,reps):
    methods=[('A',old.integrated),('B',old.independent),('B-margin',margin)]
    times={n:[] for n,_ in methods};last={}
    for j in range(reps):
        for k in range(3):
            n,f=methods[(index+j+k)%3]
            start=perf_counter();out=f(raw,patches);times[n].append((perf_counter()-start)*1000);last[n]=out
    rows=[]
    for n in times:
        row=dict(dataset=ds,frame=frame,model=n,ms=np.mean(times[n]),reps=reps)
        for label in patches:
            z,v,p=last[n].get(label,(np.nan,0,0))
            row.update({label+'_z':z,label+'_valid':v,label+'_pixels':p})
        rows.append(row)
    return rows
def others():
    ref=pd.read_csv(PREV/'architecture_frames.csv')
    marks=pd.read_csv(old.S/'bilateral_tools/landmarks/depth_per_landmark.csv').query("side=='Left' and region=='inward_10'").set_index('frame')
    pts,ix=masks_data();rows=[]
    for k,e in enumerate(json.loads((old.S/'provenance.json').read_text())['frames']):
        key=e['frame'];m=cv.imread(str(old.S/'masks'/key/'Instrument_Full.png'),0)>0
        pos=marks.loc[key]; coords=rt.disk_pixels((pos.x,pos.y),3,m.shape,m)
        raw=[cv.imread(e[s]) for s in ('left','right')]
        if k==0:measure(raw,{'tool':coords},'warmup',key,0,2)
        rows+=measure(raw,{'tool':coords},'tool14',key,k,6)
        for ds in ['joint14_wide','joint14']:
            rec=ref.query('dataset==@ds and frame==@key and arch=="A"').iloc[0]
            i=int(rec.sphere_frame);seam=int(rec.seam_native)
            ball=old.capture(i);mask=filled(pts[ix[i]:ix[i+1]])
            both=[np.concatenate([b[:seam],t[seam:]]) for b,t in zip(ball,raw)]
            rows+=measure(both,{'sphere':old.sphere_pixels(mask),'tool':coords},ds,key,k,6)
    pd.DataFrame(rows).to_csv(OUT/'parts/others.csv',index=False)
def dynamic(start):
    caps=video_pair(start);pts,ix=masks_data();rows=[]
    for i in range(start,min(start+180,1331)):
        raw=next_pair(caps);p={'sphere':old.sphere_pixels(filled(pts[ix[i]:ix[i+1]]))}
        if i==start:measure(raw,p,'warmup',i,i,2)
        rows+=measure(raw,p,'dynamic100',i,i,1)
    for cap in caps:cap.release()
    pd.DataFrame(rows).to_csv(OUT/f'parts/d{start:04d}.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='others':others()
    else:dynamic(int(sys.argv[1]))
    print('completed',sys.argv[1],flush=True)
