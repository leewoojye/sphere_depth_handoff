# 전체 시차맵 방식과 표적별 시차맵 방식의 국소 깊이를 비교한 실험 모듈입니다.
# 원래 모듈 구성에 따라 가져오는 파일이며, 초기화할 때 같은 폴더의 selected.json에서 구체 위치 규칙을 읽습니다.

from datetime import datetime
from time import perf_counter
import json,sys
import cv2 as cv
import numpy as np
import pandas as pd
from quadrants import DYN,OUT,CTX,rt,video_pair,next_pair,masks_data,filled,geom,point
from contours import sphere
RULE=json.loads((OUT/'selected.json').read_text())['offset']
S=OUT.parent/'261201_instrument00_sgbm_eval'
def sphere_pixels(mask):
    g=geom(mask)
    if g is None:return None
    c,r=g
    xy=point(mask,np.array(c),r,'LL',RULE)
    return rt.disk_pixels(xy,3,mask.shape,mask)
def read_patch(d,coords):
    yy,xx=coords;v=d[yy,xx];v=v[np.isfinite(v)&(v>0)]
    return (CTX.fx*CTX.B/float(np.median(v)) if v.size else np.nan,len(v),len(xx))
def single(raw,coords,options):
    pair=CTX.rectify(*raw);yy,xx=coords
    d=rt.compute_disparity_sgbm(*pair,roi_bbox=(xx.min(),yy.min(),np.ptp(xx)+1,np.ptp(yy)+1),**options)
    return read_patch(d,coords)
def integrated(raw,patches,options=None):
    pair=CTX.rectify(*raw);d=rt.compute_disparity_sgbm(*pair,**(options or {}))
    return {k:read_patch(d,v) for k,v in patches.items() if v is not None}
def independent(raw,patches,options=None):
    return {k:single(raw,v,(options or {}).get(k,{})) for k,v in patches.items() if v is not None}
def run(raw,patches,i,ds,reps=1):
    times={'A':[],'B':[]};res={}
    idx=int(i) if isinstance(i,int) else sum(map(ord,i))
    for repeat in range(reps):
        order=['A','B'] if (idx+repeat)%2==0 else ['B','A']
        for k in order:
            start=perf_counter()
            res[k]=(integrated if k=='A' else independent)(raw,patches)
            times[k].append((perf_counter()-start)*1000)
    rows=[]
    for k in times:
        row=dict(dataset=ds,frame=i,arch=k,ms=np.mean(times[k]),reps=reps)
        for kind in patches:
            z,val,n=res[k].get(kind,(np.nan,0,0));row.update({kind+'_z':z,kind+'_valid':val,kind+'_n':n})
        rows.append(row)
    return rows
def capture(i):
    caps=video_pair(i);raw=next_pair(caps)
    for cap in caps:cap.release()
    return raw
def main(start,count,wide=False):
    cv.setNumThreads(2);pts,ix=masks_data(); parts=OUT/'parts';rows=[]
    if start==0:
        tab=pd.read_csv(S/'bilateral_tools/landmarks/depth_per_landmark.csv').query("side=='Left'").set_index(['frame','region'])
        if wide:
            motion=pd.read_csv(DYN/'motion.csv')
            eligible=motion.query('y_native < 325 and x_native == x_native').sort_values('x_native')
            varied=eligible.iloc[np.linspace(0,len(eligible)-1,14).round().astype(int)].frame.to_numpy()
        for k,e in enumerate(json.loads((S/'provenance.json').read_text())['frames']):
            key=e['frame'];a=tab.loc[(key,'apex')];b=tab.loc[(key,'inward_10')]
            u=np.subtract(*np.array(e['holes']));u=u/np.linalg.norm(u);xy=np.rint([a.x,a.y]+10*u)
            np.testing.assert_equal(xy,[b.x,b.y]);m=cv.imread(str(S/'masks'/key/'Instrument_Full.png'),0)>0
            tool=rt.disk_pixels(xy,3,m.shape,m);raw=[cv.imread(e[s]) for s in ['left','right']]
            if k==0:run(raw,{'tool':tool},key,'warmup')
            if not wide:rows+=run(raw,{'tool':tool},key,'tool14',3)
            i=int(varied[k]) if wide else 249+k;ball=capture(i);m=filled(pts[ix[i]:ix[i+1]]);sph=sphere_pixels(m)
            # Use one native horizontal seam for both eyes. Keep sphere and tool at native coordinates.
            edges=[sphere(im) for im in ball]
            assert edges[0] is not None
            bottom=max(ct[:,:,1].max() for ct in edges if ct is not None) + (20 if edges[1] is None else 0)
            xx=int(2*xy[0]);yy=int(2*xy[1]);tool_top=min(CTX.maps[0][1][yy-8:yy+9,xx-8:xx+9].min(),CTX.maps[1][1][yy-18:yy+19,xx-190:xx+9].min())
            assert bottom+10<tool_top
            seam=int((bottom+tool_top)/2)
            joint=[np.concatenate((src[:seam],dst[seam:]),axis=0) for src,dst in zip(ball,raw)]
            patches={'tool':tool,'sphere':sph}
            entries=run(joint,patches,key,'joint14_wide' if wide else 'joint14',5)
            for entry in entries:entry.update(sphere_frame=i,seam_native=seam)
            rows+=entries
            if k==0 and not wide:
                # Check parameter coupling by toggling filtering and photometric normalization.
                sig=[];base=independent(joint,patches)
                for part in patches:
                    p={'use_p1':False,'use_f1':False}
                    modes={'B':independent(joint,patches,{part:p}),'A':integrated(joint,patches,p)}
                    other='sphere' if part=='tool' else 'tool'
                    assert modes['B'][other]==base[other]
                    for arch,res in modes.items():
                        for ob,(z,n,total) in res.items():sig.append(dict(tune=part,arch=arch,target=ob,z=z,valid=n))
                for arch,res in [('A',integrated(joint,patches)),('B',base)]:
                    for ob,(z,n,total) in res.items():sig.append(dict(tune='default',arch=arch,target=ob,z=z,valid=n))
                pd.DataFrame(sig).to_csv(OUT/'tuning_check.csv',index=False)
                im=CTX.rectify(*joint)[0]
                for label,co in patches.items():
                    Y,X=co;x,y=round(X.mean()),round(Y.mean())
                    cv.circle(im,(x,y),7,(0,240,255),1);cv.putText(im,label,(x+10,y+5),0,.65,(0,240,255),2,cv.LINE_AA)
                cv.putText(im,'Stereo composite / workload test',(14,30),0,.8,(255,255,255),2,cv.LINE_AA)
                cv.imwrite(str(OUT/'joint_benchmark_input.png'),im)
        pd.DataFrame(rows).to_csv(parts/('architecture_wide.csv' if wide else 'architecture_other.csv'),index=False);rows=[]
        if wide:return
    caps=video_pair(start)
    for i in range(start,min(start+count,1331)):
        raw=next_pair(caps);m=filled(pts[ix[i]:ix[i+1]]);p={'sphere':sphere_pixels(m)}
        if i==start:run(raw,p,i,'warmup')
        rows+=run(raw,p,i,'dynamic100')
    for cap in caps:cap.release()
    pd.DataFrame(rows).to_csv(parts/f'arch{start:04d}.csv',index=False)
    print(start,len(rows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),'--wide' in sys.argv)
