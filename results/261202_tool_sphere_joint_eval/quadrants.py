# 구체 실루엣에서 방위별 측정 위치를 정합니다. point()는 중심에서 좌하단(7시 30분)
# 경계를 찾은 뒤 10 px 안쪽으로 이동한 위치를 반환합니다. 오른쪽 패널의 측정 지점에 사용합니다.

from pathlib import Path
import sys, json
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'261202_realtime_local_depth'))
from survey import CTX,rt,static_pair,video_pair,next_pair,masks_data,filled,geom,DYN
DIRECTIONS={'LL':(-1,1),'UR':(1,-1),'LR':(1,1)}
DISTANCES=['0.2R','0.35R','0.5R','0.65R','10px','15px','20px','rim10']
RULES=[('center','0')]+[(q,a) for q in DIRECTIONS for a in DISTANCES]
def point(mask,center,r,q,a):
    if q=='center':return center
    u=np.array(DIRECTIONS[q])/np.sqrt(2)
    if a=='rim10':
        t=np.arange(0,2*r+10,.5)
        xy=np.rint(center+t[:,None]*u).astype(int)
        inside=(xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
        vals=np.zeros(len(t),bool);vals[inside]=mask[xy[inside,1],xy[inside,0]]
        edge=t[np.flatnonzero(~vals)[0]]-.5 if (~vals).any() else t[-1]
        dist=max(0,edge-10)
    else:dist=float(a[:-1])*r if a.endswith('R') else float(a[:-2])
    return center+u*dist

def measure(pair,m,idx):
    props=geom(m)
    if props:
        c,r=props;c=np.array(c)
        l,right=rt.prepare_pair(*pair)
        d=rt._matcher(True).compute(l,right).astype('f')/16
        rev=rt._matcher(True,True).compute(right,l).astype('f')/16
        gray=cv.cvtColor(pair[0],cv.COLOR_BGR2GRAY)
    rows=[]
    for q,a in RULES:
        row=dict(frame=idx,quadrant=q,distance=a,n=0,valid=0,lrc=0,glare=0,glarevalid=0,leftstrip=0,nearcap=0)
        if props:
            p=point(m,c,r,q,a); yy,xx=rt.disk_pixels(p,3,m.shape,m)
            v=d[yy,xx];ok=(v>0)&(v<=xx);xr=np.rint(xx[ok]-v[ok]).astype(int)
            dr=rev[yy[ok],xr];consistent=(dr>=-191)&(dr<0)&(xr-dr<m.shape[1])&(abs(dr+v[ok])<=1)
            glare=gray[yy,xx]>=245
            row.update(n=len(xx),valid=ok.sum(),lrc=consistent.sum(),x=p[0],y=p[1],radius=r,
                       glare=glare.sum(),glarevalid=(glare&ok).sum(),leftstrip=(xx<192).sum(),nearcap=(v[ok]>=190).sum(),
                       z=CTX.fx*CTX.B/np.median(v[ok]) if ok.any() else np.nan,
                       sd=(CTX.fx*CTX.B/v[ok]).std() if ok.any() else np.nan)
        rows.append(row)
    return rows
def part(start):
    cv.setNumThreads(1);pts,ix=masks_data();caps=video_pair(start);rows=[]
    for i in range(start,min(start+50,1331)):
        pair=CTX.rectify(*next_pair(caps));rows+=measure(pair,filled(pts[ix[i]:ix[i+1]]),i)
    for cap in caps:cap.release()
    pd.DataFrame(rows).to_csv(OUT/f'parts/q{start:04d}.csv',index=False)
    return start
def main():
    (OUT/'parts').mkdir(exist_ok=True)
    raw,m=static_pair();s=pd.DataFrame(measure(CTX.rectify(*raw),m,0));s.to_csv(OUT/'static50.csv',index=False)
    with ProcessPoolExecutor(8) as pool:
        for i in pool.map(part,range(0,1331,50)): print(i,flush=True)
    t=pd.concat([pd.read_csv(p) for p in sorted((OUT/'parts').glob('q*.csv'))],ignore_index=True)
    assert len(t)==1331*25 and not t.duplicated(['frame','quadrant','distance']).any()
    keys=['quadrant','distance'];t['delta']=t.groupby(keys).z.diff().abs()
    t['valid_pct']=100*t.valid/t.n.replace(0,np.nan);t['lrc_pct']=100*t.lrc/t.valid.replace(0,np.nan)
    t['motion']=pd.read_csv(DYN/'motion.csv').state.to_numpy()[t.frame]
    t.to_csv(OUT/'dynamic100.csv',index=False);rows=[]
    for (q,a),g in t.groupby(keys,sort=False):
        a=str(a);st=s[(s.quadrant==q)&(s.distance==a)].iloc[0];dd=g.delta.dropna()
        rows.append(dict(q=q,offset=a,static_z=st.z,abs50=abs(st.z-50),static_sd=st.sd,static_valid=100*st.valid/st.n,
                         frames=g.z.count(),valid=100*g.valid.sum()/g.n.sum(),lrc=100*g.lrc.sum()/g.valid.sum(),delta_sd=dd.std(ddof=0),
                         spikes=(dd>10).sum(),spike_pct=100*(dd>10).mean(),z_median=g.z.median(),leftstrip_pct=100*g.leftstrip.sum()/g.n.sum(),
                         nearcap_pct=100*g.nearcap.sum()/g.valid.sum(),glare_pct=100*g.glare.sum()/g.n.sum(),glare_pixels=g.glare.sum(),
                         glare_valid_pct=100*g.glarevalid.sum()/g.glare.sum() if g.glare.sum() else np.nan))
    summary=pd.DataFrame(rows);ll=summary[summary.q=='LL']
    # Equal ranks for five dynamic criteria. Static error serves as a tie-break.
    ranks=ll[['frames','valid','lrc']].rank(ascending=False).sum(axis=1)+ll[['delta_sd','spike_pct']].rank().sum(axis=1)
    summary.loc[ll.index,'stability_rank_sum']=ranks
    best=summary.loc[ll.index].sort_values(['stability_rank_sum','abs50']).iloc[0]
    summary.to_csv(OUT/'quadrants_summary.csv',index=False)
    (OUT/'selected.json').write_text(json.dumps(dict(quadrant='LL',offset=best.offset,rule='equal-rank dynamic; static error tie-break'),indent=2))
    print(best)
if __name__=='__main__':main()
