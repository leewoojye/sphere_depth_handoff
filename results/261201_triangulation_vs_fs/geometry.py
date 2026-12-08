# 보정 JSON을 읽어 좌우 초점거리, 주점, 기선 길이가 서로 일치하는지 검사하고 정렬 맵을 만듭니다.
# contours.py가 이 보정 정보와 영상 기하 함수를 가져옵니다. 가운데 패널용 SGBM 설정은 realtime_depth.py에 있습니다.

from pathlib import Path
import json, subprocess
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CAL = ROOT/'results/instrument00_depth_b5p804/calibration_b5p804.json'
SPHERE = ROOT/'inputs/sphere'
TOOLS = ROOT/'data/instrument00'
MOVIES = ROOT/'inputs/drive_followup/sphere'
MODEL = ROOT/'FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth'
spec = json.loads(CAL.read_text())
B = 5.804
P1,P2,Q = [np.asarray(spec[k]) for k in ('P1','P2','Q')]
assert abs(spec['baseline_mm']-B)<=.001 and abs(np.linalg.norm(spec['T'])-B)<=.001
assert abs(P1[0,0]-P2[0,0])<1e-6 and abs(P1[0,2]-P2[0,2])<1e-6
assert abs(-P2[0,3]/P2[0,0]-B)<.001 and abs(1/Q[3,2]-B)<.001 and abs(Q[2,3]-P1[0,0])<1e-6
FX = P1[0,0]*.5
MAPS = [cv2.initUndistortRectifyMap(*[np.asarray(spec[k+str(i)]) for k in ('K','D','R','P')],(1920,1080),cv2.CV_32FC1) for i in (1,2)]
def rectify(image, idx):
    assert image.shape==(1080,1920,3)
    return cv2.resize(cv2.remap(image,*MAPS[idx],cv2.INTER_LINEAR),(960,540))
def depth(d):
    valid=np.isfinite(d)&(d>0)&(d<=np.arange(d.shape[1])[None,:])
    return np.divide(FX*B,d,out=np.full(d.shape,np.nan,np.float32),where=valid)
def sgbm():
    return cv2.StereoSGBM_create(minDisparity=0,numDisparities=192,blockSize=5,P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,speckleWindowSize=0,speckleRange=0,mode=cv2.STEREO_SGBM_MODE_SGBM)
def raw_match(matcher,images):
    return matcher.compute(*[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in images]).astype('float32')/16
def circle_roi(mask):
    m=cv2.moments(mask.astype('uint8'))
    x,y=m['m10']/m['m00'],m['m01']/m['m00']
    r=np.sqrt(m['m00']/np.pi)*.15
    yy,xx=np.ogrid[:540,:960]
    return (x,y,r),mask&((xx-x)**2+(yy-y)**2<=r*r)
def probe(p):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate','-of','json',str(p)]))['streams'][0]
if __name__=='__main__':
    pairs=[]
    for base,expected in ((SPHERE,5),(TOOLS,14)):
        left=sorted(base.rglob('left_*.png'))
        right=[p.with_name(p.name.replace('left_', 'right_',1)) for p in left]
        assert len(left)==expected and all(p.is_file() for p in right)
        pairs+=list(map(lambda v:list(map(str,v)),zip(left,right)))
    assert MODEL.stat().st_size>1e9
    videos={}
    for mm in (100,200):
        clips=[MOVIES/f'{mm}-mm'/f'{s}_0000.mp4' for s in ('left','right')]
        stats=[probe(p) for p in clips]
        assert stats[0]==stats[1]
        videos.update({str(p):s for p,s in zip(clips,stats)})
    rec=dict(calibration=str(CAL),P1=P1.tolist(),P2=P2.tolist(),Q=Q.tolist(),baseline_mm=B,T_norm_mm=np.linalg.norm(spec['T']),half_fx=FX,static_pairs=pairs,videos=videos,model=str(MODEL),checkpoint_bytes=MODEL.stat().st_size)
    print(json.dumps(rec,indent=2))
    (OUT/'K.txt').write_text(' '.join(map(str,P1[:3,:3].flatten()))+'\n0.005804\n')
