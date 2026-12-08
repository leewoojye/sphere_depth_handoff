# 구체 3패널 영상을 만드는 진입점입니다. movie()는 좌우 영상과 프레임별 윤곽을 읽고,
# box_depth()는 박스 왼쪽 208 px, 다른 방향 24 px까지 포함해 SGBM 시차를 계산합니다.
# 가운데 패널은 박스 내부의 깊이만 80~160 mm 고정 색 범위로 표시합니다.
# 이 배포본은 루트의 render_sphere.py로 실행하세요. 원본의 instrument()는 별도 도구 실험용입니다.

"""Render meeting figures from the saved rectified landmarks and sphere contours."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

OUT = Path(__file__).resolve().parent
RES = OUT.parent
sys.path.insert(0, str(RES / '261202_patch_bias_and_margin'))
import margin_benchmark as previous
from quadrants import point
from survey import CTX, rt, geom, filled, masks_data, video_pair, next_pair

WHITE = (246, 246, 246)
INK = (27, 29, 32)
GOLD = (15, 217, 255)
PINK = (225, 87, 255)
FONT = cv.FONT_HERSHEY_SIMPLEX
AA = cv.LINE_AA
LUT = cv.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv.COLORMAP_TURBO)[:, 0]


def put(im, s, xy, size=.6, color=WHITE, width=1):
    cv.putText(im, s, xy, FONT, size, color, width, AA)


def depth_colors(disparity, lo, hi):
    valid = np.isfinite(disparity) & (disparity > 0)
    out = np.zeros((*disparity.shape, 3), np.uint8)
    z = CTX.fx * CTX.B / disparity[valid]
    out[valid] = LUT[np.rint(np.clip((z-lo)/(hi-lo), 0, 1)*255).astype(np.uint8)]
    return out


def colorbar(im, x, y, w, lo, hi):
    im[y:y+11, x:x+w] = LUT[np.linspace(0, 255, w).astype(np.uint8)]
    put(im, f'{lo} mm', (x, y+31), .50)
    put(im, f'{hi} mm', (x+w-67, y+31), .50)


def save(name, img):
    if not cv.imwrite(str(OUT / name), img):
        raise OSError(name)


def tool_view(im, apex, patch, coords):
    # Zoom is built before annotation so the r=3 circle and each sampled pixel stay legible.
    ax, ay = apex
    px, py = patch
    x = int(np.clip((ax+px)//2-28, 0, im.shape[1]-56))
    y = int(np.clip((ay+py)//2-20, 0, im.shape[0]-40))
    crop = im[y:y+40, x:x+56].copy()
    yy, xx = coords
    crop[yy-y, xx-x] = PINK
    ins = cv.resize(crop, (168, 120), interpolation=cv.INTER_NEAREST)
    def zpt(p):
        return ((p[0]-x)*3+1, (p[1]-y)*3+1)
    cv.drawMarker(ins, zpt(apex), GOLD, cv.MARKER_TILTED_CROSS, 13, 2, AA)
    cv.circle(ins, zpt(patch), 11, WHITE, 1, AA)
    view = cv.resize(im, (480,270), interpolation=cv.INTER_AREA)
    cv.rectangle(view, (x//2,y//2), ((x+56)//2,(y+40)//2), WHITE, 1)
    cv.drawMarker(view, (ax//2,ay//2), GOLD, cv.MARKER_TILTED_CROSS, 9, 1, AA)
    cv.circle(view, (px//2,py//2), 2, PINK, 1, AA)
    view[5:125, 306:474] = ins
    cv.rectangle(view, (305,4),(474,125), WHITE, 1)
    return view


def instrument():
    s = previous.old.S
    frames = json.loads((s/'provenance.json').read_text())['frames']
    marks = previous.pd.read_csv(s/'bilateral_tools/landmarks/depth_per_landmark.csv').query("side=='Left'").set_index(['frame','region'])
    ref = previous.pd.read_csv(previous.OUT/'benchmark_frames.csv').query("dataset=='tool14' and model=='A'").set_index('frame')
    assert len(frames)==len(ref)==14
    sheet = np.full((105+7*324, 1960, 3), INK, np.uint8)
    put(sheet, 'Instrument00   /   Left gripper tip', (20,41), 1.10, WHITE, 2)
    put(sheet, 'Rectified left + SGBM depth    |    Insets: gold cross = apex; pink pixels = r <= 3 px patch, 10 px inward', (20,79), .71)
    colorbar(sheet,1450,28,470,60,260)
    for i,e in enumerate(frames):
        name=e['frame']
        pair=CTX.rectify(*(cv.imread(e[k]) for k in ('left','right')))
        mask=cv.imread(str(s/'masks'/name/'Instrument_Full.png'),0)>0
        apex,patch=[tuple(int(v) for v in marks.loc[(name,k),['x','y']]) for k in ('apex','inward_10')]
        coords=rt.disk_pixels(patch,3,mask.shape,mask)
        d=rt.compute_disparity_sgbm(*pair,use_p1=True,use_f1=True)
        z,n,total=previous.old.read_patch(d,coords)
        assert np.isclose(z,ref.loc[name,'tool_z']) and n==ref.loc[name,'tool_valid']
        # Two independent columns read down by movement sequence.
        col,row=divmod(i,7)
        x,y=12+col*977,106+row*324
        put(sheet,name.removeprefix('tool_').replace('_','  /  '),(x,y+27),.76,WHITE,2)
        put(sheet,f'Z {z:.2f} mm    valid {n}/{total} px',(x+540,y+27),.70)
        sheet[y+36:y+306,x:x+480]=tool_view(pair[0],apex,patch,coords)
        sheet[y+36:y+306,x+482:x+962]=tool_view(depth_colors(d,60,260),apex,patch,coords)
    save('instrument00_left_tip_montage.png',sheet)


def box_depth(pair,box):
    x,y,w,h=box
    l,r=rt.prepare_pair(*pair)
    x0,y0=max(0,x-208),max(0,y-24)
    x1,y1=min(960,x+w+24),min(540,y+h+24)
    if x1-x0<=rt.DISPARITIES:
        return np.full((h,w),np.nan,np.float32)
    raw=rt._matcher(True).compute(l[y0:y1,x0:x1],r[y0:y1,x0:x1])
    d=raw[y-y0:y-y0+h,x-x0:x-x0+w].astype(np.float32)/16
    return np.where((d>0)&(d<=np.arange(x-x0,x-x0+w)),d,np.nan)


def movie():
    pts,ix=masks_data()
    caps=video_pair()
    assert len(ix)==1332 and all(cap.get(cv.CAP_PROP_FPS)==30 for cap in caps)
    output=OUT/'sphere_box_and_roi_3panel_h264.mp4'
    writer=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','2880x620','-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    samples=[]
    base=np.full((620,2880,3),INK,np.uint8)
    put(base,'01   Rectified left  /  sphere box',(18,29),.76,WHITE,2)
    put(base,'02   SGBM depth  /  inside sphere box',(978,29),.76,WHITE,2)
    colorbar(base,978,583,570,80,160)
    put(base,'Black: missing or outside box',(1560,604),.60)
    put(base,'100-mm moving sphere    /    960 x 540',(18,605),.68)
    put(base,'Magenta ring: locator    /    white circle: measured patch (r = 3 px)',(1938,605),.65)
    valid_frames=0
    missed={}
    try:
        for i in range(1331):
            pair=CTX.rectify(*next_pair(caps))
            contour=pts[ix[i]:ix[i+1]]
            m=filled(contour)
            canvas=base.copy()
            left,mid,right=[canvas[38:578,x:x+960] for x in (0,960,1920)]
            left[:]=right[:]=pair[0]
            mid[:]=0
            reason='no sphere contour'
            n=total=0
            z=np.nan
            props=geom(m)
            if props:
                c,r=props
                box=cv.boundingRect(m.astype(np.uint8))
                x,y,w,h=box
                center=point(m,np.asarray(c),r,'LL','rim10')
                yy,xx=rt.disk_pixels(center,3,m.shape,m)
                d=box_depth(pair,box)
                mid[y:y+h,x:x+w]=depth_colors(d,80,160)
                values=d[yy-y,xx-x]
                ok=values[np.isfinite(values)]
                total,n=len(values),len(ok)
                if n:
                    z=CTX.fx*CTX.B/float(np.median(ok))
                    valid_frames+=1
                else:
                    reason='left search border' if len(xx) and xx.max()<192 else 'no valid patch disparity'
                for panel in (left,right):
                    cv.rectangle(panel,(x,y),(x+w-1,y+h-1),GOLD,2,AA)
                p=tuple(np.rint(center).astype(int))
                cv.circle(right,p,9,(0,0,0),4,AA)
                cv.circle(right,p,9,PINK,2,AA)
                cv.circle(right,p,3,WHITE,1,AA)
            annotation=f'Z {z:.2f} mm' if n else f'Z n/a ({reason})'
            if not n:
                missed[reason]=missed.get(reason,0)+1
            put(canvas,f'03   F{i:04d}    {annotation}    valid {n}/{total} px',(1938,29),.74,WHITE,2)
            if i in (183,249,258,930):
                samples.append(cv.resize(canvas,(2160,465),interpolation=cv.INTER_AREA))
            writer.stdin.write(canvas.tobytes())
        assert all(not cap.read()[0] for cap in caps)
    finally:
        for cap in caps:cap.release()
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Video encoding failed')
    assert len(samples)==4
    save('sphere_3panel_samples.png',cv.vconcat(samples))
    print('1331 frames;',valid_frames,'valid',missed,flush=True)


if __name__=='__main__':
    instrument()
    movie()
