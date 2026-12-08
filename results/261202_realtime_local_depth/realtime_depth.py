# 깊이 추정에 공통으로 쓰는 OpenCV 함수입니다. 보정 JSON으로 정렬 맵을 한 번 만들고,
# 좌우 영상을 정렬한 뒤 밝기·대비 정렬과 가우시안 블러를 적용합니다.
# 가운데 패널은 이 모듈의 prepare_pair()와 _matcher(True)를 사용합니다. SGBM 시차 단위는 픽셀입니다.

"""Local optical Z in mm. Inputs to measurement functions are rectified uint8 BGR or gray."""
from dataclasses import dataclass
from pathlib import Path
from threading import local
from time import perf_counter
import json
import cv2 as cv
import numpy as np

DISPARITIES = 192
DEFAULT_SPHERE_RULE = "up_rim"
_local = local()


@dataclass
class StereoContext:
    maps: tuple
    fx: float
    B: float
    native_size: tuple
    image_size: tuple

    def rectify(self, left, right):
        """Original pipeline: native-resolution remap, followed by linear resize."""
        out = []
        for img, maps in zip((left, right), self.maps):
            if img is None or img.shape[1::-1] != self.native_size:
                raise ValueError(f"Expected native images of size {self.native_size}")
            native = cv.remap(img, *maps, cv.INTER_LINEAR)
            out.append(cv.resize(native, self.image_size, interpolation=cv.INTER_LINEAR))
        return tuple(out)


def init_stereo_rectifier(calib_path, image_size=(960, 540)):
    spec = json.loads(Path(calib_path).read_text())
    native = tuple(spec["image_size"])
    size = tuple(image_size)
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("image_size must be a positive (width, height)")
    p1, p2 = (np.asarray(spec[k], dtype=float) for k in ("P1", "P2"))
    assert abs(p1[0, 0] - p2[0, 0]) < 1e-6 and abs(p1[0, 2] - p2[0, 2]) < 1e-6
    assert abs(spec["baseline_mm"] - 5.804) <= .001
    assert abs(-p2[0, 3] / p2[0, 0] - 5.804) <= .001
    maps = tuple(cv.initUndistortRectifyMap(
        *(np.asarray(spec[k+str(i)], dtype=float) for k in ("K", "D", "R", "P")),
        native, cv.CV_32FC1) for i in (1, 2))
    return StereoContext(maps, p1[0, 0] * size[0] / native[0], 5.804, native, size)


def _matcher(filtered, reverse=False):
    if not hasattr(_local, "matchers"):
        _local.matchers = {}
    key = (filtered, reverse)
    if key not in _local.matchers:
        _local.matchers[key] = cv.StereoSGBM_create(
            minDisparity=-191 if reverse else 0, numDisparities=DISPARITIES, blockSize=5,
            P1=600 if filtered else 200, P2=2400 if filtered else 800,
            disp12MaxDiff=192, preFilterCap=31, uniquenessRatio=10 if filtered else 0,
            speckleWindowSize=100 if filtered else 0, speckleRange=2 if filtered else 0,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY if filtered else cv.STEREO_SGBM_MODE_SGBM)
    return _local.matchers[key]


def _gray(img):
    if img.dtype != np.uint8:
        raise ValueError("Expected uint8 rectified image")
    return img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def prepare_pair(left, right, use_p1=True):
    l, r = _gray(left), _gray(right)
    if l.shape != r.shape:
        raise ValueError("Stereo images must have the same dimensions")
    if not use_p1:
        return l, r
    ml, sl = cv.meanStdDev(l)
    mr, sr = cv.meanStdDev(r)
    gain = sl.item() / max(sr.item(), 1.e-6)
    lut = np.rint((np.arange(256, dtype=np.float32)-mr.item())*gain+ml.item()).clip(0,255).astype(np.uint8)
    return cv.GaussianBlur(l,(3,3),.6), cv.GaussianBlur(cv.LUT(r,lut),(3,3),.6)


def compute_disparity_sgbm(left_rect, right_rect, use_p1=True, use_f1=True, roi_bbox=None):
    """Return float32 disparity on the original rectified grid, NaN outside xywh or invalid.
    ROI computation includes 192 left search columns and spatial context for SGBM paths.
    Cropped and full-frame path aggregation can differ. No LRC filtering in either mode.
    """
    l, r = prepare_pair(left_rect, right_rect, use_p1)
    H,W = l.shape
    if W <= DISPARITIES:
        raise ValueError("Image width must exceed the disparity range")
    if roi_bbox is None:
        x,y,w,h = 0,0,W,H
    else:
        x,y,w,h = map(int,roi_bbox)
        if min(x,y)<0 or min(w,h)<=0 or x+w>W or y+h>H:
            raise ValueError("roi_bbox must be an in-frame (x,y,width,height)")
    out = np.full((H,W),np.nan,np.float32)
    if x+w<=DISPARITIES:
        return out
    x0,x1 = max(0,x-DISPARITIES-48),min(W,x+w+48)
    y0,y1 = max(0,y-48),min(H,y+h+48)
    raw = _matcher(use_f1).compute(l[y0:y1,x0:x1],r[y0:y1,x0:x1])
    d = raw[y-y0:y-y0+h,x-x0:x-x0+w].astype(np.float32)/16
    ok = (d>0)&(d<=np.arange(x,x+w))
    out[y:y+h,x:x+w] = np.where(ok,d,np.nan)
    return out


def sphere_patch(rule, center, radius, mask=None):
    cx,cy = map(float,center)
    if not np.isfinite([cx,cy,radius]).all() or radius<=0:
        raise ValueError("Sphere geometry must be finite and radius positive")
    if rule.startswith("center_"):
        distance=rule.split("_")[1]
        return (cx,cy), {"3":3., "5":5., "10pct":radius*.10, "15pct":radius*.15}[distance]
    direction, amount=rule.split("_")
    ax,ay={"up":(0,-1),"down":(0,1),"left":(-1,0),"right":(1,0)}[direction]
    if amount=="rim":
        # A contour supplied by the caller gives the actual cardinal intersection.
        extent=radius
        if mask is not None and 0 <= round(cx) < mask.shape[1] and 0 <= round(cy) < mask.shape[0]:
            ix,iy=round(cx),round(cy)
            line=np.flatnonzero(mask[iy,:] if ax else mask[:,ix])
            if line.size:
                u=cx if ax else cy
                extent=line[-1]-u if ax+ay>0 else u-line[0]
        shift=max(0.,extent-10)
    else:
        shift=float(amount)
    return (cx+ax*shift,cy+ay*shift),3.


def disk_pixels(center, radius, shape, mask=None):
    x,y=center
    if not np.isfinite([x,y,radius]).all() or radius<0:
        raise ValueError("Invalid circular patch")
    h,w=shape
    x0,x1=max(0,int(np.ceil(x-radius))),min(w,int(np.floor(x+radius))+1)
    y0,y1=max(0,int(np.ceil(y-radius))),min(h,int(np.floor(y+radius))+1)
    yy,xx=np.mgrid[y0:max(y0,y1),x0:max(x0,x1)]
    inside=(xx-x)**2+(yy-y)**2<=radius**2
    if mask is not None:
        if mask.shape!=shape:
            raise ValueError("Mask and rectified frame sizes differ")
        inside &= mask[yy,xx].astype(bool)
    return yy[inside],xx[inside]


@dataclass(frozen=True)
class DepthResult:
    z_mm: float
    valid_pixels: int
    roi_pixels: int
    elapsed_ms: float


def _measure(left,right,center,radius,ctx,mask,local_roi,use_p1,use_f1,start):
    if left.shape[1::-1]!=ctx.image_size or right.shape[:2]!=left.shape[:2]:
        raise ValueError("Rectified dimensions do not match calibration")
    yy,xx=disk_pixels(center,radius,left.shape[:2],mask)
    vals=np.empty(0,np.float32)
    if xx.size:
        bbox=None
        if local_roi:
            bbox=(xx.min(),yy.min(),np.ptp(xx)+1,np.ptp(yy)+1)
        d=compute_disparity_sgbm(left,right,use_p1,use_f1,bbox)
        vals=d[yy,xx];vals=vals[np.isfinite(vals)]
    z=ctx.fx*ctx.B/float(np.median(vals)) if vals.size else np.nan
    return DepthResult(z,int(vals.size),int(xx.size),1000*(perf_counter()-start))


def extract_tool_depth(left_rect,right_rect,tip_xy,axis_unit_vec,stereo_ctx,offset_px=10,radius_px=3,
                       *,mask=None,local_roi=True,use_p1=True,use_f1=True):
    """axis_unit_vec points FROM the tip TOWARDS the shaft on the rectified left image."""
    start=perf_counter();axis=np.asarray(axis_unit_vec,dtype=float)
    if axis.shape!=(2,) or not np.isfinite(axis).all() or np.linalg.norm(axis)==0:
        raise ValueError("Expected a nonzero inward axis vector")
    center=np.rint(np.asarray(tip_xy)+axis/np.linalg.norm(axis)*offset_px)
    return _measure(left_rect,right_rect,center,radius_px,stereo_ctx,mask,local_roi,use_p1,use_f1,start)


def extract_sphere_depth(left_rect,right_rect,sphere_center_xy,sphere_radius_px,stereo_ctx,
                         *,rule=None,mask=None,local_roi=True,use_p1=True,use_f1=True):
    """Center, visible silhouette radius and optional left mask are in rectified pixels."""
    start=perf_counter()
    if sphere_center_xy is None:
        return DepthResult(np.nan,0,0,1000*(perf_counter()-start))
    center,r=sphere_patch(rule or DEFAULT_SPHERE_RULE,sphere_center_xy,sphere_radius_px,mask)
    return _measure(left_rect,right_rect,center,r,stereo_ctx,mask,local_roi,use_p1,use_f1,start)
