# 구체 윤곽을 검출하고 정렬 좌표로 옮기거나 채워진 마스크로 변환합니다.
# 이번 영상은 이미 저장된 윤곽 좌표를 사용합니다. filled()가 그 좌표를 960×540 실루엣으로 복원합니다.

from geometry import *

def sphere(im):
    small=cv2.resize(im,(480,270),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),0),cv2.HOUGH_GRADIENT,1,20,param1=60,param2=21,minRadius=8,maxRadius=75)
    good=[]
    if circles is None:return None
    yy,xx=np.ogrid[:270,:480]
    for x,y,r in circles[0]:
        if min(x-r,y-r,479-x-r,269-y-r)<2:continue
        d=np.hypot(xx-x,yy-y);contrast=float(np.median(gray[(d>r*1.08)&(d<r*1.24)]))-np.median(gray[d<.85*r])
        if contrast>22:good.append((contrast,x,y,r))
    if not good:return None
    _,x,y,r=max(good);x=4*x+1.5;y=4*y+1.5;r*=4
    x0=max(0,int(x-1.3*r));y0=max(0,int(y-1.3*r))
    g=cv2.cvtColor(im[y0:int(y+1.3*r)+1,x0:int(x+1.3*r)+1],cv2.COLOR_BGR2GRAY)
    yy,xx=np.ogrid[:g.shape[0],:g.shape[1]];d=np.hypot(xx+x0-x,yy+y0-y)
    th=(float(np.median(g[d<.85*r]))+np.median(g[(d>1.08*r)&(d<1.24*r)]))*.5
    cs,_=cv2.findContours(((d<1.15*r)&(g<th)).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cs:return None
    ct=max(cs,key=cv2.contourArea)
    if cv2.contourArea(ct)<.65*np.pi*r*r:return None
    return ct+np.array([[[x0,y0]]],np.int32)

def contour(im,offset=0):
    # Fixed field around the sphere: excludes dark perimeter vignetting in the WLI captures.
    gray=cv2.cvtColor(im[100:1060,400:1500],cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(7,7),1.5)
    otsu=cv2.threshold(blur,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[0]
    mask=cv2.threshold(blur,otsu+offset,255,cv2.THRESH_BINARY_INV)[1]
    cs=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    c=max(cs,key=cv2.contourArea);x,y,w,h=cv2.boundingRect(c)
    assert min(x,y)>0 and x+w<gray.shape[1] and y+h<gray.shape[0]
    return c.reshape(-1,2)+[400,100]

def rect_contour(c):
    pts=cv2.undistortPointsIter(c.reshape(-1,1,2).astype(np.float64),*[np.array(spec[k+'1']) for k in ('K','D','R','P')],(3,50,1e-10))
    return np.rint((pts.reshape(-1,2)+.5)*.5-.5).astype(np.int32)
def filled(c):
    m=np.zeros((540,960),np.uint8)
    if len(c):cv2.fillPoly(m,[c],1)
    return m.astype(bool)
