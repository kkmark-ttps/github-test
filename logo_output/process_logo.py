import cv2, numpy as np
S=4
img=cv2.imread('up4.png').astype(np.float32)/255.0  # BGR
gray0=cv2.cvtColor((img*255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
hsv0=cv2.cvtColor((img*255).astype(np.uint8),cv2.COLOR_BGR2HSV)
H,W=img.shape[:2]
# 1) helmets -> red (on opaque image, before alpha)
hsv=cv2.cvtColor((img*255).astype(np.uint8),cv2.COLOR_BGR2HSV)
polys=[((184,204),[(120,255),(165,215),(240,200),(300,212),(390,295),(330,302),(195,302),(140,285)]),
 ((234,194),[(105,250),(150,215),(240,200),(300,215),(350,270),(320,292),(200,297),(130,287)]),
 ((283,184),[(100,240),(130,195),(220,175),(300,190),(330,230),(320,272),(200,282),(110,282)])]
poly=np.zeros((H,W),np.uint8)
for (ox,oy),pts in polys:
    p=np.array([[(ox+x/20)*S,(oy+y/20)*S] for x,y in pts],np.int32)
    cv2.fillPoly(poly,[p],1)
hm=(poly>0)&(hsv[...,2]>95)&(hsv[...,1]>35)
hm=hm.astype(np.uint8)
hmf=cv2.GaussianBlur(hm.astype(np.float32),(5,5),1.2)[...,None]
red=np.zeros_like(img); 
v=hsv[...,2].astype(np.float32)/255.0
shade=np.clip((v-0.45)/0.5,0.35,1.0)
red[...,2]=0.90*shade; red[...,1]=0.10*shade; red[...,0]=0.12*shade  # BGR
img=img*(1-hmf)+red*hmf
# 2) color-to-alpha against white
a=np.max(1.0-img,axis=2)
a=np.clip(a,0,1)
safe=np.maximum(a,1e-4)[...,None]
col=np.clip((img-(1-a[...,None]))/safe,0,1)
# 3) pigment adjustments
hsv=cv2.cvtColor(col,cv2.COLOR_BGR2HSV)  # float: H 0-360, S,V 0-1
h,s,vv=hsv[...,0],hsv[...,1],hsv[...,2]
notred=(1-hmf[...,0])
s=np.clip(s*1.30,0,1)
ochre=((h>=22)&(h<=50))*notred      # brown/ochre mountain
h=np.where(ochre>0, h-(h-26)*0.55, h) # pull toward caramel brown
s=np.where(ochre>0, np.clip(s*1.0,0,1), s)
vv=np.where(ochre>0, vv*0.86, vv)
teal=((h>=160)&(h<=215))
s=np.where(teal, np.clip(s*1.30,0,1), s)
vv=np.where(teal, vv*0.82, vv)
green=((h>=70)&(h<160))
s=np.where(green, np.clip(s*1.15,0,1), s); vv=np.where(green, vv*0.92, vv)
col=cv2.cvtColor(np.dstack([h,s,vv]).astype(np.float32),cv2.COLOR_HSV2BGR)
# watercolor softening on mountain
m=(ochre*(a>0.08)).astype(np.float32)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
prot=((gray0<120)|((hsv0[...,0]>=25)&(hsv0[...,0]<=35)&(hsv0[...,1]>120))|((hsv0[...,1]<40)&(gray0>150)&(gray0<240))).astype(np.uint8)
prot=np.maximum(prot,(hmf[...,0]>0.1).astype(np.uint8))
prot=cv2.GaussianBlur(cv2.dilate(prot,np.ones((9,9),np.uint8)).astype(np.float32),(0,0),2)
m=m*(1-prot)
ms=cv2.GaussianBlur(m,(0,0),6)
num=cv2.GaussianBlur(col*m[...,None],(0,0),7); den=cv2.GaussianBlur(m,(0,0),7)[...,None]
soft=num/np.maximum(den,1e-4)
rng=np.random.default_rng(7)
nz=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),18); nz/=nz.std()
nz2=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),3); nz2/=nz2.std()
tex=1+0.07*nz+0.025*nz2
soft=np.clip(soft*tex[...,None],0,1)
w=(m*ms)[...,None]*0.85
col=col*(1-w)+soft*w
# pale green watercolor wash mixed into the mountain
nz3=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),40); nz3/=nz3.std()
yy=np.linspace(0,1,H,dtype=np.float32)[:,None]
gm=((hsv0[...,0]>=36)&(hsv0[...,0]<=85)&(hsv0[...,1]>55)&(hsv0[...,2]<200)).astype(np.uint8)
gm=cv2.morphologyEx(gm,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
d=cv2.distanceTransform((1-gm).astype(np.uint8),cv2.DIST_L2,5)
t=np.exp(-d/320.0)[...,None]**1.3
t=np.clip(t*(1+0.15*nz3[...,None]),0,1)
pale=np.array([0.62,0.86,0.66],np.float32)   # BGR very light green
deep=np.array([0.30,0.58,0.36],np.float32)   # BGR toward neighbouring green
nb=col[(gm>0)&(a>0.5)]
sel=(gm>0)&(a>0.3)
A=np.clip(a[sel],0,1)**0.55
disp=col[sel]*A[:,None]+(1-A[:,None])
dc=np.median(disp,axis=0).astype(np.float32)
hv=cv2.cvtColor(dc.reshape(1,1,3),cv2.COLOR_BGR2HSV)[0,0]
hv[2]=min(1,hv[2]*1.55); hv[1]*=0.85
dc=cv2.cvtColor(hv.reshape(1,1,3).astype(np.float32),cv2.COLOR_HSV2BGR)[0,0]
At=0.96
nbc=np.clip((dc-(1-At))/At,0,1).astype(np.float32); print('neighbor display BGR',dc,'pigment',nbc)
target=np.broadcast_to(nbc,col.shape).astype(np.float32)
greenmix=np.clip(target*(1+0.14*nz[...,None]+0.10*nz3[...,None]+0.04*nz2[...,None]),0,1)
om=(((h>=15)&(h<=55))|(m>0)).astype(np.uint8)*(a>0.02)
md=cv2.dilate(m,np.ones((41,41),np.uint8))*om*(1-prot)
gw=1.0*cv2.GaussianBlur(md.astype(np.float32),(0,0),3)
col=col*(1-gw[...,None])+greenmix*gw[...,None]
a=a*(1-gw)+(At**(1/0.55))*gw
# soft, slightly feathered edge with pigment pooling on mountain
am=cv2.GaussianBlur(a,(0,0),3)
region=cv2.GaussianBlur(cv2.dilate(m,np.ones((15,15),np.uint8)),(0,0),4)
region=region*(1-prot)
a=a*(1-region)+am*region
a=np.clip(a*(1+0.06*nz*region),0,1)
# recolor remaining brownish edge lines around the mountain to green
hh=cv2.cvtColor(np.clip(col,0,1).astype(np.float32),cv2.COLOR_BGR2HSV)
near=cv2.dilate(m,np.ones((41,41),np.uint8))>0
shirt=cv2.dilate(((hsv0[...,0]>=23)&(hsv0[...,0]<=38)&(hsv0[...,1]>110)&(hsv0[...,2]>150)).astype(np.uint8),np.ones((7,7),np.uint8))>0
br=near&(~shirt)&((hh[...,0]<=58)|(hh[...,0]>=330))&(hh[...,1]>0.2)&(cv2.dilate(hmf[...,0],np.ones((9,9),np.uint8))<0.05)
hh[...,0]=np.where(br,105.0,hh[...,0]); hh[...,1]=np.where(br,hh[...,1]*0.45,hh[...,1]); hh[...,2]=np.where(br,hh[...,2]*0.9,hh[...,2])
col=cv2.cvtColor(hh,cv2.COLOR_HSV2BGR)
# ---- edge cleanup around the left mountain ----
H0,S0,V0=hsv0[...,0],hsv0[...,1],hsv0[...,2]
och=((H0>=5)&(H0<=26)&(S0>25)).astype(np.uint8)
och[hmf[...,0]>0.05]=0
och=cv2.morphologyEx(och,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(och)
Mf=np.zeros_like(och)
for i in range(1,n):
    if st[i,4]>20000: Mf[lab==i]=1
Mf=cv2.morphologyEx(Mf,cv2.MORPH_CLOSE,np.ones((31,31),np.uint8))
near2=cv2.dilate(Mf,np.ones((65,65),np.uint8))>0
hh=cv2.cvtColor(np.clip(col,0,1).astype(np.float32),cv2.COLOR_BGR2HSV)
warm=((hh[...,0]<=95)|(hh[...,0]>=330))&(hh[...,1]>0.12)
helm=cv2.dilate(hmf[...,0],np.ones((7,7),np.uint8))>0.05
rb=np.zeros((H,W),bool)
for x0,x1,y0,y1 in [(165,222,222,262),(215,272,208,250),(265,320,198,240)]:
    rb[y0*S:y1*S,x0*S:x1*S]=True
shirt2=(cv2.dilate(((hsv0[...,0]>=26)&(hsv0[...,0]<=38)&(hsv0[...,1]>150)&(hsv0[...,2]>180)).astype(np.uint8),np.ones((5,5),np.uint8))>0)&rb
cand=near2&(H0>=5)&(H0<=30)&(S0>15)&(~shirt2)&(~helm)
# faint fringe -> drop, stronger strokes -> turn into the mountain green
core=cv2.erode(Mf,np.ones((7,7),np.uint8))>0
other=((H0>=36)&(H0<=130)&(S0>25))|(V0<140)
other=cv2.morphologyEx(other.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
yel=((hh[...,0]<=100)|(hh[...,0]>=330))|(a<0.5)
band2=cv2.dilate(Mf,np.ones((31,31),np.uint8))>0
drop=band2&(~core)&(~rb)&(~helm)&(~other)&yel
a=np.where(drop,0,a)
rec=cand&~drop
gcol=np.clip(nbc*(1+0.10*nz[...,None]),0,1)
v_orig=hh[...,2:3]
newc=np.clip(gcol*np.clip(v_orig/ max(float(nbc.max()),1e-3),0.4,1.3),0,1)
col=np.where(rec[...,None],newc,col)
# 4) strengthen faint washes
a2=np.where(a<0.05,0,a)
a2=np.clip(a2,0,1)**0.55
a2=cv2.GaussianBlur(a2,(3,3),0.6)
# 5) sharpen colors slightly (unsharp)
bl=cv2.GaussianBlur(col,(0,0),2.0)
sh=0.5*(1-region)[...,None]
col=np.clip(col*(1+sh)-bl*sh,0,1)
# upscale to 4096
col=cv2.resize(col,(4096,4096),interpolation=cv2.INTER_LANCZOS4)
a2=np.clip(cv2.resize(a2,(4096,4096),interpolation=cv2.INTER_LANCZOS4),0,1)
col=np.clip(col,0,1)
col=col*(a2[...,None]>0.004)
rgba=np.dstack([col,a2])
cv2.imwrite('logo_transparent_4096.png',(rgba*255+0.5).astype(np.uint8))
def comp(bg):
    bg=np.array(bg,np.float32)[::-1]/255
    return ((col*a2[...,None]+bg*(1-a2[...,None]))*255+0.5).astype(np.uint8)
cv2.imwrite('logo_white_4096.png',comp((255,255,255)))
cv2.imwrite('on_yellow.jpg',cv2.resize(comp((240,196,18)),(1024,1024),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,92])
cv2.imwrite('on_white.jpg',cv2.resize(comp((255,255,255)),(1024,1024),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,92])
