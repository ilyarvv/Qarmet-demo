import json,cv2,numpy as np,time,sys
from pathlib import Path
cv2.setNumThreads(2)
model=cv2.dnn.readNetFromONNX("best.onnx")
cap=cv2.VideoCapture(sys.argv[1] if len(sys.argv)>1 else "source.mp4")
ok,img=cap.read()
assert ok,"No readable video"
h,w=img.shape[:2]; fps=cap.get(cv2.CAP_PROP_FPS)
print(fps,w,h,cap.get(cv2.CAP_PROP_FRAME_COUNT),flush=True)
def predict(img):
 s=min(640/w,640/h); iw,ih=round(w*s),round(h*s); x,y=(640-iw)//2,(640-ih)//2
 a=np.full((640,640,3),114,np.uint8); a[y:y+ih,x:x+iw]=cv2.resize(img,(iw,ih))
 model.setInput(cv2.dnn.blobFromImage(a,1/255,(640,640),swapRB=True))
 p=np.squeeze(model.forward())
 if p.shape[0]<p.shape[1]: p=p.T
 assert 5 < p.shape[1] < 150,p.shape
 boxes=[]
 for k in (0,1):
  pts=[]; scores=[]
  ids=np.flatnonzero((p[:,4:].argmax(axis=1)==k) & (p[:,4+k]>=.33))
  for idx in ids:
   cx,cy,bw,bh=p[idx,:4]; l=max(0,round((cx-bw/2-x)/s)); t=max(0,round((cy-bh/2-y)/s)); r=min(w,round((cx+bw/2-x)/s)); b=min(h,round((cy+bh/2-y)/s))
   if r>l and b>t: pts.append([l,t,r-l,b-t]); scores.append(float(p[idx,4+k]))
  if pts:
   for j in np.array(cv2.dnn.NMSBoxes(pts,scores,.33,.45)).reshape(-1):
    boxes.append([k,*pts[j],round(scores[j],2)])
 return boxes
step=2; frames=[]
idx=0
while ok:
 if idx%step==0:
  boxes=predict(img); frames.append([round(idx/fps,3),boxes])
  if idx%(step*25)==0: print(idx,boxes,flush=True)
 if idx>=int(fps*45): break
 idx+=1
 ok,img=cap.read()
counts=[sum(any(b[0]==k for b in boxes) for _,boxes in frames) for k in (0,1)]
both=[t for t,boxes in frames if len({b[0] for b in boxes})==2]
r=dict(width=w,height=h,frames=frames,counts=counts,both=both)
Path(sys.argv[2] if len(sys.argv)>2 else "detections.js").write_text("window.PPE="+json.dumps(r,separators=(",",":"))+";")
print("COUNTS",counts,"BOTH",len(both),both[:10],flush=True)


