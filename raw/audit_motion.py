"""Inspect each output pose against the moving plate, tray and neighbour frames."""
from pathlib import Path
import csv
import numpy as np
m=np.load('raw.npz')
w=np.load('runoff.npy')
s=m['x'][:,m['paste']]
assert len(s[0])==294 and len(w[0])==25000
assert np.isfinite(w).all() and np.isfinite(s).all()
rows=[]
for f,(a,c,z) in enumerate(m['pose']):
 row={'frame':f,'angle_deg':round(np.degrees(a),2)}
 for label,p in [('stock',w),('paste',s)]:
  x,y,h=p[f].T
  u=(x-c)*np.cos(a)-(h-z)*np.sin(a)
  d=(x-c)*np.sin(a)+(h-z)*np.cos(a)
  r=np.hypot(u,y)
  v=np.clip((r-.097)/.041,0,1)
  gap=d-.023*(v*v*(3-2*v))**.9
  near=(r<.139)&(abs(gap)<.013)
  tray=(h<.005)&~near
  row.update({label+'_near_plate':sum(near),label+'_near_tray':sum(tray),label+'_other':sum(~(tray|near)),
    label+'_inside_plate':sum((r<.136)&(gap<-.0001)&(gap>-.003)),label+'_below_tray':sum(h<-.00451),
    label+'_max_step_mm':round(1000*np.linalg.norm(p[f]-p[max(f-1,0)],axis=1).max(),2)})
 rows.append(row)
with Path('frame_audit.csv').open('w') as file:
 out=csv.DictWriter(file,fieldnames=rows[0])
 out.writeheader();out.writerows(rows)
for k in rows[0]:
 if k.endswith(('plate','tray','mm')):print(k,max(row[k] for row in rows))
