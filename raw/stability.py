import numpy as np
ix=np.where(np.load("sim_cache.npz")['kind']<2)[0]
for name in ('control/raw.npz','raw.npz'):
 m=np.load(name)
 for f,(a,c,z) in enumerate(m['pose'][:7]):
  x,y,h=m['x'][f,ix].T
  print(f,np.percentile(((x-c)*np.sin(a)+(h-z)*np.cos(a))*1000,95))
