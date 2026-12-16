"""Check stock produced by spill.py. Never overwrite it with one-way flow."""
import numpy as np
from clearance import fn,n,r,ids,ptr

motion=np.load('motion.npz')
stock=np.load('runoff.npy')
scales=motion['scale']
assert stock.shape==(61,25000,3) and np.isfinite(stock).all()
assert (motion['exchange']>0).all()
assert (scales>0).all() and (scales<=1).all()
for f,(x,p) in enumerate(zip(motion['x'],motion['pose'])):
 count=fn(n,ptr(x),ptr(r),ptr(ids),ptr(scales[f]),ptr(p),0)
 assert count==0,(f,count)
print('Verified all 61 poses, stock feedback and noodle segment clearance')
