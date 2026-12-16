import numpy as np,ctypes as ct
D=np.load('sim_cache.npz')
n=len(D['rad'])
ids=np.arange(n,dtype='i')
for i,l,k in zip(D['strand_start'],D['strand_len'],D['strand_kind']):
 if k>=2:continue
 ids[i:i+l]=i
r=D['rad'][:n].astype('d')
ptr=lambda a:ct.c_void_p(a.ctypes.data)
fn=ct.CDLL('./spill.dylib').clearance
def resolve(data):
 A=data['x']
 scale=np.ones((len(A),n))
 counts=[]
 for f,(x,p) in enumerate(zip(A,data['pose'])):
  counts.append(fn(n,ptr(x),ptr(r),ptr(ids),ptr(scale[f]),ptr(p),8))
  assert fn(n,ptr(x),ptr(r),ptr(ids),ptr(scale[f]),ptr(p),0)==0,f
 print('pre-compression contacts',sum(counts),'relative radii',np.percentile(scale,[0,.1,1,10,50,100]))
 data['scale']=scale
 np.savez('motion.npz',**data)
if __name__=='__main__':resolve(dict(np.load('raw.npz')))
