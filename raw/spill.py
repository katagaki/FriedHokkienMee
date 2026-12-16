import numpy as np, ctypes as ct
D=np.load('sim_cache.npz')
from scipy.spatial.transform import Rotation
# Spherical samples on the rind and flat face, with the origin on the cut.
def ring(rx,ry,z,n):
 a=np.arange(n)*2*np.pi/n
 return np.stack([rx*np.cos(a),ry*np.sin(a),np.full(n,z)],axis=1)
lime=np.vstack((ring(.0117,.011,-.003,12),ring(.007,.0068,-.009,8),[0,0,-.012],[0,0,-.003]))
lime=lime@Rotation.from_euler('xyz',[38,-8,10],degrees=True).as_matrix().T
# Staggered layers of chilli paste, free to exchange neighbours.
# A curved swipe with a torn edge and an uneven ridge along the spoon track.
paste=np.mgrid[-12:13,-6:7,0:5].reshape(3,-1).T.astype(float)
paste[:,:2]+=(paste[:,2:3]%2)*.5
paste*=np.array([2.12,2.12,1.85])
u,v,h=paste.T
field=np.minimum.reduce([((u-a)/w)**2+((v-b)/d)**2+(h/k)**2
 for a,b,w,d,k in [(-15,1,6,5,3.3),(-7,0,10,8,6.1),(2,-2,8,6.7,4.3),
 (9,1,7,7,5.7),(16,1,6,4,3.1),(21,3,3.6,2.5,2),(-4,-8,3,2.4,2.3),(-22,3,2,2,2)]])
paste=paste[field+np.random.default_rng(56).uniform(-.28,.28,len(field))<1]
paste[:,1]+=paste[:,0]**2/195
paste[:,2]-=2.04
paste*=.001
paste+=np.random.default_rng(162).normal(0,.000085,paste.shape)
paste=paste@Rotation.from_euler('z',.89).as_matrix().T
X=np.vstack((D['X'],lime+[.071,.036,.0157],paste+[.074,-.057,.0032]))
print('chilli parcels',len(paste),flush=True)
r=np.r_[D['rad'],np.full(len(lime),.00345),np.full(len(paste),.00109)].astype(float)
lime_idx=np.arange(len(D['X']),len(D['X'])+len(lime))
paste_idx=np.arange(lime_idx[-1]+1,len(X))
ids=np.arange(len(X),dtype='i')
E=[]
for i,l in zip(D['strand_start'],D['strand_len']):
 ids[i:i+l]=i
 for d,k in [(1,100),(2,26),(3,5)]:
  E.extend((j,j+d,k) for j in range(i,i+l-d))
groups=[]
for k in (4,5,6):
 for g in np.where(D['kind']==k)[0].reshape(-1,{4:13,5:14,6:32}[k]):
  groups.append(g)
  ids[g]=g[0]
  E.extend((i,j,85) for i in g for j in g if i<j)
for g,k in ((lime_idx,91),):
 ids[g]=g[0]
 E.extend((i,j,k) for i in g for j in g if i<j)
initial=X.copy()
E=np.array(E,'i')
# Equal volume liquid parcels from the original shallow stock field.
rng=np.random.default_rng(123)
h=D['fluid_h']
n=25000
ij=np.array(np.unravel_index(rng.choice(h.size,n,p=h.ravel()/h.sum()),h.shape))
u,v=(ij+rng.random((2,n)))*D['fluid_dx']-D['fluid_L']
q=np.clip((np.hypot(u,v)-.097)/.041,0,1)
radius=(3*h.sum()*D['fluid_dx']**2/(4*np.pi*n))**(1/3)
z=.023*(q*q*(3-2*q))**.9+radius
food=len(X)
X=np.vstack((X,np.c_[u,v,z]))
ids=np.r_[ids,np.arange(food,len(X),dtype='i')]
r=np.r_[r,np.full(n,radius)]
exchange=np.zeros(61)
A=np.zeros((61,*X.shape));pose=np.zeros((len(A),3))
ptr=lambda a:ct.c_void_p(a.ctypes.data)
ct.CDLL('./spill.dylib').spill(len(X),ptr(X),ptr(r),ptr(ids),len(E),ptr(E),len(A),ptr(A),ptr(pose),food,ptr(exchange),int(paste_idx[0]))
assert np.isfinite(A).all() and exchange.sum()>0
np.save("runoff.npy",A[:,food:].astype("f"))
print("stock correction",exchange.sum(),"settled",np.percentile(A[-1,food:,2],[0,50,99,100]))
A=A[:,:food]
print(A[::5].mean(1),A[-1].min(0),A[-1].max(0))
np.savez('raw.npz',x=A,exchange=exchange,pose=pose,initial=initial,lime=lime_idx,paste=paste_idx)
