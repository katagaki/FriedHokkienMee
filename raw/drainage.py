"""Viscous film drainage and reattachment on the moving noodle network, in SI units."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
D=np.load('sim_cache.npz')
M=np.load('motion.npz')
A=M['x'][:,:len(D['rad'])]
r=D['rad']
left=np.concatenate([np.arange(i,i+l-1) for i,l,k in zip(D['strand_start'],D['strand_len'],D['strand_kind']) if k<2])
right=left+1
def distribute(src,vol):
 return np.bincount(src,vol,minlength=len(r))
ds=np.linalg.norm(A[0,right]-A[0,left],axis=1)
area=np.pi*r*(distribute(left,ds)+distribute(right,ds))
# The excess stock drains along the strand. A bound wet layer remains
# independently represented by the coat shader even at zero excess.
V=area/area.sum()*9e-6
initial=V.copy()
velocity=np.gradient(gaussian_filter1d(A,.72,axis=0),1/30,axis=0)
acc=np.gradient(velocity,1/30,axis=0)
rho,mu,gamma=1015.,.0065,.047
dt=1/240
records=[V.copy()]
events=[]
from scipy.spatial import cKDTree
airborne=[]
captured=0.
for f in range(1,len(A)):
 X=A[f]
 # Sweep the falling parcel relative to each moving strand over the frame.
 if airborne:
  pending=[]
  tree=cKDTree(X)
  for index in airborne:
   t,i,vol,end=events[index]
   p=A[t,i].copy();p[2]-=r[i]
   speed=velocity[t,i]
   radius=np.cbrt(vol*3/(4*np.pi))
   age=(f-t)/30
   q=p+speed*age;q[2]-=4.905*age**2
   _,near=tree.query(q,k=64)
   near=near[(D['kind'][near]<2)&(abs(near-i)>3)]
   prev=age-1/30
   q0=p+speed*prev;q0[2]-=4.905*prev**2
   delta=q0-A[f-1,near]
   step=q-X[near]-delta
   fraction=np.clip(-(delta*step).sum(1)/((step*step).sum(1)+1e-20),0,1)
   gap=np.linalg.norm(delta+fraction[:,None]*step,axis=1)-r[near]-radius
   hits=np.flatnonzero((gap<0)&(q0[2]+fraction*(q[2]-q0[2])>-.0042))
   if len(hits):
    j=near[hits[np.argmin(fraction[hits])]]
    V[j]+=vol
    captured+=vol
    events[index][3]=f
   elif q[2]>-.0042:pending.append(index)
  airborne=pending
 g=np.array([0,0,-9.81])-acc[f]
 seg=X[right]-X[left]
 length=np.maximum(np.linalg.norm(seg,axis=1),1e-6)
 along=np.sum(seg*(g[left]+g[right])*.5,axis=1)/length
 src=np.where(along>0,left,right)
 dst=np.where(along>0,right,left)
 for step in range(8):
  # Mobile liquid concentrates on the lower arc of each cylinder.
  h=V[src]/(.035*area[src])
  speed=rho*np.abs(along)*np.minimum(h,.0015)**2/(3*mu)
  flux=V[src]*np.minimum(speed*dt/length,.45)
  V+=distribute(dst,flux)-distribute(src,flux)
 a,c,z=M['pose'][f]
 local=(X[:,0]-c)*np.cos(a)-(X[:,2]-z)*np.sin(a)
 # Pendant liquid can detach past the rim when inertial and gravitational
 # loading exceeds the capillary force across its pinned contact line.
 cap=gamma*.24*r
 detach=(local>.14)&(X[:,2]>.012)&(rho*V*np.maximum(-g[:,2],0)>cap)&(V>1.6e-9)
 for i in np.flatnonzero(detach):
  vol=V[i]*.83
  V[i]-=vol
  airborne.append(len(events))
  events.append([f,i,vol,len(A)])
 records.append(V.copy())
assert np.min(records)>=0
assert abs(V.sum()+sum(e[2] for e in events)-captured-initial.sum())<1e-14
print('reabsorbed mL',captured*1e6,'released drops',len(events),'ml released',sum(e[2] for e in events)*1e6,'by frame',np.bincount([e[0] for e in events]))
np.savez('drainage.npz',volume=records,events=np.array(events).reshape(-1,4),velocity=velocity.astype('f'))
