import bpy,os,numpy as np
bpy.ops.wm.open_mainfile(filepath=os.path.abspath('spill.blend'))
s=bpy.context.scene
m=np.load('motion.npz')
D=np.load('sim_cache.npz')
x=m['x']
m_scale=m['scale']
for f in range(61):
 s.frame_set(f)
 graph=bpy.context.evaluated_depsgraph_get()
 plate=s.objects['Plate']
 assert abs(plate.rotation_euler.y-m['pose'][f,0])<1e-5,(f,plate.rotation_euler.y,m['pose'][f,0])
 # Check all stored control points and the evaluated coordinates and radius of each
 # spline against the centre of the nearest eight-sided bevel ring.
 from scipy.spatial import cKDTree
 for kind,prefix in enumerate(('Yellow','BeeHoon')):
  starts=D['strand_start'][D['strand_kind']==kind]
  lengths=D['strand_len'][D['strand_kind']==kind]
  for j in range(6):
   o=s.objects[prefix+str(j)].evaluated_get(graph)
   mesh=o.to_mesh()
   coords=np.empty(len(mesh.vertices)*3,'f')
   mesh.vertices.foreach_get('co',coords)
   centers=coords.reshape(-1,8,3).mean(1)
   o.to_mesh_clear()
   points=np.concatenate([x[f,i:i+n] for i,n in zip(starts[j::6],lengths[j::6])])
   assert len(points)+2*len(starts[j::6])==len(centers)
   data=o.data.shape_keys.key_blocks[f].data
   radii=np.empty(len(data),"f")
   data.foreach_get("radius",radii)
   idx=np.concatenate([np.arange(i,i+n) for i,n in zip(starts[j::6],lengths[j::6])])
   assert np.max(abs(radii-m_scale[f,idx]))<1e-6,(f,o.name)
   raw=np.empty(len(data)*3,"f")
   data.foreach_get("co",raw)
   assert np.max(abs(raw.reshape(-1,3)-points))<1e-6
   error,order=cKDTree(centers).query(points)
   assert error.max()<1e-6,(f,o.name,error.max())
   rings=coords.reshape(-1,8,3)-centers[:,None]
   actual=np.linalg.norm(rings,axis=2).max(1)[order]
   assert abs(actual-radii*o.data.bevel_depth).max()<1e-6,(f,o.name)
 for prefix in ('Stock at contacts ','Runoff ','Sambal flow ','Plate film '):
  visible=[v.name for v in s.objects if v.name.startswith(prefix) and not v.hide_render]
  assert visible==[prefix+('%02d'%f)],visible
print('Verified 61 frames')
