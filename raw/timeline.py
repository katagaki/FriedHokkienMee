"""Embed the simulation in a portable Blender scene without playback scripts."""
def key(obj,attr,f):
 obj.keyframe_insert(data_path=attr,frame=f)

def record(f):
 if not f:
  s.frame_start=0
  s.frame_end=len(A)-1
  s.render.fps=30
  for o in O:
   if o.hide_render or o in (strip,side,aisle):o.hide_set(True)
  for area in bpy.context.screen.areas:
   if area.type=='VIEW_3D':
    area.spaces.active.region_3d.view_perspective='CAMERA'
    area.spaces.active.overlay.show_overlays=False
 for attr in ('lens','shift_y'):key(cam.data,attr,f)
 for o,_,_ in attached:key(o,'location',f)
 key(O['Plate'],'location',f)
 key(O['Plate'],'rotation_euler',f)
 for o in [o for o,_,_ in body]:
  key(o,'location',f)
  o.rotation_mode='QUATERNION'
  key(o,'rotation_quaternion',f)
 for o in deform:
  if not f:
   o.shape_key_add(name='Rest',from_mix=False)
   o.data.shape_keys.use_relative=False
  else:
   k=o.shape_key_add(name='Step %02d'%f,from_mix=False)
   if o.type=='CURVE':
    co=np.concatenate([X[g] for g in deform[o]])
   else:
    g,d=deform[o]
    co=X[g]+d
   assert len(k.data)==len(co)
   if o.type=="CURVE" and o.name.startswith(("Yellow","BeeHoon")):
    k.data.foreach_set("radius",compression[f,np.concatenate(deform[o])].astype("f"))
   k.data.foreach_set('co',co.astype('f').ravel())
  keys=o.data.shape_keys
  keys.eval_time=keys.key_blocks[-1].frame
  key(keys,'eval_time',f)
 for o in (liquid,drops,paste_mesh,smear):
  o.name+=' %02d'%f
  for t in (f-1,f,f+1):
   o.hide_viewport=o.hide_render=t!=f
   for attr in ('hide_viewport','hide_render'):key(o,attr,t)
 if f==len(A)-1:
  s.frame_set(0)
  s.render.filepath='//baked/'
  bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath('spill.blend'),compress=True)

def instance_drops(points,radii):
 global template
 if 'template' not in globals():
  src=bpy.data.meshes.new('Stock lens')
  src.from_pydata(unit.tolist(),[],tri.tolist())
  src.shade_smooth()
  src.materials.append(mat)
  proto=bpy.data.objects.new('Lens geometry',src)
  s.collection.objects.link(proto)
  proto.hide_render=True
  proto.hide_set(True)
  template=bpy.data.node_groups.new('Stock lenses','GeometryNodeTree')
  for io in ('INPUT','OUTPUT'):
   template.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
  nodes=template.nodes
  info=nodes.new('GeometryNodeObjectInfo')
  info.inputs['Object'].default_value=proto
  scale=nodes.new('GeometryNodeInputNamedAttribute')
  scale.data_type='FLOAT_VECTOR'
  scale.inputs['Name'].default_value='radii'
  inst=nodes.new('GeometryNodeInstanceOnPoints')
  for target,source in [('Points',nodes.new('NodeGroupInput').outputs[0]),('Instance',info.outputs['Geometry']),('Scale',scale.outputs['Attribute'])]:
   template.links.new(source,inst.inputs[target])
  template.links.new(inst.outputs[0],nodes.new('NodeGroupOutput').inputs[0])
 me=bpy.data.meshes.new('Liquid contacts')
 me.from_pydata(points.tolist(),[],[])
 me.attributes.new('radii','FLOAT_VECTOR','POINT').data.foreach_set('vector',radii.astype('f').ravel())
 ob=bpy.data.objects.new('Stock at contacts',me)
 s.collection.objects.link(ob)
 ob.modifiers.new('Wet contacts','NODES').node_group=template
 return ob
