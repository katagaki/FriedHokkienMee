import bpy,numpy as np, os
from mathutils import Vector, Matrix
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
bpy.ops.wm.open_mainfile(filepath=os.path.abspath('market.blend'))
s=bpy.context.scene
O=s.objects
D=np.load('sim_cache.npz')
M=np.load('motion.npz')
A=M['x']
compression=M['scale']
initial=M['initial']
water=np.load('runoff.npy')
s.render.resolution_x=int(os.getenv('WIDTH','864'))
s.render.resolution_y=s.render.resolution_x*3//4
s.cycles.samples=int(os.getenv('SPP','10'))
s.cycles.max_bounces=8 if os.getenv('DETAIL') or os.getenv('TABLE') else 5
s.cycles.transmission_bounces=4
s.render.use_persistent_data=False
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='METAL'
prefs.get_devices()
for d in prefs.devices:d.use=True
s.cycles.device='GPU'
cam=s.camera
target=Vector((-.012,0,.071))
cam.location=target+Vector((.29,-.62,.484))
cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=46
bpy.ops.mesh.primitive_plane_add(size=12,location=(0,0,-.76))
floor=bpy.context.object
tile=bpy.data.materials.new("Hawker centre tiles")
tile.use_nodes=True
nodes=tile.node_tree.nodes
links=tile.node_tree.links
tex=nodes.new('ShaderNodeTexBrick')
tex.offset=0
tex.inputs['Scale'].default_value=1
tex.inputs['Brick Width'].default_value=.30
tex.inputs['Row Height'].default_value=.30
tex.inputs['Mortar Size'].default_value=.002
tex.inputs['Color1'].default_value=(.27,.24,.21,1)
tex.inputs['Color2'].default_value=(.37,.35,.32,1)
tex.inputs['Mortar'].default_value=(.12,.105,.09,1)
links.new(nodes.new('ShaderNodeTexCoord').outputs['Object'],tex.inputs[0])
links.new(tex.outputs[0],nodes.get('Principled BSDF').inputs[0])
floor.data.materials.append(tile)
cam.data.dof.focus_distance=.87
cam.data.dof.aperture_fstop=12
cam.data.dof.use_dof=True
tree=cKDTree(D['X'])
attached=[]
strand=[]
deform={}
body=[]
chives=[]
def obs(name):
 return sorted([o for o in O if o.name.split('.')[0]==name],key=lambda o:o.name)
for o in O:
 if o.name.startswith(('Stock','Gravy','Clinging','Oil beads','ChiliOil','Chopstick')):o.hide_render=True
for name in ['Fried bits','Egg folds']:
 for o in obs(name):
  pos=o.location.copy()
  pt=pos if name=='Fried bits' else o.data.vertices[34].co
  idx=tree.query(pt)[1]
  # Limit the gap to the radius of the supporting strand after settling.
  delta=np.array(pt)-initial[idx]
  contact=delta*min(1.,.92*D['rad'][idx]/max(np.linalg.norm(delta),1e-8))
  attached.append((o,idx,np.array(pos)-np.array(pt)+contact))
for k,name in enumerate(['Egg','Lard','Curd','Crumb'],7):
 if k==9:continue
 ix=D['single_idx'][np.isin(D['single_kind'],[7,9] if k==7 else [k])]
 for o,i in zip(obs(name),ix):attached.append((o,i,np.zeros(3)))
body.append((O['Calamansi'],M['lime'],O['Calamansi'].matrix_world.copy()))
import sauces
O['Sambal'].hide_render=True
paste_idx=M['paste']
chilli=A[:,paste_idx]
history=list(sauces.deposits(M['pose'],water,chilli))
film_material=sauces.film_shader()
smear=paste_mesh=None
# Chilli seeds and flakes ride separate parcels, never a shared rigid pose.
# Distribute pieces over the exposed parcels of the settled spoonful.
rng_chilli=np.random.default_rng(1975)
particles=chilli[0]
neighbors=cKDTree(particles[:,:2]).query_ball_tree(cKDTree(particles[:,:2]),.00172)
tops=np.array([i for i,g in enumerate(neighbors) if particles[i,2]>=particles[g,2].max()])
pieces=obs('Chilli')
minced=[]
palette=[]
for label,color in [('Fried chilli skin',(.092,.0018,.0005)),('Chopped pepper',(.255,.009,.001)),
                    ('Toasted aromatics',(.265,.052,.004)),('Chilli seed',(.52,.206,.036)),
                    ('Caramelized flakes',(.032,.001,.0003))]:
 mat=bpy.data.materials.new(label)
 mat.use_nodes=True
 bs=mat.node_tree.nodes['Principled BSDF']
 bs.inputs['Base Color'].default_value=(*color,1)
 bs.inputs['Roughness'].default_value=.34
 bs.inputs['Coat Weight'].default_value=.18
 bs.inputs['Coat Roughness'].default_value=.12
 palette.append(mat)
for j in range(max(len(pieces),len(tops)*3)):
 o=pieces[j%len(pieces)]
 if j>=len(pieces):
  o=o.copy()
  s.collection.objects.link(o)
 k=rng_chilli.choice(5,p=[.37,.326,.12,.014,.17])
 o.material_slots[0].link='OBJECT'
 o.material_slots[0].material=palette[k]
 o.scale=tuple(rng_chilli.uniform([.38,.34,.52],[1.48,1.24,2.09]) if k!=3 else [.82,1.03,.73])
 o.rotation_euler=tuple(rng_chilli.uniform([-.82,-.81,0],[.82,.81,6.28]))
 i=tops[j%len(tops)]
 d=rng_chilli.uniform([-.001,-.001,.00081],[.001,.001,.00132])
 if j>=2*len(tops):
  d=np.array([.00112,-.00091,.00038])+rng_chilli.uniform(-.00032,.00032,3)
 attached.append((o,paste_idx[i],d))
 minced.append((o,paste_idx[i]))
for k,name,l in [(4,'Prawn',13),(5,'Squid',14),(6,'Pork',32)]:
 for o,g in zip(obs(name),np.where(D['kind']==k)[0].reshape(-1,l)):
  body.append((o,g,o.matrix_world.copy()))
for k,name,count in [(0,'Yellow',6),(1,'BeeHoon',6),(2,'Sprout',4),(3,'Chives',4)]:
 groups=[np.arange(i,i+l) for i,l,t in zip(D['strand_start'],D['strand_len'],D['strand_kind']) if t==k]
 for j in range(count):
  o=O[name+str(j)]
  if k==3:
   ix=np.repeat(np.concatenate(groups[j::count]),2)
   chives.append((o,ix,np.array([v.co[:] for v in o.data.vertices])-initial[ix]))
  else:
   deform[o]=groups[j::count]
   o.data.bevel_resolution=2
   if k==0:o.data.bevel_depth=float(D['rad'][groups[0][0]])
   for sp,g in zip(o.data.splines,groups[j::count]):
    assert len(sp.points)==len(g)
    if k<2:sp.type='POLY'
    strand.append((sp,g))
mat=bpy.data.materials['Gravy'].copy()
nt=mat.node_tree
# Keep reflections but let the tray and plate show through the runoff.
runoff=nt.nodes['Principled BSDF']
# Cloudy prawn stock. Warm scattered light and a neutral water surface.
for e,c in zip(nt.nodes['Color Ramp'].color_ramp.elements,[(.20,.092,.038,1),(.60,.385,.19,1)]):
 e.color=c
runoff.inputs['Transmission Weight'].default_value=.62
runoff.inputs['Coat Weight'].default_value=.095
runoff.inputs['Specular IOR Level'].default_value=.36
runoff.inputs['Roughness'].default_value=.212
runoff.inputs['Coat Roughness'].default_value=.082
runoff.inputs['Subsurface Weight'].default_value=.035
clear=nt.nodes.new('ShaderNodeBsdfTransparent')
clear.inputs[0].default_value=(1,.993,.968,1)
mix=nt.nodes.new('ShaderNodeMixShader')
# The thin film on elevated contacts transmits more than the stock pool.
body_fraction=nt.nodes.new('ShaderNodeAttribute')
body_fraction.attribute_name='stock_body'
opacity=nt.nodes.new('ShaderNodeMapRange')
opacity.inputs['To Min'].default_value=.32
opacity.inputs['To Max'].default_value=.76
nt.links.new(body_fraction.outputs['Fac'],opacity.inputs[0])
nt.links.new(opacity.outputs[0],mix.inputs[0])
# Small flecks of egg suspended in the stock.
crumbs=nt.nodes.new('ShaderNodeTexNoise')
crumbs.inputs['Scale'].default_value=610
crumbs.inputs['Detail'].default_value=2
nt.links.new(nt.nodes.new('ShaderNodeTexCoord').outputs['Object'],crumbs.inputs['Vector'])
bits=nt.nodes.new('ShaderNodeMapRange')
for key,val in [('From Min',.655),('From Max',.735),('To Max',.77)]:
 bits.inputs[key].default_value=val
nt.links.new(crumbs.outputs['Fac'],bits.inputs[0])
tint=nt.nodes.new('ShaderNodeMixRGB')
nt.links.new(bits.outputs[0],tint.inputs[0])
nt.links.new(nt.nodes['Color Ramp'].outputs[0],tint.inputs[1])
tint.inputs[2].default_value=(.97,.77,.39,1)
nt.links.new(tint.outputs[0],runoff.inputs['Base Color'])
nt.links.new(clear.outputs[0],mix.inputs[1])
nt.links.new(runoff.outputs[0],mix.inputs[2])
nt.links.new(mix.outputs[0],nt.nodes['Material Output'].inputs[0])
# Put the wet interface directly on each ingredient. This preserves the
# silhouettes even where two noodles run very close together.
for name in ('YellowNoodle','BeeHoon','Sprout','Chive','Prawn','Squid','Pork','Egg'):
 material=bpy.data.materials.get(name)
 if not material:continue
 tree=material.node_tree
 shader=tree.nodes['Principled BSDF']
 shader.inputs['Coat IOR'].default_value=1.415
 shader.inputs['Coat Weight'].default_value=.94 if name!='Egg' else .56
 shader.inputs['Coat Tint'].default_value=(1,.975,.904,1)
 if not shader.inputs['Coat Roughness'].is_linked:
  shader.inputs['Coat Roughness'].default_value=.103
 else:
  gloss=shader.inputs['Coat Roughness'].links[0].from_node
  gloss.inputs['To Min'].default_value=.052
  gloss.inputs['To Max'].default_value=.113
 if shader.inputs['Coat Normal'].is_linked:
  ripple=shader.inputs['Coat Normal'].links[0].from_node
  ripple.inputs['Strength'].default_value=.23

 # Light diffuses through the cooked starch under a single water-like
 # interface. Leave the strand colour and the simulated stock volume intact.
 if name in ('YellowNoodle','BeeHoon'):
  rice=name=='BeeHoon'
  if not rice:
   base=next(n for n in tree.nodes if n.type=='MIX' and not n.inputs['A'].is_linked)
   base.inputs['A'].default_value=(.89,.68,.105,1)
   base.inputs['B'].default_value=(.945,.77,.155,1)
   next(n for n in tree.nodes if n.type=='MIX' and n.inputs['A'].is_linked).inputs['B'].default_value=(.64,.476,.069,1)
  if rice:
   # A little diffuse transmission through hydrated rice starch.
   shader.inputs['Transmission Weight'].default_value=.13
   shader.inputs['IOR'].default_value=1.395
  shader.inputs['Metallic'].default_value=0
  shader.inputs['Subsurface Weight'].default_value=.65 if rice else .32
  shader.inputs['Subsurface Scale'].default_value=.00195 if rice else .0021
  shader.inputs['Specular IOR Level'].default_value=.48
  shader.inputs['Coat Weight'].default_value=1
  shader.inputs['Coat IOR'].default_value=1.425
  shader.inputs['Coat Tint'].default_value=(1,.993,.962,1)
  # Broad, soft starch response beneath small, uneven wet highlights.
  starch=shader.inputs['Roughness'].links[0].from_node
  starch.inputs['To Min'].default_value=.16
  starch.inputs['To Max'].default_value=.33
  gloss.inputs['To Min'].default_value=.033
  gloss.inputs['To Max'].default_value=.091
  gloss.inputs['From Min'].default_value=.37
  gloss.inputs['From Max'].default_value=.65
  ripple.inputs['Strength'].default_value=.25
  ripple.inputs['Distance'].default_value=.00034
  tree.links.new(ripple.inputs['Height'].links[0].from_socket,gloss.inputs['Value'])

# Overhead fluorescent strip reflected in the wet food and loose broth.
bpy.ops.mesh.primitive_plane_add(size=1,location=(-.24,.43,.44))
strip=bpy.context.object
strip.name='Reflected overhead strip'
strip.scale=(.60,.09,1)
strip.rotation_euler=Vector(strip.location).to_track_quat('Z','Y').to_euler()
strip.visible_camera=strip.visible_shadow=strip.visible_diffuse=False
strip.visible_transmission=False
lamp=bpy.data.materials.new('Fluorescent reflection')
lamp.use_nodes=True
emit=lamp.node_tree.nodes.new('ShaderNodeEmission')
emit.inputs['Strength'].default_value=17
emit.inputs['Color'].default_value=(.91,.985,1,1)
lamp.node_tree.links.new(emit.outputs[0],lamp.node_tree.nodes['Material Output'].inputs[0])
strip.data.materials.append(lamp)
# Second reflected luminaire at a grazing angle catches curved sidewalls.
side=strip.copy()
s.collection.objects.link(side)
side.location=(.38,.32,.18)
side.rotation_euler=Vector(side.location).to_track_quat("Z","Y").to_euler()
side.scale=(.43,.097,1)
# A narrow reflection from the open aisle catches the crests of
# individual strands without adding a second reflective shader.
aisle=strip.copy()
s.collection.objects.link(aisle)
aisle.location=(-.47,.17,.16)
aisle.rotation_euler=Vector(aisle.location).to_track_quat('Z','Y').to_euler()
aisle.scale=(.26,.18,1)
# A broad opening in front of the diner catches the near-facing curves.
window=strip.copy()
s.collection.objects.link(window)
window.location=(.24,-.42,.22)
window.rotation_euler=Vector(window.location).to_track_quat('Z','Y').to_euler()
window.scale=(.43,.16,1)
window.hide_set(True)
# Small liquid lenses collect at close contacts. Restrict their support
# to pairs on different strands, and let them shrink as the contacts open.
labels=np.arange(len(D['X']))
for i,l in zip(D['strand_start'],D['strand_len']):labels[i:i+l]=i
r=D['rad']
rng=np.random.default_rng(304)
anchors=np.flatnonzero((D['kind']<3)&(rng.random(len(r))<.34))
drops=None
def coat(X,f):
 global drops
 if drops and not bake:bpy.data.meshes.remove(drops.data,do_unlink=True)
 dist,ids=cKDTree(X[:len(r)]).query(X[anchors],k=9)
 valid=(labels[ids]!=labels[anchors,None])&(D['kind'][ids]<4)
 effective=r*compression[f]
 gap=dist-effective[anchors,None]-effective[ids]
 valid&=(gap<.00072)&(gap>-.00067)
 ii,jj=np.where(valid)
 a=anchors[ii];b=ids[ii,jj]
 w=effective[a]/(effective[a]+effective[b])
 points=X[a]+(X[b]-X[a])*w[:,None]
 # Share the available stock among contact patches on each strand.
 volume=drain['volume'][f]
 n=np.maximum(np.bincount(np.r_[a,b],minlength=len(r)),1)
 available=volume[a]/n[a]+volume[b]/n[b]
 size=np.cbrt(available/(4*np.pi/3*1.27*1.12*.82))*np.sqrt(np.clip(1-(gap[ii,jj]/.00072)**2,0,1))
 points[:,2]-=.22*size
 radii=size[:,None]*np.array([1.27,1.12,.82])
 # Stock shed from moving strands beyond the lip follows gravity until
 # impact, where it spreads into a flat wet spot.
 if len(stream[f]):
  parcel=np.array(stream[f])
  points=np.vstack((points,parcel[:,:3]))
  radii=np.vstack((radii,parcel[:,3:]))
 # Keep isolated stock parcels visible outside the density surface.
 if len(spray):
  points=np.vstack((points,spray))
  radii=np.vstack((radii,spray_radii))
 if bake:
  drops=instance_drops(points,radii)
  return
 v=(points[:,None,:]+unit[None,:,:]*radii[:,None,:]).reshape(-1,3)
 faces=(tri[None,:,:]+len(unit)*np.arange(len(points))[:,None,None]).reshape(-1,3)
 me=bpy.data.meshes.new('Stock at contacts')
 me.from_pydata(v.tolist(),[],faces.tolist());me.shade_smooth()
 me.materials.append(mat)
 drops=bpy.data.objects.new('Stock at contacts',me);s.collection.objects.link(drops)
from scipy.spatial import ConvexHull
unit=rng.normal(size=(38,3))
unit/=np.linalg.norm(unit,axis=1)[:,None]
tri=ConvexHull(unit).simplices.copy()
u,v,w=unit[tri].transpose(1,0,2)
flip=(np.cross(v-u,w-u)*u).sum(1)<0
tri[flip]=tri[flip,::-1]
with np.load('drainage.npz') as cache:
 drain=dict(cache)
stream=[[] for _ in A]
for t,i,vol,end in drain['events']:
 t,i=int(t),int(i)
 p=A[t,i].copy();p[2]-=r[i]
 vel=drain['velocity'][t,i]
 d=np.cbrt(vol/(4*np.pi/3))
 for j in range(t,int(end)):
  dt=(j-t)/30
  q=p+vel*dt;q[2]-=4.905*dt**2
  if q[2]<-.0042:
   q[2]=-.00435
   if -.15<q[0]<.176 and abs(q[1])<.13:
    for k in range(j,int(end)):
     spread=1.4+.85*(1-np.exp(-(k-j)/2))
     stream[k].append([*q,spread*d,spread*d,d/spread**2])
   break
  stream[j].append([*q,d/1.14,d/1.14,d*1.14**2])

# Irregular wok staining and tiny pores follow the ingredient surfaces.
def mottling(name,scale,low,high):
 tree=bpy.data.materials[name].node_tree
 nodes=tree.nodes;links=tree.links
 bs=nodes['Principled BSDF'];base=bs.inputs['Base Color']
 tex=nodes.new('ShaderNodeTexNoise')
 tex.inputs['Scale'].default_value=scale
 tex.inputs['Detail'].default_value=4.5
 tex.inputs['Roughness'].default_value=.68
 links.new(nodes.new('ShaderNodeTexCoord').outputs['Object'],tex.inputs['Vector'])
 ramp=nodes.new('ShaderNodeValToRGB')
 for e,p,color in zip(ramp.color_ramp.elements,(.31,.63),(low,high)):
  e.position=p;e.color=(*color,1)
 links.new(tex.outputs['Fac'],ramp.inputs[0])
 mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY'
 mix.inputs[0].default_value=1
 if base.is_linked:links.new(base.links[0].from_socket,mix.inputs[1])
 else:mix.inputs[1].default_value=base.default_value
 links.new(ramp.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],base)
for args in [('YellowNoodle',136,(.68,.59,.32),(.98,.96,.86)),
 ('BeeHoon',126,(.53,.41,.31),(.9,.84,.76)),('Egg',335,(.58,.37,.14),(1,1,.97)),
 ('Prawn',465,(.86,.58,.37),(1,1,.99)),('Squid',310,(.87,.70,.56),(1,1,1)),
 ('Sambal',305,(.47,.24,.15),(1,.97,.95))]:
 mottling(*args)
sauces.fried_chilli()
# Broad reflected daylight from the table side softens the shadows in the pile.
s.view_settings.look='AgX - Medium High Contrast'
s.view_settings.exposure=-.82
plate=O['Plate'].active_material
plate.diffuse_color=plate.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.46,.69,.165,1)
O['Opposite aisle'].data.energy=58
O['Open aisle'].data.size=2.4
O['Open aisle'].data.energy=205
O['Ceiling strip A'].data.energy=62
O['Ceiling strip B'].data.energy=60
s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=1.35
from garnish import refine
refine(O,obs("Prawn"))
# The shell and flesh of each peeled prawn curl a little differently.
for i,o in enumerate(obs('Prawn')):
 o.data=o.data.copy()
 for v in o.data.vertices:
  x,y,z=v.co
  v.co.z+=.00072*np.sin(160*x+i)*np.cos(144*y)
  v.co.x+=.00053*np.sin(200*y+i*2)
# Surface irregularity stays with moving objects rather than swimming through them.
for o in O:
 for mod in o.modifiers:
  if mod.type=='DISPLACE':mod.texture_coords='LOCAL'

liquid=None
def stock(f):
 global liquid,spray,spray_radii
 if liquid and not bake:
  bpy.data.meshes.remove(liquid.data,do_unlink=True)
 # Reconstruct concave stock patches between wet strands along with the pool.
 # Splat at close-pair midpoints, weighted by the film remaining there.
 X=water[f];dx=.00095
 food=A[f,:len(r)]
 wet=r*compression[f]
 dist,near=cKDTree(food).query(food[anchors],k=10)
 gap=dist-wet[anchors,None]-wet[near]
 ii,jj=np.where((gap<.00123)&(labels[near]!=labels[anchors,None])&(D['kind'][near]<5))
 a=anchors[ii];b=near[ii,jj]
 ratio=wet[a]/(wet[a]+wet[b])
 centers=food[a]+(food[b]-food[a])*ratio[:,None]
 film=drain['volume'][f]
 supply=np.clip((film[a]+film[b])/(drain['volume'][0,a]+drain['volume'][0,b]+1e-14),0,1.25)
 mass=np.r_[np.ones(len(X)),3.25*supply*np.clip(1-gap[ii,jj]/.00123,0,1)]
 X=np.vstack((X,centers))
 lo=(np.floor(X.min(0)/dx)-5)*dx
 cell=(X-lo)/dx
 idx=np.floor(cell).astype(int)
 frac=cell-idx
 grid=np.zeros(idx.max(0)+7,'f')
 # Trilinear deposition keeps the thin free surface continuous in motion.
 for corner in np.ndindex(2,2,2):
  weight=np.where(corner,frac,1-frac).prod(1)
  np.add.at(grid,tuple((idx+corner).T),weight*mass)
 field=gaussian_filter(grid,(1.48,1.48,1.01))
 from scipy.ndimage import map_coordinates
 density=map_coordinates(field,cell[:len(water[f])].T,order=1)
 small=density<.11
 spray=water[f,small].copy()
 radius=(3*D['fluid_h'].sum()*D['fluid_dx']**2/(4*np.pi*water.shape[1]))**(1/3)
 size=radius*np.sqrt(np.clip((.11-density[small])/.067,0,1))
 spray_radii=np.repeat(size[:,None],3,axis=1)
 landed=spray[:,2]<-.003
 spray_radii[landed]*=[1.42,1.42,1/1.42**2]
 spray[landed,2]=-.00447+spray_radii[landed,2]
 v,faces,_,_=marching_cubes(field,.11,gradient_direction='ascent')
 v=v*dx+lo
 v[:,2]=np.maximum(-.00448,v[:,2])
 me=bpy.data.meshes.new('Runoff')
 me.from_pydata(v.tolist(),[],faces.tolist());me.shade_smooth()
 me.materials.append(mat)
 distance=cKDTree(water[f]).query(v,distance_upper_bound=.004)[0]
 body=np.clip((.004-distance)/.002,0,1)
 me.attributes.new('stock_body','FLOAT','POINT').data.foreach_set('value',body.astype('f'))
 liquid=bpy.data.objects.new('Runoff',me);s.collection.objects.link(liquid)
bake=os.getenv('BAKE')
if bake:
 deform.update({o:(g,d) for o,g,d in chives})
 exec(open('timeline.py').read())
for f in map(int,os.getenv('FRAMES',','.join(map(str,range(len(A))))).strip(',').split(',')):
 # Fixed field of view so apparent acceleration follows the solver.
 cam.data.lens=39
 cam.data.shift_y=.053
 X=A[f]
 a,c,z=M['pose'][f]
 O['Plate'].location=(c,0,z)
 O['Plate'].rotation_euler.y=a
 for o,i,d in attached:o.location=X[i]+d
 for o,g,base in body:
  p=initial[g];q=X[g]
  U,_,V=np.linalg.svd((q-q.mean(0)).T@(p-p.mean(0)))
  R=U@np.diag([1,1,np.linalg.det(U@V)])@V
  o.matrix_world=Matrix.Translation(q.mean(0))@Matrix(R).to_4x4()@Matrix.Translation(-p.mean(0))@base
 for sp,g in strand:
  if sp.type=='POLY':sp.points.foreach_set('radius',compression[f,g].astype('f'))
  sp.points.foreach_set('co',np.c_[X[g],np.ones(len(g))].astype('f').ravel())
 for o,g,d in chives:
  o.data.vertices.foreach_set('co',(X[g]+d).astype('f').ravel());o.data.update()
 stock(f)
 coat(X,f)
 if not bake and smear:
  for ob in (smear,paste_mesh):bpy.data.meshes.remove(ob.data,do_unlink=True)
 paste_mesh=sauces.paste(chilli[f],chilli[0])
 # Let the surface partially bury each flake as its parent parcel deforms.
 from mathutils.bvhtree import BVHTree
 me=paste_mesh.data
 skin=BVHTree.FromPolygons([v.co for v in me.vertices],[face.vertices[:] for face in me.polygons],all_triangles=True)
 for fleck,idx in minced:
  point,normal,_,distance=skin.find_nearest(fleck.location)
  if distance<.0017 and (fleck.location-point).dot(point-Vector(X[idx]))>0:
   fleck.location=point.lerp(Vector(X[idx]),.09)
 smear=sauces.streaks(history[f],M['pose'][f],film_material)
 if os.getenv("TABLE"):
  cam.location=(.104,-.347,.465)
  cam.rotation_euler=(Vector((.006,.025,.008))-cam.location).to_track_quat('-Z','Y').to_euler()
  cam.data.lens=55
  cam.data.shift_y=0
  cam.data.dof.focus_distance=.58
 if os.getenv("DETAIL"):
  cam.location=(.085,-.281,.306)
  cam.rotation_euler=(Vector((.008,0,.012))-cam.location).to_track_quat('-Z','Y').to_euler()
  cam.data.lens=60
  cam.data.shift_y=0
  cam.data.dof.focus_distance=.408
  cam.data.dof.aperture_fstop=26
 if os.getenv("SAMBAL"):
  target=Vector((.074,-.057,.003))
  cam.location=target+Vector((.122,-.102,.158))
  cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
  cam.data.lens=103
  cam.data.shift_y=0
  cam.data.dof.focus_distance=(target-cam.location).length
  cam.data.dof.aperture_fstop=40
 if os.getenv("CITRUS"):
  fruit=O['Calamansi'].matrix_world
  target=fruit.translation
  cam.location=target+fruit.to_3x3().normalized()@Vector((.012,-.051,.146))
  cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
  cam.data.lens=105
  cam.data.shift_y=0
  cam.data.dof.focus_distance=(target-cam.location).length
  cam.data.dof.aperture_fstop=38
 s.render.filepath=os.path.abspath(os.getenv('DEST','frames')+'/%03d.png'%f)
 if os.getenv('SAVE_STILL') and f==0:
  bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath('wet_noodles.blend'),compress=True)
 if bake:record(f)
 elif not os.getenv("ONLY_SAVE"):bpy.ops.render.render(write_still=True)
