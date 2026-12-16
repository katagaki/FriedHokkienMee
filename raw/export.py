"""Export the plated dish at rest, with portable Preview Surface materials."""
from pathlib import Path
import bpy, numpy as np
here=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(here/'wet_noodles.blend'))
s=bpy.context.scene
parts=('Plate','Yellow','BeeHoon','Prawn','Pork','Lard','Squid','Sprout','Chives','Egg','Calamansi','Fried bits','Crumb','Chilli','Crisp edge','Sambal flow','Runoff','Stock at contacts')
colors={'Egg folds':(.76,.5,.16),'Yellow':(.70,.426,.102),'BeeHoon':(.83,.722,.485),'Pork':(.36,.157,.076),'Chives':(.052,.146,.012),'Sprout':(.68,.57,.29),'Sambal flow':(.19,.009,.002),'Egg':(.73,.431,.123),'Lard':(.48,.223,.048),'Crumb':(.43,.175,.035),'Runoff':(.44,.247,.089),'Stock at contacts':(.66,.426,.186),'Plate film':(.52,.29,.084),'Squid':(.79,.67,.55)}
def material(label,rgb,rough=.35,alpha=1):
 m=bpy.data.materials.new(label);m.use_nodes=True
 b=m.node_tree.nodes['Principled BSDF']
 b.inputs[0].default_value=(*rgb,1)
 b.inputs['Roughness'].default_value=rough;b.inputs['Alpha'].default_value=alpha
 m.diffuse_color=(*rgb,alpha)
 return m
groups={}
for o in list(s.objects):
 if o.hide_render or not o.name.startswith(parts):continue
 key=o.name.split('.')[0].rstrip('0123456789')
 groups.setdefault(key,[]).append(o)
bpy.ops.object.select_all(action='DESELECT')
final=[]
for key,objects in groups.items():
 for o in objects:o.hide_set(False);o.select_set(True)
 ctx=bpy.context;ctx.view_layer.objects.active=objects[0]
 bpy.ops.object.convert(target='MESH')
 if len(objects)>1:bpy.ops.object.join()
 ob=ctx.object;me=ob.data
 ratio={'Fried bits':.075,'Crumb':.17,'Crisp edge':.18,'Chilli':.35,'Calamansi':.36,'Plate':.12,'Egg':.32,'Runoff':.37,'Stock at contacts':.14,'Plate film':.4,'Prawn':.6}.get(key,.72)
 if len(me.vertices)>3000:
  mod=ob.modifiers.new('Simplify','DECIMATE');mod.ratio=ratio
  bpy.ops.object.modifier_apply(modifier=mod.name)
 me=ob.data
 if key in ('Prawn','Calamansi'):
  # Preserve the bands from the source's point colors across USD viewers.
  col=np.array([v.color[:3] for v in me.attributes['Col'].data])
  tones=np.array([[.91,.72,.54],[.94,.49,.29],[.89,.255,.103],[.64,.102,.041],[.53,.29,.155],[.98,.82,.63]])
  if key=='Calamansi':
   tones=np.array([[.049,.152,.006],[.034,.087,.004],[.075,.202,.012],[.47,.266,.004],[.57,.34,.014],[.83,.70,.26],[.375,.195,.003]])
  me.materials.clear()
  for i,rgb in enumerate(tones):me.materials.append(material(key+'_tone_'+str(i),rgb,.265))
  for p in me.polygons:p.material_index=int(np.argmin(((tones-col[list(p.vertices)].mean(0))**2).sum(1)))
 else:
  for i,m in enumerate(list(me.materials)):
   rgb=colors.get(key,{'LimeSkin':(.066,.156,.012),'LimeFlesh':(.89,.493,.085)}.get(m.name))
   if rgb is None:rgb=m.node_tree.nodes.get('Principled BSDF').inputs[0].default_value[:3]
   me.materials[i]=material(m.name+'_USD',rgb,.235 if key in ('Runoff','Stock at contacts','Plate film','Sambal flow') else .32,{'Runoff':.68,'Stock at contacts':.29,'Plate film':.19}.get(key,1))
 me.shade_smooth()
 for a in list(me.attributes):
  if a.name!="material_index" and not a.is_internal and not a.is_required:me.attributes.remove(a)
 print(key,len(me.vertices),flush=True)
 final.append(ob);bpy.ops.object.select_all(action='DESELECT')
base=min((ob.matrix_world@v.co).z for ob in final if ob.name=='Plate' for v in ob.data.vertices)
for ob in final:
 ob.location.z-=base;ob.select_set(True)
ctx.view_layer.update()
result=bpy.ops.wm.usd_export(filepath=str(here.parent/'Hokkien_Mee.usdz'),selected_objects_only=True,export_animation=False,export_custom_properties=False,export_mesh_colors=False,export_uvmaps=False,export_lights=False,export_cameras=False,convert_orientation=True,export_global_up_selection='Y',export_global_forward_selection='NEGATIVE_Z',root_prim_path='/HokkienMee',triangulate_meshes=True,merge_parent_xform=True)
assert 'FINISHED' in result
