"""Surface reconstruction for mobile chilli paste and the thin plate film."""
import bpy
import numpy as np
from scipy.ndimage import gaussian_filter,shift
from skimage.measure import marching_cubes

def surface(r):
    v=np.clip((r-.097)/.041,0,1)
    return .023*(v*v*(3-2*v))**.9

def deposits(poses,water,chilli):
    # Advect retained stock and chilli oil in plate coordinates. The contact
    # history is computed even for a single requested frame.
    rng=np.random.default_rng(241)
    film=np.zeros((2,201,201),'f')
    channels=gaussian_filter(rng.random((201,201)),(4,1))
    channels=np.clip((channels-.455)*11,0,1)
    # Pinned flecks remain at contact sites while the lighter oil creeps.
    stain=np.zeros_like(channels)
    grain=gaussian_filter(rng.random((201,201)),.72)
    for f,(a,c,z) in enumerate(poses):
        for k,points in enumerate((water[f],chilli[f])):
            X,Y,Z=points.T
            u=(X-c)*np.cos(a)-(Z-z)*np.sin(a)
            h=(X-c)*np.sin(a)+(Z-z)*np.cos(a)
            r=np.hypot(u,Y)
            mask=(r<.138)&(np.abs(h-surface(r))<(.00155 if not k else .002))
            wet=np.zeros_like(channels)
            ix=np.rint(np.array([u[mask],Y[mask]])/.0014+100).astype(int)
            np.add.at(wet,tuple(ix),1)
            if k:
                stain=np.maximum(stain*.995,np.minimum(1,gaussian_filter(wet,.78)*1.2)*np.clip((grain-.36)*3,0,1))
            wet=gaussian_filter(wet,(1.55,1.15))
            move=(.72 if not k else .105)*np.sin(a)
            film[k]=shift(film[k],(move,0),order=1)*(.973 if not k else .939)
            film[k]=np.maximum(film[k],np.minimum(1,wet*(1.7 if not k else 3.7))*(.22+.78*channels))
        result=film.copy()
        result[1]=np.maximum(stain*.67,result[1]*(.32+.81*grain))
        yield result

def mesh(name,v,faces,mat):
    me=bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(),[],faces.tolist())
    me.shade_smooth()
    me.materials.append(mat)
    ob=bpy.data.objects.new(name,me)
    bpy.context.scene.collection.objects.link(ob)
    return ob

def paste(points,origin):
    dx=.00094
    lo=(np.floor(points.min(0)/dx)-4)*dx
    pos=(points-lo)/dx
    ix=np.floor(pos).astype(int)
    g=np.zeros(ix.max(0)+6,'f')
    # Uneven density follows the parcels as the fried paste stretches.
    from scipy.spatial import cKDTree
    x,y,z=origin.T*1000
    mass=np.clip(1+.44*np.sin(x*.61+y*.31)*np.cos(y*.81)+.36*np.sin(x*.98-z*.78)+.24*np.cos(y*.41+z),.38,1.8)
    for corner in np.ndindex(2,2,2):
        w=np.where(corner,pos-ix,1-(pos-ix)).prod(1)
        np.add.at(g,tuple((ix+corner).T),w*mass)
    field=gaussian_filter(g,1.02)
    v,faces,normals,_=marching_cubes(field,.036,gradient_direction='ascent')
    v=v*dx+lo
    v[:,2]=np.maximum(-.00448,v[:,2])
    dist,idx=cKDTree(points).query(v,k=6)
    weights=np.exp(-(dist/.0018)**2)
    rest=v+np.sum((origin-points)[idx]*weights[:,:,None],1)/weights.sum(1)[:,None]
    # Surface relief stays tied to the same pockets of pulp during the pour.
    a,b,c=rest.T*1000
    relief=(.63*np.sin(.69*a+.45*b)*np.cos(.83*b-.31*c)
            +.42*np.sin(1.31*a-.39*b+.76*c)+.24*np.sin(2.21*b+1.95*a)
            +.28*np.cos(1.93*b-.93*c))
    v+=normals*(np.clip(c/3.7,0,1)*(.00004+.00071*relief))[:,None]
    v[:,2]=np.maximum(-.00448,v[:,2])
    ob=mesh('Sambal flow',v,faces,bpy.data.materials['Sambal'])
    attr=ob.data.attributes.new('chilli_origin','FLOAT_VECTOR','POINT')
    attr.data.foreach_set('vector',rest.astype('f').ravel())
    return ob

def film_shader():
    m=bpy.data.materials.new('Stock and chilli oil residue')
    m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes['Principled BSDF']
    attr=tree.nodes.new('ShaderNodeAttribute')
    attr.attribute_name='deposit'
    tree.links.new(attr.outputs['Color'],bs.inputs['Base Color'])
    tree.links.new(attr.outputs['Alpha'],bs.inputs['Alpha'])
    bs.inputs['Roughness'].default_value=.16
    bs.inputs['Coat Weight'].default_value=.6
    bs.inputs['Coat Roughness'].default_value=.075
    return m

def streaks(fields,pose,material):
    a,c,z=pose
    stock,oil=fields
    # A narrow skirt of separated red oil wicks out beyond the paste.
    halo=np.clip((gaussian_filter(oil,1.28)-.055)*2.5,0,1)
    alpha=np.clip(.47*stock+.7*oil+.44*halo,0,.96)
    i,j=np.indices((200,200))
    m=(alpha[:-1,:-1]>.012)&((i-100)**2+(j-100)**2<97**2)
    quads=(201*i[m]+j[m])[:,None]+np.array([0,201,202,1])
    idx,faces=np.unique(quads.ravel(),return_inverse=True)
    x,y=(np.array(np.unravel_index(idx,stock.shape))-100)*.0014
    h=surface(np.hypot(x,y))+.000032+.00009*alpha.flat[idx]
    v=np.c_[c+x*np.cos(a)+h*np.sin(a),y,z-x*np.sin(a)+h*np.cos(a)]
    ob=mesh('Plate film',v,faces.reshape(-1,4),material)
    red=np.minimum(1,oil.flat[idx]*1.8+halo.flat[idx])[:,None]
    color=(1-red)*[.39,.21,.065]+red*([.29,.023,.001]-oil.flat[idx][:,None]*[.21,.018,0])
    attr=ob.data.color_attributes.new('deposit','FLOAT_COLOR','POINT')
    attr.data.foreach_set('color',np.c_[color,alpha.flat[idx]].astype('f').ravel())
    return ob

def fried_chilli():
    """Broken skins and fried rempah, with smoother oil in the hollows."""
    tree=bpy.data.materials['Sambal'].node_tree
    tree.nodes.clear()
    node=tree.nodes.new
    link=tree.links.new
    bs=node('ShaderNodeBsdfPrincipled')
    link(bs.outputs[0],node('ShaderNodeOutputMaterial').inputs[0])
    uv=node('ShaderNodeAttribute')
    uv.attribute_name='chilli_origin'
    def noise(scale,detail):
        n=node('ShaderNodeTexNoise')
        link(uv.outputs['Vector'],n.inputs['Vector'])
        n.inputs['Scale'].default_value=scale
        n.inputs['Detail'].default_value=detail
        n.inputs['Roughness'].default_value=.63
        return n.outputs['Fac']
    def ramp(value,stops):
        n=node('ShaderNodeValToRGB')
        link(value,n.inputs[0])
        for i,(p,c) in enumerate(stops):
            el=n.color_ramp.elements[i] if i<2 else n.color_ramp.elements.new(p)
            el.position=p
            el.color=(*c,1)
        return n.outputs[0]
    grain=noise(1180,3)
    chunks=noise(215,3)
    pigment=ramp(chunks,[(.31,(.012,.0003,.0002)),(.46,(.047,.0012,.0003)),(.56,(.151,.004,.0008)),(.71,(.344,.029,.002))])
    minced=ramp(grain,[(.31,(.18,.07,.02)),(.47,(.66,.44,.18)),(.62,(1,.99,.72)),(.675,(2.3,5.8,3.2))])
    mix=node('ShaderNodeMixRGB')
    mix.blend_type='MULTIPLY'
    mix.inputs[0].default_value=1
    link(pigment,mix.inputs[1])
    link(minced,mix.inputs[2])
    link(mix.outputs[0],bs.inputs['Base Color'])
    bs.inputs['IOR'].default_value=1.39
    bs.inputs['Specular IOR Level'].default_value=.24
    bs.inputs['Coat Roughness'].default_value=.095
    bs.inputs['Coat Tint'].default_value=(1,.55,.21,1)
    link(ramp(chunks,[(.40,(.8,)*3),(.52,(.048,)*3)]),bs.inputs['Coat Weight'])
    link(ramp(grain,[(.32,(.21,)*3),(.56,(.344,)*3)]),bs.inputs['Roughness'])
    prev=None
    for fac,strength,dist in ((chunks,.72,.0015),(grain,.68,.00052)):
        bump=node('ShaderNodeBump')
        bump.inputs['Strength'].default_value=strength
        bump.inputs['Distance'].default_value=dist
        link(fac,bump.inputs['Height'])
        if prev:link(prev,bump.inputs['Normal'])
        prev=bump.outputs['Normal']
    link(prev,bs.inputs['Normal'])
    link(prev,bs.inputs['Coat Normal'])
