"""Detailed render meshes in the existing simulated bodies' local coordinates."""
import bpy
import numpy as np

def mesh(name,parts,material):
    vertices=[];faces=[];colors=[]
    for pos,col in parts:
        n,m=pos.shape[:2]
        ids=np.arange(n*m).reshape(n,m)+len(vertices)
        nxt=np.roll(ids,-1,axis=1)
        faces.extend(np.stack([ids[:-1],nxt[:-1],nxt[1:],ids[1:]],axis=-1).reshape(-1,4).tolist())
        faces.extend([ids[0,::-1].tolist(),ids[-1].tolist()])
        vertices.extend(pos.reshape(-1,3).tolist())
        colors.extend(col.reshape(-1,3).tolist())
    me=bpy.data.meshes.new(name)
    me.from_pydata(vertices,[],faces)
    me.materials.append(material)
    me.shade_smooth()
    attr=me.color_attributes.new('Col','FLOAT_COLOR','POINT')
    attr.data.foreach_set('color',np.c_[colors,np.ones(len(colors))].astype('f').ravel())
    return me

def prawn(index):
    rng=np.random.default_rng(880+index)
    n,m=196,48
    t=np.linspace(0,1,n)[:,None]
    angle=t*1.38*np.pi
    radius=.012*(1+.55*t)
    C=np.hstack([radius*np.cos(angle),radius*np.sin(angle),.0011*np.sin(t*10)])
    T=np.gradient(C,axis=0)
    T/=np.linalg.norm(T,axis=1)[:,None]
    N=np.cross(T,[0,0,1])
    N/=np.linalg.norm(N,axis=1)[:,None]
    B=np.cross(N,T)
    p=np.arange(m)*2*np.pi/m
    c=np.cos(p);w=np.sin(p)
    # Curving seams wrap from the back down to the softer belly.
    seg=6.45*t+.10*np.sin(t*15+index*.5)+.21*c+.043*np.sin(p*3+14*t+index)
    phase=seg%1
    crease=np.exp(-((phase-.18)/.069)**2)
    ridge=np.exp(-((phase-.31)/.115)**2)
    back=np.clip(c,0,1)
    split=np.exp(-((np.sin(p-.05*np.sin(t*25)))/.125)**2)*back
    r=.00865*(1-.625*t**1.42)*np.sqrt(1-(1-np.clip(t/.083,0,1))**2+.0002)
    grain=np.sin(19*p+6*np.sin(7*t)+t*13)+.45*np.sin(12*p+t*38)
    r=r*(1-.13*crease+.044*ridge-.12*split+.017*grain+.012*np.sin(6*p+32*t))
    def expand(v):return v[...,None]
    pos=C[:,None]+N[:,None]*expand(r*c*(.83+.31*back))+B[:,None]*expand(r*w*.87)
    band=np.exp(-((phase-.47)/.237)**2)
    fleck=rng.normal(0,.057,phase.shape)
    pigment=np.clip((.12+1.03*band+.095*grain+fleck)*(.48+.52*np.clip(c+1.0,0,1))+.11*back,0,1)
    pigment=np.maximum(pigment,np.clip(8*(t-.84),0,.95))
    ivory=np.array([.94,.785,.625])
    coral=np.array([.90,.109,.023])
    color=(ivory+expand(pigment)*(coral-ivory))*expand(1-.32*crease-.31*split+fleck)
    parts=[(pos[:,::-1],color[:,::-1])]
    # Four flared uropods around a narrower, pointed central telson.
    q=np.linspace(0,1,36)[:,None]
    p=np.arange(28)*2*np.pi/28
    for j in range(-2,3):
        a=j*.314+rng.uniform(-.05,.05)
        d=T[-1]*np.cos(a)+B[-1]*np.sin(a)
        side=B[-1]*np.cos(a)-T[-1]*np.sin(a)
        span=.00275 if j else .00165
        u=span*(.15+.85*np.sin(np.pi*q**(1.6 if j else .72))**.52)*np.cos(p)
        rib=np.cos(13*np.cos(p)+.8*q)
        height=.00046*np.sin(p)*(1+.18*rib)+.00028*(abs(j)-1)+.0012*(q**2)
        l=.0125-.0009*abs(j)+rng.uniform(-.0005,.0005)
        xyz=C[-1]+d*expand(l*q-.0017)+side*expand(u)+N[-1]*expand(height)
        tint=np.array([.84,.114,.022])+expand((1+rib)*.09+.31*q)*np.array([.15,.51,.21])
        parts.append((xyz,tint*expand(1-.43*q**8)))
    return mesh('Segmented prawn',parts,bpy.data.materials['Prawn'])

def refine(objects,prawns):
    for i,o in enumerate(prawns):
        o.data=prawn(i)
        o.modifiers.clear()
    bs=bpy.data.materials['Prawn'].node_tree.nodes['Principled BSDF']
    bs.inputs['Subsurface Scale'].default_value=.00082
    bs.inputs['Subsurface Weight'].default_value=.29
    calamansi(objects)

def calamansi(objects):
    from scipy.ndimage import gaussian_filter
    lime=objects['Calamansi']
    lime.modifiers.clear()
    objects['Citrus vesicles'].hide_render=True
    objects['Citrus vesicles'].hide_set(True)
    # A single moist cut plane with recessed, irregular septa and shallow
    # pockets for juice. Distances below are expressed in millimetres.
    rng=np.random.default_rng(145)
    n,m=126,432
    t=np.linspace(0,2*np.pi,m,endpoint=False)[None,:]
    outer=15.4+.24*np.sin(3*t+.2)+.19*np.sin(5*t)+.06*np.cos(11*t)
    r=outer*np.linspace(.0001,1,n)[:,None]
    x=r*np.cos(t);y=r*np.sin(t)
    angle=np.arctan2(y+.38,x-.46)
    radius=np.hypot(y+.38,x-.46)
    edges=np.array([.08,.86,1.68,2.57,3.22,4.05,4.92,5.52])
    sep=np.min([np.abs(np.sin((angle-a-.034*np.sin(radius*.51+i))*.5))*2*radius for i,a in enumerate(edges)],axis=0)
    def noise(s):
        z=gaussian_filter(rng.standard_normal(r.shape),s,mode=('reflect','wrap'))
        return z/z.std()
    fibers=noise((4.6,1.1))
    cells=noise((1.6,1.1))
    pulp=noise((8,8))
    membrane=np.exp(-(sep/(.115+.14*np.exp(-radius/5)))**2)
    core=np.clip((1.5-radius+.14*pulp)/.68,0,1)
    pith=np.clip((r-outer+1.05+.12*pulp)/.48,0,1)
    skin=np.clip((r-outer+.73+.08*cells)/.3,0,1)
    white=np.maximum.reduce([membrane*.74,core,pith])
    z=.22+.18*(1-r/outer)+(.016*fibers+.021*cells+.034*pulp)*(1-white)*np.clip(radius/5,.1,1)-.10*membrane-.14*core
    z=z*(1-skin)-.12*skin
    color=np.array([.47,.266,.004])*(1+(.095*fibers+.075*cells+.135*pulp)*np.clip(radius/5,.2,1))[...,None]
    color=color*(1-white[...,None])+np.array([.88,.705,.29])*white[...,None]
    color=color*(1-skin[...,None])+np.array([.049,.152,.006])*skin[...,None]*(1+.3*cells[...,None])
    # Continue the outer ring into the peel without a separate cap seam.
    phi=np.linspace(.014,1.5707,64)[:,None]
    peel=np.stack((outer*np.cos(t)*np.cos(phi),outer*np.sin(t)*np.cos(phi),-.12-15*np.sin(phi)+0*t),axis=-1)
    verts=np.concatenate([np.stack((x,y,z),axis=-1),peel])*.001
    cols=np.concatenate([color,np.tile(color[-1:],(64,1,1))])
    material=bpy.data.materials['LimeFlesh']
    tree=material.node_tree
    shader=tree.nodes['Principled BSDF']
    attr=tree.nodes.new('ShaderNodeAttribute');attr.attribute_name='Col'
    tree.links.new(attr.outputs['Color'],shader.inputs['Base Color'])
    for name,value in [('Roughness',.213),('Subsurface Weight',.18),('Subsurface Scale',.00046),
                       ('Transmission Weight',.19),('Coat Weight',.32),('Coat Roughness',.094)]:
        shader.inputs[name].default_value=value
    bump=shader.inputs['Normal'].links[0].from_node
    bump.inputs['Strength'].default_value=.18
    bump.inputs['Distance'].default_value=.00014
    # This sweep starts at the cut centre, so reverse its winding.
    me=mesh('Calamansi cut and peel',[(verts[:,::-1],cols[:,::-1])],material)
    me.materials.append(bpy.data.materials['LimeSkin'])
    for p in me.polygons:
        if p.index>=(n-1)*m and p.index!=len(me.polygons)-2:p.material_index=1
    lime.data=me
    seeds=sorted([o for o in objects if o.name.startswith('Calamansi seed')],key=lambda o:o.name)
    for i,o in enumerate(seeds):
        if i>=3:
            o.hide_render=True;o.hide_set(True);continue
        a,d,L,W=[(1.24,5.25,1.40,2.18),(.48,4.95,1.23,1.94),(3.7,4.45,.8,1.07)][i]
        o.location=(.001*(.46+d*np.cos(a)),.001*(-.38+d*np.sin(a)),.000425)
        o.rotation_euler=(.06,-.04,a)
        o.scale=(L,W,.45)
    pip=bpy.data.materials['Pip'].node_tree.nodes['Principled BSDF']
    pip.inputs['Base Color'].default_value=(.86,.78,.37,1)
