"""GPLv2. Splits the wheels, droops the slat underside and retunes the flaps. Run beside a repo/ folder with the previous files."""
import base64,copy
import json,numpy as np
g=json.load(open('repo/typhoon_fg.gltf'));bn=open('repo/typhoon_fg.bin','rb').read()
def acc(i):
    a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];n={'VEC2':2,'VEC3':3}[a['type']]
    return np.frombuffer(bn,'<f4',a['count']*n,v['byteOffset']).reshape(-1,n).astype(float)
def qm(q):
    x,y,z,w=q;return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
N={n['name']:n for n in g['nodes']}
ex=bytearray();B=g['buffers'];g['buffers'].append({});BI=len(B)-1
def add(a,typ):
    a=np.asarray(np.round(np.asarray(a,float)*512)/512,'<f4');g['bufferViews'].append({'buffer':BI,'byteOffset':len(ex),'byteLength':a.nbytes});ex.extend(a.tobytes())
    d={'bufferView':len(g['bufferViews'])-1,'componentType':5126,'count':len(a),'type':typ,'min':a.min(0).tolist(),'max':a.max(0).tolist()};g['accessors'].append(d);return len(g['accessors'])-1
def sub(i,a,b):  # slice [a,b) vertices of an accessor, no data copied
    o=g['accessors'][i];P=acc(i)[a:b] if 'byteOffset' not in o else None;f=np.asarray(P,'f4')
    g['accessors'].append({**{k:v for k,v in o.items()},'byteOffset':a*12,'count':b-a,'min':[round(float(x)-5e-4,3) for x in f.min(0)],'max':[round(float(x)+5e-4,3) for x in f.max(0)]});return len(g['accessors'])-1
def inv(q): return [-q[0],-q[1],-q[2],q[3]]
def qmul(a,b):
    ax,ay,az,aw=a;bx,by,bz,bw=b
    return [aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw,aw*bw-ax*bx-ay*by-az*bz]
def mat(name,c,m=.1,r=.7): g['materials'].append({'name':name,'doubleSided':True,'pbrMetallicRoughness':{'metallicFactor':m,'roughnessFactor':r,'baseColorFactor':c}});return len(g['materials'])-1
HOLE,MARK,RIM=mat('wheel_holes',[.008,.008,.009,1],0,.9),mat('tyre_mark',[.75,.06,.05,1]),mat('wheel_rim',[.7,.71,.7,1],0,.5)
P90=[-.5,-.5,-.5,.5]           # working axes -> file axes
IDX={n['name']:i for i,n in enumerate(g['nodes'])}
def node(**k): g['nodes'].append(k);return len(g['nodes'])-1
def mesh(pr): g['meshes'].append({'primitives':pr});return len(g['meshes'])-1
W=lambda f:f[...,[2,0,1]]      # file -> working (right, fwd, up)
info={}
def split(gear,wheel,is_wheel,is_steer,side):
    m=g['nodes'][IDX[gear+'Mount']];Rm=qm(m['rotation']);tm=np.array(m['translation']);me=g['meshes'][g['nodes'][IDX[gear]]['mesh']]
    groups={'keep':[],'spin':[],'rim':[],'steer':[]};tyre=None
    for pr in me['primitives']:
        i,j=pr['attributes']['POSITION'],pr['attributes']['NORMAL'];P=W(acc(i)@Rm.T+tm)
        key={};vid=np.array([key.setdefault(tuple(np.round(p,4)),len(key)) for p in P]);par=list(range(len(key)))
        def f(x):
            while par[x]!=x: par[x]=par[par[x]];x=par[x]
            return x
        for k in range(0,len(P),3):
            for q in vid[k+1:k+3]: par[f(q)]=f(vid[k])
        lab=np.array([f(vid[k]) for k in range(0,len(P),3)]);tri=P.reshape(-1,3,3);kind={}
        for l in np.unique(lab):
            V=tri[lab==l].reshape(-1,3);lo,hi=V.min(0),V.max(0);t=g['materials'][pr['material']]['name']=='tyre'
            kind[l]='spin' if t else 'rim' if is_wheel(lo,hi) else 'steer' if is_steer(lo,hi) else 'keep'
            if t and (tyre is None or len(V)>len(tyre)): tyre=V
            if kind[l]=='rim': info.setdefault(gear,[]).append((lo.round(3).tolist(),hi.round(3).tolist()))
        ks=[kind[l] for l in lab];a=0
        for b in range(1,len(ks)+1):
            if b==len(ks) or ks[b]!=ks[a]:
                groups[ks[a]].append({'attributes':{'POSITION':sub(i,a*3,b*3),'NORMAL':sub(j,a*3,b*3)},'material':pr['material'] if ks[a]!='rim' else RIM});a=b
    c=(tyre.min(0)+tyre.max(0))/2;r=np.ptp(tyre[:,1])/2
    w=np.linalg.svd((np.unique(tyre.round(4),axis=0)-c))[2];print(wheel,'centre',c.round(3),'radius',round(r,3),round(np.ptp(tyre[:,2])/2,3),'axle',w[-1].round(3),{k:len(v) for k,v in groups.items()})
    me['primitives']=groups['keep']
    gearW=lambda p:np.linalg.solve(Rm,(np.asarray(p,float)[[1,2,0]]-tm))      # working point -> gear local
    q_up=qmul(inv(m['rotation']),P90)                                          # child frame = plane axes while the gear is down
    back=dict(rotation=inv(q_up))                                              # brings gear-local meshes into that frame
    R_up=qm(q_up)
    def geo(name,prims,origin,shift=(0,0,0)): return node(name=name,mesh=mesh(prims),translation=(-(R_up.T@gearW(origin))+np.array(shift)).tolist(),**back)
    kids=[geo(wheel+'Tyre',groups['spin'],c)]
    for k,pr in enumerate(groups['rim']):          # rims sit 1 cm off the tyre axis in the original: centre them so they do not wobble
        X=W(acc2(pr['attributes']['POSITION'])@Rm.T+tm);cc=(X.min(0)+X.max(0))/2;kids.append(geo(f'{wheel}Rim{k}',[pr],c,(0,c[1]-cc[1],c[2]-cc[2])))
    # visible detail: lightening holes in the rim and the red tyre slip marks
    for sx in side:
        face=c[0]*0+(tyre[:,0].max()-c[0] if sx>0 else tyre[:,0].min()-c[0]);rr=.5*r
        T=[];U=[];a=np.linspace(0,2*np.pi,8,endpoint=False)
        x0=rimface[wheel][0 if sx<0 else 1]-c[0]+.004*sx
        for h in a:
            o=np.array([x0,np.cos(h)*.31*r,np.sin(h)*.31*r]);k=np.linspace(0,2*np.pi,9);e=o+np.c_[0*k,np.cos(k)*.075*r,np.sin(k)*.075*r]
            for q in range(8): T+=[o,e[q],e[q+1]]
        for h in (0,np.pi):                         # follows the tyre's own sidewall
            prof=[]
            for rad in np.linspace(.56*r,.97*r,7):
                d=np.hypot(tyre[:,1]-c[1],tyre[:,2]-c[2]);s=tyre[np.abs(d-rad)<.03*r];x=(s[:,0].max() if sx>0 else s[:,0].min()) if len(s) else None
                if x is not None: prof.append((rad,x-c[0]+.004*sx))
            for (r0,xa),(r1,xb) in zip(prof,prof[1:]):
                p=lambda rad,x,o:np.array([x,np.cos(h)*rad-np.sin(h)*o,np.sin(h)*rad+np.cos(h)*o]);w_=.035*r
                A,B_,C_,D_=p(r0,xa,-w_),p(r0,xa,w_),p(r1,xb,w_),p(r1,xb,-w_);U+=[A,B_,C_,A,C_,D_]
        for L,mt in ((T,HOLE),(U,MARK)):
            L=np.array(L);kids.append(node(name=f'{wheel}Detail{mt}{"R" if sx>0 else "L"}',mesh=mesh([{'attributes':{'POSITION':add(L,'VEC3'),'NORMAL':add(np.tile([float(sx),0,0],(len(L),1)),'VEC3')},'material':mt}])))
    wn=node(name=wheel,children=kids)
    if groups['steer']:
        o=np.array([0,c[1],0]);o[1]=STEER_Y
        st=node(name='noseSteer',children=[geo('noseFork',groups['steer'],o),node(name=wheel+'Mount',translation=(c-o).tolist(),children=[wn])])
        top=node(name='noseSteerMount',translation=gearW(o).tolist(),rotation=q_up,children=[st])
    else: top=node(name=wheel+'Mount',translation=gearW(c).tolist(),rotation=q_up,children=[wn])
    g['nodes'][IDX[gear]].setdefault('children',[]).append(top);return r
def acc2(i):
    a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];return np.frombuffer(bn,'<f4',a['count']*3,v['byteOffset']+a.get('byteOffset',0)).reshape(-1,3).astype(float)
STEER_Y=3.235
rimface={'leftWheel':(-2.228,-1.923),'rightWheel':(1.923,2.228),'noseWheel':(-.119,.081)}
main=lambda lo,hi:abs((lo[2]+hi[2])/2+1.6775)<.02 and abs((lo[1]+hi[1])/2+.985)<.02 and abs((hi[2]-lo[2])-(hi[1]-lo[1]))<.02
no=lambda lo,hi:False
rL=split('leftGear','leftWheel',main,no,(-1,))
rR=split('rightGear','rightWheel',main,no,(1,))
rN=split('noseGear','noseWheel',lambda lo,hi:abs((lo[2]+hi[2])/2+1.778)<.02 and abs((hi[2]-lo[2])-(hi[1]-lo[1]))<.03,lambda lo,hi:lo[2]<-1.5 ,(-1,1))

# ---- underside of the leading edge droops with the slats instead of staying on the wing
def cut(pr,a,b):
    at={}
    for k,i in pr['attributes'].items():
        o=g['accessors'][i];n=2 if k=='TEXCOORD_0' else 3
        if n==3: at[k]=sub(i,a*3,b*3)
        else: g['accessors'].append({**o,'byteOffset':a*3*8,'count':(b-a)*3});at[k]=len(g['accessors'])-1
    return {'attributes':at,'material':pr['material']}
bm=g['meshes'][g['nodes'][IDX['body']]['mesh']];bp=bm['primitives'][0];assert bp['material']==0
RUN={'slatLeft':(575,619),'slatRight':(881,925)};end=g['accessors'][bp['attributes']['POSITION']]['count']//3
bm['primitives'][0:1]=[cut(bp,a,b) for a,b in ((0,575),(619,881),(925,end))]
for nm,(a,b) in RUN.items():
    mo=g['nodes'][IDX[nm+'Mount']];Rm=qm(mo['rotation']);tm=np.array(mo['translation'])
    k=node(name=nm+'Lower',mesh=mesh([cut(bp,a,b)]),translation=(-np.linalg.solve(Rm,tm)).tolist(),rotation=qmul(inv(mo['rotation']),P90))
    g['nodes'][IDX[nm]].setdefault('children',[]).append(k)
print(info)
B[BI]={'byteLength':len(ex),'uri':'data:application/octet-stream;base64,'+base64.b64encode(ex).decode()}
g.setdefault('extensionsUsed',[])
if 'KHR_materials_unlit' not in g['extensionsUsed']: g['extensionsUsed'].append('KHR_materials_unlit')
nm=[n['name'] for n in g['nodes']];assert len(nm)==len(set(nm))
for q in g['nodes'][len(IDX):]:
    for k in('translation','rotation'):
        if k in q: q[k]=[round(float(x),6) for x in q[k]]
json.dump(g,open('repo/typhoon_fg.gltf','w'),separators=(',',':'));print('gltf',len(open('repo/typhoon_fg.gltf').read()),'extra',len(ex))
# ---- definition
d=json.load(open('repo/aircraft.json'));D=d[0];parts=D['parts'];by={p['name']:p for p in parts}
for p,r in (('leftGearLeg',rL),('rightGearLeg',rR),('frontGearSuspension',rN)): by[p]['radius']=round(float(r),3)
def viz(n,a): parts.append({'name':n+'Viz','type':'none','parent':'fuselage','node':n,'animations':a})
for n,p in (('leftWheel','leftGearLeg'),('rightWheel','rightGearLeg'),('noseWheel','frontGearSuspension')): viz(n,[{'type':'rotate','axis':'X','value':p+'Rotation','ratio':1}])
by['leftGearLeg']['collisionPoints']=[[0,0,-1.66]];by['rightGearLeg']['collisionPoints']=[[0,0,-1.66]];by['frontGearSuspension']['collisionPoints']=[[0,0,-.735]];D['startAltitude']=2.15
viz('noseSteer',[{'type':'rotate','axis':'Y','value':['yaw','steering'],'ratio':-40}])
parts.append({'name':'flapLift','type':'airfoil','position':[0,0,0],'rotation':[-15,0,0],'liftFactor':0,'dragFactor':0,'forceDirection':'Z','points':{'forceSourcePoint':[0,-.6,0]},
  'animations':[{'type':'property','name':'liftFactor','value':'flapsValue','ratio':10}]})
by['flapDrag']['animations'][0].update(value='flapsValue',ratio=2.2)
by['needleClimbViz']['animations'][0].update(offset=90,fmin=-60,fmax=240);by['ballRollViz']['animations'][0]['ratio']=-1
json.dump(d,open('repo/aircraft.json','w'),indent=1)
