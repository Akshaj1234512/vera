"""Forward kinematics for all fabricated parts, including closed planar linkages."""
import numpy as np,math
def I():return np.eye(4)
def trans(d):
    m=I();m[:3,3]=d;return m
def spin(c,axis,deg):
    c=np.asarray(c);a=np.asarray(axis);a=a/np.linalg.norm(a)
    x,y,z=a;k=np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    t=math.radians(deg);r=np.eye(3)+math.sin(t)*k+(1-math.cos(t))*(k@k)
    m=I();m[:3,:3]=r;m[:3,3]=c-r@c;return m
def at(m,p):return m[:3,:3]@p+m[:3,3]
def frames(spec,levels):
    groups={g:I() for g in spec['groups']};js={j['name']:j for j in spec['joints']}
    def rotation(n,t):j=js[n];return spin(j['center'],j['axis'],t)
    for n in ['Jaw','Gaze yaw L','Gaze yaw R','Gaze pitch L','Gaze pitch R','Brow L','Brow R','Blink L','Blink R']:
        j=js[n];t=levels.get(n,0);groups[n]=groups[j['parent']]@rotation(n,t)
        if n=='Jaw':
            groups['Jaw crank']=rotation('Jaw input',t)
            groups['Jaw motor horn']=rotation('Jaw motor',t)
            cp=np.array(js['Jaw motor rod pin']['center']);groups['Jaw motor link']=trans(at(groups['Jaw motor horn'],cp)-cp)
            p=js['Jaw crank pin']['center'];groups['Jaw coupler']=trans(at(groups['Jaw crank'],p)-p)
        if n.startswith('Blink'):
            sign=np.dot(js[n+' motor']['axis'],j['axis'])
            groups[n+' servo horn']=rotation(n+' motor',sign*t)
            p=js[n+' crank pin']['center'];groups[n+' connecting rod']=trans(at(groups[n+' servo horn'],p)-p)
    for n in ('Corner L','Corner R','Upper lip','Lower lip'):
        motor=spec['motors'][n];j=js[n];parent=groups[j['parent']];s=levels.get(n,0);u=np.array(js[n+' motor']['axis'])
        Q=np.array(js[n+' crank pin']['center']);S=np.array(js[n+' output pin']['center']);d=np.array(j['axis'])
        r=motor['crank_radius'];l=motor['rod_length'];lo=0;hi=math.radians(motor['full_input_deg'])
        for _ in range(35):
            mid=(lo+hi)/2;delta=r*math.sin(mid)+math.sqrt(l*l-(r*(1-math.cos(mid)))**2)-l
            if delta<s:lo=mid
            else:hi=mid
        t=(lo+hi)/2;horn=rotation(n+' motor',math.degrees(t));q=at(horn,Q);v=(S+s*d-q)/l
        twist=math.degrees(math.atan2(u@np.cross(d,v),d@v));link=trans(q-Q)@spin(Q,u,twist)
        groups[n]=parent@trans(s*d);groups[n+' servo horn']=parent@horn;groups[n+' coupler']=parent@link
    return groups
