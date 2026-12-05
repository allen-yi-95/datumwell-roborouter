"""Compose Menagerie UR5e + 2F-85 with parallel locking and official camera datum."""
from pathlib import Path
import copy
import xml.etree.ElementTree as E

import os
OUT = Path(os.environ.get('ROBOROUTER_SIM_DATA', Path.home() / '.cache' / 'roborouter')).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)


def build():
    u=E.parse(OUT/'models/universal_robots_ur5e/ur5e.original.xml').getroot()
    r=E.parse(OUT/'models/robotiq_2f85/2f85.original.xml').getroot()
    u.remove(u.find('keyframe'))
    u.find('compiler').set('meshdir','.')
    u.find('option').attrib.update(timestep=str(1/600),cone='elliptic',impratio='10')
    for e in u.findall('.//mesh'):
        if 'file' in e.attrib:e.set('file',str(OUT/'models/universal_robots_ur5e/assets'/e.get('file')))
    refs=['name','class','childclass','body1','body2','joint','joint1','joint2','mesh','material','tendon']
    for e in r.iter():
        if e.tag=='mesh' and 'file' in e.attrib and 'name' not in e.attrib:e.set('name',Path(e.get('file')).stem)
        for k in refs:
            if k in e.attrib:e.set(k,'rq_'+e.get(k))
        if 'file' in e.attrib:e.set('file',str(OUT/'models/robotiq_2f85/assets'/e.get('file')))
    for e in list(r.find('default')):u.find('default').append(copy.deepcopy(e))
    for e in list(r.find('asset')):u.find('asset').append(copy.deepcopy(e))
    for section in ['contact','tendon','equality']:
        u.append(copy.deepcopy(r.find(section)))
    for e in list(r.find('actuator')):u.find('actuator').append(copy.deepcopy(e))
    wrist=u.find(".//body[@name='wrist_3_link']")
    flange=E.SubElement(wrist,'body',name='flange',pos='0 0.1 0',quat='-1 1 0 0')
    E.SubElement(flange,'site',name='flange_site',size='.003')
    flange.append(copy.deepcopy(r.find('worldbody/body')))
    # Lock each pad orientation relative to the gripper base (parallel-lock approximation).
    for side in ['left','right']:
        E.SubElement(u.find('equality'),'joint',joint1=f'rq_{side}_follower_joint',joint2=f'rq_{side}_spring_link_joint',polycoef='0 -1 0 0 0',solref='.003 1')
    # Official CAD lens datum, optical axis from rotationX=30deg. MuJoCo looks along -Z.
    E.SubElement(flange,'camera',name='wrist_rgb',pos='-.0036 .0929725116 .0439412233',xyaxes='-1 0 0 0 .8660254038 .5',fovy='110')
    # Camera body is a visual/inertial proxy; lens pose comes from the official CAD.
    E.SubElement(flange,'geom',type='box',name='camera_body_proxy',pos='-.0208 .09136 .03014',size='.036 .022 .016',rgba='.10 .11 .12 1',contype='0',conaffinity='0',group='2',mass='.18')
    w=u.find('worldbody')
    E.SubElement(w,'light',pos='0 -.4 2',dir='0 0 -1',diffuse='.8 .8 .8')
    E.SubElement(w,'geom',name='table',type='box',pos='0 -.4 -.04',size='1 .85 .04',rgba='.72 .66 .55 1',friction='.8 .005 .0001')
    E.SubElement(w,'geom',name='target',type='box',pos='.12 -.52 .002',size='.065 .065 .002',rgba='.08 .3 .85 1',contype='0',conaffinity='0')
    block=E.SubElement(w,'body',name='red_block',pos='-.1 -.52 .022')
    E.SubElement(block,'freejoint',name='block_free')
    E.SubElement(block,'geom',name='block_geom',type='box',size='.02 .02 .02',mass='.05',rgba='.85 .05 .04 1',friction='1 .01 .001',condim='4')
    E.SubElement(w,'camera',name='overview',pos='1 -1.4 1.1',xyaxes='.77 .64 0 -.32 .39 .86',fovy='48')
    E.SubElement(u,'visual')
    E.SubElement(u.find('visual'),'global',offwidth='1280',offheight='720')
    E.indent(u)
    path=OUT/'scene.xml';E.ElementTree(u).write(path,encoding='unicode')
    return path

if __name__=='__main__': print(build())
