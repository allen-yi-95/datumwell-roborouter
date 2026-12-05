"""Physics-only Cartesian target adapter; never moves the object directly."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
from PIL import Image
from .build_scene import OUT, build


class Simulation:
    def __init__(self, render=True, projection='pinhole'):
        self.m=mujoco.MjModel.from_xml_path(str(build()))
        # Menagerie's demonstration position servos are heavily damped. Tune for
        # 30 Hz Cartesian tracking; preserve the UR actuator force limits.
        gains=np.array([3000,3000,2500,1500,1500,1500],dtype=float)
        damping=np.array([100,100,80,25,25,25],dtype=float)
        self.m.actuator_gainprm[:6,0]=gains
        self.m.actuator_biasprm[:6,1]=-gains
        self.m.actuator_biasprm[:6,2]=-damping
        self.d=mujoco.MjData(self.m)
        self.scratch=mujoco.MjData(self.m)
        self.site=self.m.site('flange_site').id
        self.block=self.m.body('red_block').id
        self.pad1=self.m.body('rq_left_pad').id;self.pad2=self.m.body('rq_right_pad').id
        # Physical flange is Rx(pi). Model tool axes are Ry(pi): pure local Rz(pi).
        self.tool_rotation=R.from_euler('z',180,degrees=True).as_matrix()
        self.d.qpos[:6]=[1.01,-1.65,1.64,-1.56,-1.57,2.58]
        mujoco.mj_forward(self.m,self.d)
        self.home_xyz=np.array([-.13,-.46,.49])
        self.home_native_R=R.from_euler('x',180,degrees=True).as_matrix()
        q=self.ik(self.home_xyz,self.home_native_R,self.d.qpos[:6])
        self.d.qpos[:6]=q;self.d.ctrl[:6]=q;self.d.ctrl[6]=0
        mujoco.mj_forward(self.m,self.d)
        self.renderer=mujoco.Renderer(self.m,height=720,width=1280) if render else None
        self.projection=projection
        self.cube_renderer=mujoco.Renderer(self.m,height=512,width=512) if render and projection=='equidistant189' else None
        if self.cube_renderer:self._prepare_fisheye()
        self.count=0
        self.dispatched_count=0
        self.completed_count=0
        for _ in range(600):self._step()
        self.home_state=self.state()

    def ik(self,xyz,rot,seed):
        s=self.scratch;s.qpos[:]=self.d.qpos;s.qpos[:6]=seed
        for _ in range(50):
            mujoco.mj_forward(self.m,s)
            mat=s.site_xmat[self.site].reshape(3,3)
            err=np.r_[xyz-s.site_xpos[self.site],R.from_matrix(rot@mat.T).as_rotvec()]
            if np.linalg.norm(err)<2e-5:break
            jp=np.zeros((3,self.m.nv));jr=jp.copy();mujoco.mj_jacSite(self.m,s,jp,jr,self.site)
            j=np.vstack([jp[:,:6],jr[:,:6]])
            dq=j.T@np.linalg.solve(j@j.T+.0002*np.eye(6),err)
            s.qpos[:6]+=np.clip(dq,-.12,.12)
        return s.qpos[:6].copy()

    def state(self):
        xyz=self.d.site_xpos[self.site].copy()
        mat=self.d.site_xmat[self.site].reshape(3,3)@self.tool_rotation
        # Normalize measured driver encoder position, never echo a target command.
        opening=1-float(np.mean(self.d.qpos[[6,10]]))/.8
        return np.r_[xyz,R.from_matrix(mat).as_quat(),np.clip(opening,0,1)]

    def _step(self):
        self.d.qfrc_applied[:]=0
        self.d.qfrc_applied[:6]=self.d.qfrc_bias[:6]
        mujoco.mj_step(self.m,self.d)

    def action(self,row):
        a=np.array(row,dtype=float)
        a[3:7]/=np.linalg.norm(a[3:7]);a[7]=np.clip(a[7],0,1)
        xyz=np.clip(a[:3],self.home_xyz-.6,self.home_xyz+.6)
        q=self.ik(xyz,R.from_quat(a[3:7]).as_matrix()@self.tool_rotation.T,self.d.ctrl[:6])
        self.d.ctrl[:6]=q;self.d.ctrl[6]=255*(1-a[7])
        self.dispatched_count+=1
        for _ in range(20):self._step()
        self.count+=1
        self.completed_count+=1
        return {'target_error_m':float(np.linalg.norm(self.d.site_xpos[self.site]-xyz)),
                'object_xyz':self.d.xpos[self.block].tolist(),'state':self.state().tolist(),
                'contacts':int(self.d.ncon)}

    def image(self,camera='wrist_rgb'):
        if camera=='wrist_rgb' and self.cube_renderer:return self._fisheye_image()
        self.renderer.update_scene(self.d,camera=camera)
        return self.renderer.render().copy()

    def _prepare_fisheye(self):
        # Sensitivity experiment: 189deg *diagonal*, equidistant projection.
        # 189deg is an accessory video specification, NOT a calibrated UVC model.
        self.cam_id=self.m.camera('wrist_rgb').id
        self.camera_quat=self.m.cam_quat[self.cam_id].copy()
        xx,yy=np.meshgrid(np.arange(1280)-639.5,359.5-np.arange(720))
        radius=np.hypot(xx,yy);f=np.hypot(1280,720)/np.deg2rad(189)
        theta=radius/f;scale=np.sin(theta)/np.maximum(radius,1e-9)
        ray=np.stack([scale*xx,scale*yy,-np.cos(theta)],axis=-1)
        self.faces=[]
        directions=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
        owner=np.argmax(ray@directions.T,axis=-1)
        for i,forward in enumerate(directions):
            up=np.array([0,1,0]) if abs(forward[1])<.5 else np.array([0,0,1])
            right=np.cross(forward,up);right=right/np.linalg.norm(right)
            up=np.cross(right,forward);mat=np.column_stack([right,up,-forward])
            mask=owner==i;v=ray[mask]@mat
            uv=np.stack([255.5-256*v[:,1]/(-v[:,2]),255.5+256*v[:,0]/(-v[:,2])])
            self.faces.append((mat,mask,uv))

    def _fisheye_image(self):
        from scipy.ndimage import map_coordinates
        base=R.from_quat(self.camera_quat[[1,2,3,0]]).as_matrix()
        result=np.zeros((720,1280,3),dtype=np.uint8)
        original_fovy=self.m.cam_fovy[self.cam_id]
        try:
            self.m.cam_fovy[self.cam_id]=90
            for mat,mask,uv in self.faces:
                q=R.from_matrix(base@mat).as_quat();self.m.cam_quat[self.cam_id]=q[[3,0,1,2]]
                mujoco.mj_camlight(self.m,self.d)
                self.cube_renderer.update_scene(self.d,camera='wrist_rgb')
                im=self.cube_renderer.render()
                result[mask]=np.stack([map_coordinates(im[:,:,k],uv,order=1,mode='nearest') for k in range(3)],axis=1)
        finally:
            self.m.cam_quat[self.cam_id]=self.camera_quat;self.m.cam_fovy[self.cam_id]=original_fovy
            mujoco.mj_camlight(self.m,self.d)
        return result

    def success(self):
        p=self.d.xpos[self.block]
        return bool(abs(p[0]-.12)<.045 and abs(p[1]+.52)<.045 and .015<p[2]<.04)

    def save_observation(self,path):
        path.mkdir(parents=True,exist_ok=True)
        im=self.image();Image.fromarray(im).save(path/'raw-1280x720.png')
        Image.fromarray(im).resize((640,360),Image.Resampling.BILINEAR).save(path/'input.png')
        Image.fromarray(self.image('overview')).save(path/'overview.png')
        import json
        (path/'state.json').write_text(json.dumps(self.state().tolist()))

    def close(self):
        if self.renderer:self.renderer.close()
        if self.cube_renderer:self.cube_renderer.close()


if __name__=='__main__':
    s=Simulation();s.save_observation(OUT/'initial');print('state',s.state());print('contacts',s.d.ncon);s.close()
