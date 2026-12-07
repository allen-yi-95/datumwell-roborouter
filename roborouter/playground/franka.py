"""WALL controls the bare flange in the robot base frame; 1 closes the hand."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class FrankaControl:
    def __init__(self, model, data, flange, actuators, fingers, gripper, base):
        self.m, self.d = model, data
        self.site = model.site(flange).id
        self.act = np.asarray(actuators)
        joints = model.actuator_trnid[self.act, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.scratch = mujoco.MjData(model)
        self.fingers = [model.body(n).id for n in fingers]
        self.gripper = model.actuator(gripper).id
        self.base = model.body(base).id
        self.retained = 0.0

    def pose(self):
        base = self.d.xmat[self.base].reshape(3, 3)
        return (base.T @ (self.d.site_xpos[self.site] - self.d.xpos[self.base]),
                base.T @ self.d.site_xmat[self.site].reshape(3, 3))

    def joint_target(self, xyz, rotation):
        s = self.scratch
        s.qpos[:] = self.d.qpos
        base = self.d.xmat[self.base].reshape(3, 3)
        goal = base @ xyz + self.d.xpos[self.base]
        orientation = Rotation.from_matrix(base @ rotation)
        linear, angular = (np.zeros((3, self.m.nv)) for _ in range(2))
        for _ in range(70):
            mujoco.mj_forward(self.m, s)
            cur = Rotation.from_matrix(s.site_xmat[self.site].reshape(3, 3))
            err = np.r_[goal - s.site_xpos[self.site], (orientation * cur.inv()).as_rotvec()]
            if np.linalg.norm(err) < 0.0003:
                break
            mujoco.mj_jacSite(self.m, s, linear, angular, self.site)
            jac = np.vstack((linear[:, self.v], angular[:, self.v]))
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0002 * np.eye(6), err)
            s.qpos[self.q] = np.clip(s.qpos[self.q] + np.clip(step, -.1, .1), *self.limits.T)
        return s.qpos[self.q].copy()

    def contacts(self):
        touched = [set(), set()]
        for c in self.d.contact:
            if c.dist > 0:
                continue
            a, b = self.m.geom_bodyid[c.geom]
            for i, finger in enumerate(self.fingers):
                other = b if a == finger else a if b == finger else 0
                if other and self.m.body_dofnum[other] == 6:
                    touched[i].add(int(other))
        return touched[0] & touched[1]

    def command(self, pos, rot, closure, measured):
        self.d.ctrl[self.act] = self.joint_target(pos, rot)
        if closure < .15:
            self.retained = 0.
        elif closure > measured + .05 and self.contacts():
            self.retained = max(self.retained, closure)
        lo, hi = self.m.actuator_ctrlrange[self.gripper]
        self.d.ctrl[self.gripper] = lo + (hi - lo) * (1 - max(closure, self.retained))

    def step(self):
        self.d.qfrc_applied[self.v] = self.d.qfrc_bias[self.v]
        mujoco.mj_step(self.m, self.d)
