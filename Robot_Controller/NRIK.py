import mujoco as mj
import math
import numpy as np
from scipy.linalg import logm

class NRIK:

    def __init__(self, model, data, site):
        # Mujoco
        self.model = model
        self.data = data
        self.site = site
        self.numJoints = model.nv
        # Jacobian Setup
        self.jacp = np.zeros((3,self.numJoints))
        self.jacr = np.zeros((3,self.numJoints))


    # Inverse Kinematics for Spatial Twist
    def solveIK_vel(self, endVel, endOmega):
        q = self.data.qpos

        # Obtain position and rotation jacobian
        self.jacp, self.jacr = self.getSpaceJacobian()
        jac = np.vstack([self.jacp, self.jacr]) # Total Jacobian

        # Joint velocities
        qdot = np.linalg.inv(jac) @ np.vstack([endVel, endOmega])

        return qdot


    # Inverse Kinematics for Position and Pose
    def solveIK_full_arm(self, endPos, endRot):
        # Set error bounds and iteration limit
        posErrLim = 0.001
        max_iter = 100
        # Initialization
        q = self.data.qpos
        i = 0
        posErr = 1

        desired_pos = np.vstack([endPos, endRot])
        curr_pos = self.site.xpos

        # NR Loop
        while (posErr > posErrLim and i < max_iter):
            # Obtain Space Jacobian
            self.jacp, self.jacr = self.getSpaceJacobian()
            jac = np.vstack([self.jacp, self.jacr])

            # Newton Raphson
            q += np.linalg.inv(jac) @ (desired_pos - curr_pos)
            self.data.qpos = q
            
            # Do FK to calculate error
            mj.mj_kinematics(self.model, self.data)
            curr_pos = self.site.xpos

            # Calculate error
            posErr = np.abs(desired_pos - curr_pos)
            i += 1

        # Convergence Checks
        if (i == max_iter):
            raise ValueError("System did not converge")

        return self.data.qpos


    # Inverse Kinematics for Position Only
    def solveIK_3dof(self, desired_pos):
        # Set error bounds and iteration limit
        posErrLim = 0.001
        max_iter = 100
        # Initialization
        q = self.data.qpos
        i = 0
        posErr = 1

        curr_pos = self.site.xpos

        # NR Loop
        while (posErr > posErrLim and i < max_iter):
            # Obtain Space Jacobian
            self.jacp, self.jacr = self.getSpaceJacobian()

            # Newton Raphson
            # NOTE: have to take pseudo-inverse for jacp since it is not square
            q += np.linalg.pinv(self.jacp) @ (desired_pos - curr_pos)
            self.data.qpos = q

            # Do FK to calculate error
            mj.mj_kinematics(self.model, self.data)
            curr_pos = self.site.xpos

            # Calculate error
            posErr = np.abs(desired_pos - curr_pos)
            i += 1

        # Convergence Checks
        if (i == max_iter):
            raise ValueError("System did not converge")

        return self.data.qpos

    # Returns Space Jacobian
    def getSpaceJacobian(self):
      # Initialization
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        # Use self.data to fill jacp and jacr
        mj.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site.id)

        return self.jacp, self.jacr


    # Returns Space Jacobian
    def getBodyJacobian(self):
      # Initialization
        self.jacp, self.jacr = self.getSpaceJacobian()
        jac_s = np.vstack([self.jacp, self.jacr])

        # Obtain adjoint matrix
        ad_SB = self.adjointMatrix_SB # space -> body
        
        return ad_SB @ jac_s


    # Space -> Body Adjoint matrix
    def adjointMatrix_SB(self):
        # Ensure FK is updated
        mj.mj_kinematics(self.model, self.data)
        end_effector_id = # WORK IN PROGRESS; WAITING FOR URDF

        # Position and Rotation frames
        p = self.data.xpos[end_effector_id]
        R = self.data.xmat[end_effector_id]

        # Construct [p] (skew-symmetric matrix)
        skew_p = self.skew_symmetric(p)

        return np.block([[R, np.zeros(3, 3)], [skew_p @ R, R]]) # Adjoint matrix for Space -> Body

    # Body -> Space Adjoint matrix
    def adjointMatrix_BS(self):
        # Ensure FK is updated
        mj.mj_kinematics(self.model, self.data)
        end_effector_id = # WORK IN PROGRESS; WAITING FOR URDF

        # Position and Rotation frames
        p = self.data.xpos[end_effector_id]
        R = self.data.xmat[end_effector_id]

        # Construct [p] (skew-symmetric matrix)
        skew_p = self.skew_symmetric(p)

        return np.block([[R.T, np.zeros(3, 3)], [-R.T @ skew_p, R.T]]) # Adjoint matrix for Body -> Space


    # Returns skew-symmetric matrix of 3x1 vector
    def skew_symmetric(p):
        # ASSUMES p IS 3x1 VECTOR
        return [[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]]
