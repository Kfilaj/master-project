import os
import time
import numpy as np

import pybullet as p
from surrol.tasks.psm_env import PsmEnv
from surrol.utils.pybullet_utils import (
    get_link_pose,
)
from surrol.const import ASSET_DIR_PATH


class NeedleLift(PsmEnv):
    """
    NeedleLift-v0: Lift a needle from a surface to a target height
    
    Task description:
    - Pick up a needle lying on a tray
    - Lift it to a target position above the surface
    - Maintain stable grasp at target height
    
    Goal: 3D target position (x, y, z) where needle should be lifted to
    Success: Needle grasped and positioned within distance threshold of goal
    """
    POSE_TRAY = ((0.55, 0, 0.6751), (0, 0, 0))
    WORKSPACE_LIMITS = ((0.50, 0.60), (-0.05, 0.05), (0.681, 0.745))
    SCALING = 5.
    LIFT_HEIGHT = 0.03  # Target lift height above needle's initial position
    GRASP_THRESHOLD = 0.02  # Distance threshold for successful grasp (relaxed)

    def _env_setup(self):
        super(NeedleLift, self)._env_setup()
        self.has_object = True
        self.block_gripper = False  # Enable gripper control for grasping

        # Initialize robot at a position above the workspace
        workspace_limits = self.workspace_limits1
        pos = (workspace_limits[0][0] + 0.02,
               workspace_limits[1][1],
               workspace_limits[2][1])
        orn = (0.5, 0.5, -0.5, -0.5)
        joint_positions = self.psm1.inverse_kinematics((pos, orn), self.psm1.EEF_LINK_INDEX)
        self.psm1.reset_joint(joint_positions)

        # Load tray pad as surface
        obj_id = p.loadURDF(os.path.join(ASSET_DIR_PATH, 'tray/tray_pad.urdf'),
                            np.array(self.POSE_TRAY[0]) * self.SCALING,
                            p.getQuaternionFromEuler(self.POSE_TRAY[1]),
                            globalScaling=self.SCALING)
        p.changeVisualShape(obj_id, -1, specularColor=(10, 10, 10))
        self.obj_ids['fixed'].append(obj_id)  # 1

        # Load needle on the tray with random position and orientation
        needle_x = workspace_limits[0].mean() + (np.random.rand() - 0.5) * 0.08
        needle_y = workspace_limits[1].mean() + (np.random.rand() - 0.5) * 0.08
        needle_z = workspace_limits[2][0] + 0.005  # Slightly above tray surface
        yaw = (np.random.rand() - 0.5) * np.pi  # Random orientation
        
        self.needle_initial_pos = np.array([needle_x, needle_y, needle_z])
        
        obj_id = p.loadURDF(os.path.join(ASSET_DIR_PATH, 'needle/needle_40mm.urdf'),
                            self.needle_initial_pos,
                            p.getQuaternionFromEuler((0, 0, yaw)),
                            useFixedBase=False,  # Allow needle to be picked up
                            globalScaling=self.SCALING)
        p.changeVisualShape(obj_id, -1, specularColor=(80, 80, 80))
        self.obj_ids['rigid'].append(obj_id)  # 0
        self.obj_id, self.obj_link1 = self.obj_ids['rigid'][0], -1  # Use base link

        # Store needle's initial position for goal generation
        self.needle_start_pos = self.needle_initial_pos.copy()

        # Contact tracking for grasp detection
        self._contact_constraint = None
        self._contact_approx = False
        self._grasp_success = False

    def _sample_goal(self) -> np.ndarray:
        """
        Sample a target position for lifting the needle.
        Goal is a 3D position above the needle's initial position.
        """
        # Target position: lift needle to specified height above its starting position
        lift_target = self.needle_start_pos.copy()
        lift_target[2] += self.LIFT_HEIGHT * self.SCALING
        
        # Add small random variation to make task more diverse
        lift_target[0] += (np.random.rand() - 0.5) * 0.02 * self.SCALING
        lift_target[1] += (np.random.rand() - 0.5) * 0.02 * self.SCALING
        
        return lift_target

    def _sample_goal_callback(self):
        """
        Update goal visualization sphere position
        """
        if len(self.obj_ids['fixed']) > 1:  # Goal sphere exists
            p.resetBasePositionAndOrientation(self.obj_ids['fixed'][0], self.goal, (0, 0, 0, 1))

    def _is_grasped(self) -> bool:
        """
        Check if needle is successfully grasped by the gripper
        """
        # Get gripper jaw positions
        jaw_pos = self.psm1.get_current_jaw_position()
        
        # Check if gripper is closed enough (relaxed threshold)
        if jaw_pos > 0.6:  # Gripper mostly open (was 0.8)
            return False
            
        # Get needle position and gripper position
        needle_pos, _ = get_link_pose(self.obj_id, self.obj_link1)
        gripper_pos = self.psm1.pose_rcm2world(self.psm1.get_current_position(), 'tuple')[0]
        
        # Check if needle is close to gripper (relaxed threshold)
        distance = np.linalg.norm(np.array(needle_pos) - np.array(gripper_pos))
        
        return distance < self.GRASP_THRESHOLD * self.SCALING

    def _get_achieved_goal(self) -> np.ndarray:
        """
        Get current achieved goal (needle position if grasped, gripper position otherwise)
        """
        if self._is_grasped():
            # If grasped, achieved goal is needle position
            needle_pos, _ = get_link_pose(self.obj_id, self.obj_link1)
            return np.array(needle_pos)
        else:
            # If not grasped, achieved goal is gripper position but moved far from target
            # This ensures that _is_success returns False when not grasped
            gripper_pos = self.psm1.pose_rcm2world(self.psm1.get_current_position(), 'tuple')[0]
            # Return a position that's far from any reasonable target to indicate failure
            gripper_pos = np.array(gripper_pos)
            gripper_pos[2] = self.workspace_limits1[2][0] - 0.1 * self.SCALING  # Well below target
            return gripper_pos

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray):
        """
        Check if task is successfully completed
        Returns numpy array for compatibility with HER
        """
        # Use goal distance like the base class
        from surrol.tasks.psm_env import goal_distance
        d = goal_distance(achieved_goal, desired_goal)
        return (d < self.distance_threshold).astype(np.float32)

    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
        """
        Compute reward for the current state
        Using sparse reward: +0 for success, -1 for failure
        """
        success = self._is_success(achieved_goal, desired_goal)
        return success.astype(np.float32) - 1.

    def get_oracle_action(self, obs) -> np.ndarray:
        """
        Define a human expert strategy for demonstration
        
        Strategy:
        1. If needle not grasped: approach needle with open gripper
        2. When close to needle: close gripper
        3. If grasped: move towards target goal
        """
        current_pos = obs['achieved_goal']
        target_pos = obs['desired_goal']
        
        # Get needle position for approach phase
        needle_pos, _ = get_link_pose(self.obj_id, self.obj_link1)
        needle_pos = np.array(needle_pos)
        
        # Check grasp status
        is_grasped = self._is_grasped()
        
        if not is_grasped:
            # Phase 1 & 2: Approach needle and grasp
            distance_to_needle = np.linalg.norm(current_pos - needle_pos)
            
            if distance_to_needle > self.GRASP_THRESHOLD * self.SCALING * 1.5:  # Approach threshold
                # Approach needle
                delta_pos = (needle_pos - current_pos) / 0.01
                gripper_action = 1.0  # Keep gripper open
            else:
                # Close to needle, close gripper and move to needle center
                delta_pos = (needle_pos - current_pos) / 0.01 * 0.5  # Slower approach
                gripper_action = -1.0  # Close gripper
        else:
            # Phase 3: Lift to target
            delta_pos = (target_pos - current_pos) / 0.01
            gripper_action = -1.0  # Keep gripper closed
        
        # Limit action magnitude
        if np.abs(delta_pos).max() > 1:
            delta_pos /= np.abs(delta_pos).max()
        delta_pos *= 0.4  # Slightly faster movement
        
        # No yaw change for this task
        action = np.array([delta_pos[0], delta_pos[1], delta_pos[2], 0., gripper_action])
        return action

    def _get_obs(self) -> dict:
        """
        Get observation dictionary
        """
        # Get the base observation
        obs = super()._get_obs()
        
        # Update achieved goal to use our custom logic
        obs['achieved_goal'] = self._get_achieved_goal()
        
        return obs


if __name__ == "__main__":
    env = NeedleLift(render_mode='human')  # create one process and corresponding env

    env.test()
    env.close()
    time.sleep(2)