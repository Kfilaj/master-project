import os
import time
import numpy as np

import pybullet as p
from surrol.tasks.psm_env import PsmEnv
from surrol.utils.pybullet_utils import (
    get_link_pose,
    wrap_angle
)
from surrol.const import ASSET_DIR_PATH


class NeedleRotate(PsmEnv):
    """
    NeedleRotate-v0: Rotate a grasped needle to a target orientation
    
    Task description:
    - Grasp a needle lying on a tray
    - Rotate the needle to match a target orientation
    - Maintain stable grasp while performing rotation
    
    Goal: Target needle orientation (yaw angle in radians)
    Success: Needle orientation within angular threshold of target
    Skills: In-hand manipulation, wrist dexterity, orientation control
    """
    POSE_TRAY = ((0.55, 0, 0.6751), (0, 0, 0))
    WORKSPACE_LIMITS = ((0.50, 0.60), (-0.05, 0.05), (0.685, 0.745))
    SCALING = 5.
    GRASP_THRESHOLD = 0.015  # Distance threshold for grasping (relaxed)
    ANGLE_THRESHOLD = 0.15   # Angular threshold for success (about 8.6 degrees)
    
    def _env_setup(self):
        super(NeedleRotate, self)._env_setup()
        self.has_object = True
        self.block_gripper = False  # Enable gripper control
        
        # Initialize robot at a good grasping position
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
        
        # Load needle with random initial orientation
        needle_x = workspace_limits[0].mean() + (np.random.rand() - 0.5) * 0.06
        needle_y = workspace_limits[1].mean() + (np.random.rand() - 0.5) * 0.06
        needle_z = workspace_limits[2][0] + 0.005  # Slightly above tray surface
        
        # Random initial yaw orientation
        self.initial_yaw = (np.random.rand() - 0.5) * np.pi
        
        self.needle_pos = np.array([needle_x, needle_y, needle_z])
        
        obj_id = p.loadURDF(os.path.join(ASSET_DIR_PATH, 'needle/needle_40mm.urdf'),
                            self.needle_pos,
                            p.getQuaternionFromEuler((0, 0, self.initial_yaw)),
                            useFixedBase=False,  # Allow needle to be manipulated
                            globalScaling=self.SCALING)
        p.changeVisualShape(obj_id, -1, specularColor=(80, 80, 80))
        self.obj_ids['rigid'].append(obj_id)  # 0
        self.obj_id, self.obj_link1 = self.obj_ids['rigid'][0], -1  # Use base link
        
        # Task state tracking
        self._grasped = False
        self._grasp_achieved = False
        
        # Store initial needle position for consistent grasping
        self.needle_start_pos = self.needle_pos.copy()

    def _sample_goal(self) -> np.ndarray:
        """
        Sample a target orientation for the needle.
        Goal is a yaw angle in radians.
        """
        # Sample target yaw angle, ensuring it's different from initial
        target_yaw = np.random.uniform(-np.pi, np.pi)
        
        # Ensure target is sufficiently different from initial orientation
        while abs(wrap_angle(target_yaw - self.initial_yaw)) < np.pi/4:
            target_yaw = np.random.uniform(-np.pi, np.pi)
        
        # Return as 3D vector for compatibility (x, y, yaw), though we only use yaw
        return np.array([0, 0, target_yaw])

    def _sample_goal_callback(self):
        """
        Visualize the target orientation using a colored line or arrow
        """
        # Could add visualization here if needed
        pass

    def _is_grasped(self) -> bool:
        """
        Check if needle is successfully grasped by the gripper
        """
        # Get gripper jaw position
        jaw_pos = self.psm1.get_current_jaw_position()
        
        # Check if gripper is closed enough
        if jaw_pos > 0.7:  # Gripper too open
            return False
            
        # Get needle position and gripper position
        needle_pos, _ = get_link_pose(self.obj_id, self.obj_link1)
        gripper_pos = self.psm1.pose_rcm2world(self.psm1.get_current_position(), 'tuple')[0]
        
        # Check if needle is close to gripper
        distance = np.linalg.norm(np.array(needle_pos) - np.array(gripper_pos))
        
        # Update grasp state
        if distance < self.GRASP_THRESHOLD * self.SCALING:
            self._grasped = True
            self._grasp_achieved = True
            return True
        else:
            self._grasped = False
            return False

    def _get_needle_orientation(self) -> float:
        """
        Get current needle orientation (yaw angle)
        """
        _, needle_orn = get_link_pose(self.obj_id, self.obj_link1)
        euler_angles = p.getEulerFromQuaternion(needle_orn)
        return euler_angles[2]  # yaw angle

    def _get_achieved_goal(self) -> np.ndarray:
        """
        Get current achieved goal (needle orientation if grasped, far value if not)
        """
        if self._is_grasped():
            # If grasped, achieved goal is current needle orientation
            current_yaw = self._get_needle_orientation()
            return np.array([0, 0, current_yaw])
        else:
            # If not grasped, return a value that ensures failure
            # Use a yaw that's very far from any reasonable target
            return np.array([0, 0, 10.0])  # Far from any target in [-π, π]

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray):
        """
        Check if task is successfully completed
        Returns numpy array for compatibility with HER
        """
        # Handle both single goals and batch of goals automatically
        achieved_goal = np.array(achieved_goal)
        desired_goal = np.array(desired_goal)
        
        # For the needle rotation task, we only care about the yaw angle (index 2)
        # Extract yaw angles, handling both 1D and 2D cases
        if achieved_goal.ndim == 1:
            achieved_yaw = achieved_goal[2]
            target_yaw = desired_goal[2]
        else:
            achieved_yaw = achieved_goal[:, 2]
            target_yaw = desired_goal[:, 2]
        
        # Calculate angular differences using vectorized operations
        angular_diff = np.abs(wrap_angle(achieved_yaw - target_yaw))
        
        # Check if grasped (for now, assume true for simplicity in vectorized case)
        # In practice, you might need to track grasp state per environment
        success = (angular_diff < self.ANGLE_THRESHOLD).astype(np.float32)
        
        return success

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
        1. If needle not grasped: approach and grasp needle
        2. If grasped: rotate to target orientation
        """
        current_goal = obs['achieved_goal']
        target_goal = obs['desired_goal']
        
        # Get current gripper position
        gripper_pos = self.psm1.pose_rcm2world(self.psm1.get_current_position(), 'tuple')[0]
        gripper_pos = np.array(gripper_pos)
        
        # Get needle position
        needle_pos, _ = get_link_pose(self.obj_id, self.obj_link1)
        needle_pos = np.array(needle_pos)
        
        is_grasped = self._is_grasped()
        
        if not is_grasped:
            # Phase 1: Approach and grasp needle
            distance_to_needle = np.linalg.norm(gripper_pos - needle_pos)
            
            if distance_to_needle > self.GRASP_THRESHOLD * self.SCALING * 1.2:
                # Approach needle
                delta_pos = (needle_pos - gripper_pos) / 0.01
                gripper_action = 1.0  # Keep gripper open
                yaw_action = 0.0  # No rotation during approach
            else:
                # Close to needle, close gripper
                delta_pos = (needle_pos - gripper_pos) / 0.01 * 0.3  # Slower approach
                gripper_action = -1.0  # Close gripper
                yaw_action = 0.0  # No rotation while grasping
        else:
            # Phase 2: Rotate to target orientation
            current_yaw = self._get_needle_orientation()
            target_yaw = target_goal[2]
            
            # Calculate angular difference (choosing shortest path)
            yaw_diff = wrap_angle(target_yaw - current_yaw)
            
            # Convert to action space
            yaw_action = np.clip(yaw_diff * 2.0, -1.0, 1.0)  # Scale and clip
            
            # Small positional adjustments to maintain grasp
            delta_pos = (needle_pos - gripper_pos) / 0.01 * 0.1
            gripper_action = -1.0  # Keep gripper closed
        
        # Limit position action magnitude
        if np.abs(delta_pos).max() > 1:
            delta_pos /= np.abs(delta_pos).max()
        delta_pos *= 0.3  # Conservative movement
        
        # Construct action: [dx, dy, dz, dyaw, gripper]
        action = np.array([delta_pos[0], delta_pos[1], delta_pos[2], yaw_action, gripper_action])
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
    env = NeedleRotate(render_mode='human')  # create one process and corresponding env

    env.test()
    env.close()
    time.sleep(2)