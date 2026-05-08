from __future__ import annotations
from dataclasses import MISSING
import os
import inspect
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import (
    ControllerCfg,
    MujocoControllerCfg,
    PolicyCfg
)
from booster_deploy.robots.booster import K1_CFG, T1_23DOF_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.motion_loader import MotionLoader


class BeyondMimicPolicy(Policy):
    def __init__(self, cfg: BeyondMimicPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self._model: torch.jit.ScriptModule = torch.jit.load(
            f"{self.task_path}/{self.cfg.checkpoint_path}")
        self._model.to(self.cfg.device).eval()

        self.robot = controller.robot

        self.action_scale = (
            0.25 * self.robot.effort_limit / self.robot.joint_stiffness
        ).to(self.cfg.device)

        self.robot.data.to(self.cfg.device)

        self.motion = MotionLoader(
            motion_file=f"{self.task_path}/{self.cfg.motion_path}",
            track_body_names=[self.cfg.anchor_body_name],
            track_joint_names=self.robot.cfg.sim_joint_names,
            default_motion_body_names=self.robot.cfg.sim_body_names,
            default_motion_joint_names=self.robot.cfg.sim_joint_names,
            align_to_first_frame=True,
            device=self.cfg.device
        )
        self._apply_motion_ground_clearance()
        self._policy_obs_dim = self._infer_policy_input_dim()

        self.default_joint_pos = self.robot.default_joint_pos.to(
            self.cfg.device)
        self.standby_joint_pos = self.default_joint_pos.clone()
        self.idle_joint_pos = self.motion.joint_pos[0][
            self.robot.data.sim2real_joint_indexes
        ].to(self.cfg.device)
        self.final_joint_pos = self.motion.joint_pos[-1][
            self.robot.data.sim2real_joint_indexes
        ].to(self.cfg.device)

    def reset(self) -> None:
        self.init_root_yaw_quat_w_inv = lab_math.quat_inv(
            lab_math.yaw_quat(self.robot.data.root_quat_w))
        self.anchor_index = self.motion.track_body_names.index(
            self.cfg.anchor_body_name)
        self.current_frame = 0
        self.last_action = torch.zeros(
            self.robot.num_joints,
            dtype=torch.float32, device=self.cfg.device)
        self.motion.to(self.cfg.device)
        if self.cfg.wait_for_trigger:
            self._set_command()
            self._set_reference_qpos(self.idle_joint_pos)
            self._set_controller_state(
                self.idle_joint_pos,
                torch.zeros_like(self.idle_joint_pos),
            )
        self._is_triggered = not self.cfg.wait_for_trigger
        self._has_finished = False

    def trigger(self) -> None:
        if not self.cfg.wait_for_trigger:
            return
        self.init_root_yaw_quat_w_inv = lab_math.quat_inv(
            lab_math.yaw_quat(self.robot.data.root_quat_w))
        self.current_frame = 0
        self._set_command()
        self._set_controller_state(
            self.cmd_dof_pos[self.robot.data.sim2real_joint_indexes],
            self.cmd_dof_vel[self.robot.data.sim2real_joint_indexes],
        )
        self._is_triggered = True
        self._has_finished = False
        print("Triggered one BeyondMimic motion playback.")

    def _set_command(self):
        row_ids = min(self.current_frame, self.motion.time_step_total - 1)

        self.cmd_dof_pos = self.motion.joint_pos[row_ids]
        self.cmd_dof_vel = self.motion.joint_vel[row_ids]

        self.cmd_root_pos_w = self.motion.body_pos_w[
            row_ids, self.anchor_index]
        self.cmd_root_quat_w = self.motion.body_quat_w[
            row_ids, self.anchor_index]
        self.cmd_root_lin_vel_w = self.motion.body_lin_vel_w[
            row_ids, self.anchor_index]
        self.cmd_root_ang_vel_w = self.motion.body_ang_vel_w[
            row_ids, self.anchor_index]

    def _infer_policy_input_dim(self) -> int | None:
        """Best-effort TorchScript input width detection for old/new exports."""
        try:
            return int(self._model.actor[0].weight.shape[1])  # type: ignore[index, attr-defined]
        except Exception:
            pass

        for name, module in self._model.named_modules():
            if name.endswith("actor.0") and hasattr(module, "weight"):
                return int(module.weight.shape[1])
        return None

    def _apply_motion_ground_clearance(self) -> None:
        """Lift the reference so the first-frame foot collision boxes do not start inside the ground."""
        if not self.cfg.ground_clearance_body_names:
            return

        body_names = getattr(self.motion, "_body_names", [])
        body_pos_w = getattr(self.motion, "_body_pos_w", None)
        if body_pos_w is None:
            return

        body_indexes = [
            body_names.index(name)
            for name in self.cfg.ground_clearance_body_names
            if name in body_names
        ]
        if not body_indexes:
            return

        foot_bottom_z = (
            body_pos_w[0, body_indexes, 2]
            + self.cfg.ground_clearance_collision_bottom_z
        )
        z_offset = self.cfg.ground_clearance_margin - torch.min(foot_bottom_z)
        if z_offset > 0.0:
            self.motion._body_pos_w[..., 2] += z_offset
            print(
                "Lifted BeyondMimic reference by "
                f"{float(z_offset):.3f} m to avoid initial foot penetration."
            )

    def compute_observation(self) -> torch.Tensor:
        """Computes observations"""
        self._set_command()

        command = torch.cat([self.cmd_dof_pos, self.cmd_dof_vel], dim=0)
        cur_root_quat_w = lab_math.quat_mul(
            self.init_root_yaw_quat_w_inv, self.robot.data.root_quat_w)

        pos, ori = lab_math.subtract_frame_transforms(
            self.robot.data.root_pos_w,
            cur_root_quat_w,
            self.cmd_root_pos_w,
            self.cmd_root_quat_w,
        )

        motion_anchor_pos_b = pos  # noqa: F841

        motion_anchor_ori_b = lab_math.matrix_from_quat(ori)[..., :2].flatten()

        real2sim_map = self.robot.data.real2sim_joint_indexes
        dof_pos = self.robot.data.joint_pos[real2sim_map]
        joint_pos = dof_pos - self.default_joint_pos[real2sim_map]
        joint_vel = self.robot.data.joint_vel[real2sim_map]

        obs_terms = [command]
        if self._policy_obs_dim == self.robot.num_joints * 5 + 15:
            obs_terms.append(motion_anchor_pos_b)
        obs_terms.append(motion_anchor_ori_b)
        if self._policy_obs_dim == self.robot.num_joints * 5 + 15:
            obs_terms.append(self.robot.data.root_lin_vel_b)
        obs_terms.extend(
            [
                self.robot.data.root_ang_vel_b,
                joint_pos,
                joint_vel,
                self.last_action,
            ]
        )
        obs = torch.cat(tuple(obs_terms), dim=-1)
        return obs.reshape(1, -1)

    def inference(self) -> torch.Tensor:
        """Called by the controller each step to obtain the action tensor.

        Reads `robot.data` and velocity commands from the controller,
        runs the underlying model's inference, and returns an action
        as a `torch.Tensor`.
        """

        if self.cfg.wait_for_trigger and not self._is_triggered:
            self._set_command()
            self._set_reference_qpos(self.idle_joint_pos)
            self._set_controller_state(
                self.idle_joint_pos,
                torch.zeros_like(self.idle_joint_pos),
            )
            return self.standby_joint_pos

        if self.current_frame >= self.motion.time_step_total:
            if self.cfg.wait_for_trigger:
                if not self._has_finished:
                    print("BeyondMimic motion playback finished; holding the final pose.")
                self._has_finished = True
                self._is_triggered = False
                self.current_frame = self.motion.time_step_total - 1
                self._set_command()
                self._set_reference_qpos(self.final_joint_pos)
                return self.final_joint_pos
            self.current_frame = self.motion.time_step_total - 1

        with torch.no_grad():
            obs = self.compute_observation()
            action = self._model(obs).flatten()

        # for motion visualization in Mujoco controller
        self._set_reference_qpos(
            self.cmd_dof_pos[self.robot.data.sim2real_joint_indexes]
        )

        self.current_frame += 1
        self.last_action = action

        if action is None:
            raise RuntimeError("Underlying model returned None from inference")

        if self.cfg.enable_safety_fallback:
            # monitor policy state validity during execution.
            gravity_w = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32,
                                     device=self.cfg.device)
            projected_gravity = lab_math.quat_apply_inverse(
                self.robot.data.root_quat_w, gravity_w)
            motion_projected_gravity = lab_math.quat_apply_inverse(
                self.cmd_root_quat_w, gravity_w)

            if torch.dot(projected_gravity, motion_projected_gravity) < 0.5:
                print("\nLarge root tracking error is detected, stopping policy"
                      " for safety. You can disable safety fallback by setting "
                      f"{self.cfg.__class__.__name__}.enable_safety_fallback "
                      "to False.")
                self.controller.stop()

        sim2real_map = self.robot.data.sim2real_joint_indexes
        return (
            action[sim2real_map] * self.action_scale
            + self.default_joint_pos
        )

    def _set_reference_qpos(self, joint_pos: torch.Tensor) -> None:
        if hasattr(self.controller, "set_reference_qpos"):
            ref_qpos = torch.cat(
                [self.cmd_root_pos_w, self.cmd_root_quat_w, joint_pos],
                dim=0,
            )
            self.controller.set_reference_qpos(ref_qpos)    # type: ignore

    def _set_controller_state(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> None:
        if hasattr(self.controller, "set_state"):
            qpos = torch.cat(
                [self.cmd_root_pos_w, self.cmd_root_quat_w, joint_pos],
                dim=0,
            )
            qvel = torch.cat(
                [self.cmd_root_lin_vel_w, self.cmd_root_ang_vel_w, joint_vel],
                dim=0,
            )
            self.controller.set_state(qpos, qvel)  # type: ignore[attr-defined]


@configclass
class BeyondMimicPolicyCfg(PolicyCfg):
    constructor = BeyondMimicPolicy
    checkpoint_path: str = MISSING
    motion_path: str = MISSING

    anchor_body_name: str = "Trunk"
    wait_for_trigger: bool = False
    ground_clearance_body_names: list[str] = MISSING
    ground_clearance_collision_bottom_z: float = 0.0
    ground_clearance_margin: float = 0.005


@configclass
class K1BeyondMimicControllerCfg(ControllerCfg):
    robot = K1_CFG.replace(     # type: ignore
        joint_stiffness=[
            4.0, 4.0,
            4.0, 4.0, 4.0, 4.0,
            4.0, 4.0, 4.0, 4.0,
            80., 80.0, 80., 80., 30., 30.,
            80., 80.0, 80., 80., 30., 30.,
        ],
        joint_damping=[
            1., 1.,
            1., 1., 1., 1.,
            1., 1., 1., 1.,
            2., 2., 2., 2., 2., 2.,
            2., 2., 2., 2., 2., 2.,
        ]
    )
    enable_velocity_commands = False
    policy: BeyondMimicPolicyCfg = BeyondMimicPolicyCfg(
        ground_clearance_body_names=[],
    )
    mujoco = MujocoControllerCfg(
        init_pos=[0.0, 0.0, 0.57],
        visualize_reference_ghost=True,
    )


@configclass
class T1BeyondMimicControllerCfg(ControllerCfg):
    robot = T1_23DOF_CFG.replace(     # type: ignore
        default_joint_pos=[
            0.0, 0.0,
            0.2, -1.3, 0.0, -0.5,
            0.2, 1.3, 0.0, 0.5,
            0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        ],
        joint_stiffness=[
            7.1061, 7.1061,
            111.5278, 111.5278, 111.5278, 111.5278,
            111.5278, 111.5278, 111.5278, 111.5278,
            188.7508,
            206.8422, 188.7508, 188.7508, 251.0692, 268.1318, 268.1318,
            206.8422, 188.7508, 188.7508, 251.0692, 268.1318, 268.1318,
        ],
        joint_damping=[
            0.4524, 0.4524,
            7.1008, 7.1008, 7.1008, 7.1008,
            7.1008, 7.1008, 7.1008, 7.1008,
            12.0168,
            13.1689, 12.0168, 12.0168, 15.9830, 17.0691, 17.0691,
            13.1689, 12.0168, 12.0168, 15.9830, 17.0691, 17.0691,
        ],
        effort_limit=[
            7.0, 7.0,
            38.3, 38.3, 38.3, 38.3,
            38.3, 38.3, 38.3, 38.3,
            68.0,
            96.0, 68.0, 68.0, 130.0, 76.0, 76.0,
            96.0, 68.0, 68.0, 130.0, 76.0, 76.0,
        ],
    )
    enable_velocity_commands = False
    policy: BeyondMimicPolicyCfg = BeyondMimicPolicyCfg(
        ground_clearance_body_names=["left_foot_link", "right_foot_link"],
        ground_clearance_collision_bottom_z=-0.0432508,
    )
    mujoco = MujocoControllerCfg(
        init_pos=[0.0, 0.0, 0.58],
        visualize_reference_ghost=True,
        terminal_trigger_key=" ",
    )
