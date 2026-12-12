# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 dice-in-box scene that mirrors a measured real tabletop setup.

World frame: the origin is the ``shoulder_pan`` axis at table-top height (z = 0), +X points
forward (toward the mat) and +Y points to the robot's left. "Left" as seen from the front of the
table (the front camera's left) is therefore -Y.

Measured layout of the real setup (cm, from the shoulder axis):

* Mat: 42 (Y) x 30 (X); back edge at x = 4 (touching the base), center at (19, 0).
* Box: 10 x 10, 5 high, open top; against the mat's left edge, center at x = 19.5, 16 to the left.
* Die: 1.6 cube; initial position uniformly within +-5 of the mat center in x and y.
* Front camera (Logitech C920): tripod on the right side, about x = 16, 33 to the right, 26 above the table.

The shoulder axis of the real (Seeed) arm is 4 cm from the mat-side edge of its base; in the
official model it is 2.6 cm, so the simulated base leaves a 1.4 cm gap to the mat.
"""

from __future__ import annotations

import math

from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import RigidBodyMaterialCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg, preset

from .open_box import OpenBoxCfg

from isaaclab_assets.robots.so101 import SO101_CFG  # isort: skip

##
# Layout [m]
##

SHOULDER_AXIS_IN_ROOT = (0.0230745, 0.0207909)
"""World XY of the ``shoulder_pan`` axis when the robot root is at the origin facing +X (from the USD joint frame)."""

ROBOT_ROOT_POS = (-SHOULDER_AXIS_IN_ROOT[0], -SHOULDER_AXIS_IN_ROOT[1], -0.03008)
"""Robot root position that puts the shoulder axis at the world origin and the base foot on the table (z = 0)."""

MAT_SIZE = (0.30, 0.42, 0.003)
"""Mat size (x, y, thickness). The thickness was not measured."""

MAT_CENTER = (0.19, 0.0)

BOX_SIZE = (0.10, 0.10, 0.055)
"""Box size (x, y, height); the real container is 5.5 cm high (measured 2026-12-11)."""

BOX_CENTER = (0.195, -0.16)
"""Box center: against the mat's left edge, at the middle of the mat front to back (measured from the real
front camera image on 2026-12-10: 19.5 cm forward, 17.1 cm to the left at the rounded rim)."""

DIE_SIZE = 0.016
DIE_MASS = 0.005
"""Die mass [kg] (not measured; an acrylic 16 mm die is about 4-5 g)."""

DIE_RANGE = 0.05
"""Half range of the random die position around the mat center, in x and y."""

FRONT_CAM_POS = (0.1854, 0.3483, 0.2009)
"""Front camera (lens center) position: tripod on the right side of the table.

Fitted on 2026-12-11 to the real C920 image of 20:28 from the six mat markers p1, p3 to p7 (focal length and
pose, 2.3 px rms). The tape measure of 2026-12-10 gave 18 cm forward, 35 cm right, 22 cm high. The earlier fit
from the mat corner and edges (0.1613, 0.3254, 0.2599) put the markers 20 to 65 px off in the real image.
"""

FRONT_CAM_ROT = (0.000108, 0.843414, -0.537203, 0.008103)
"""Front camera orientation (x, y, z, w) in the ROS camera convention, from the same fit.

It looks almost straight to the left (-Y), about 25 deg down, with about 1 deg of roll.
"""

FRONT_CAM_FOCAL_LENGTH = 18.57
"""Front camera focal length [mm] for a 20.955 mm aperture (about 59 deg horizontal, 567 px at 640 x 480).

From the same fit; the spec value (78 deg diagonal at 16:9, cropped to 4:3) is about 56 deg.
"""

WRIST_CAM_POS = (-0.0018863, 0.0522645, -0.0585318)
"""Wrist camera position in the ``gripper`` body frame (the camera prim authored in the SO-101 USD)."""

WRIST_CAM_TILT_DEG = -35.0
"""Rotation about the ``gripper`` X axis of the USD wrist camera."""

WRIST_CAM_ROLL_DEG = 90.0
"""Roll about the optical axis added to the USD wrist camera so the image matches the real camera mount."""

TABLE_X_RANGE = (-0.10, 0.70)
"""Table top extent in x. The back edge (wall side) was not measured."""

TABLE_WIDTH = 1.2

LEROBOT_TO_MODEL_OFFSET_DEG: dict[str, float] = {
    "shoulder_pan": 9.27,
    "shoulder_lift": -3.74,
    "elbow_flex": -10.42,
    "wrist_flex": 4.66,
    "wrist_roll": 0.04,
}
"""Offsets [deg] to add to the real follower's LeRobot degrees to get the model's joint angles.

LeRobot puts 0 deg at the middle of each joint's calibrated range; the model's 0 is the homing pose (raw
2047). So model deg = (raw - 2047) * 360 / 4095 = LeRobot deg + (mid - 2047) * 360 / 4095. Checked on
2026-12-10 by overlaying the real cameras with the follower at rest and with the wrist hanging down.
The gripper is in LeRobot's 0..100 range: convert it to raw, then (raw - 2047) * 360 / 4095. The real closed
gripper (raw 1781, -23 deg) is below the model's -10 deg limit; clamp it to -10 deg when passing real values to the
simulation. The model's range is kept as is, since a wider one lets the jaws pass into each other.
"""

REAL_JOINT_CORRECTION_DEG: dict[str, float] = {
    "shoulder_pan": -6.94,
    "shoulder_lift": 3.54,
    "elbow_flex": -0.54,
    "wrist_flex": -6.67,
    "wrist_roll": 0.0,
}
"""Measured corrections [deg] to add to the model angles from :data:`LEROBOT_TO_MODEL_OFFSET_DEG`.

With the calibration-based offsets alone, the real hand was 3 to 5 cm off where the model put it. On 2026-12-11 the
fixed-jaw tip of the real follower was touched to 8 known mat points with the leader arm; least squares on these
four angles brought the tip error from 30.2 mm to 5.8 mm (rms; each angle moved by less than 0.9 deg when one point
was left out). ``wrist_roll`` is not observable with tip touches and is left at 0.
"""

REAL_JOINT_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_lift": (-104.90, 104.50),
    "wrist_flex": (-104.91, 100.89),
}
"""Joint limits set to the real follower's calibrated ranges (the model allows +-100 and +-95 deg).

The calibrated range in LeRobot degrees (+-104.7 and +-102.9 deg) converted to model angles with
:data:`LEROBOT_TO_MODEL_OFFSET_DEG` plus :data:`REAL_JOINT_CORRECTION_DEG`.
"""

# Folded rest pose [rad]: the real follower read on 2026-12-10 00:59 (LeRobot -1.19, -103.25, 97.01, -100.22),
# converted with the offsets and corrections above. wrist_roll was turned to LeRobot 1.7 on 2026-12-10 (from 14.8)
# so that the folded jaws look straight on the real arm. shoulder_pan is straight ahead (0; set on 2026-12-12,
# from 1.14), the real rest pose's pan of LeRobot -2.33.
SO101_REST_JOINT_POS: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": math.radians(-103.45),
    "elbow_flex": math.radians(86.05),
    "wrist_flex": math.radians(-102.23),
    "wrist_roll": math.radians(1.66),
    "gripper": math.radians(-10.0),  # real: closed (-20 deg), clipped to the model's limit
}

BOX_RELEASE_TCP_HEIGHT = 0.10 + MAT_SIZE[2]
"""Height of the gripper tip when it releases the die above the box: 10 cm above the mat."""

ROBOT_PLASTIC_COLOR = (0.92, 0.92, 0.90)
"""Color of the 3D-printed parts. The real arm is white; the USD authors them yellow."""

CAMERA_RENDERER_CFG = IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="DLAA"))
"""RTX settings of both cameras. DLAA gives clean 640 x 480 images; FXAA and "Off" leave heavy noise.

Known issue: after the die is teleported by a reset, a faint image of it stays at its previous position for
several seconds (seen with DLSS and DLAA, also with ambient occlusion disabled).
"""


def quat_mul(
    q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Return the Hamilton product ``q1 * q2`` of two (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def axis_angle_quat(axis: int, angle_deg: float) -> tuple[float, float, float, float]:
    """Return the (x, y, z, w) quaternion of a rotation about a coordinate axis (0: X, 1: Y, 2: Z)."""
    half = math.radians(angle_deg) / 2.0
    q = [0.0, 0.0, 0.0, math.cos(half)]
    q[axis] = math.sin(half)
    return tuple(q)


def set_joint_limits_deg(env, env_ids, limits: dict[str, tuple[float, float]]):
    """Set revolute joint limits [deg] of every SO-101 in USD (``prestartup`` event, before the sim reads them)."""
    from pxr import UsdPhysics

    for name, (lower, upper) in limits.items():
        for prim in sim_utils.find_matching_prims(f"/World/envs/env_.*/Robot/joints/{name}"):
            joint = UsdPhysics.RevoluteJoint(prim)
            joint.GetLowerLimitAttr().Set(lower)
            joint.GetUpperLimitAttr().Set(upper)


def set_robot_plastic_color(env, env_ids, color: tuple[float, float, float]):
    """Recolor the 3D-printed parts of every SO-101 (``prestartup`` event); motors and the camera keep their colors."""
    from pxr import Gf

    for prim in sim_utils.find_matching_prims(
        "/World/envs/env_.*/Robot/Looks/material_a_(3)?d_printed/Shader"
    ):
        prim.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(*color))


##
# Scene definition
##


@configclass
class SO101DiceBoxSceneCfg(InteractiveSceneCfg):
    """Table, mat, box, die, SO-101 and the wrist and front cameras."""

    robot: ArticulationCfg = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(
            SO101_CFG.init_state,
            pos=ROBOT_ROOT_POS,
            rot=(0.0, 0.0, 2**-0.5, 2**-0.5),  # +90 deg about Z (xyzw): the arm faces +X
            joint_pos=SO101_REST_JOINT_POS,
        ),
        spawn=replace(
            SO101_CFG.spawn,
            make_uninstanceable=True,  # lets the prestartup events recolor materials and set joint limits
            variants={
                "Robot": "robot",
                "Sensor": "sensors",
                "Physics": preset(default="physx", isaacsim_physx="physx", physx="physx"),
            },
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5 * sum(TABLE_X_RANGE), 0.0, -0.02)),
        spawn=sim_utils.CuboidCfg(
            size=(TABLE_X_RANGE[1] - TABLE_X_RANGE[0], TABLE_WIDTH, 0.04),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.13, 0.08), roughness=0.6),
        ),
    )

    wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_X_RANGE[0] - 0.02, 0.0, 0.5)),
        spawn=sim_utils.CuboidCfg(
            size=(0.02, 2.0, 2.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.84, 0.82), roughness=0.9),
        ),
    )

    mat = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Mat",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(MAT_CENTER[0], MAT_CENTER[1], 0.5 * MAT_SIZE[2])),
        spawn=sim_utils.CuboidCfg(
            size=MAT_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03), roughness=0.95),
        ),
    )

    box = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(BOX_CENTER[0], BOX_CENTER[1], MAT_SIZE[2])),
        spawn=OpenBoxCfg(
            size=BOX_SIZE,
            wall_thickness=0.002,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.9, 0.95), roughness=0.2, opacity=0.35),
        ),
    )

    die = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Die",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(MAT_CENTER[0], MAT_CENTER[1], MAT_SIZE[2] + 0.5 * DIE_SIZE), rot=(0.0, 0.0, 0.0, 1.0)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(DIE_SIZE, DIE_SIZE, DIE_SIZE),
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1, disable_gravity=False
            ),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=DIE_MASS),
            physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.93), roughness=0.4),
        ),
    )

    # Wrist camera: at the pose and lens of the camera authored in the SO-101 USD ("sensors" variant),
    # rolled about its optical axis to match the real camera mount.
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/WristCam",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        renderer_cfg=CAMERA_RENDERER_CFG,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=13.6, horizontal_aperture=20.955, vertical_aperture=15.716, clipping_range=(0.005, 5.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=WRIST_CAM_POS,
            rot=quat_mul(axis_angle_quat(0, WRIST_CAM_TILT_DEG), axis_angle_quat(2, WRIST_CAM_ROLL_DEG)),
            convention="opengl",
        ),
    )

    # Front camera: Logitech C920 at 640 x 480.
    front_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/FrontCam",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        renderer_cfg=CAMERA_RENDERER_CFG,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FRONT_CAM_FOCAL_LENGTH,
            horizontal_aperture=20.955,
            vertical_aperture=15.716,
            clipping_range=(0.02, 5.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=FRONT_CAM_POS, rot=FRONT_CAM_ROT, convention="ros"
        ),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(1.0, 0.97, 0.92), intensity=1500.0),
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.75)),
        spawn=sim_utils.GroundPlaneCfg(),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Absolute joint position targets for the arm and the gripper."""

    arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        scale=1.0,
        use_default_offset=False,
    )
    gripper_action = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["gripper"], scale=1.0, use_default_offset=False
    )


@configclass
class ObservationsCfg:
    """Observation specifications. Camera images are read from the scene sensors."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Joint state and die position."""

        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        die_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("die")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Startup and reset events."""

    robot_color = EventTerm(func=set_robot_plastic_color, mode="prestartup", params={"color": ROBOT_PLASTIC_COLOR})

    joint_limits = EventTerm(func=set_joint_limits_deg, mode="prestartup", params={"limits": REAL_JOINT_LIMITS_DEG})

    reset_robot = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_die = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-DIE_RANGE, DIE_RANGE), "y": (-DIE_RANGE, DIE_RANGE), "yaw": (-math.pi, math.pi)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("die"),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    die_dropped = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("die")}
    )


@configclass
class PhysicsCfg(PresetCfg):
    """PhysX only (the task has no Newton variant yet)."""

    isaacsim_physx = PhysxCfg(bounce_threshold_velocity=0.01, solve_articulation_contact_last=True)
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx)
    default = isaacsim_physx


@configclass
class SO101DiceBoxEnvCfg(ManagerBasedRLEnvCfg):
    """SO-101 dice-in-box environment (scene only; no rewards)."""

    # replicate_physics=False: required by the prestartup recolor event (USD edits per environment)
    scene: SO101DiceBoxSceneCfg = SO101DiceBoxSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    commands = None
    rewards = None
    curriculum = None

    def __post_init__(self):
        # 30 Hz control: physics at 120 Hz, one action every 4 physics steps (same as the real LeRobot data)
        self.decimation = 4
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.sim.physics = PhysicsCfg()
        self.viewer.eye = (0.75, 0.45, 0.45)
        self.viewer.lookat = (0.15, 0.0, 0.05)
