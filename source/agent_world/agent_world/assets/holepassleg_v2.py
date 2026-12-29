"""Independent thigh-mounted passive gas-spring Dogleg asset (2026-11-29 CAD)."""
import json
from pathlib import Path

from isaaclab.actuators import IdealPDActuatorCfg

from agent_world import AssetPath
from .holepass_hip import identified_hip_actuator
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg

ASSET_DIR = Path(AssetPath) / "usd_files/holepassleg_v2"
MODEL = json.loads((ASSET_DIR / "model.json").read_text())
LEG_NAMES = ("front1_joint", "rear1_joint", "front2_joint", "front3_joint", "front4_joint", "rear2_joint",
             "gas_spring_rear_mount", "gas_spring_slider")
# Policy action zero and joint-position observations now use the XML's real
# zero pose: 125 mm leg length, wheel vertically below hip. No 250 mm offset.
NEUTRAL = {f"{side}_{name}": 0.0 for side in ("left", "right") for name in LEG_NAMES}

HolepassV2_CFG = ArticulationCfg(
    soft_joint_pos_limit_factor=0.95,
    spawn=sim_utils.UsdFileCfg(
        # Self-contained v2 CAD conversion.
        usd_path=str(ASSET_DIR / "holepassleg_v2.usdc"),
        activate_contact_sensors=True,
        copy_from_source=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False,
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=6,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.38),
        joint_pos={b["name"]: NEUTRAL.get(b["name"], 0.0) for b in MODEL["joints"]},
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Four leg drive joints.  The remaining leg joints are passive
        # mechanism joints.
        "legs_act": identified_hip_actuator(IdealPDActuatorCfg(
            joint_names_expr=[".*_front1_joint", ".*_rear1_joint"],
            stiffness=120.0,
            damping=2.5,
            effort_limit=40.0,
            velocity_limit=17.0,
            armature=0.0158,
        )),
        "legs_inact": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_front2_joint",
                ".*_front3_joint",
                ".*_front4_joint",
                ".*_rear2_joint",
            ],
            stiffness=0.0,
            damping=0.01,
            effort_limit=50.0,
            velocity_limit=300.0,
            armature=0.0001,
        ),
        "wheel": IdealPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            stiffness=0.0,
            damping=0.2,
            effort_limit=5.0,
            velocity_limit=60.0,
            armature=0.0,
        ),
        "gimbal_yaw": IdealPDActuatorCfg(
            joint_names_expr=["gimbal_yaw_joint"],
            stiffness=0.0,
            damping=0.5,
            effort_limit=2.0,
            velocity_limit=30.0,
            armature=0.0001,
        ),
        "gimbal_pitch": IdealPDActuatorCfg(
            joint_names_expr=["gimbal_pitch_joint"],
            stiffness=20.0,
            damping=0.5,
            effort_limit=10.0,
            velocity_limit=30.0,
            armature=0.0001,
        ),
        # Free mechanism joints from the XML.  They are left unpowered while
        # the spherical closure joints enforce the parallel-link geometry.
        "passive": IdealPDActuatorCfg(
            joint_names_expr=[
                "chassis_roller_.*_joint",
                "feeder_joint",
                "pitch_drive_joint",
                "pitch_crank_rod_joint",
            ],
            stiffness=0.0,
            damping=0.01,
            effort_limit=0.0,
            velocity_limit=300.0,
            armature=0.0001,
        ),
    },
)

HolepassV2_CFG.actuators["spring"] = IdealPDActuatorCfg(
    joint_names_expr=[".*_gas_spring_slider"], stiffness=0.0, damping=500.0,
    effort_limit=1000.0, velocity_limit=50.0, armature=.0001,
)
HolepassV2_CFG.actuators["spring_mount"] = IdealPDActuatorCfg(
    joint_names_expr=[".*_gas_spring_rear_mount"], stiffness=0.0, damping=.01,
    effort_limit=0.0, velocity_limit=300.0, armature=.0001,
)
