# Unitree Z1 Robot Model Source & Verification Record

- **Robot**: Unitree Z1 (6-DoF Manipulator)
- **Primary Source**: `google-deepmind/mujoco_menagerie` (`unitree_z1/`)
  - Repository URL: https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_z1
  - Upstream URDF Source: https://github.com/unitreerobotics/unitree_ros/tree/master/robots/z1_description
  - Exact Commit SHA: `71f066ad0be9cd271f7ed58c030243ef157af9f4`
  - Commit Date: `2026-07-04T20:08:40Z`
- **License**: BSD 3-Clause License (Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. "Unitree Robotics")
- **Format**: Native MuJoCo MJCF (`z1.xml`) with STL visual meshes and primitive cylinder collision geometries.

## Physical & Kinematic Audit Summary

| Body | Parent | Mass (kg) | Joint | Axis | Range (rad) | Range (deg) | Torque Limit (Nm) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `link00` | `world` | 0.4725 | fixed | — | — | — | — |
| `link01` | `link00` | 0.6733 | `joint1` | `0 0 1` | `[-2.618, 2.618]` | `[-150°, 150°]` | `[-30, 30]` |
| `link02` | `link01` | 1.1913 | `joint2` | `0 1 0` | `[0.000, 2.967]` | `[0°, 170°]` | `[-60, 60]` |
| `link03` | `link02` | 0.8394 | `joint3` | `0 1 0` | `[-2.880, 0.000]` | `[-165°, 0°]` | `[-30, 30]` |
| `link04` | `link03` | 0.5640 | `joint4` | `0 1 0` | `[-1.518, 1.518]` | `[-87°, 87°]` | `[-30, 30]` |
| `link05` | `link04` | 0.3894 | `joint5` | `0 0 1` | `[-1.344, 1.344]` | `[-77°, 77°]` | `[-30, 30]` |
| `link06` | `link05` | 0.2888 | `joint6` | `1 0 0` | `[-2.793, 2.793]` | `[-160°, 160°]` | `[-30, 30]` |

- **Total Arm Mass**: ~4.4187 kg (excluding end-effector tool).
- **Actuators**: Position-controlled affine `<general>` actuators (`motor1`..`motor6`) with PD gains (`kp=1000, kd=100`, and `kp=1500, kd=150` on `motor2`) and realistic torque saturation.
- **Collision Setup**: Visual STL meshes are disabled for contact (`contype="0" conaffinity="0"`), while simplified cylinders handle collision detection cleanly without mesh-penetration artifacts.
- **End-Effector Extension**: Our task scene (`assets/scenes/z1_push_scene.xml`) mounts a `pusher_tool` body on `link06` at `pos="0.051 0 0"` with a wrist-mounted `ft_sensor_site` (`<force>` + `<torque>` sensors) measuring the exact 6-axis wrench between `link06` and `pusher_tool`.

## Task-specific V2 overrides

The upstream robot XML is preserved. The task XML uses a 0.16 kg twin-sided paddle assembly. Position actuator (kp, kd) values for joints 1 through 6 are (1000,100), (1500,150), (1000,50), (900,25), (650,12), and (300,4). These are simulation tuning choices. The original torque bounds remain in place.
