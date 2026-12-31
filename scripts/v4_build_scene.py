"""Build assets/scenes/v4_t_paddle.xml with corrected official gripperStator inertia,
realistic joint servo gains (paired with gravity+velocity feedforward in control loop),
low gripper joint friction, and free-body T-paddle (zero weld constraints).

Preserves all V2/V3 XML files untouched.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert proper orthogonal 3x3 rotation matrix to MuJoCo [w, x, y, z] quaternion."""
    # Ensure det(R) = +1
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[:, 2] *= -1.0
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def compute_gripper_stator_inertial() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Official Unitree Z1 gripperStator inertial from unitree_ros/z1_description URDF.

    URDF:
      <origin rpy="1.5707963267948966 0 0" xyz="0.04764427 -0.00035819 -0.00249162"/>
      <mass value="0.52603655"/>
      <inertia ixx="0.00038683" ixy="3.59e-06" ixz="-7.662e-05"
               iyy="0.00068614" iyz="-2.09e-06" izz="0.00066293"/>
    """
    mass = 0.52603655
    pos = np.array([0.04764427, -0.00035819, -0.00249162], dtype=np.float64)
    I_urdf = np.array(
        [
            [0.00038683, 3.59e-06, -7.662e-05],
            [3.59e-06, 0.00068614, -2.09e-06],
            [-7.662e-05, -2.09e-06, 0.00066293],
        ],
        dtype=np.float64,
    )
    # R_x(pi/2): maps inertial frame axes to gripperStator frame
    angle = np.pi / 2.0
    c, s = np.cos(angle), np.sin(angle)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    I_local = Rx @ I_urdf @ Rx.T
    I_local = 0.5 * (I_local + I_local.T)
    eigvals, eigvecs = np.linalg.eigh(I_local)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1.0
    quat = rot_to_quat_wxyz(eigvecs)
    return mass, pos, eigvals, quat


def build_v4_scene() -> Path:
    base = ET.parse(ASSETS / "robots/z1/z1_gripper.xml").getroot()
    kf = base.find("keyframe")
    if kf is not None:
        base.remove(kf)

    scene = ET.parse(ASSETS / "scenes/z1_push_scene.xml").getroot()
    base.find("compiler").set("meshdir", "../robots/z1/assets")

    opt = base.find("option")
    opt.set("integrator", "implicitfast")
    opt.set("timestep", "0.0005")
    opt.set("gravity", "0 0 -9.81")
    opt.set("cone", "elliptic")
    opt.set("impratio", "10")

    base.find("asset").extend(scene.find("asset"))
    base.append(scene.find("visual"))

    world = base.find("worldbody")
    world.extend(scene.find("worldbody"))

    # --- Reparent gripperStator geometry into its own body with official inertia ---
    link06 = base.find(".//body[@name='link06']")
    stator_mass, stator_pos, stator_diaginertia, stator_quat = (
        compute_gripper_stator_inertial()
    )

    stator_body = ET.Element("body", name="gripperStator", pos="0.051 0 0")
    ET.SubElement(
        stator_body,
        "inertial",
        pos=f"{stator_pos[0]:.8f} {stator_pos[1]:.8f} {stator_pos[2]:.8f}",
        quat=f"{stator_quat[0]:.8f} {stator_quat[1]:.8f} {stator_quat[2]:.8f} {stator_quat[3]:.8f}",
        mass=f"{stator_mass:.8f}",
        diaginertia=f"{stator_diaginertia[0]:.8e} {stator_diaginertia[1]:.8e} {stator_diaginertia[2]:.8e}",
    )

    to_remove = []
    for elem in list(link06):
        if elem.tag != "geom":
            continue
        cls = elem.get("class", "")
        mesh = elem.get("mesh", "")
        if mesh == "z1_GripperStator":
            new_elem = ET.Element(
                "geom",
                type="mesh",
                mesh="z1_GripperStator",
                **{"class": "visual"},
            )
            stator_body.append(new_elem)
            to_remove.append(elem)
        elif cls == "z1_gripper_stator_collision":
            new_elem = ET.Element(
                "geom",
                type="mesh",
                group="3",
                mass="0",
                density="0",
                mesh=mesh,
            )
            stator_body.append(new_elem)
            to_remove.append(elem)
        elif cls == "z1_gripper_stator_pad_collision_1":
            new_elem = ET.Element(
                "geom",
                type="box",
                group="3",
                mass="0",
                density="0",
                size="0.014 0.015 0.004",
                pos="0.135 -0.015 -0.0125",
            )
            stator_body.append(new_elem)
            to_remove.append(elem)
        elif cls == "z1_gripper_stator_pad_collision_2":
            new_elem = ET.Element(
                "geom",
                type="box",
                group="3",
                mass="0",
                density="0",
                size="0.014 0.015 0.004",
                pos="0.135 0.015 -0.0125",
            )
            stator_body.append(new_elem)
            to_remove.append(elem)

    for elem in to_remove:
        link06.remove(elem)

    link06.append(stator_body)

    # ee_tip site on link06 matches grip_t.xml world position
    ET.SubElement(
        link06,
        "site",
        name="ee_tip",
        pos="0.236 0 -0.0045",
        size="0.002",
        rgba="0 0 0 0",
    )

    # --- Fix jointGripper friction (was inheriting default 1.0 Nm = 25% of +/-4 Nm!) ---
    j_grip = base.find(".//joint[@name='jointGripper']")
    j_grip.set("frictionloss", "0.08")
    j_grip.set("damping", "0.2")

    # --- Realistic Z1-like joint servo gains (paired with gravity + vel feedforward) ---
    # ctrllimited="false" allows gravity/velocity feedforward offset inside controller
    # while forcerange preserves exact physical torque limits.
    arm_gains = [
        (450, 28, 30),
        (650, 42, 60),
        (450, 24, 30),
        (300, 12, 30),
        (200, 6, 30),
        (100, 2.0, 30),
    ]
    actuators = base.find("actuator")
    for i, (kp, kd, flim) in enumerate(arm_gains):
        motor = actuators[i]
        motor.set("gainprm", str(kp))
        motor.set("biasprm", f"0 -{kp} -{kd}")
        motor.set("forcerange", f"-{flim} {flim}")
        motor.set("forcelimited", "true")
        motor.set("ctrllimited", "false")
        if "ctrlrange" in motor.attrib:
            del motor.attrib["ctrlrange"]

    grip_motor = actuators[6]
    grip_motor.set("gainprm", "60")
    grip_motor.set("biasprm", "0 -60 -1.5")
    grip_motor.set("forcerange", "-4 4")
    grip_motor.set("forcelimited", "true")
    grip_motor.set("ctrllimited", "true")
    grip_motor.set("ctrlrange", "-1.51844 0")

    # --- Free-body T-paddle (zero weld constraints) ---
    tool = ET.SubElement(world, "body", name="t_tool", pos="0.4 0 0.25")
    ET.SubElement(tool, "freejoint", name="tool_free")
    ET.SubElement(
        tool,
        "geom",
        name="handle",
        type="box",
        size="0.026 0.024 0.004",
        pos="-0.043 0 0",
        mass="0.028",
        rgba="0.95 0.47 0.12 1",
        priority="2",
        friction="1.0 0.005 0.0001",
        solref="0.005 1",
        solimp="0.97 0.99 0.001",
        condim="4",
    )
    ET.SubElement(
        tool,
        "geom",
        name="blade",
        type="box",
        size="0.017 0.075 0.008",
        mass="0.092",
        rgba="0.95 0.32 0.06 1",
        priority="1",
        friction="0.35 0.001 0.0001",
        solref="0.015 1",
    )

    out_path = ASSETS / "scenes/v4_t_paddle.xml"
    ET.indent(base)
    ET.ElementTree(base).write(out_path, encoding="utf-8")
    return out_path


def verify_scene(v4_path: Path) -> None:
    import mujoco as mj

    m_v4 = mj.MjModel.from_xml_path(str(v4_path))
    m_v3 = mj.MjModel.from_xml_path(str(ASSETS / "scenes/grip_t.xml"))

    arm_and_tool = [
        "link00",
        "link01",
        "link02",
        "link03",
        "link04",
        "link05",
        "link06",
        "gripperStator",
        "gripperMover",
        "t_tool",
    ]
    total_mass = 0.0
    print("=== V4 Scene Mass Breakdown ===")
    for name in arm_and_tool:
        bid = mj.mj_name2id(m_v4, mj.mjtObj.mjOBJ_BODY, name)
        mass = float(m_v4.body_mass[bid])
        total_mass += mass
        print(f"  {name:16s}: {mass:.6f} kg")
    print(f"  TOTAL (arm+grip+t_tool): {total_mass:.6f} kg (expected ~5.341 kg)")
    print(f"  nq={m_v4.nq} nv={m_v4.nv} nu={m_v4.nu} neq={m_v4.neq} dt={m_v4.opt.timestep} cone={m_v4.opt.cone} impratio={m_v4.opt.impratio}")
    assert m_v4.neq == 0, "Unexpected equality/weld constraint!"
    assert abs(total_mass - 5.341) < 0.005

    # Verify stator pad world position matches grip_t.xml
    d_v4, d_v3 = mj.MjData(m_v4), mj.MjData(m_v3)
    q = np.array([0.1, 1.3, -1.0, 1.1, 0.2, -0.3, -0.117])
    d_v4.qpos[:7] = q
    d_v3.qpos[:7] = q
    mj.mj_forward(m_v4, d_v4)
    mj.mj_forward(m_v3, d_v3)

    ee_diff = np.linalg.norm(
        d_v4.site_xpos[m_v4.site("ee_tip").id] - d_v3.site_xpos[m_v3.site("ee_tip").id]
    )
    print(f"  ee_tip alignment diff vs v3: {ee_diff:.3e} m")
    assert ee_diff < 1e-6

    # Match box pad geoms by size
    def pad_positions(m, d):
        pts = []
        for g in range(m.ngeom):
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX and np.allclose(
                m.geom_size[g], [0.014, 0.015, 0.004]
            ):
                pts.append(d.geom_xpos[g].copy())
        return sorted(pts, key=lambda p: tuple(np.round(p, 5)))

    p4, p3 = pad_positions(m_v4, d_v4), pad_positions(m_v3, d_v3)
    assert len(p4) == len(p3) == 4
    max_pad_diff = max(np.linalg.norm(a - b) for a, b in zip(p4, p3))
    print(f"  Max finger pad alignment diff vs v3: {max_pad_diff:.3e} m")
    assert max_pad_diff < 1e-6
    print("V4 scene build and verification PASSED.")


if __name__ == "__main__":
    p = build_v4_scene()
    verify_scene(p)
