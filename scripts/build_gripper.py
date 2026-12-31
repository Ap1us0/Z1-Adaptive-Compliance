"""Generate two scenes from the local Menagerie gripper. No wrist wrench sensors."""

from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1] / "assets"
for t in [False, True]:
    base = ET.parse(root / "robots/z1/z1_gripper.xml").getroot()
    base.remove(base.find("keyframe"))
    scene = ET.parse(root / "scenes/z1_push_scene.xml").getroot()
    base.find("compiler").set("meshdir", "../robots/z1/assets")
    base.find("option").attrib.update(scene.find("option").attrib)
    base.find("option").attrib.update(cone="elliptic", impratio="10")
    base.find("asset").extend(scene.find("asset"))
    base.append(scene.find("visual"))
    world = base.find("worldbody")
    world.extend(scene.find("worldbody"))
    arm = base.find(".//body[@name='link06']")
    ET.SubElement(
        arm,
        "site",
        name="ee_tip",
        pos=".236 0 -.0045" if t else ".182 0 -.006",
        size=".002",
        rgba="0 0 0 0",
    )
    for i, (k, d) in enumerate(
        [
            (1000, 100),
            (1500, 150),
            (1000, 50),
            (900, 25),
            (650, 12),
            (300, 4),
            (55, 1.4),
        ]
    ):
        motor = base.find("actuator")[i]
        motor.set("gainprm", str(k))
        motor.set("biasprm", f"0 -{k} -{d}")
    base.find("actuator")[-1].set("forcerange", "-4 4")
    if t:
        tool = ET.SubElement(world, "body", name="t_tool", pos=".4 0 .25")
        ET.SubElement(tool, "freejoint", name="tool_free")
        ET.SubElement(
            tool,
            "geom",
            name="handle",
            type="box",
            size=".026 .024 .004",
            pos="-.043 0 0",
            mass=".028",
            rgba=".95 .47 .12 1",
            priority="2",
            friction="1.0 .005 .0001",
            solref=".005 1",
            solimp=".97 .99 .001",
            condim="4",
        )
        ET.SubElement(
            tool,
            "geom",
            name="blade",
            type="box",
            size=".017 .075 .008",
            mass=".092",
            rgba=".95 .32 .06 1",
            priority="1",
            friction=".35 .001 .0001",
            solref=".015 1",
        )
    ET.indent(base)
    ET.ElementTree(base).write(
        root / "scenes" / ("grip_t.xml" if t else "grip_direct.xml"), encoding="utf-8"
    )
