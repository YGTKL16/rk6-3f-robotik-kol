"""Headless UE 5.8 scene builder, GLB importer, and 5-pose UE5<->FK parity verifier."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import unreal

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from cad.parameters import (
    ARM_JOINTS,
    CAM_HUB_JOINT,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
    PICK_PAD_POS_M,
    PLACE_TRAY_POS_M,
    TCP_Z_IN_PALM,
    WORKBENCH_CENTER_M,
    WORKBENCH_PROPS,
    WORKBENCH_SIZE_M,
    get_finger_joints,
)
import ue5_live_bridge as bridge


def _mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _rot_mat4(axis: tuple[float, float, float], deg: float) -> list[list[float]]:
    rad = math.radians(deg)
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    x, y, z = ax / n, ay / n, az / n
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _trans_mat4(xyz_m: list[float] | tuple[float, float, float]) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, float(xyz_m[0])],
        [0.0, 1.0, 0.0, float(xyz_m[1])],
        [0.0, 0.0, 1.0, float(xyz_m[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _fk_tcp_pos_m(q_deg: list[float]) -> list[float]:
    T = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for j, deg in zip(ARM_JOINTS, q_deg):
        T = _mat_mul(T, _trans_mat4([v * 0.001 for v in j["xyz_mm"]]))
        T = _mat_mul(T, _rot_mat4(j["axis"], deg))
    T = _mat_mul(T, _trans_mat4([0.0, 0.0, TCP_Z_IN_PALM * 0.001]))
    return [T[0][3], T[1][3], T[2][3]]

UE5_MESH_SRC_DIR = PROJECT_ROOT / "assets" / "meshes" / "ue5"
MAP_PATH = "/Game/Maps/RK6_Workbench_Twin"


def _import_glb_assets() -> dict[str, list[unreal.StaticMesh]]:
    """Import every GLB in assets/meshes/ue5/ into /Game/RK6/Meshes/<stem>/."""
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    ed_lib = unreal.EditorAssetLibrary
    imported: dict[str, list[unreal.StaticMesh]] = {}

    for glb_path in sorted(UE5_MESH_SRC_DIR.glob("*.glb")):
        stem = glb_path.stem
        dest_folder = f"/Game/RK6/Meshes/{stem}"
        task = unreal.AssetImportTask()
        task.filename = str(glb_path)
        task.destination_path = dest_folder
        task.automated = True
        task.save = True
        task.replace_existing = True
        asset_tools.import_asset_tasks([task])

        # Collect all StaticMesh assets created in dest_folder (handles both combined and multi-node GLB)
        meshes: list[unreal.StaticMesh] = []
        for apath in ed_lib.list_assets(dest_folder, recursive=True):
            obj = ed_lib.load_asset(apath)
            if isinstance(obj, unreal.StaticMesh):
                meshes.append(obj)
        assert meshes, f"No StaticMesh imported for {glb_path}"
        imported[stem] = meshes
        bb = meshes[0].get_bounding_box()
        sz = bb.max - bb.min
        unreal.log(f"[UE5 SETUP] Imported {stem}: {len(meshes)} StaticMesh(es), first bbox cm=({sz.x:.2f}, {sz.y:.2f}, {sz.z:.2f})")

    return imported


def _create_basic_material(name: str, rgba: tuple[float, float, float, float], metallic: float = 0.05, roughness: float = 0.5) -> unreal.Material:
    mat_path = f"/Game/RK6/Materials/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(mat_path):
        unreal.EditorAssetLibrary.delete_asset(mat_path)

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mat = asset_tools.create_asset(name, "/Game/RK6/Materials", unreal.Material, unreal.MaterialFactoryNew())
    mel = unreal.MaterialEditingLibrary

    col_node = mel.create_material_expression(mat, unreal.MaterialExpressionConstant4Vector, -300, -100)
    col_node.set_editor_property("constant", unreal.LinearColor(rgba[0], rgba[1], rgba[2], rgba[3]))
    mel.connect_material_property(col_node, "", unreal.MaterialProperty.MP_BASE_COLOR)

    met_node = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 100)
    met_node.set_editor_property("r", float(metallic))
    mel.connect_material_property(met_node, "", unreal.MaterialProperty.MP_METALLIC)

    rgh_node = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 220)
    rgh_node.set_editor_property("r", float(roughness))
    mel.connect_material_property(rgh_node, "", unreal.MaterialProperty.MP_ROUGHNESS)

    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(mat_path)
    return mat


def _spawn_empty_pivot(label: str, parent: unreal.Actor | None, rel_loc: unreal.Vector, rel_rot: unreal.Rotator = unreal.Rotator(0, 0, 0)) -> unreal.Actor:
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    # StaticMeshActor comes with a built-in RootComponent (StaticMeshComponent) in all UE5 versions
    act = sub.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    act.get_editor_property("static_mesh_component").set_mobility(unreal.ComponentMobility.MOVABLE)
    act.set_actor_label(label)
    if parent is not None:
        act.attach_to_actor(
            parent,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
    act.set_actor_relative_location(rel_loc, False, False)
    act.set_actor_relative_rotation(rel_rot, False, False)
    return act


def _attach_link_meshes(
    label_prefix: str,
    parent: unreal.Actor,
    meshes: list[unreal.StaticMesh],
    mesh_rot_offset: unreal.Rotator = unreal.Rotator(0, 0, 0),
) -> unreal.Actor:
    """Spawn StaticMeshActors for a link attached cleanly at parent's origin."""
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    holder = _spawn_empty_pivot(f"Link_{label_prefix}", parent, unreal.Vector(0, 0, 0), mesh_rot_offset)
    for idx, sm in enumerate(meshes):
        sma = sub.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
        sma.set_actor_label(f"Mesh_{label_prefix}_{idx}")
        smc = sma.get_editor_property("static_mesh_component")
        smc.set_static_mesh(sm)
        smc.set_mobility(unreal.ComponentMobility.MOVABLE)
        sma.attach_to_actor(
            holder,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        sma.set_actor_relative_location(unreal.Vector(0, 0, 0), False, False)
        sma.set_actor_relative_rotation(unreal.Rotator(0, 0, 0), False, False)
    return holder


def _detect_gltf_mesh_yaw_offset(base_meshes: list[unreal.StaticMesh]) -> unreal.Rotator:
    """Inspect imported base_link bounding box to ensure X_length=13cm aligns with UE5 +X."""
    bmin = unreal.Vector(1e9, 1e9, 1e9)
    bmax = unreal.Vector(-1e9, -1e9, -1e9)
    for m in base_meshes:
        bb = m.get_bounding_box()
        bmin = unreal.Vector(min(bmin.x, bb.min.x), min(bmin.y, bb.min.y), min(bmin.z, bb.min.z))
        bmax = unreal.Vector(max(bmax.x, bb.max.x), max(bmax.y, bb.max.y), max(bmax.z, bb.max.z))
    ext = bmax - bmin
    unreal.log(f"[UE5 SETUP] Combined base_link bbox extents cm: ({ext.x:.2f}, {ext.y:.2f}, {ext.z:.2f})")
    # Base length X = 13.0 cm, width Y = 9.6 cm. If Interchange swapped X/Y (ext.x < ext.y), apply 90 deg yaw!
    if ext.y > ext.x + 1.5:
        unreal.log("[UE5 SETUP] Detected glTF X/Y 90-deg axis convention -> applying Yaw=-90 offset on link meshes")
        return unreal.Rotator(roll=0.0, pitch=0.0, yaw=-90.0)
    return unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0)


def _setup_environment_and_props(imported: dict[str, list[unreal.StaticMesh]]) -> None:
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    # Atmospheric sky + single Movable Directional Sun + Movable real-time SkyLight
    atmo = sub.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    atmo.set_actor_label("StudioSkyAtmosphere")

    dir_light = sub.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(250, -200, 520), unreal.Rotator(roll=0.0, pitch=-42.0, yaw=-135.0))
    dir_light.set_actor_label("SunLight")
    dlc = dir_light.light_component
    dlc.set_mobility(unreal.ComponentMobility.MOVABLE)
    dlc.set_intensity(7.0)
    try:
        dlc.set_editor_property("atmosphere_sun_light", True)
    except Exception:
        pass

    sky_light = sub.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 560), unreal.Rotator(0, 0, 0))
    sky_light.set_actor_label("StudioSkyLight")
    slc = sky_light.light_component
    slc.set_mobility(unreal.ComponentMobility.MOVABLE)
    slc.set_intensity(2.0)
    try:
        slc.set_editor_property("real_time_capture", True)
    except Exception:
        pass

    # 2 clean movable studio lights placed far out of the close-up robot frame
    studio_lights = [
        ("StudioKeyLight", unreal.Vector(160, 140, 220), 5.0, unreal.LinearColor(1.0, 0.98, 0.94, 1.0), True),
        ("StudioFillLight", unreal.Vector(-150, -140, 200), 3.0, unreal.LinearColor(0.88, 0.94, 1.0, 1.0), False),
    ]
    for lname, lpos, lintensity, lcol, lshadows in studio_lights:
        pl = sub.spawn_actor_from_class(unreal.PointLight, lpos, unreal.Rotator(0, 0, 0))
        pl.set_actor_label(lname)
        plc = pl.light_component
        plc.set_mobility(unreal.ComponentMobility.MOVABLE)
        plc.set_intensity(lintensity)
        plc.set_light_color(lcol, True)
        plc.set_attenuation_radius(900.0)
        plc.set_cast_shadows(lshadows)
        try:
            plc.set_editor_property("use_inverse_squared_falloff", False)
        except Exception:
            pass

    # Unbound PostProcessVolume with clamped exposure so desktop studio stays crisp and well-lit
    ppv = sub.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    ppv.set_actor_label("StudioPostProcess")
    ppv.set_editor_property("unbound", True)
    try:
        pps = ppv.get_editor_property("settings")
        for attr, val in [
            ("override_auto_exposure_min_brightness", True),
            ("auto_exposure_min_brightness", 0.6),
            ("override_auto_exposure_max_brightness", True),
            ("auto_exposure_max_brightness", 1.4),
            ("override_auto_exposure_bias", True),
            ("auto_exposure_bias", 0.4),
        ]:
            if hasattr(pps, attr):
                setattr(pps, attr, val)
        ppv.set_editor_property("settings", pps)
    except Exception as exc:
        unreal.log_warning(f"[UE5 SETUP] PostProcess exposure clamp partial: {exc}")

    # Environment StaticMeshes using Interchange precompiled PBR GLB materials (zero checkerboard!)
    for lbl, stem, pos_cm in [
        ("Studio_Floor", "env_studio_floor", unreal.Vector(0.0, 0.0, -4.0)),
        ("Workbench_Table", "env_workbench_table", bridge.pos_m_to_ue_cm(WORKBENCH_CENTER_M)),
        ("PickPad", "env_pick_pad", unreal.Vector(PICK_PAD_POS_M[0] * 100.0, -PICK_PAD_POS_M[1] * 100.0, 0.10)),
        ("PlaceTray", "env_place_tray", unreal.Vector(PLACE_TRAY_POS_M[0] * 100.0, -PLACE_TRAY_POS_M[1] * 100.0, 0.10)),
    ]:
        act = sub.spawn_actor_from_class(unreal.StaticMeshActor, pos_cm, unreal.Rotator(0, 0, 0))
        act.set_actor_label(lbl)
        act.get_editor_property("static_mesh_component").set_static_mesh(imported[stem][0])

    # 3 Workbench Props (movable, driven by UDP telemetry)
    for prop in WORKBENCH_PROPS:
        stem = Path(prop["stl_name"]).stem
        pmesh = imported[stem][0]
        p_act = sub.spawn_actor_from_class(unreal.StaticMeshActor, bridge.pos_m_to_ue_cm(prop["pick_pos_m"]), unreal.Rotator(0, 0, 0))
        p_act.set_actor_label(f"RK6_Prop_{prop['name']}")
        pmc = p_act.get_editor_property("static_mesh_component")
        pmc.set_static_mesh(pmesh)
        pmc.set_mobility(unreal.ComponentMobility.MOVABLE)

    # Studio camera framing workbench close-up
    cam = sub.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(56.0, 40.0, 30.0), unreal.Rotator(roll=0.0, pitch=-22.0, yaw=-142.0))
    cam.set_actor_label("RK6_StudioCamera")


def _run_5_pose_fk_parity_test(pivots: dict[str, unreal.Actor], tcp_marker: unreal.Actor) -> None:
    """Mandatory 5-pose UE5 <-> FK world-TCP coordinate parity verification (< 0.5 cm)."""
    test_poses = [
        ("zero", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("home", list(HOME_ARM_DEG)),
        ("asym_pick", [-26.0, 34.0, 62.0, 15.0, 80.0, -25.0]),
        ("asym_place", [28.0, 22.0, 74.0, -35.0, 78.0, 40.0]),
        ("reach_high", [-45.0, -20.0, 50.0, 60.0, -35.0, 90.0]),
    ]
    max_err_cm = 0.0
    for pname, q_deg in test_poses:
        jdict = {j["name"]: float(v) for j, v in zip(ARM_JOINTS, q_deg)}
        jdict["j_gripper_cam"] = 10.0
        for i in range(1, 4):
            jdict[f"j7_finger_{i}"] = 4.0
        bridge.apply_pose_deg(jdict, pivots=pivots)

        ue_tcp = tcp_marker.get_actor_location()
        fk_pos_m = _fk_tcp_pos_m(q_deg)
        exp_ue = bridge.pos_m_to_ue_cm(fk_pos_m)
        err_cm = math.sqrt((ue_tcp.x - exp_ue.x) ** 2 + (ue_tcp.y - exp_ue.y) ** 2 + (ue_tcp.z - exp_ue.z) ** 2)
        max_err_cm = max(max_err_cm, err_cm)
        unreal.log(
            f"[UE5 PARITY] {pname:12s} | UE=({ue_tcp.x:.3f}, {ue_tcp.y:.3f}, {ue_tcp.z:.3f}) cm | "
            f"FK=({exp_ue.x:.3f}, {exp_ue.y:.3f}, {exp_ue.z:.3f}) cm | err={err_cm:.4f} cm"
        )
        assert err_cm < 0.5, f"UE5<->FK parity error {err_cm:.4f} cm >= 0.5 cm on pose {pname}!"

    unreal.log(f"[UE5 PARITY] ALL 5 POSES PASSED! Max TCP error = {max_err_cm:.5f} cm")


def main() -> None:
    lvl_sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    ok = lvl_sub.new_level(MAP_PATH)
    assert ok, f"Failed to create new level at {MAP_PATH}"

    # Destroy ANY lingering template actors so level starts 100% empty
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for existing in list(actor_sub.get_all_level_actors()):
        actor_sub.destroy_actor(existing)
    remaining = actor_sub.get_all_level_actors()
    assert len(remaining) == 0, f"Expected clean level, found {len(remaining)} leftover actors!"

    imported = _import_glb_assets()
    mesh_rot = _detect_gltf_mesh_yaw_offset(imported["base_link"])
    _setup_environment_and_props(imported)

    # Build hierarchical 10-pivot RK6 robot rig
    rk6_root = _spawn_empty_pivot("RK6_Root", None, unreal.Vector(0, 0, 0))
    _attach_link_meshes("base_link", rk6_root, imported["base_link"], mesh_rot)

    pivots: dict[str, unreal.Actor] = {}
    parent_act: unreal.Actor = rk6_root

    for j in ARM_JOINTS:
        j_pos = bridge.pos_m_to_ue_cm([v * 0.001 for v in j["xyz_mm"]])
        piv = _spawn_empty_pivot(f"Pivot_{j['name']}", parent_act, j_pos)
        pivots[j["name"]] = piv
        _attach_link_meshes(j["child"], piv, imported[j["child"]], mesh_rot)
        parent_act = piv

    # Central cam hub
    cam_pos = bridge.pos_m_to_ue_cm([v * 0.001 for v in CAM_HUB_JOINT["xyz_mm"]])
    piv_cam = _spawn_empty_pivot(f"Pivot_{CAM_HUB_JOINT['name']}", parent_act, cam_pos)
    pivots[CAM_HUB_JOINT["name"]] = piv_cam
    _attach_link_meshes("cam_hub_link", piv_cam, imported["cam_hub_link"], mesh_rot)

    # 3 symmetric 120-deg finger mounts + hinge pivots
    for fj in get_finger_joints():
        f_pos = bridge.pos_m_to_ue_cm([v * 0.001 for v in fj["xyz_mm"]])
        # RH +azimuth around +Z maps to UE5 Yaw = -azimuth (explicit roll/pitch/yaw!)
        az_rot = unreal.Rotator(roll=0.0, pitch=0.0, yaw=-float(fj["azimuth_deg"]))
        mount = _spawn_empty_pivot(f"FingerMount_{fj['name']}", parent_act, f_pos, az_rot)
        fpiv = _spawn_empty_pivot(f"Pivot_{fj['name']}", mount, unreal.Vector(0, 0, 0))
        pivots[fj["name"]] = fpiv
        _attach_link_meshes(fj["child"], fpiv, imported["finger_link"], mesh_rot)

    # TCP marker at (0, 0, TCP_Z_IN_PALM * 0.1 cm) under Pivot_j6_wrist_roll
    tcp_marker = _spawn_empty_pivot("TCP_Marker", parent_act, unreal.Vector(0.0, 0.0, TCP_Z_IN_PALM * 0.1))

    # Run mandatory 5-pose UE5 <-> FK parity test
    _run_5_pose_fk_parity_test(pivots, tcp_marker)

    # Restore HOME pose before saving level
    home_dict = {j["name"]: float(v) for j, v in zip(ARM_JOINTS, HOME_ARM_DEG)}
    home_dict["j_gripper_cam"] = HOME_GRIP_DEG * 2.5
    for i in range(1, 4):
        home_dict[f"j7_finger_{i}"] = HOME_GRIP_DEG
    bridge.apply_pose_deg(home_dict, pivots=pivots)

    # Singleton assertions (guarantee zero duplicate arms, lights, or props)
    all_acts = actor_sub.get_all_level_actors()
    labels = [a.get_actor_label() for a in all_acts]
    assert labels.count("RK6_Root") == 1, f"Duplicate RK6_Root! {labels.count('RK6_Root')}"
    assert labels.count("Workbench_Table") == 1, f"Duplicate Workbench_Table! {labels.count('Workbench_Table')}"
    assert labels.count("SunLight") == 1, f"Duplicate SunLight! {labels.count('SunLight')}"
    assert sum(1 for lb in labels if lb.startswith("RK6_Prop_")) == 3, "Expected exactly 3 props"
    assert sum(1 for lb in labels if lb.startswith("Pivot_")) == 10, "Expected exactly 10 pivots"
    unreal.log(f"[UE5 SETUP] Singleton check PASSED (total actors={len(all_acts)}, RK6_Root=1, Props=3, Pivots=10)")

    # Log world bounds of key actors to verify flush assembly
    for act in all_acts:
        lbl = act.get_actor_label()
        if lbl in ("Workbench_Table", "RK6_Root", "Pivot_j2_shoulder_pitch", "Pivot_j6_wrist_roll", "TCP_Marker"):
            loc = act.get_actor_location()
            unreal.log(f"[UE5 BOUNDS] {lbl:26s} loc_cm=({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})")

    saved = lvl_sub.save_current_level()
    assert saved, f"save_current_level() returned False for {MAP_PATH}!"
    unreal.log(f"[UE5 SETUP] Saved {MAP_PATH} successfully!")


if __name__ == "__main__":
    main()
