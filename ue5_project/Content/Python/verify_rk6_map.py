"""Independent disk-reload verification of /Game/Maps/RK6_Workbench_Twin.umap."""

from __future__ import annotations

import unreal

MAP_PATH = "/Game/Maps/RK6_Workbench_Twin"


def main() -> None:
    lvl_sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    loaded = lvl_sub.load_level(MAP_PATH)
    assert loaded, f"Failed to load saved map {MAP_PATH} from disk!"

    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    all_acts = actor_sub.get_all_level_actors()
    by_label = {}
    labels = []
    for act in all_acts:
        lbl = act.get_actor_label()
        labels.append(lbl)
        by_label[lbl] = act

    assert labels.count("RK6_Root") == 1, f"Expected 1 RK6_Root, found {labels.count('RK6_Root')}"
    assert labels.count("Workbench_Table") == 1, f"Expected 1 Workbench_Table, found {labels.count('Workbench_Table')}"
    assert labels.count("Studio_Floor") == 1, f"Expected 1 Studio_Floor, found {labels.count('Studio_Floor')}"
    assert labels.count("SunLight") == 1, f"Expected 1 SunLight, found {labels.count('SunLight')}"
    assert sum(1 for lb in labels if lb.startswith("RK6_Prop_")) == 3, "Expected 3 RK6_Prop_* actors"
    assert sum(1 for lb in labels if lb.startswith("Pivot_")) == 10, "Expected 10 Pivot_* actors"

    wb_mesh = by_label["Workbench_Table"].get_editor_property("static_mesh_component").get_editor_property("static_mesh")
    fl_mesh = by_label["Studio_Floor"].get_editor_property("static_mesh_component").get_editor_property("static_mesh")
    assert "env_workbench_table" in wb_mesh.get_path_name(), f"Unexpected Workbench mesh: {wb_mesh.get_path_name()}"
    assert "env_studio_floor" in fl_mesh.get_path_name(), f"Unexpected Floor mesh: {fl_mesh.get_path_name()}"

    # Verify sleek v2 upper_arm PLA bounds & presence of S2/S3 MG996R meshes
    ua_charcoal_ext = None
    ua_has_s3_servo = False
    tt_has_s2_servo = False
    for lbl, act in by_label.items():
        if lbl.startswith("Mesh_upper_arm_link_"):
            sm = act.get_editor_property("static_mesh_component").get_editor_property("static_mesh")
            sp = sm.get_path_name()
            if "pla_charcoal" in sp:
                bb = sm.get_bounding_box()
                ua_charcoal_ext = bb.max - bb.min
            if "mg996r_body" in sp:
                ua_has_s3_servo = True
        elif lbl.startswith("Mesh_turntable_link_"):
            sm = act.get_editor_property("static_mesh_component").get_editor_property("static_mesh")
            if "mg996r_body" in sm.get_path_name():
                tt_has_s2_servo = True

    assert ua_charcoal_ext is not None, "Missing upper_arm_link pla_charcoal StaticMesh!"
    assert ua_charcoal_ext.y <= 5.5, f"Expected sleek upper_arm Y <= 5.5 cm, got {ua_charcoal_ext.y:.2f} cm"
    assert tt_has_s2_servo, "Missing S2 mg996r_body StaticMesh under turntable_link!"
    assert ua_has_s3_servo, "Missing S3 mg996r_body StaticMesh under upper_arm_link!"
    ua_ext = ua_charcoal_ext

    # Verify 120-deg symmetric finger mount rotators (zero roll/pitch, clean yaw)
    expected_yaws = {
        "FingerMount_j7_finger_1": 0.0,
        "FingerMount_j7_finger_2": -120.0,
        "FingerMount_j7_finger_3": 120.0,  # -240 deg wraps to +120 deg in UE Rotator
    }
    for fm_name, exp_yaw in expected_yaws.items():
        rc = by_label[fm_name].get_editor_property("root_component")
        r = rc.get_editor_property("relative_rotation")
        assert abs(r.roll) < 0.05 and abs(r.pitch) < 0.05, f"{fm_name} tilted! rot=({r.roll}, {r.pitch}, {r.yaw})"
        diff = ((r.yaw - exp_yaw + 180.0) % 360.0) - 180.0
        assert abs(diff) < 0.1, f"{fm_name} yaw {r.yaw:.2f} != {exp_yaw:.2f}"

    unreal.log(
        f"[UE5 DISK VERIFY] ALL SAVED MAP ASSERTIONS PASSED! "
        f"(actors={len(all_acts)}, upper_arm_bbox_cm=({ua_ext.x:.2f}, {ua_ext.y:.2f}, {ua_ext.z:.2f}), finger_mounts=OK)"
    )


if __name__ == "__main__":
    main()
