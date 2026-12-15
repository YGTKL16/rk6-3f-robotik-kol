"""Optional omni.ui control panel for Isaac Sim GUI mode."""

from __future__ import annotations

from typing import Callable

from cad.parameters import ARM_JOINTS, FINGER_LIMIT_MAX_DEG, HOME_ARM_DEG, HOME_GRIP_DEG


class RK6IsaacUI:
    """Interactive Isaac Sim window with sliders, IK target, mode buttons, and Reset."""

    def __init__(
        self,
        on_mode_change: Callable[[str], None],
        on_joint_change: Callable[[list[float], float], None],
        on_ik_target: Callable[[list[float]], None],
        on_reset: Callable[[], None],
    ) -> None:
        import omni.ui as ui

        self.on_mode_change = on_mode_change
        self.on_joint_change = on_joint_change
        self.on_ik_target = on_ik_target
        self.on_reset = on_reset
        self.joint_models: list[ui.SimpleFloatModel] = []
        self.grip_model = ui.SimpleFloatModel(HOME_GRIP_DEG)
        self.ik_models = [ui.SimpleFloatModel(0.175), ui.SimpleFloatModel(0.0), ui.SimpleFloatModel(0.075)]
        self.status_label = None

        self.window = ui.Window("RK6-3F Digital Twin Control", width=340, height=490)
        with self.window.frame:
            with ui.VStack(spacing=6, height=0):
                ui.Label("RK6-3F 6-DOF + 3-Finger Control", height=24)
                with ui.HStack(height=28, spacing=4):
                    ui.Button("Pick & Place", clicked_fn=lambda: self.on_mode_change("demo"))
                    ui.Button("Manual", clicked_fn=lambda: self.on_mode_change("manual"))
                    ui.Button("IK Mode", clicked_fn=lambda: self.on_mode_change("ik"))
                    ui.Button("Reset", clicked_fn=self._handle_reset)

                ui.Separator(height=4)
                for j, val in zip(ARM_JOINTS, HOME_ARM_DEG):
                    lo, hi = j["limit_deg"]
                    m = ui.SimpleFloatModel(val)
                    m.add_value_changed_fn(lambda _: self._emit_joints())
                    self.joint_models.append(m)
                    with ui.HStack(height=22):
                        ui.Label(j["name"], width=125)
                        ui.FloatSlider(model=m, min=lo, max=hi)

                self.grip_model.add_value_changed_fn(lambda _: self._emit_joints())
                with ui.HStack(height=22):
                    ui.Label("j7_gripper_3f", width=125)
                    ui.FloatSlider(model=self.grip_model, min=0.0, max=FINGER_LIMIT_MAX_DEG)

                ui.Separator(height=4)
                ui.Label("IK Target (meters X, Y, Z)", height=20)
                with ui.HStack(height=24, spacing=4):
                    for im in self.ik_models:
                        ui.FloatDrag(model=im, step=0.002)
                    ui.Button("Go IK", width=60, clicked_fn=self._emit_ik)

                self.status_label = ui.Label("Mode: demo | Phase: INIT", height=24)

    def _emit_joints(self) -> None:
        self.on_mode_change("manual")
        self.on_joint_change([m.as_float for m in self.joint_models], self.grip_model.as_float)

    def _emit_ik(self) -> None:
        self.on_mode_change("ik")
        self.on_ik_target([m.as_float for m in self.ik_models])

    def _handle_reset(self) -> None:
        for m, v in zip(self.joint_models, HOME_ARM_DEG):
            m.set_value(v)
        self.grip_model.set_value(HOME_GRIP_DEG)
        self.on_reset()

    def set_status(self, text: str) -> None:
        if self.status_label is not None:
            self.status_label.text = text
