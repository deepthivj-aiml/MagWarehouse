"""Run coordinated carriers on a configured MagBotSim tile layout."""

from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np
from magbotsim import BasicMagBotEnv, MoverImpedanceController

from .layout import Tile, WarehouseLayout


class MagWarehouseWorld:
    """Provide multi-mover physics, controls, and a normalized collision guard."""

    def __init__(
        self,
        layout: WarehouseLayout,
        settings: Mapping[str, Any],
        start_tiles: Sequence[Tile],
        target_tiles: Sequence[Tile],
        seed: int,
        render_mode: str | None = None,
    ) -> None:
        if not start_tiles or len(start_tiles) != len(target_tiles):
            raise ValueError("start_tiles and target_tiles must have the same non-zero length")
        self.layout = layout
        self.settings = settings
        self.num_movers = len(start_tiles)
        self.orientation = np.asarray(settings["orientation_wxyz"], dtype=float)
        self.start_tiles = tuple(start_tiles)
        self.target_tiles = tuple(target_tiles)
        self.minimum_separation_m = (
            2.0 * float(settings["mover_collision_radius_m"])
            + float(settings["mover_safety_margin_m"])
        )
        self.start_xy = np.asarray(
            [[(tile[0] + 0.5) * layout.tile_size_m[0], (tile[1] + 0.5) * layout.tile_size_m[1]]
             for tile in self.start_tiles]
        )
        self.target_xy = np.asarray(
            [[(tile[0] + 0.5) * layout.tile_size_m[0], (tile[1] + 0.5) * layout.tile_size_m[1]]
             for tile in self.target_tiles]
        )
        collision = {
            "shape": "circle",
            "size": float(settings["mover_collision_radius_m"]),
            "offset_wall": float(settings["wall_safety_margin_m"]),
        }
        self.env = BasicMagBotEnv(
            layout_tiles=layout.tiles,
            num_movers=self.num_movers,
            tile_params={"size": np.asarray(layout.tile_size_m, dtype=float) / 2.0},
            initial_mover_zpos=float(settings["initial_clearance_m"]),
            table_height=float(settings["table_height_m"]),
            std_noise=float(settings["sensor_noise_std"]),
            render_mode=render_mode,
            width_no_camera_specified=int(settings["render_width"]),
            height_no_camera_specified=int(settings["render_height"]),
            collision_params=collision,
            initial_mover_start_xy_pos=self.start_xy,
        )
        try:
            self.env.rng_noise = np.random.default_rng(seed=seed)
            self._install_actuators()
            start_qpos = self.env.get_mover_qpos(self.env.mover_names, add_noise=False)
            if self.collision_detected(start_qpos):
                raise ValueError("initial carrier positions collide with a wall or another mover")
            initial_separation = self._minimum_pairwise_distance(start_qpos[:, :2])
            if initial_separation < self.minimum_separation_m:
                raise ValueError("initial carriers violate the configured safety separation")
            self.minimum_observed_separation_m = initial_separation
            for mover_index, target in enumerate(self.target_xy):
                self.validate_target_xy(target, mover_index)
        except Exception:
            self.env.close()
            raise

    def tile_position(self, tile: Tile) -> np.ndarray:
        x_positions, y_positions = self.env.get_tile_xy_pos()
        return np.array([x_positions[tile], y_positions[tile]], dtype=float)

    def _install_actuators(self) -> None:
        self.controllers: list[MoverImpedanceController] = []
        self.x_actuator_ids: list[int] = []
        self.y_actuator_ids: list[int] = []
        actuator_xml = ["<actuator>"]
        for mover_index, joint_name in enumerate(self.env.mover_joint_names):
            body_id = self.env.model.joint(joint_name).bodyid[0]
            mover_mass = float(self.env.model.body(body_id).subtreemass[0])
            controller = MoverImpedanceController(
                model=self.env.model,
                mover_joint_name=joint_name,
                mover_half_height=float(self.env.mover_size[mover_index, 2]),
                joint_mask=np.array([0, 0, 1, 1, 1, 1]),
                translational_stiffness=np.asarray(self.settings["translational_stiffness"]),
                rotational_stiffness=np.asarray(self.settings["rotational_stiffness"]),
            )
            actuator_xml.extend(
                [
                    (
                        f'<general name="mover_actuator_x_{mover_index}" joint="{joint_name}" '
                        f'gear="1 0 0 0 0 0" dyntype="none" gaintype="fixed" '
                        f'gainprm="{mover_mass} 0 0" biastype="none"/>'
                    ),
                    (
                        f'<general name="mover_actuator_y_{mover_index}" joint="{joint_name}" '
                        f'gear="0 1 0 0 0 0" dyntype="none" gaintype="fixed" '
                        f'gainprm="{mover_mass} 0 0" biastype="none"/>'
                    ),
                    controller.generate_actuator_xml_string(idx_mover=mover_index),
                ]
            )
            self.controllers.append(controller)
        actuator_xml.append("</actuator>")
        model_xml = self.env.generate_model_xml_string(
            mover_start_xy_pos=self.start_xy,
            mover_goal_xy_pos=self.target_xy,
            custom_xml_strings={"custom_outworldbody_xml_str": "\n".join(actuator_xml)},
        )
        self.env.model = mujoco.MjModel.from_xml_string(model_xml)
        self.env.data = mujoco.MjData(self.env.model)
        mujoco.mj_forward(self.env.model, self.env.data)
        self.env.update_cached_mover_mujoco_data()
        for controller in self.controllers:
            controller.update_cached_mujoco_data(self.env.model)
        self.x_actuator_ids = [
            self.env.model.actuator(f"mover_actuator_x_{index}").id for index in range(self.num_movers)
        ]
        self.y_actuator_ids = [
            self.env.model.actuator(f"mover_actuator_y_{index}").id for index in range(self.num_movers)
        ]
        if self.env.render_mode is not None:
            self.env.viewer_collection.reload_model(self.env.model, self.env.data)

    def collision_detected(self, mover_qpos: np.ndarray | None = None) -> bool:
        """Return True when MagBotSim reports any wall or mover collision."""
        poses = (
            self.env.get_mover_qpos(self.env.mover_names, add_noise=False)
            if mover_qpos is None
            else np.asarray(mover_qpos, dtype=float)
        )
        if poses.shape != (self.num_movers, 7):
            raise ValueError(f"mover_qpos must have shape ({self.num_movers}, 7)")
        wall = self.env.check_wall_collision(
            self.env.mover_names, self.env.c_size, mover_qpos=poses, add_qpos_noise=False
        )
        mover = self.env.check_mover_collision(
            self.env.mover_names, self.env.c_size, mover_qpos=poses, add_qpos_noise=False
        )
        return bool(np.any(wall) or mover)

    def validate_target_xy(self, target_xy: np.ndarray, mover_index: int) -> None:
        target = np.asarray(target_xy, dtype=float)
        if not 0 <= mover_index < self.num_movers:
            raise IndexError(f"mover_index is out of range: {mover_index}")
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError("target must contain two finite world coordinates")
        qpos = np.asarray(
            [[target[0], target[1], float(self.settings["initial_clearance_m"]), *self.orientation]]
        )
        wall = self.env.check_wall_collision(
            [self.env.mover_names[mover_index]], self.env.c_size,
            mover_qpos=qpos, add_qpos_noise=False,
        )
        if np.any(wall):
            raise ValueError(f"target is not wall-clear: {target.tolist()}")

    def step_accelerations(self, accelerations: np.ndarray) -> None:
        """Apply one XY acceleration per mover, guard predicted clearance, then step MuJoCo."""
        commands = np.asarray(accelerations, dtype=float)
        if commands.shape != (self.num_movers, 2) or not np.isfinite(commands).all():
            raise ValueError(f"accelerations must have shape ({self.num_movers}, 2) and be finite")
        positions = self.env.get_mover_qpos(self.env.mover_names, add_noise=False)
        velocities = self.env.get_mover_qvel(self.env.mover_names, add_noise=False)
        current_separation = self._minimum_pairwise_distance(positions[:, :2])
        self.minimum_observed_separation_m = min(self.minimum_observed_separation_m, current_separation)
        dt = float(self.env.cycle_time)
        predicted = positions[:, :2] + velocities[:, :2] * dt + 0.5 * commands * dt**2
        if self._minimum_pairwise_distance(predicted) < self.minimum_separation_m:
            raise RuntimeError("traffic coordinator blocked a step that would violate mover clearance")
        for index, controller in enumerate(self.controllers):
            self.env.data.ctrl[[self.x_actuator_ids[index], self.y_actuator_ids[index]]] = commands[index]
            controller.update(
                self.env.model,
                self.env.data,
                np.array([0.0, 0.0, float(self.settings["initial_clearance_m"])]),
                self.orientation.copy(),
            )
        mujoco.mj_step(self.env.model, self.env.data)
        actual = self.env.get_mover_qpos(self.env.mover_names, add_noise=False)
        actual_separation = self._minimum_pairwise_distance(actual[:, :2])
        self.minimum_observed_separation_m = min(self.minimum_observed_separation_m, actual_separation)
        if self.collision_detected(actual):
            raise RuntimeError("MagBotSim collision detected after coordinated control step")
        if actual_separation < self.minimum_separation_m:
            raise RuntimeError("coordinated control violated the configured mover safety separation")

    def _minimum_pairwise_distance(self, positions: np.ndarray) -> float:
        distances = [
            float(np.linalg.norm(positions[first] - positions[second]))
            for first in range(self.num_movers)
            for second in range(first + 1, self.num_movers)
        ]
        return min(distances, default=float("inf"))

    def close(self) -> None:
        self.env.close()
