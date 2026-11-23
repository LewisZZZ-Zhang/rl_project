"""Capture complete force telemetry after every MuJoCo physics substep."""

from __future__ import annotations

from typing import Any

import numpy as np

from forcevla_connector.telemetry import PhysicsTelemetrySample
from forcevla_connector.telemetry import StepTelemetryBatch
from forcevla_connector.telemetry import TelemetryLayout
from forcevla_connector.telemetry import build_telemetry_layout
from forcevla_connector.telemetry import capture_physics_sample
from forcevla_connector.telemetry import stack_physics_samples


class SubstepTelemetryTraceMixin:
    """Add a lossless 500 Hz telemetry batch to a robosuite environment.

    robosuite executes many MuJoCo steps for one control action. The hook is
    deliberately placed after each internal ``sim.step()`` so transient forces
    and contacts are not reduced to the final 20 Hz observation.
    """

    _capture_substep_telemetry: bool = False
    _capture_full_telemetry: bool = True

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """Reset episode-local telemetry counters along with the environment."""
        result = super().reset(*args, **kwargs)  # type: ignore[misc]
        self._telemetry_control_index = 0
        self._last_step_telemetry_batch: StepTelemetryBatch | None = None
        self._substep_telemetry_samples: list[PhysicsTelemetrySample] = []
        self._last_step_wrench_world = np.empty((0, 6), dtype=np.float64)
        self._last_step_wrench_local = np.empty((0, 6), dtype=np.float64)
        self._substep_wrench_world: list[np.ndarray] = []
        self._substep_wrench_local: list[np.ndarray] = []
        self._capture_substep_telemetry = False
        return result

    def set_full_telemetry_capture(self, *, enabled: bool) -> None:
        """Select lossless recording or lightweight live-wrench capture."""

        self._capture_full_telemetry = bool(enabled)
        if not enabled:
            self._last_step_telemetry_batch = None

    def telemetry_layout(self) -> TelemetryLayout:
        """Return the static signal layout for the currently compiled model."""
        raw_model = getattr(self.sim.model, "_model", self.sim.model)  # type: ignore[attr-defined]
        model_identity = id(raw_model)
        if getattr(self, "_telemetry_layout_model_identity", None) != model_identity:
            self._telemetry_layout_cache = build_telemetry_layout(self)
            self._telemetry_layout_model_identity = model_identity
        return self._telemetry_layout_cache

    def capture_telemetry_snapshot(
        self,
        *,
        control_index: int | None = None,
        physics_substep_index: int = 0,
    ) -> PhysicsTelemetrySample:
        """Copy one snapshot without advancing physics (safe in headless code)."""
        if control_index is None:
            control_index = int(getattr(self, "_telemetry_control_index", 0))
        return capture_physics_sample(
            self,
            self.telemetry_layout(),
            control_index=control_index,
            physics_substep_index=physics_substep_index,
        )

    def step(self, action: np.ndarray) -> Any:
        """Execute one control action and retain every internal physics sample."""
        action_copy = np.asarray(action, dtype=np.float64).copy()
        control_index = int(getattr(self, "_telemetry_control_index", 0))
        self._substep_telemetry_samples = []
        self._substep_wrench_world = []
        self._substep_wrench_local = []
        self._capture_substep_telemetry = True
        try:
            result = super().step(action)  # type: ignore[misc]
            if self._capture_full_telemetry:
                if not self._substep_telemetry_samples:
                    raise RuntimeError("robosuite control step produced no MuJoCo telemetry samples")
                self._last_step_telemetry_batch = stack_physics_samples(
                    self.telemetry_layout(),
                    control_index=control_index,
                    action=action_copy,
                    samples=self._substep_telemetry_samples,
                )
                self._last_step_wrench_world = self._last_step_telemetry_batch.wrench_samples_world
                self._last_step_wrench_local = self._last_step_telemetry_batch.wrench_samples_local
            else:
                if not self._substep_wrench_world:
                    raise RuntimeError("robosuite control step produced no MuJoCo wrench samples")
                self._last_step_telemetry_batch = None
                self._last_step_wrench_world = np.stack(self._substep_wrench_world)
                self._last_step_wrench_local = np.stack(self._substep_wrench_local)
            self._telemetry_control_index = control_index + 1
            return result
        except Exception:
            self._last_step_telemetry_batch = None
            self._last_step_wrench_world = np.empty((0, 6), dtype=np.float64)
            self._last_step_wrench_local = np.empty((0, 6), dtype=np.float64)
            raise
        finally:
            self._capture_substep_telemetry = False
            self._substep_telemetry_samples = []
            self._substep_wrench_world = []
            self._substep_wrench_local = []

    def _update_observables(self, force: bool = False) -> Any:  # noqa: FBT001, FBT002
        """Capture immediately after robosuite advances an internal step."""
        result = super()._update_observables(force=force)  # type: ignore[misc]
        if getattr(self, "_capture_substep_telemetry", False):
            if self._capture_full_telemetry:
                sample = self.capture_telemetry_snapshot(
                    control_index=int(getattr(self, "_telemetry_control_index", 0)),
                    physics_substep_index=len(self._substep_telemetry_samples),
                )
                self._substep_telemetry_samples.append(sample)
            else:
                local = np.asarray(self.wrench_sensor_local(), dtype=np.float64).copy()  # type: ignore[attr-defined]
                layout = self.telemetry_layout()
                rotation = np.asarray(
                    self.sim.data.site_xmat[layout.ft_site_id],  # type: ignore[attr-defined]
                    dtype=np.float64,
                ).reshape(3, 3)
                world = np.concatenate((rotation @ local[:3], rotation @ local[3:]))
                self._substep_wrench_local.append(local)
                self._substep_wrench_world.append(world)
        return result

    def last_step_telemetry(self) -> StepTelemetryBatch | None:
        """Return an independent copy of the latest 500 Hz control-step batch."""
        batch = getattr(self, "_last_step_telemetry_batch", None)
        return None if batch is None else batch.copy()

    def take_last_step_telemetry(self) -> StepTelemetryBatch | None:
        """Transfer ownership of the latest batch to an asynchronous writer."""

        batch = getattr(self, "_last_step_telemetry_batch", None)
        self._last_step_telemetry_batch = None
        return batch

    def last_step_wrench_samples_world(self) -> np.ndarray:
        """Compatibility view with shape ``(physics_substeps, 6)``."""
        batch = getattr(self, "_last_step_telemetry_batch", None)
        if batch is not None:
            return batch.wrench_samples_world
        return np.asarray(self._last_step_wrench_world, dtype=np.float64).copy()

    def last_step_wrench_samples_local(self) -> np.ndarray:
        """Return raw sensor-frame wrist wrenches for the latest action."""
        batch = getattr(self, "_last_step_telemetry_batch", None)
        if batch is not None:
            return batch.wrench_samples_local
        return np.asarray(self._last_step_wrench_local, dtype=np.float64).copy()


# Keep the established name so evaluators do not need a migration just to use
# the richer batch. The old wrench-only method remains source compatible.
SubstepWrenchTraceMixin = SubstepTelemetryTraceMixin


__all__ = ["SubstepTelemetryTraceMixin", "SubstepWrenchTraceMixin"]
