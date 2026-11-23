"""Episode-local scoring for a held probe that touches, stops, then releases.

Simulator contact/geometry truth is used only for scoring and operator feedback;
this module never generates a control command.
"""

from dataclasses import dataclass
import math

from forcevla_connector.spec import ConnectorSpec


@dataclass
class ContactStopProgress:
    hold_seconds: float = 0.0
    completed: bool = False
    overpressed: bool = False
    reason: str = "Pick up"
    speed_m_s: float = 0.0

    def update(
        self,
        *,
        spec: ConnectorSpec,
        dt: float,
        picked_up: bool,
        grasped: bool,
        contact: bool,
        geometry_ok: bool,
        peak_compression: float,
        speed_m_s: float,
        wall_force_n: float,
    ) -> None:
        values = (dt, peak_compression, speed_m_s, wall_force_n)
        if not all(math.isfinite(v) for v in values) or dt <= 0:
            self.hold_seconds = 0.0
            self.completed = False
            self.reason = "Invalid feedback"
            return
        self.speed_m_s = abs(speed_m_s)
        if peak_compression > spec.contact_stop_max_compression:
            self.overpressed = True
        # An excessive press disqualifies this take even if the probe is lifted later.
        if self.overpressed:
            self.hold_seconds = 0.0
            self.completed = False
            self.reason = "Too deep — reset"
            return
        if self.completed:
            self.reason = "Contact lost" if not contact or not geometry_ok else "Release" if grasped else "Complete"
            return
        light_contact = abs(peak_compression - spec.soft_pad_target_compression) <= spec.soft_pad_compression_tolerance
        if not picked_up:
            reason = "Pick up"
        elif not grasped:
            reason = "Grip lost — retry"
        elif wall_force_n > spec.contact_stop_wall_force_n:
            reason = "Clear the wall"
        elif not contact:
            reason = "Lower slowly"
        elif peak_compression > spec.soft_pad_target_compression + spec.soft_pad_compression_tolerance:
            reason = "Ease up"
        elif not geometry_ok:
            reason = "Contact — adjust alignment"
        elif not light_contact:
            reason = "Light contact"
        elif abs(speed_m_s) > spec.contact_stop_speed_m_s:
            reason = "Stop moving"
        else:
            self.hold_seconds += dt
            self.completed = self.hold_seconds + 1e-9 >= spec.contact_stop_hold_seconds
            self.reason = "Release" if self.completed else "Hold still"
            return
        self.hold_seconds = 0.0
        self.reason = reason
