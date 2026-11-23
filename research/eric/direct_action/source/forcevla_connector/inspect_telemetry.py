"""Inspect every force-related signal exposed by connector insertion."""

from __future__ import annotations

import argparse
import json

import numpy as np

from forcevla_connector.environment import make_connector_env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="zero-action control steps to run")
    parser.add_argument("--full-layout", action="store_true", help="print the machine-readable field schema")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    env = make_connector_env(horizon=args.steps + 2, initialization_noise=None)
    try:
        env.reset()
        batch = None
        for _ in range(args.steps):
            action = np.zeros(env.action_dim, dtype=np.float64)
            action[-1] = 1.0
            _observation, _reward, _done, _info = env.step(action)
            batch = env.last_step_telemetry()
        if batch is None:
            raise RuntimeError("connector environment produced no telemetry")

        layout = batch.layout
        print("Connector telemetry OK")
        print(
            f"physics_dt={layout.timestep_s:.6f}s "
            f"substeps_per_action={batch.physics_substeps} "
            f"nq={layout.nq} nv={layout.nv} nu={layout.nu} nbody={layout.nbody}"
        )
        print("sensors:")
        for sensor in layout.sensors:
            values = batch.fields["sensordata"][-1, sensor.address : sensor.address + sensor.dimension]
            print(
                f"  {sensor.name}: type={sensor.sensor_type} frame={sensor.frame} "
                f"units={sensor.units} value={np.array2string(values, precision=5)}"
            )
        print("actuators:")
        for actuator in layout.actuators:
            value = float(batch.fields["actuator_force"][-1, actuator.index])
            print(f"  {actuator.name}: role={actuator.role} unit={actuator.force_unit} force={value:+.6g}")
        print("generalized-force fields:", ", ".join(layout.available_qfrc_fields))
        print("physics fields:")
        for name, values in sorted(batch.fields.items()):
            array = np.asarray(values)
            finite = bool(np.isfinite(array).all()) if np.issubdtype(array.dtype, np.number) else True
            print(f"  {name}: shape={array.shape} dtype={array.dtype} finite={finite}")
        print(f"contact rows in last action: {len(batch.contacts)}")
        print(
            "grip diagnostic: "
            f"valid={bool(batch.fields['bilateral_grip_valid'][-1])} "
            f"force={float(batch.fields['bilateral_grip_force'][-1]):.6g} N"
        )
        if args.full_layout:
            print(json.dumps(layout.to_metadata(), indent=2, sort_keys=True))
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
