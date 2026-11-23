"""Collect one scripted connector-insertion episode with 500 Hz telemetry."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from forcevla_connector.environment import ConnectorInsertionEnv
from forcevla_connector.evaluation import ControllerSettings
from forcevla_connector.evaluation import run_trial
from forcevla_connector.protocol import CONTRACT_ID
from forcevla_connector.protocol import SCHEMA_REVISION
from forcevla_connector.protocol import split_episode_seed
from forcevla_connector.spec import DEFAULT_CONNECTOR_SPEC
from forcevla_connector.spec import FixturePose
from forcevla_connector.spec import sample_fixture_pose
from forcevla_connector.telemetry import Hdf5TelemetryWriter


class ScriptedTelemetryRecorder:
    """Lazily bind one HDF5 writer to the model created by ``run_trial``."""

    def __init__(self, output_path: Path, run_metadata: dict[str, Any]) -> None:
        self.output_path = output_path
        self.run_metadata = dict(run_metadata)
        self.writer: Hdf5TelemetryWriter | None = None

    def __call__(
        self,
        env: ConnectorInsertionEnv,
        action: np.ndarray,
        reward: float,
        done: bool,  # noqa: FBT001 - positional observer contract used by the evaluator
        phase: str,
    ) -> None:
        if self.writer is None:
            self.writer = Hdf5TelemetryWriter(
                self.output_path,
                env.telemetry_layout(),
                metadata=self.run_metadata,
            )
            self.writer.begin_episode(self.run_metadata)
        batch = env.last_step_telemetry()
        if batch is None:
            raise RuntimeError("environment did not expose telemetry for the completed control step")
        self.writer.append_control_step(
            batch,
            action=action,
            reward=reward,
            done=done,
            phase=phase,
        )

    def close(self, *, complete: bool) -> Path | None:
        if self.writer is None:
            return None
        return self.writer.close(complete=complete)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("position", "guarded"), default="guarded")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--xy-range-mm", type=float, default=3.0)
    parser.add_argument("--yaw-range-deg", type=float, default=2.0)
    parser.add_argument("--oracle-fixture-pose", action="store_true")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("forcevla_connector/recordings/scripted_connector_episode.h5"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = args.output if args.output.suffix.lower() in {".h5", ".hdf5"} else args.output.with_suffix(".h5")
    summary_path = output_path.with_suffix(".summary.json")
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite telemetry summary: {summary_path}")
    domain_seeds = split_episode_seed(args.seed)
    actual_fixture = sample_fixture_pose(
        domain_seeds.geometry,
        xy_range=args.xy_range_mm / 1000.0,
        yaw_range_deg=args.yaw_range_deg,
    )
    estimated_fixture = actual_fixture if args.oracle_fixture_pose else FixturePose()
    metadata = {
        "contract_id": CONTRACT_ID,
        "schema_revision": SCHEMA_REVISION,
        "collector": "forcevla_connector.collect",
        "created_utc": datetime.now(UTC).isoformat(),
        "controller": args.controller,
        "seed": args.seed,
        "domain_seeds": domain_seeds.to_dict(),
        "actual_fixture": asdict(actual_fixture),
        "estimated_fixture": asdict(estimated_fixture),
        "control_frequency_hz": 20,
        "physics_frequency_hz": 500,
        "connector_spec": DEFAULT_CONNECTOR_SPEC.to_dict(),
        "grasp_mode": "independent_free_body_with_bilateral_finger_contact",
        "controller_settings": asdict(ControllerSettings()),
    }
    recorder = ScriptedTelemetryRecorder(output_path, metadata)
    complete = False
    try:
        result = run_trial(
            controller=args.controller,
            seed=args.seed,
            actual_fixture=actual_fixture,
            estimated_fixture=estimated_fixture,
            log_every=args.log_every,
            step_observer=recorder,
        )
        complete = True
    finally:
        recorded_path = recorder.close(complete=complete)

    if recorded_path is None:
        raise RuntimeError("scripted rollout produced no telemetry control steps")
    summary = {"metadata": metadata, "result": result.to_dict()}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"telemetry: {recorded_path}")
    print(f"summary:   {summary_path}")
    print(f"success={result.success} reason={result.abort_reason} steps={result.steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
