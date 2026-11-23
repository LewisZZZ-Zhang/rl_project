"""ForceVLA bridge with timeouts for transactional episode transitions."""

import json

from embodied_ops.teleop import TeleopCommandName
from embodied_ops.teleop import foxglove_bridge

from forcevla_connector.recovery import queue_recovery
from foxglove import MessageSchema
from foxglove import Schema
from foxglove import Service
from foxglove import ServiceSchema


def recovery_service(router):
    def message_schema(name):
        return MessageSchema(
            encoding="json",
            schema=Schema(
                name=name,
                encoding="jsonschema",
                data=json.dumps({"type": "object", "additionalProperties": True}).encode(),
            ),
        )

    schema = ServiceSchema(
        "forcevla.SessionRecovery",
        request=message_schema("forcevla.RecoveryRequest"),
        response=message_schema("forcevla.RecoveryResponse"),
    )
    return Service(
        "/teleop/session/recover", schema=schema, handler=lambda _request: json.dumps(queue_recovery(router)).encode()
    )


def main() -> int:
    shared_services = foxglove_bridge.build_services
    foxglove_bridge.build_services = lambda router: [*shared_services(router), recovery_service(router)]
    foxglove_bridge.COMMAND_TIMEOUT_MS[TeleopCommandName.HOLD.value] = 60_000
    for command in (
        TeleopCommandName.NEXT_EPISODE,
        TeleopCommandName.STOP_RECORDING,
        TeleopCommandName.DISCARD_RECORDING,
        TeleopCommandName.RESET_EPISODE,
    ):
        foxglove_bridge.COMMAND_TIMEOUT_MS[command.value] = 60_000
    return foxglove_bridge.main()


if __name__ == "__main__":
    raise SystemExit(main())
