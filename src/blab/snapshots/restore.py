"""What Restore inputs brings back from an entry's stored inputs into the open project."""

from __future__ import annotations

import copy
from typing import Any

#: The project inputs Restore inputs brings back; symmetry, frequency range, observation planes and other
#: preferences stay as they are in the open project.
RESTORED_INPUT_KEYS = (
    "generator_documents",
    "active_generator_document_id",
    "imported_meshes",
    "physical_system",
    "component_channel_by_id",
    "channel_config_by_name",
)


def restored_project_payload(
    current: dict[str, Any], restored: dict[str, Any], *, channel_config_by_name: dict[str, Any]
) -> dict[str, Any]:
    """``current`` with the restored inputs (``RESTORED_INPUT_KEYS``) taken from ``restored``.

    ``channel_config_by_name`` replaces the captured channel settings: an entry's own channel settings may
    have been edited after its solve started.
    """

    payload = copy.deepcopy(current)
    for key in RESTORED_INPUT_KEYS:
        if key in restored:
            payload[key] = copy.deepcopy(restored[key])
    payload["channel_config_by_name"] = copy.deepcopy(channel_config_by_name)
    return payload
