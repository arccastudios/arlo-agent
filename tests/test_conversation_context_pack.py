"""Regression tests for ConversationContextPack / RecentItem validation.

CP dispatches include a pack of recent items as context. If the Pydantic
literal types here lag behind new item types added on the CP side, the
agent rejects every new dispatch that touches a conversation containing
one of the new items — blocking ALL turns for that user silently until
someone looks at agent logs.

These tests pin every ItemType value to a test. Adding a new type to the
TypeScript enum requires adding it here too, or CI/pytest fails loud.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from arlo_runtime.types import RecentItem


class TestRecentItemTypes:
    """RecentItem.type must accept every value the CP can emit.

    Mirror of control-plane/src/types/item.ts § ItemType. When adding a new
    type there, add it here too.
    """

    @pytest.mark.parametrize(
        "item_type",
        [
            "USER_MESSAGE",
            "ASSISTANT_MESSAGE",
            "INTERIM_ASSISTANT_MESSAGE",
            "TOOL_CALL",
            "PROGRESS",
        ],
    )
    def test_accepts_all_item_types(self, item_type: str) -> None:
        """Every CP-emitted ItemType must validate as a RecentItem."""
        item = RecentItem.model_validate(
            {
                "itemId": "it-1",
                "turnId": "turn-1",
                "type": item_type,
                "status": "COMPLETED",
                "createdAt": "2026-04-16T00:00:00Z",
                "payload": {},
            }
        )
        assert item.type == item_type

    def test_rejects_unknown_type(self) -> None:
        """Literal validation rejects unknown types — this is the guardrail."""
        with pytest.raises(ValidationError):
            RecentItem.model_validate(
                {
                    "itemId": "it-1",
                    "turnId": "turn-1",
                    "type": "DEFINITELY_NOT_A_REAL_TYPE",
                    "status": "COMPLETED",
                    "createdAt": "2026-04-16T00:00:00Z",
                    "payload": {},
                }
            )
