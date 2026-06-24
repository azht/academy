from __future__ import annotations

import enum

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator


class Permission(enum.IntFlag):
    """Bitflag controlling which request types a sender may deliver.

    Flags can be combined with `|` to grant multiple permissions at once:
    `Permission.PING | Permission.ACTION`.
    """

    PING = 1
    ACTION = 2
    CANCEL = 4
    SHUTDOWN = 8


class PermissionSet(BaseModel):
    """Permission grant for a single sender identity.

    Attributes:
        flags: Bitmask of allowed request types.
        allowed_actions: Permitted action method names. `None` means all
            actions are allowed; a non-empty frozenset restricts to only
            the named methods.
    """

    model_config = ConfigDict(frozen=True)

    flags: Permission = Field(description='Bitmask of allowed request types.')
    allowed_actions: frozenset[str] | None = Field(
        default=None,
        description='Allowed action names. None permits all actions.',
    )

    @field_validator('allowed_actions')
    @classmethod
    def _no_empty_set(
        cls,
        v: frozenset[str] | None,
    ) -> frozenset[str] | None:
        if v is not None and len(v) == 0:
            raise ValueError(
                'allowed_actions must be None (all actions permitted) or '
                'non-empty; to deny all actions omit ACTION from flags.',
            )
        return v
