from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from academy.identifier import AgentId
from academy.identifier import UserId
from academy.permission import Permission
from academy.permission import PermissionSet
from academy.runtime import RuntimeConfig


def test_permission_flags_combine() -> None:
    combined = Permission.PING | Permission.ACTION
    assert Permission.PING in combined
    assert Permission.ACTION in combined
    assert Permission.CANCEL not in combined
    assert Permission.SHUTDOWN not in combined
    # Each flag must occupy a distinct bit so no two flags overlap.
    flags = [
        Permission.PING,
        Permission.ACTION,
        Permission.CANCEL,
        Permission.SHUTDOWN,
    ]
    for i, a in enumerate(flags):
        for b in flags[i + 1 :]:
            assert a & b == 0


def test_permission_zero_flag() -> None:
    p = Permission(0)
    assert Permission.PING not in p
    assert Permission.ACTION not in p


def test_permission_all_flags() -> None:
    all_flags = (
        Permission.PING
        | Permission.ACTION
        | Permission.CANCEL
        | Permission.SHUTDOWN
    )
    for flag in (
        Permission.PING,
        Permission.ACTION,
        Permission.CANCEL,
        Permission.SHUTDOWN,
    ):
        assert flag in all_flags


def test_permission_set_defaults() -> None:
    ps = PermissionSet(flags=Permission.PING | Permission.ACTION)
    assert ps.allowed_actions is None


def test_permission_set_restricted_actions() -> None:
    ps = PermissionSet(
        flags=Permission.ACTION,
        allowed_actions=frozenset({'add', 'remove'}),
    )
    assert ps.allowed_actions is not None
    assert ps.allowed_actions == frozenset({'add', 'remove'})
    assert 'add' in ps.allowed_actions
    assert 'remove' in ps.allowed_actions
    assert 'delete' not in ps.allowed_actions


def test_permission_set_rejects_empty_allowed_actions() -> None:
    with pytest.raises(ValidationError):
        PermissionSet(flags=Permission.ACTION, allowed_actions=frozenset())


def test_permission_set_is_immutable() -> None:
    ps = PermissionSet(flags=Permission.PING)
    with pytest.raises(ValidationError):
        ps.flags = Permission.ACTION  # type: ignore[misc]


def test_runtime_config_acl_defaults_to_none() -> None:
    config = RuntimeConfig()
    assert config.acl is None


def test_runtime_config_acl_accepts_entity_keys() -> None:
    aid: AgentId[Any] = AgentId.new(name='worker')
    uid = UserId.new(name='manager')
    acl = {
        aid: PermissionSet(
            flags=Permission.PING | Permission.ACTION | Permission.CANCEL,
        ),
        uid: PermissionSet(
            flags=Permission.PING
            | Permission.ACTION
            | Permission.CANCEL
            | Permission.SHUTDOWN,
        ),
    }
    config = RuntimeConfig(acl=acl)
    assert config.acl is not None
    assert Permission.SHUTDOWN not in config.acl[aid].flags
    assert Permission.SHUTDOWN in config.acl[uid].flags


def test_runtime_config_acl_excluded_from_model_dump() -> None:
    aid: AgentId[Any] = AgentId.new()
    config = RuntimeConfig(acl={aid: PermissionSet(flags=Permission.PING)})
    assert 'acl' not in config.model_dump()
    assert 'acl' not in config.model_dump(mode='json')


def test_runtime_config_model_copy_preserves_acl() -> None:
    """model_copy() must not drop the acl field.

    Used in the Manager retry path.
    """
    aid: AgentId[Any] = AgentId.new()
    pset = PermissionSet(flags=Permission.PING | Permission.ACTION)
    config = RuntimeConfig(acl={aid: pset})
    copied = config.model_copy(update={'terminate_on_error': False})
    assert copied.acl is not None
    assert copied.acl[aid] == pset
    assert copied.terminate_on_error is False
