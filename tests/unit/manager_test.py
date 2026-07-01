from __future__ import annotations

import asyncio
import multiprocessing
import pathlib
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from typing import ParamSpec
from unittest import mock

import pytest

from academy.agent import action
from academy.agent import Agent
from academy.exception import BadEntityIdError
from academy.exception import ForbiddenError
from academy.exception import MailboxTerminatedError
from academy.exception import PingCancelledError
from academy.exchange import HttpExchangeFactory
from academy.exchange import LocalExchangeFactory
from academy.exchange import LocalExchangeTransport
from academy.exchange import UserExchangeClient
from academy.handle import exchange_context
from academy.handle import Handle
from academy.identifier import EntityId
from academy.identifier import UserId
from academy.logging.configs.file import FileLogging
from academy.manager import _run_agent_async
from academy.manager import Manager
from academy.permission import Permission
from academy.permission import PermissionSet
from academy.runtime import RuntimeConfig
from testing.agents import EmptyAgent
from testing.agents import IdentityAgent
from testing.agents import SleepAgent
from testing.constant import TEST_CONNECTION_TIMEOUT
from testing.constant import TEST_SLEEP_INTERVAL
from testing.constant import TEST_WAIT_TIMEOUT

P = ParamSpec('P')


class _FlexAgent(Agent):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()


@pytest.mark.asyncio
async def test_from_exchange_factory() -> None:
    async with await Manager.from_exchange_factory(
        factory=LocalExchangeFactory(),
        executors=ThreadPoolExecutor(),
    ) as manager:
        assert isinstance(repr(manager), str)
        assert isinstance(str(manager), str)


@pytest.mark.asyncio
async def test_bad_executor_type() -> None:
    e: Any = ThreadPoolExecutor

    with pytest.raises(ValueError, match='Invalid executors parameter'):
        async with await Manager.from_exchange_factory(
            factory=LocalExchangeFactory(),
            executors=e,
        ):
            ...


@pytest.mark.asyncio
async def test_launch_and_shutdown(
    manager: Manager[LocalExchangeTransport],
) -> None:
    # Two ways to launch: agent instance or deferred agent initialization
    handle1 = await manager.launch(SleepAgent(TEST_SLEEP_INTERVAL))
    handle2 = await manager.launch(SleepAgent, args=(TEST_SLEEP_INTERVAL,))

    assert len(manager.running()) == 2  # noqa: PLR2004

    await asyncio.sleep(5 * TEST_SLEEP_INTERVAL)

    await manager.shutdown(handle1.agent_id)
    await manager.shutdown(handle2)

    await manager.wait({handle1})
    await manager.wait({handle2})

    assert len(manager.running()) == 0

    # Should be a no-op since the agent is already shutdown
    await manager.shutdown(handle1)


@pytest.mark.asyncio
async def test_shutdown_on_exit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    # The manager fixture uses a context manager that when exited should
    # shutdown this agent and wait on it
    await manager.launch(agent)
    await asyncio.sleep(5 * TEST_SLEEP_INTERVAL)
    assert len(manager.running()) == 1


@pytest.mark.asyncio
async def test_wait_empty_iterable(
    manager: Manager[LocalExchangeTransport],
) -> None:
    await manager.wait({})


@pytest.mark.asyncio
async def test_wait_bad_identifier(
    manager: Manager[LocalExchangeTransport],
) -> None:
    registration = await manager.register_agent(EmptyAgent)
    with pytest.raises(BadEntityIdError):
        await manager.wait({registration.agent_id})


@pytest.mark.asyncio
async def test_wait_timeout(
    manager: Manager[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    handle = await manager.launch(agent)
    with pytest.raises(TimeoutError):
        await manager.wait({handle}, timeout=TEST_SLEEP_INTERVAL)


@pytest.mark.asyncio
async def test_wait_timeout_all_completed(
    manager: Manager[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    handle1 = await manager.launch(agent)
    handle2 = await manager.launch(agent)
    await manager.shutdown(handle1, blocking=True)
    with pytest.raises(TimeoutError):
        await manager.wait(
            {handle1, handle2},
            timeout=TEST_SLEEP_INTERVAL,
            return_when=asyncio.ALL_COMPLETED,
        )


@pytest.mark.asyncio
async def test_shutdown_bad_identifier(
    manager: Manager[LocalExchangeTransport],
) -> None:
    registration = await manager.register_agent(EmptyAgent)
    with pytest.raises(BadEntityIdError):
        await manager.shutdown(registration.agent_id)


@pytest.mark.asyncio
async def test_register_agents_and_launch(
    manager: Manager[LocalExchangeTransport],
) -> None:
    registrations = await manager.register_agents(
        [(EmptyAgent, None), (IdentityAgent, None)],
    )
    assert len(registrations) == 2  # noqa: PLR2004
    await manager.launch(
        EmptyAgent(),
        registration=registrations[0],
    )
    await manager.launch(
        IdentityAgent(),
        registration=registrations[1],
    )
    assert len(manager.running()) == 2  # noqa: PLR2004


@pytest.mark.asyncio
async def test_launch_batch_empty_is_noop(
    manager: Manager[LocalExchangeTransport],
) -> None:
    with mock.patch.object(
        manager.exchange_client,
        'register_agents',
        new_callable=mock.AsyncMock,
    ) as register_agents:
        async with manager.launch_batch():
            pass
    assert len(manager.running()) == 0
    assert register_agents.await_count == 0


@pytest.mark.asyncio
async def test_launch_batch_methods_raise_after_close(
    manager: Manager[LocalExchangeTransport],
) -> None:
    batch = manager.launch_batch()
    async with batch:
        pass
    with pytest.raises(RuntimeError, match='batch is closed'):
        await batch.queue(EmptyAgent)
    with pytest.raises(RuntimeError, match='batch is closed'):
        await batch.submit()


@pytest.mark.asyncio
async def test_launch_batch_accepts_instance(
    manager: Manager[LocalExchangeTransport],
) -> None:
    instance = EmptyAgent()
    async with manager.launch_batch() as batch:
        handle = await batch.queue(instance)
        assert batch._intents[0].agent is instance
    assert handle.agent_id in manager.running()


@pytest.mark.asyncio
async def test_launch_batch_queues_and_returns_handle(
    manager: Manager[LocalExchangeTransport],
) -> None:
    async with manager.launch_batch() as batch:
        handle = await batch.queue(EmptyAgent)
        with pytest.raises(RuntimeError, match='not bound'):
            _ = handle.agent_id
    assert manager._handles[handle.agent_id] is handle


@pytest.mark.asyncio
async def test_launch_batch_name_flows_into_agent_id(
    manager: Manager[LocalExchangeTransport],
) -> None:
    async with manager.launch_batch() as batch:
        handle = await batch.queue(EmptyAgent, name='worker-1')
    assert handle.agent_id.name == 'worker-1'


@pytest.mark.asyncio
async def test_launch_batch_submits_on_exit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    async with manager.launch_batch() as batch:
        h1 = await batch.queue(EmptyAgent)
        h2 = await batch.queue(IdentityAgent)
    assert len(manager.running()) == 2  # noqa: PLR2004
    assert manager._handles[h1.agent_id] is h1
    assert manager._handles[h2.agent_id] is h2
    running_ids = manager.running()
    assert h1.agent_id in running_ids
    assert h2.agent_id in running_ids


@pytest.mark.asyncio
async def test_launch_batch_body_exception_skips_submit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    handles: list[Any] = []

    async def body() -> None:
        async with manager.launch_batch() as batch:
            handles.append(await batch.queue(EmptyAgent))
            handles.append(await batch.queue(IdentityAgent))
            raise ValueError('from body')

    with pytest.raises(ValueError, match='from body'):
        await body()
    assert len(manager.running()) == 0
    for handle in handles:
        assert handle._agent_id is None


@pytest.mark.asyncio
async def test_launch_batch_sibling_handle_resolved_after_submit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    captured_sibling_args: list[Any] = []
    async with manager.launch_batch() as batch:
        parent = await batch.queue(EmptyAgent)
        await batch.queue(_FlexAgent, args=(parent,))
        sibling_args = batch._intents[1].args
        assert sibling_args is not None
        captured_sibling_args.append(sibling_args)
    assert len(manager.running()) == 2  # noqa: PLR2004
    sibling_parent_ref = captured_sibling_args[0][0]
    assert sibling_parent_ref is parent
    assert sibling_parent_ref.agent_id in manager.running()


@pytest.mark.asyncio
async def test_launch_batch_evicts_on_register_failure(
    manager: Manager[LocalExchangeTransport],
) -> None:
    failing_register = mock.AsyncMock(
        side_effect=RuntimeError('injected register_agents failure'),
    )
    handles: list[Any] = []

    async def body() -> None:
        async with manager.launch_batch() as batch:
            handles.append(await batch.queue(EmptyAgent))
            handles.append(await batch.queue(EmptyAgent))

    with (
        mock.patch.object(
            manager.exchange_client,
            'register_agents',
            new=failing_register,
        ),
        pytest.raises(RuntimeError, match='injected register_agents failure'),
    ):
        await body()

    failing_register.assert_awaited_once()
    assert len(manager.running()) == 0
    # Register failed before any rebind happened, so the handles
    # remain unbound and were never inserted into the cache.
    for handle in handles:
        assert handle._agent_id is None


@pytest.mark.asyncio
async def test_launch_batch_terminates_on_launch_failure(
    manager: Manager[LocalExchangeTransport],
) -> None:
    original_launch = manager.launch
    call_count = 0

    async def _failing_launch(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 2:  # noqa: PLR2004
            raise RuntimeError('injected launch failure')
        return await original_launch(*args, **kwargs)

    failing_launch = mock.AsyncMock(side_effect=_failing_launch)
    wrapped_terminate = mock.AsyncMock(
        wraps=manager.exchange_client.terminate,
    )

    async def body() -> None:
        async with manager.launch_batch() as batch:
            await batch.queue(EmptyAgent)  # Launches
            await batch.queue(EmptyAgent)  # Fails to launch
            await batch.queue(EmptyAgent)  # Orphaned

    with (
        mock.patch.object(manager, 'launch', new=failing_launch),
        mock.patch.object(
            manager.exchange_client,
            'terminate',
            new=wrapped_terminate,
        ),
        pytest.raises(RuntimeError, match='injected launch failure'),
    ):
        await body()

    # First launch succeeds
    # Second launch fails to launch
    # Third launch is orphaned
    assert failing_launch.await_count == 2  # noqa: PLR2004
    assert wrapped_terminate.await_count == 2  # noqa: PLR2004
    assert len(manager.running()) == 1


@pytest.mark.asyncio
async def test_launch_batch_evicts_on_launch_failure(
    manager: Manager[LocalExchangeTransport],
) -> None:
    original_launch = manager.launch
    call_count = 0

    async def _failing_launch(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 2:  # noqa: PLR2004
            raise RuntimeError('injected launch failure')
        return await original_launch(*args, **kwargs)

    failing_launch = mock.AsyncMock(side_effect=_failing_launch)

    handles: list[Any] = []

    async def body() -> None:
        async with manager.launch_batch() as batch:
            handles.append(await batch.queue(EmptyAgent))  # Launches
            handles.append(await batch.queue(EmptyAgent))  # Fails to launch
            handles.append(await batch.queue(EmptyAgent))  # Orphaned

    with (
        mock.patch.object(manager, 'launch', new=failing_launch),
        pytest.raises(RuntimeError, match='injected launch failure'),
    ):
        await body()

    assert failing_launch.await_count == 2  # noqa: PLR2004
    running, failed, orphaned = handles
    # First launch succeeded: bound and cached.
    assert manager._handles.get(running.agent_id) is running
    # Second launch's handle was bound (agent_id was set) but the
    # launch call failed; the cache entry was popped during rollback.
    assert failed._agent_id is not None
    assert failed._agent_id not in manager._handles
    # Third launch was never reached: the handle is still unbound.
    assert orphaned._agent_id is None


@pytest.mark.asyncio
async def test_launch_batch_terminate_failure_propagates(
    manager: Manager[LocalExchangeTransport],
) -> None:
    original_launch = manager.launch
    call_count = 0

    async def _failing_launch(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 2:  # noqa: PLR2004
            raise RuntimeError('injected launch failure')
        return await original_launch(*args, **kwargs)

    failing_terminate = mock.AsyncMock(
        side_effect=RuntimeError('injected terminate failure'),
    )

    async def body() -> None:
        async with manager.launch_batch() as batch:
            await batch.queue(EmptyAgent)
            await batch.queue(EmptyAgent)
            await batch.queue(EmptyAgent)

    with (
        mock.patch.object(manager, 'launch', new=_failing_launch),
        mock.patch.object(
            manager.exchange_client,
            'terminate',
            new=failing_terminate,
        ),
        pytest.raises(
            RuntimeError,
            match='injected terminate failure',
        ) as exc_info,
    ):
        await body()

    assert isinstance(exc_info.value.__context__, RuntimeError)
    assert 'injected launch failure' in str(exc_info.value.__context__)


@pytest.mark.asyncio
async def test_launch_batch_explicit_submit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    batch = manager.launch_batch()
    h1 = await batch.queue(EmptyAgent)
    h2 = await batch.queue(EmptyAgent)
    await batch.submit()

    assert h1.agent_id in manager.running()
    assert h2.agent_id in manager.running()


@pytest.mark.asyncio
async def test_launch_batch_submit_after_close_raises(
    manager: Manager[LocalExchangeTransport],
) -> None:
    batch = manager.launch_batch()
    await batch.queue(EmptyAgent)
    await batch.submit()
    with pytest.raises(RuntimeError, match='batch is closed'):
        await batch.submit()


@pytest.mark.asyncio
async def test_launch_batch_aexit_skips_after_explicit_submit(
    manager: Manager[LocalExchangeTransport],
) -> None:
    async with manager.launch_batch() as batch:
        handle = await batch.queue(EmptyAgent)
        await batch.submit()
    assert manager._handles[handle.agent_id] is handle


@pytest.mark.asyncio
async def test_duplicate_launched_agents_error(
    manager: Manager[LocalExchangeTransport],
) -> None:
    registration = await manager.register_agent(EmptyAgent)
    await manager.launch(EmptyAgent(), registration=registration)
    with pytest.raises(
        RuntimeError,
        match=f'{registration.agent_id} has already been executed.',
    ):
        await manager.launch(EmptyAgent(), registration=registration)
    assert len(manager.running()) == 1


@pytest.mark.asyncio
async def test_shutdown_nonblocking(
    manager: Manager[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    handle = await manager.launch(agent)
    await manager.shutdown(handle, blocking=False)
    await manager.wait({handle}, timeout=TEST_WAIT_TIMEOUT)


@pytest.mark.asyncio
async def test_shutdown_blocking(
    manager: Manager[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    handle = await manager.launch(agent)
    await manager.shutdown(handle, blocking=True)
    assert len(manager.running()) == 0


@pytest.mark.asyncio
async def test_bad_default_executor(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    with pytest.raises(ValueError, match='No executor named "second"'):
        Manager(
            exchange_client=exchange_client,
            executors={'first': ThreadPoolExecutor()},
            default_executor='second',
        )


@pytest.mark.asyncio
async def test_add_and_set_executor_errors(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    executor = ThreadPoolExecutor()
    async with Manager(
        exchange_client=exchange_client,
        executors={'first': executor},
    ) as manager:
        with pytest.raises(
            ValueError,
            match=r'Executor named "first" already exists\.',
        ):
            manager.add_executor('first', executor)
        with pytest.raises(
            ValueError,
            match=r'An executor named "second" does not exist\.',
        ):
            manager.set_default_executor('second')


@pytest.mark.asyncio
async def test_multiple_executor(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    async with Manager(
        exchange_client=exchange_client,
        executors={'first': ThreadPoolExecutor()},
    ) as manager:
        await manager.launch(EmptyAgent(), executor='first')

        manager.add_executor('second', ThreadPoolExecutor())
        manager.set_default_executor('second')
        await manager.launch(EmptyAgent())
        await manager.launch(EmptyAgent(), executor='first')


class FailOnStartupAgent(Agent):
    def __init__(self, max_errors: int | None = None) -> None:
        self.errors = 0
        self.max_errors = max_errors

    async def agent_on_startup(self) -> None:
        if self.max_errors is None or self.errors < self.max_errors:
            await asyncio.sleep(1)
            self.errors += 1
            raise RuntimeError('Agent startup failed')


@pytest.mark.asyncio
async def test_ping_cancelled_error(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    # Note: this test presently relies on agent to be shared across
    # each agent execution in other threads.
    agent = FailOnStartupAgent(max_errors=1)
    async with Manager(
        exchange_client,
        max_retries=2,
    ) as manager:
        handle = await manager.launch(agent)
        with pytest.raises(PingCancelledError):
            await handle.ping(timeout=TEST_CONNECTION_TIMEOUT)


@pytest.mark.asyncio
async def test_retry_on_error(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    # Note: this test presently relies on agent to be shared across
    # each agent execution in other threads.
    agent = FailOnStartupAgent(max_errors=2)
    async with Manager(
        exchange_client,
        max_retries=3,
    ) as manager:
        handle = await manager.launch(agent)
        while True:
            try:
                await handle.ping(timeout=TEST_CONNECTION_TIMEOUT)
            except PingCancelledError:
                pass
            else:
                break

        await handle.ping(timeout=TEST_CONNECTION_TIMEOUT)

        # assert agent.errors == 2
        await handle.shutdown()


@pytest.mark.parametrize('raise_error', (True, False))
@pytest.mark.asyncio
async def test_wait_ignore_agent_errors(
    raise_error: bool,
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    agent = FailOnStartupAgent()
    manager = Manager(
        exchange_client,
        executors=ThreadPoolExecutor(max_workers=1),
    )
    handle = await manager.launch(agent)

    if raise_error:
        with pytest.raises(RuntimeError, match='Agent startup failed'):
            await manager.wait({handle}, raise_error=raise_error)
    else:
        await manager.wait({handle}, raise_error=raise_error)

    with pytest.raises(RuntimeError, match='Agent startup failed'):
        await manager.close()


@pytest.mark.asyncio
async def test_warn_executor_overload(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    async with Manager(
        exchange_client,
        executors=ThreadPoolExecutor(max_workers=1),
    ) as manager:
        await manager.launch(agent)
        with pytest.warns(RuntimeWarning, match='Executor overload:'):
            await manager.launch(agent)
        assert len(manager.running()) == 2  # noqa: PLR2004


@pytest.mark.asyncio
async def test_executor_pass_kwargs(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    class MockExecutor(ThreadPoolExecutor):
        def submit(
            self,
            fn: Callable[P, Any],
            /,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Future[Any]:
            assert 'parsl_resource_spec' in kwargs
            return super().submit(fn, *args, **kwargs)

    agent = SleepAgent(TEST_SLEEP_INTERVAL)
    async with Manager(
        exchange_client,
        executors=MockExecutor(),
    ) as manager:
        hdl = await manager.launch(
            agent,
            submit_kwargs={'parsl_resource_spec': {'cores': 1}},
        )
        await hdl.ping(timeout=TEST_WAIT_TIMEOUT)
        await hdl.shutdown()


# Logging done in a subprocess is not captured by pytest so we cannot use
# pytest's caplog fixture to validate output.
@pytest.mark.asyncio
async def test_worker_init_logging_logfile(
    http_exchange_factory: HttpExchangeFactory,
    tmp_path: pathlib.Path,
) -> None:
    filepath = tmp_path / 'test-worker-init-logging.log'

    lc = FileLogging(logfile=filepath)
    spawn_context = multiprocessing.get_context('spawn')

    async with await Manager.from_exchange_factory(
        http_exchange_factory,
        executors=ProcessPoolExecutor(max_workers=1, mp_context=spawn_context),
    ) as manager:
        agent = SleepAgent(TEST_SLEEP_INTERVAL)
        handle = await manager.launch(
            agent,
            log_config=lc,
        )
        await handle.shutdown()
        await manager.wait({handle})

    assert filepath.exists(), 'log file from manager should exist'


@pytest.mark.asyncio
async def test_event_loop_agent_launch(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
):
    agent = IdentityAgent()
    async with await Manager.from_exchange_factory(
        factory=exchange_client.factory(),
    ) as manager:
        hdl = await manager.launch(agent)
        result = await hdl.identity('hello')
        assert result == 'hello'

        second = await manager.launch(agent, executor='event_loop')

        await hdl.shutdown()
        await second.shutdown()
        await manager.wait([hdl, second])


@pytest.mark.asyncio
async def test_terminate_mailbox_on_launch_error(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
):
    def delay_exception():
        time.sleep(TEST_SLEEP_INTERVAL)
        raise RuntimeError()

    class FakeExecutor(ThreadPoolExecutor):
        def submit(
            self,
            fn: Callable[P, Any],
            /,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Future[Any]:
            return super().submit(delay_exception)

    class TestAgent(Agent):
        @action
        async def echo(self, thing: Any) -> Any:  # pragma: no cover
            return 'Hello'

    # Do not want to use context manager so we can explicitly expect
    # a RuntimeError while closing the manager
    manager = Manager(exchange_client, executors=FakeExecutor())

    hdl = await manager.launch(TestAgent)
    with pytest.raises(MailboxTerminatedError):
        await hdl.echo('Hello')

    with pytest.raises(RuntimeError):
        await manager.close()


@pytest.mark.asyncio
async def test_manager_acl_permits_manager_ping(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """Manager can ping an agent whose ACL permits the manager's id."""
    async with Manager(exchange_client) as manager:
        acl = {
            manager.user_id: PermissionSet(
                flags=Permission.PING | Permission.SHUTDOWN,
            ),
        }
        handle = await manager.launch(
            EmptyAgent,
            config=RuntimeConfig(acl=acl),
        )
        await handle.ping()


@pytest.mark.asyncio
async def test_manager_acl_blocks_non_permitted_sender(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """A second exchange client not in the ACL receives ForbiddenError."""
    async with Manager(exchange_client) as manager:
        acl = {
            manager.user_id: PermissionSet(
                flags=Permission.PING | Permission.SHUTDOWN,
            ),
        }
        handle = await manager.launch(
            EmptyAgent,
            config=RuntimeConfig(acl=acl),
        )
        # Create a second client on the same exchange — different UserId.
        async with (
            await exchange_client.factory().create_user_client() as stranger
        ):
            token = exchange_context.set(stranger)
            try:
                stranger_handle: Handle[EmptyAgent] = Handle(handle.agent_id)
                with pytest.raises(ForbiddenError):
                    await stranger_handle.ping()
            finally:
                exchange_context.reset(token)


@pytest.mark.asyncio
async def test_manager_register_then_launch_with_peer_acl(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """The register-then-launch pattern lets callers build peer ACLs.

    Agent IDs obtained from registration before any agent is running.
    """
    async with Manager(exchange_client) as manager:
        regs = await manager.register_agents(
            [(EmptyAgent, None), (EmptyAgent, None)],
        )
        reg_a, reg_b = regs

        # Each agent trusts the manager (for shutdown) and its peer (for ping).
        acl_a = {
            manager.user_id: PermissionSet(flags=Permission.SHUTDOWN),
            reg_b.agent_id: PermissionSet(flags=Permission.PING),
        }
        acl_b = {
            manager.user_id: PermissionSet(flags=Permission.SHUTDOWN),
            reg_a.agent_id: PermissionSet(flags=Permission.PING),
        }

        hdl_a = await manager.launch(
            EmptyAgent,
            registration=reg_a,
            config=RuntimeConfig(acl=acl_a),
        )
        hdl_b = await manager.launch(
            EmptyAgent,
            registration=reg_b,
            config=RuntimeConfig(acl=acl_b),
        )

        # Manager cannot ping either agent (not in ACL with PING flag).
        with pytest.raises(ForbiddenError):
            await hdl_a.ping()
        with pytest.raises(ForbiddenError):
            await hdl_b.ping()

        # Manager CAN shut down both agents (SHUTDOWN flag present).
        await manager.shutdown(hdl_a)
        await manager.shutdown(hdl_b)


# ---------------------------------------------------------------------------
# Phase 4: Manager-side ACL wiring tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manager_launch_injects_self_into_acl(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """Manager auto-injects its user_id with ALL flags into non-None ACLs."""
    async with Manager(exchange_client) as manager:
        # Create an ACL that does NOT include the manager — only a
        # different user_id with PING.
        acl: dict[EntityId, PermissionSet] = {
            UserId.new('other-user'): PermissionSet(flags=Permission.PING),
        }
        assert (
            manager.user_id not in acl
        )  # prove original dict has no manager entry
        handle = await manager.launch(
            IdentityAgent,
            config=RuntimeConfig(acl=acl),
        )

        # Manager should be able to ping (PING injected)
        await handle.ping()

        # Manager should be able to invoke an action (ACTION injected)
        result = await handle.identity('hello')
        assert result == 'hello'

        # Manager should be able to shutdown (SHUTDOWN injected)
        await handle.shutdown()


@pytest.mark.asyncio
async def test_manager_launch_no_inject_when_acl_none(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """No injection when ACL is None (fully open — no restrictions)."""
    async with Manager(exchange_client) as manager:
        # config=None => RuntimeConfig() => acl=None
        handle = await manager.launch(IdentityAgent)

        # With acl=None everything is permitted
        await handle.ping()
        result = await handle.identity('hello')
        assert result == 'hello'

        await handle.shutdown()


@pytest.mark.asyncio
async def test_manager_launch_no_overwrite_existing_self_entry(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """Caller's entry for manager.user_id is preserved, not overwritten."""
    async with Manager(exchange_client) as manager:
        # Caller explicitly gives manager PING and SHUTDOWN (so we can
        # clean up), but deliberately omits ACTION.  If the manager
        # overwrote this with ALL, the action call would succeed.
        acl = {
            manager.user_id: PermissionSet(
                flags=Permission.PING | Permission.SHUTDOWN,
            ),
        }
        handle = await manager.launch(
            IdentityAgent,
            config=RuntimeConfig(acl=acl),
        )

        # PING should work (preserved from caller's entry)
        await handle.ping()

        # ACTION should be FORBIDDEN because the caller did not grant
        # it and we must not have overwritten the entry with ALL.
        with pytest.raises(ForbiddenError):
            await handle.identity('hello')

        # SHUTDOWN was in the caller's entry, so this works normally.
        await handle.shutdown()


@pytest.mark.asyncio
async def test_manager_batch_injects_sibling_entries(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """Batch launcher injects sibling agent_ids with PING|ACTION|CANCEL."""
    captured_specs: list[Any] = []

    original_run = _run_agent_async

    async def _capture(spec: Any) -> None:
        captured_specs.append(spec)
        await original_run(spec)

    async with Manager(exchange_client) as manager:
        # Set up a non-None ACL on the first agent so sibling injection
        # is triggered.
        acl: dict[EntityId, PermissionSet] = {}
        with mock.patch(
            'academy.manager._run_agent_async',
            side_effect=_capture,
        ):
            async with manager.launch_batch() as batch:
                h1 = await batch.queue(
                    IdentityAgent,
                    config=RuntimeConfig(acl=acl),
                )
                h2 = await batch.queue(IdentityAgent)

        # Both agents should have launched
        assert len(captured_specs) == 2  # noqa: PLR2004

        spec_a = captured_specs[0]
        spec_b = captured_specs[1]

        agent_id_a = spec_a.registration.agent_id  # noqa: F841
        agent_id_b = spec_b.registration.agent_id

        # Agent A's ACL should have agent B injected with PING|ACTION|CANCEL
        assert spec_a.config.acl is not None
        assert agent_id_b in spec_a.config.acl
        sibling_a_entry = spec_a.config.acl[agent_id_b]
        assert Permission.PING in sibling_a_entry.flags
        assert Permission.ACTION in sibling_a_entry.flags
        assert Permission.CANCEL in sibling_a_entry.flags
        assert Permission.SHUTDOWN not in sibling_a_entry.flags

        # Agent B had acl=None (no config), so no sibling or self-injection
        # should have happened — launch() only injects when acl is non-None.
        assert spec_b.config.acl is None

        # Cleanup
        await manager.shutdown(h1)
        await manager.shutdown(h2)


@pytest.mark.asyncio
async def test_manager_batch_no_sibling_inject_when_acl_none(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """No sibling injection when agents have acl=None."""
    captured_specs: list[Any] = []

    original_run = _run_agent_async

    async def _capture(spec: Any) -> None:
        captured_specs.append(spec)
        await original_run(spec)

    async with Manager(exchange_client) as manager:
        with mock.patch(
            'academy.manager._run_agent_async',
            side_effect=_capture,
        ):
            async with manager.launch_batch() as batch:
                h1 = await batch.queue(IdentityAgent)  # config=None
                h2 = await batch.queue(IdentityAgent)  # config=None

        assert len(captured_specs) == 2  # noqa: PLR2004

        # Neither agent had a non-None ACL at queue time, so no sibling
        # injection should have happened.  config.acl is None (fully open).
        spec_a = captured_specs[0]
        spec_b = captured_specs[1]

        # The manager's own launch() injection only fires when acl is
        # non-None, so acl should remain None.
        assert spec_a.config.acl is None
        assert spec_b.config.acl is None

        await manager.shutdown(h1)
        await manager.shutdown(h2)


@pytest.mark.asyncio
async def test_manager_batch_no_overwrite_existing_sibling_entry(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """Caller's existing sibling entry is preserved, not overwritten."""
    captured_specs: list[Any] = []

    original_run = _run_agent_async

    async def _capture(spec: Any) -> None:
        captured_specs.append(spec)
        await original_run(spec)

    async with Manager(exchange_client) as manager:
        # Pre-register so we know agent_ids ahead of time.
        regs = await manager.register_agents(
            [(IdentityAgent, None), (IdentityAgent, None)],
        )
        _, reg_b = regs

        # Agent A's ACL already has agent B with PING only — the batch
        # sibling injection must preserve this and not add ACTION|CANCEL.
        acl_a: dict[EntityId, PermissionSet] = {
            reg_b.agent_id: PermissionSet(flags=Permission.PING),
        }

        # Mock register_agents on the exchange client so the batch
        # returns our known registrations (same agent_ids).
        with (
            mock.patch(
                'academy.manager._run_agent_async',
                side_effect=_capture,
            ),
            mock.patch.object(
                manager.exchange_client,
                'register_agents',
                return_value=regs,
            ),
        ):
            async with manager.launch_batch() as batch:
                h1 = await batch.queue(
                    IdentityAgent,
                    config=RuntimeConfig(acl=acl_a),
                )
                h2 = await batch.queue(IdentityAgent)

        assert len(captured_specs) == 2  # noqa: PLR2004

        spec_a = captured_specs[0]
        assert spec_a.config.acl is not None

        # Agent B's entry should still have only PING (not overwritten
        # with PING|ACTION|CANCEL by the sibling injection logic).
        assert reg_b.agent_id in spec_a.config.acl
        entry = spec_a.config.acl[reg_b.agent_id]
        assert entry.flags == Permission.PING

        await manager.shutdown(h1)
        await manager.shutdown(h2)


@pytest.mark.asyncio
async def test_manager_acl_cancel_permitted(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """With CANCEL flag present, task cancellation exercises the full path.

    CancelRequest path end-to-end: handle.action() sends CancelRequest, the
    runtime's _check_acl approves it, and the agent cancels the action.
    """
    async with Manager(exchange_client) as manager:
        acl = {
            manager.user_id: PermissionSet(
                flags=Permission.PING
                | Permission.ACTION
                | Permission.CANCEL
                | Permission.SHUTDOWN,
            ),
        }
        handle = await manager.launch(
            SleepAgent,
            args=(TEST_SLEEP_INTERVAL,),
            config=RuntimeConfig(acl=acl),
        )

        # Start a long sleep action in the background.
        fut = asyncio.ensure_future(handle.sleep(TEST_WAIT_TIMEOUT))

        # Give the action time to start executing inside the agent.
        await asyncio.sleep(5 * TEST_SLEEP_INTERVAL)

        # Cancel the asyncio task — handle.action()'s except-CancelledError
        # block sends CancelRequest to the agent; CANCEL flag permits it.
        fut.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fut

        # Agent is still alive and responsive after the cancel.
        await handle.ping()


@pytest.mark.asyncio
async def test_manager_batch_injects_both_siblings_when_both_acl_set(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """When both agents have non-None ACLs, each gets the other injected.

    The single-direction case (only A has an ACL) is covered by
    test_manager_batch_injects_sibling_entries.  This test exercises the
    symmetric path: A→B and B→A both happen when both ACLs are non-None.
    """
    captured_specs: list[Any] = []

    original_run = _run_agent_async

    async def _capture(spec: Any) -> None:
        captured_specs.append(spec)
        await original_run(spec)

    async with Manager(exchange_client) as manager:
        # Both agents have non-None (empty) ACLs so sibling injection fires
        # in both directions.
        acl_a: dict[EntityId, PermissionSet] = {}
        acl_b: dict[EntityId, PermissionSet] = {}
        with mock.patch(
            'academy.manager._run_agent_async',
            side_effect=_capture,
        ):
            async with manager.launch_batch() as batch:
                h1 = await batch.queue(
                    IdentityAgent,
                    config=RuntimeConfig(acl=acl_a),
                )
                h2 = await batch.queue(
                    IdentityAgent,
                    config=RuntimeConfig(acl=acl_b),
                )

        assert len(captured_specs) == 2  # noqa: PLR2004

        spec_a = captured_specs[0]
        spec_b = captured_specs[1]
        agent_id_a = spec_a.registration.agent_id
        agent_id_b = spec_b.registration.agent_id

        # A's ACL must contain B with PING|ACTION|CANCEL.
        assert spec_a.config.acl is not None
        assert agent_id_b in spec_a.config.acl
        entry_a = spec_a.config.acl[agent_id_b]
        assert Permission.PING in entry_a.flags
        assert Permission.ACTION in entry_a.flags
        assert Permission.CANCEL in entry_a.flags
        assert Permission.SHUTDOWN not in entry_a.flags

        # B's ACL must contain A with PING|ACTION|CANCEL.
        assert spec_b.config.acl is not None
        assert agent_id_a in spec_b.config.acl
        entry_b = spec_b.config.acl[agent_id_a]
        assert Permission.PING in entry_b.flags
        assert Permission.ACTION in entry_b.flags
        assert Permission.CANCEL in entry_b.flags
        assert Permission.SHUTDOWN not in entry_b.flags

        await manager.shutdown(h1)
        await manager.shutdown(h2)


@pytest.mark.asyncio
async def test_manager_acl_thread_pool_executor(
    exchange_client: UserExchangeClient[LocalExchangeTransport],
) -> None:
    """ACL flows correctly through the thread-pool (non-event-loop) path."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        async with Manager(exchange_client, executors=pool) as manager:
            acl = {
                manager.user_id: PermissionSet(
                    flags=Permission.PING
                    | Permission.ACTION
                    | Permission.SHUTDOWN,
                ),
            }
            handle = await manager.launch(
                IdentityAgent,
                config=RuntimeConfig(acl=acl),
            )

            # Manager can ping and call actions (permitted).
            await handle.ping()
            result = await handle.identity('hello')
            assert result == 'hello'

            # A stranger (no ACL entry) is blocked.
            async with (
                await exchange_client.factory().create_user_client()
            ) as stranger:
                token = exchange_context.set(stranger)
                try:
                    stranger_handle: Handle[IdentityAgent] = Handle(
                        handle.agent_id,
                    )
                    with pytest.raises(ForbiddenError):
                        await stranger_handle.ping()
                finally:
                    exchange_context.reset(token)
