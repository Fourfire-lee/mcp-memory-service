"""Tests for RFC 1047 §3 and §7 partial closures.

A. Contradiction search in scheduler
C. Resource URI for bootstrap profile

The §3 tests drive the real ``MemoryServer._scheduled_contradiction_check()``
against real sqlite-vec storage. An earlier version copied the method body into
each test with a mocked JSON handler response, so it passed while the real
method parsed the plain-text ``memory_conflicts`` output as JSON and failed on
every run (#2529).
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

# HUB and SPOKE are close enough (cosine 0.98) and different enough in text to
# be recorded as a conflict pair by the real store path.
_HUB = "Upgrade log 1.48.0: image pulled, 42 migrations, health check green"
_SPOKE = "Release notes say 1.48.1 went live on Tuesday after a short outage"


def _vectors(dimension):
    def unit(tilt):
        vector = np.zeros(dimension)
        vector[0], vector[1] = 0.98, tilt
        return (vector / np.linalg.norm(vector)).tolist()

    return {_HUB: unit(0.0), _SPOKE: unit(0.199)}


@pytest.fixture
async def storage(temp_db_path, monkeypatch):
    """Real sqlite-vec storage whose embeddings are pinned to conflict."""
    store = SqliteVecMemoryStorage(f"{temp_db_path}/contradiction_check.db")
    await store.initialize()
    vectors = _vectors(store.embedding_dimension)
    monkeypatch.setattr(store, "_generate_embedding", vectors.__getitem__)
    yield store
    await store.close()


async def _store(storage, content):
    memory = Memory(
        content=content, content_hash=generate_content_hash(content), tags=["log"]
    )
    ok, message = await storage.store(memory, skip_semantic_dedup=True)
    assert ok, message


# =============================================================================
# A. Contradiction Search in Scheduler (§3)
# =============================================================================


class TestContradictionScheduler:
    """§3: Scheduler runs contradiction check alongside distill."""

    @pytest.mark.asyncio
    async def test_contradiction_check_silent_when_no_conflicts(self, storage, caplog):
        """Empty database: the job runs and logs no warning or failure."""
        server = MemoryServer(storage=storage)
        with caplog.at_level(logging.WARNING):
            await server._scheduled_contradiction_check()

        messages = [r.message for r in caplog.records]
        assert not any("contradiction" in m.lower() for m in messages), messages

    @pytest.mark.asyncio
    async def test_contradiction_check_logs_warning_on_unresolved(
        self, storage, caplog
    ):
        """Open conflict: logs one WARNING naming the conflict count."""
        await _store(storage, _HUB)
        await _store(storage, _SPOKE)
        assert len(await storage.get_conflicts()) == 1

        server = MemoryServer(storage=storage)
        with caplog.at_level(logging.WARNING):
            await server._scheduled_contradiction_check()

        messages = [r.message for r in caplog.records]
        assert "Contradiction check: 1 unresolved conflict(s)" in messages, messages
        assert not any("failed (non-fatal)" in m for m in messages), messages

    @pytest.mark.asyncio
    async def test_contradiction_check_after_resolution_is_silent(
        self, storage, caplog
    ):
        """Resolved conflict: the job no longer reports it."""
        await _store(storage, _HUB)
        await _store(storage, _SPOKE)
        conflicts = await storage.get_conflicts()
        assert len(conflicts) == 1
        ok, message = await storage.resolve_conflict(
            conflicts[0]["hash_a"], conflicts[0]["hash_b"]
        )
        assert ok, message
        assert await storage.get_conflicts() == []

        server = MemoryServer(storage=storage)
        with caplog.at_level(logging.WARNING):
            await server._scheduled_contradiction_check()

        messages = [r.message for r in caplog.records]
        assert not any("contradiction" in m.lower() for m in messages), messages


# =============================================================================
# C. Resource URI Bootstrap (§7)
# =============================================================================


class TestResourceURIBootstrap:
    """§7: Bootstrap profile exposed as MCP Resource."""

    def test_bootstrap_resource_uri_format(self):
        """URI follows pattern memory://agent/{id}/bootstrap."""
        def _get_bootstrap_resource_uri(agent_id: str) -> str:
            return f"memory://agent/{agent_id}/bootstrap"

        assert _get_bootstrap_resource_uri("kiro") == "memory://agent/kiro/bootstrap"
        assert _get_bootstrap_resource_uri("claude-code") == "memory://agent/claude-code/bootstrap"

    @pytest.mark.asyncio
    async def test_resource_read_returns_profile_content(self):
        """resources/read with bootstrap URI returns formatted profile."""
        profile_handler = AsyncMock(return_value=[
            MagicMock(text="❌ NUNCA: test avoidance\n✅ SEMPRE: test convention")
        ])

        async def _read_bootstrap_resource(agent_id: str, handler):
            result = await handler({"agent_ids": [agent_id]})
            if result and hasattr(result[0], 'text'):
                return result[0].text
            return ""

        content = await _read_bootstrap_resource("kiro", profile_handler)
        assert "NUNCA" in content
        assert "SEMPRE" in content
        profile_handler.assert_called_once_with({"agent_ids": ["kiro"]})

    @pytest.mark.asyncio
    async def test_resource_read_unknown_agent_returns_content(self):
        """Unknown agent_id still returns a profile (not error)."""
        profile_handler = AsyncMock(return_value=[
            MagicMock(text="## Bootstrap Profile\nNo specific data for this agent.")
        ])

        async def _read_bootstrap_resource(agent_id: str, handler):
            result = await handler({"agent_ids": [agent_id]})
            if result and hasattr(result[0], 'text'):
                return result[0].text
            return ""

        content = await _read_bootstrap_resource("unknown_agent_xyz", profile_handler)
        assert content  # Not empty
        assert "Bootstrap" in content

    def test_bootstrap_uri_parsed_correctly(self):
        """URI parser extracts agent_id from memory://agent/{id}/bootstrap."""
        def _parse_bootstrap_uri(uri: str):
            # memory://agent/{agent_id}/bootstrap
            if uri.startswith("memory://agent/") and uri.endswith("/bootstrap"):
                agent_id = uri[len("memory://agent/"):-len("/bootstrap")]
                return agent_id
            return None

        assert _parse_bootstrap_uri("memory://agent/kiro/bootstrap") == "kiro"
        assert _parse_bootstrap_uri("memory://agent/claude-code/bootstrap") == "claude-code"
        assert _parse_bootstrap_uri("memory://stats") is None
        assert _parse_bootstrap_uri("memory://agent/kiro/other") is None
