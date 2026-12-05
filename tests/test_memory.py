from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent_brain.long_term_memory import (
    command_add,
    command_query,
    command_set_status,
    command_supersede,
    command_verify,
)


class MemoryTest(unittest.TestCase):
    def test_add_query_supersede_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = dict(
                root=str(root),
                author_type="controller",
                agent_id="controller-001",
                source_thread="synthetic-thread",
                task_id="synthetic-task",
                status="active",
                confidence=0.9,
                valid_at=None,
                evidence_ref=["synthetic/evidence.json"],
                supersedes=[],
                scope=["module-a"],
            )
            command_add(
                argparse.Namespace(
                    **base,
                    memory_id="memory-001",
                    content="The interface contract is provisional.",
                )
            )
            command_add(
                argparse.Namespace(
                    **base,
                    memory_id="memory-002",
                    content="The interface contract is stable.",
                )
            )
            command_supersede(
                argparse.Namespace(
                    root=str(root),
                    old_memory_id="memory-001",
                    new_memory_id="memory-002",
                )
            )
            query = command_query(
                argparse.Namespace(
                    root=str(root), text="interface contract", limit=20
                )
            )
            self.assertEqual(query["count"], 2)
            statuses = {row["memory_id"]: row["status"] for row in query["memories"]}
            self.assertEqual(statuses["memory-001"], "superseded")
            self.assertEqual(statuses["memory-002"], "active")
            self.assertEqual(
                command_verify(argparse.Namespace(root=str(root)))["status"], "PASS"
            )

    def _add(self, root: Path, memory_id: str, status: str = "active") -> None:
        command_add(
            argparse.Namespace(
                root=str(root),
                memory_id=memory_id,
                author_type="controller",
                agent_id="controller-001",
                source_thread="synthetic-thread",
                task_id="synthetic-task",
                content=f"Synthetic fact {memory_id}.",
                status=status,
                confidence=0.8,
                valid_at=None,
                evidence_ref=[],
                supersedes=[],
                scope=["module-b"],
            )
        )

    def _set(self, root: Path, memory_id: str, status: str, reason: str = "review"):
        return command_set_status(
            argparse.Namespace(
                root=str(root), memory_id=memory_id, status=status, reason=reason
            )
        )

    def _memory(self, root: Path, memory_id: str) -> dict:
        rows = command_query(
            argparse.Namespace(root=str(root), text="synthetic", limit=20)
        )["memories"]
        return next(row for row in rows if row["memory_id"] == memory_id)

    def test_set_status_records_reason_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._add(root, "memory-010")
            event = self._set(root, "memory-010", "uncertain", "contradicted by test")
            self.assertEqual(event["event_type"], "MEMORY_STATUS_CHANGED")
            self.assertEqual(event["payload"]["previous_status"], "active")

            memory = self._memory(root, "memory-010")
            self.assertEqual(memory["status"], "uncertain")
            self.assertEqual(memory["status_reason"], "contradicted by test")
            self.assertIsNotNone(memory["status_changed_at"])

            self._set(root, "memory-010", "archived")
            self.assertEqual(self._memory(root, "memory-010")["status"], "archived")
            self.assertEqual(
                command_verify(argparse.Namespace(root=str(root)))["status"], "PASS"
            )

    def test_set_status_rejects_invalid_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._add(root, "memory-020")
            self._add(root, "memory-021")
            command_supersede(
                argparse.Namespace(
                    root=str(root),
                    old_memory_id="memory-020",
                    new_memory_id="memory-021",
                )
            )
            cases = [
                ("missing-memory", "archived", "review", "does not exist"),
                ("memory-021", "superseded", "review", "use supersede"),
                ("memory-021", "bogus", "review", "status must be"),
                ("memory-021", "active", "review", "already active"),
                ("memory-021", "rejected", "   ", "reason is required"),
                ("memory-020", "active", "review", "superseded memories"),
            ]
            for memory_id, status, reason, message in cases:
                with self.subTest(memory_id=memory_id, status=status):
                    with self.assertRaisesRegex(ValueError, message):
                        self._set(root, memory_id, status, reason)
            # Rejected attempts must not append events.
            self.assertEqual(
                command_verify(argparse.Namespace(root=str(root)))["event_count"], 3
            )


if __name__ == "__main__":
    unittest.main()
