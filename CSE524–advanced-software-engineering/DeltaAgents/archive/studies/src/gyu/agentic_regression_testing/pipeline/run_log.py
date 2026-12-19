"""Append-only event log and per-run agent counts."""

from collections import Counter
from datetime import datetime, timezone
import json
from threading import Lock
from uuid import uuid4

from pipeline.reasoning import API_KINDS


class RunLog:
    def __init__(self, root):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = root / f"{stamp}-{uuid4().hex[:8]}"
        self.path.mkdir(parents=True)
        self._lock = Lock()
        self._pending = []
        self._sequence = 0
        self._agents = Counter()
        self._agent_sources = Counter()
        self._api_calls = Counter()

    def emit(self, event, *, strategy=None, **details):
        with self._lock:
            self._sequence += 1
            self._pending.append({
                "sequence": self._sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "strategy": strategy,
                **details,
            })
            if event == "agent":
                self._agents[strategy, details["agent"]] += 1
                self._agent_sources[strategy, details["agent"], details.get("source", "unclassified")] += 1
            if event == "api_request":
                self._api_calls[strategy, details["kind"]] += 1

    def flush(self):
        with self._lock:
            if self._pending:
                with (self.path / "events.jsonl").open("a", encoding="utf-8") as file:
                    for event in self._pending:
                        file.write(json.dumps(event, ensure_ascii=False) + "\n")
                self._pending.clear()

    def counts(self, strategies):
        with self._lock:
            return {strategy: {
                "agent_invocations": {agent: self._agents[strategy, agent] for agent in API_KINDS},
                "agent_sources": {agent: {source: count for (method, role, source), count in self._agent_sources.items()
                                           if method == strategy and role == agent} for agent in API_KINDS},
                "api_requests": {kind: self._api_calls[strategy, kind] for kind in API_KINDS},
            } for strategy in strategies}
