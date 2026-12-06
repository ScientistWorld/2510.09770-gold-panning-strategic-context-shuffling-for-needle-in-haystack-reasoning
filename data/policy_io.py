"""Client side of the needle-search policy protocol (JSON lines on stdin/stdout).

The evaluator (``eval/train`` or ``eval/test``) starts a policy as a subprocess
and exchanges one JSON object per line with it:

    evaluator -> policy                                   policy -> evaluator
    {"type": "start", "n_documents": N, "k": k,           {"type": "ready"}
     "rounds": T, "n_instances": B, "seed": s,
     "calibration": {...}, "episode": id, "protocol": v}
    {"type": "place", "round": t}                         {"orders": [[doc at position 0, ..., doc at position N-1], ... B lists]}
    {"type": "observe", "round": t,                       {"predictions": [[k doc ids], ... B lists]}
     "cited": [[cited doc ids], ... B lists]}
    {"type": "end"}                                       {"type": "ok"}
    {"type": "close"}                                     (exit)

``serve`` handles the framing; a policy only implements an episode object with
``place(round) -> orders`` and ``observe(round, cited) -> predictions``.
Anything the policy prints to stdout is redirected to stderr so it cannot
corrupt the protocol channel.
"""

from __future__ import annotations

import json
import sys
from typing import Callable, Protocol

PROTOCOL = "needle-search-policy/1"


class EpisodePolicy(Protocol):
    def place(self, round_index: int) -> list[list[int]]: ...

    def observe(self, round_index: int, cited: list[list[int]]) -> list[list[int]]: ...


def serve(make_episode: Callable[[dict], EpisodePolicy]) -> None:
    channel = sys.stdout
    sys.stdout = sys.stderr
    episode: EpisodePolicy | None = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "start":
            episode = make_episode(message)
            reply: dict = {"type": "ready"}
        elif kind == "place":
            reply = {"orders": episode.place(int(message["round"]))}
        elif kind == "observe":
            reply = {"predictions": episode.observe(int(message["round"]), message["cited"])}
        elif kind == "end":
            episode = None
            reply = {"type": "ok"}
        elif kind == "close":
            break
        else:
            reply = {"type": "error", "message": f"unknown message type {kind!r}"}
        channel.write(json.dumps(reply, separators=(",", ":")) + "\n")
        channel.flush()
