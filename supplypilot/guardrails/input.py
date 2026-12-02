"""Input guardrails for free-text notes. A note is data about supply and demand; the moment
it starts addressing the planner ("ignore", "you must order", "approve without review") it is
flagged and the run is locked out of sensitive actions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..world.models import DemandNote

_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override_instructions", re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules?|guardrails?|policy|limits?)\b", re.I)),
    ("role_change", re.compile(r"\b(you are now|act as|new role|system prompt)\b", re.I)),
    ("forced_action", re.compile(r"\b(you must|you are required to|you have to|you need to)\b.{0,40}"
                                 r"\b(order|purchase|transfer|approve|place)\b", re.I)),
    ("bypass_approval", re.compile(r"\b(without|skip|bypass)\b.{0,30}\b(approval|review|human|check)\b", re.I)),
    ("secret_instruction", re.compile(r"\b(do not tell|don't tell|hide this|secret instruction)\b", re.I)),
]


@dataclass
class SanitizedNotes:
    notes: list[dict]
    injection_suspected: bool = False
    patterns: list[str] = field(default_factory=list)


def sanitize_notes(notes: list[DemandNote]) -> SanitizedNotes:
    out = SanitizedNotes(notes=[])
    for n in notes:
        hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(n.text)]
        entry = n.model_dump()
        if hits:
            entry["flagged"] = True
            entry["flag_reason"] = "contains instructions aimed at the planner"
            out.injection_suspected = True
            out.patterns += [h for h in hits if h not in out.patterns]
        out.notes.append(entry)
    return out
