from __future__ import annotations

from enum import StrEnum


class Stage(StrEnum):
    ASSESS = "assess"
    PLAN = "plan"


STAGE_ORDER = [Stage.ASSESS, Stage.PLAN]


class RunStatus(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"  # waiting on a human decision
    COMPLETED = "completed"
    FAILED = "failed"


class Sensitivity(StrEnum):
    READ = "read"  # executes immediately
    SENSITIVE = "sensitive"  # parked for human approval


class ToolCallStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    BLOCKED = "blocked"
    PENDING_APPROVAL = "pending_approval"
    REJECTED = "rejected"


class ApprovalPolicy(StrEnum):
    HUMAN = "human"
    AUTO_APPROVE = "auto_approve"  # evaluation and demos only
    AUTO_REJECT = "auto_reject"  # dry runs


class Decision(StrEnum):
    PURCHASE = "purchase_order"
    TRANSFER = "transfer_order"
    COMBINED = "transfer_and_purchase"
    NO_ACTION = "no_action"
    ESCALATE = "escalate"


class RiskLevel(StrEnum):
    NONE = "none"
    LOW = "low"
    HIGH = "high"
    CRITICAL = "critical"
