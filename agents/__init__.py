"""Agentic Recovery Guardian modules for CareLoop."""

from dataclasses import dataclass, field


@dataclass
class AgentActivityEntry:
    """Transparent audit entry shown in the Recovery Agent Activity Feed."""

    entry_id: str
    timestamp: str
    agent_name: str
    action_title: str
    reasoning: str
    severity: str = "info"  # "urgent" | "warning" | "success" | "info"
    evidence: list[str] = field(default_factory=list)
