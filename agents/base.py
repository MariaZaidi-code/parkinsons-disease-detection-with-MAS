"""Core MAS primitives: messages, agents, and the message bus."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Message:
    sender: str
    receiver: str
    msg_type: str
    payload: Any = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class Agent:
    """Base agent. Subclasses override :meth:`handle`."""

    def __init__(self, name: str, bus: "MessageBus | None" = None):
        self.name = name
        self.bus = bus

    def handle(self, message: Message) -> Any:
        raise NotImplementedError

    def send(self, receiver: str, msg_type: str, payload: Any = None):
        if self.bus is None:
            raise RuntimeError(f"Agent {self.name} has no bus attached")
        return self.bus.send(Message(self.name, receiver, msg_type, payload))


class MessageBus:
    """Synchronous in-process message bus routing messages between agents."""

    def __init__(self):
        self.agents: dict[str, Agent] = {}
        self.history: list[Message] = []

    def register(self, agent: Agent) -> Agent:
        agent.bus = self
        self.agents[agent.name] = agent
        return agent

    def send(self, message: Message):
        self.history.append(message)
        agent = self.agents.get(message.receiver)
        if agent is None:
            raise KeyError(f"No agent registered as '{message.receiver}'")
        return agent.handle(message)

    def broadcast(self, sender: str, msg_type: str, payload: Any = None):
        return {
            name: self.send(Message(sender, name, msg_type, payload))
            for name in self.agents
            if name != sender
        }
