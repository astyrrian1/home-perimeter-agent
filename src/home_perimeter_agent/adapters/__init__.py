from .protocols import ActionSink, StateBackend, VoiceBackend
from .static_state import StaticStateBackend
from .voice_backends import NullVoiceBackend, WebhookVoiceBackend
from .webhook_sink import (
    CompositeActionSink,
    HomeAssistantActionSink,
    LogActionSink,
    WebhookActionSink,
)

__all__ = [
    "ActionSink",
    "CompositeActionSink",
    "HomeAssistantActionSink",
    "LogActionSink",
    "NullVoiceBackend",
    "StateBackend",
    "StaticStateBackend",
    "VoiceBackend",
    "WebhookActionSink",
    "WebhookVoiceBackend",
]
