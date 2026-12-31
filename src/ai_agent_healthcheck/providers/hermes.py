"""Optional diagnostics for Hermes Agent."""
from .base import JsonProviderAdapter

class HermesAgentProbe(JsonProviderAdapter):
    config_prefix = "hermes"
    health_path = "/health"
    inventory_path = None
    completion_path = None

    def __init__(self, config, gate):
        super().__init__("Hermes Agent", config, gate)
