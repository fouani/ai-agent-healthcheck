"""Optional diagnostics for OpenUltron."""
from .base import JsonProviderAdapter

class OpenUltronProbe(JsonProviderAdapter):
    config_prefix = "openultron"
    health_path = "/health"
    inventory_path = None
    completion_path = None

    def __init__(self, config, gate):
        super().__init__("OpenUltron", config, gate)
