"""Optional diagnostics for NVIDIA NIM."""
from .base import JsonProviderAdapter

class NVIDIANAdapter(JsonProviderAdapter):
    config_prefix = "nvidia_nim"

    def __init__(self, config, gate):
        super().__init__("NVIDIA NIM", config, gate)
