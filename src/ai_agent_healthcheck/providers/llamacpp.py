"""Optional diagnostics for llama.cpp."""
from .base import JsonProviderAdapter

class LlamaCppAdapter(JsonProviderAdapter):
    config_prefix = "llamacpp"
    health_path = "/health"
    completion_path = "/v1/completions"

    def __init__(self, config, gate):
        super().__init__("llama.cpp", config, gate)
