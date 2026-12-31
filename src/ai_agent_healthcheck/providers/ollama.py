"""Optional diagnostics for Ollama."""
from .base import JsonProviderAdapter

class OllamaAdapter(JsonProviderAdapter):
    config_prefix = "ollama"
    inventory_path = "/api/tags"
    completion_path = "/api/generate"
    inventory_field = "models"
    model_field = "name"

    def __init__(self, config, gate):
        super().__init__("Ollama", config, gate)
