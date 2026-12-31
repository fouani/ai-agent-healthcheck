"""Optional diagnostics for OpenAI-Compatible."""
from .base import JsonProviderAdapter

class OpenAICompatibleAdapter(JsonProviderAdapter):
    config_prefix = "openai_compat"

    def __init__(self, config, gate):
        super().__init__("OpenAI-Compatible", config, gate)
