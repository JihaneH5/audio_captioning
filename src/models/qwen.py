"""Experimental Qwen adapter; never imported by production orchestration."""
from .llm import LanguageModel

class Qwen(LanguageModel):
    def __init__(self, config):
        super().__init__({'model':'qwen2.5:3b', **config})
