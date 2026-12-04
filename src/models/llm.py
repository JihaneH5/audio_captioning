
import json
import logging
import requests

from .base import ModelNotAvailable
from ..fusion.validation import validate_caption
from jsonschema import ValidationError

logger = logging.getLogger(__name__)


class LanguageModel:

    def __init__(self, config):
        self.config = config
        self.model = None
        self.tokenizer = None

    def load(self):

        if (
            self.config["backend"] == "transformers"
            and self.model is None
        ):
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM
            )

            path = self.config.get("local_path")

            if not path:
                raise ModelNotAvailable(
                    "LLM local_path is required"
                )

            self.tokenizer = AutoTokenizer.from_pretrained(
                path,
                local_files_only=True
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True
            ).eval()

    def predict(self, messages):

        cfg = self.config

        max_tokens = cfg.get("max_tokens", 384)

        # ==========================================
        # BACKEND 1: OLLAMA
        # ==========================================

        if cfg["backend"] == "ollama":

            url = cfg.get(
                "url",
                "http://localhost:11434"
            ).rstrip("/")

            payload = {
                "model": cfg.get("model", "llama3.1:8b"),
                "messages": messages,
                "stream": False,
                "format": "json",
                "keep_alive": cfg.get("keep_alive", "30m"),
                "options": {
                    "temperature": 0,

                    "num_ctx": cfg.get("context_length", 4096)
                }
            }

            if max_tokens is not None:
                payload['options']['num_predict'] = int(max_tokens)
            try:

                response = requests.post(
                    url + "/api/chat",
                    json=payload,
                    timeout=(
                        10,
                        float(cfg.get("timeout", 300))
                    )
                )

                response.raise_for_status()

                result = response.json()

                text = result["message"]["content"]


                logger.info("LLM generation completed model=%s", payload['model'])

            except requests.exceptions.Timeout as exc:

                raise RuntimeError(
                    "LLM generation exceeded the request timeout."
                ) from exc

            except requests.exceptions.ConnectionError as exc:

                raise ModelNotAvailable(
                    "Cannot connect to Ollama. "
                    "Verify that Ollama is running."
                ) from exc

            except requests.exceptions.RequestException as exc:

                raise RuntimeError(
                    f"Ollama HTTP request failed: {exc}"
                ) from exc

            except (KeyError, ValueError) as exc:

                raise RuntimeError(
                    "Unexpected response from Ollama."
                ) from exc

        # ==========================================
        # BACKEND 2: TRANSFORMERS
        # ==========================================

        elif cfg["backend"] == "transformers":

            import torch

            self.load()

            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            )

            inputs = inputs.to(self.model.device)

            with torch.inference_mode():

                result = self.model.generate(
                    inputs,
                    max_new_tokens=int(max_tokens or 500),
                    do_sample=False
                )

            text = self.tokenizer.decode(
                result[0, inputs.shape[-1]:],
                skip_special_tokens=True
            )

        else:

            raise ValueError("Unknown LLM backend")

        if cfg['backend'] == 'ollama' and result.get('done_reason') == 'length':
            logger.warning('LLM generation truncated at configured token limit')
            raise ValueError('LLM output was truncated')

        # JSON parsing and strict schema validation.

        try:

            parsed = json.loads(text)

        except json.JSONDecodeError as exc:

            raise ValueError(
                f"LLM returned invalid JSON: {exc}"
            ) from exc

        try:

            validated = validate_caption(parsed)

            logger.info("LLM caption validation successful")

            return validated

        except (ValidationError, ValueError, TypeError, KeyError) as exc:

            logger.warning("LLM schema rejected response validator=%s", getattr(exc, 'validator', type(exc).__name__))
            raise ValueError("LLM caption schema validation failed") from exc

    def health_check(self):

        if self.config["backend"] == "transformers":

            return {
                "status": (
                    "ready"
                    if self.model is not None
                    else "not_loaded"
                )
            }

        try:

            url = self.config.get(
                "url",
                "http://localhost:11434"
            ).rstrip("/")

            response = requests.get(
                url + "/api/tags",
                timeout=5
            )

            response.raise_for_status()

            names = [
                model["name"]
                for model in response.json()["models"]
            ]

            model_name = self.config.get(
                "model",
                "llama3.1:8b"
            )

            return {
                "status": (
                    "available"
                    if model_name in names
                    else "unavailable"
                )
            }

        except (
            requests.RequestException,
            KeyError,
            ValueError
        ):

            return {"status": "unavailable"}

    def unload(self):
        self.model = None
        self.tokenizer = None
