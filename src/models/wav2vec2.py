
"""CREMA-D speaker-independent classifier from Jihane's notebook."""

import numpy as np
import torch

from numpy.core.multiarray import scalar
from .torch_adapter import TorchAdapter
from .speech_preprocessing import emotion_input


class Adapter(TorchAdapter):

    def load(self):

        if self.loaded:
            return

        from transformers import (
            Wav2Vec2Config,
            Wav2Vec2ForSequenceClassification
        )

        # Secure loading of NumPy checkpoint metadata
        safe_types = [
            (scalar, "numpy._core.multiarray.scalar"),
            (scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype(np.float16)),
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
            type(np.dtype(np.int32)),
            type(np.dtype(np.int64)),
            type(np.dtype(np.bool_))
        ]

        with torch.serialization.safe_globals(safe_types):
            ckpt = self.checkpoint()

        # Validate emotion labels
        self.labels = ckpt["labels"]

        expected_labels = [
            "angry",
            "disgust",
            "fear",
            "happy",
            "neutral",
            "sad"
        ]

        if self.labels != expected_labels:
            raise ValueError("Unexpected CREMA-D class order")

        # Load model configuration
        cfg = Wav2Vec2Config.from_pretrained(
            self.config["backbone_config"],
            local_files_only=True
        )

        cfg.num_labels = len(self.labels)
        cfg.problem_type = "single_label_classification"

        # Rebuild trained architecture
        self.model = Wav2Vec2ForSequenceClassification(cfg)

        # Load trained weights
        self.model.load_state_dict(
            ckpt["model_state_dict"],
            strict=True
        )

        self.finish_load()

    def predict(self, segments, language):

        valid = [
            i for i, s in enumerate(segments)
            if len(s["samples"]) >= 8000
        ]

        rows = [
            self.row(
                s,
                status="skipped",
                reason="too_short"
            )
            for s in segments
        ]

        if valid:

            with torch.inference_mode():

                inputs = self.tensor([
                    emotion_input(segments[i]["samples"])
                    for i in valid
                ])

                scores = (
                    self.model(inputs)
                    .logits
                    .softmax(-1)
                    .cpu()
                    .tolist()
                )

            for i, p in zip(valid, scores):

                rows[i] = self.row(
                    segments[i],
                    scores=dict(zip(self.labels, p))
                )

        return rows
