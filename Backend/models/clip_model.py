from typing import Tuple

import torch
import torch.nn as nn
from transformers import CLIPVisionModel


class CLIPFakeDetector(nn.Module):
    """Binary AI-vs-Real image classifier built on openai/clip-vit-base-patch32."""

    def __init__(self):
        super().__init__()
        # Eager attention ensures self-attention weights are returned for XAI Attention Rollout
        self.clip = CLIPVisionModel.from_pretrained(
            "openai/clip-vit-base-patch32",
            attn_implementation="eager",
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.clip.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.clip(pixel_values=pixel_values)
        return self.classifier(outputs.pooler_output)

    def forward_with_attentions(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        outputs = self.clip(pixel_values=pixel_values, output_attentions=True)
        logits = self.classifier(outputs.pooler_output)
        return logits, outputs.attentions
