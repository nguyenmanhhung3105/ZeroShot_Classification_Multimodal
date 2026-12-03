"""Demo-only modality controls over the existing fixed v3 prompt head."""

import numpy as np

from .zero_demo import FrozenPromptHead


class DemoPromptHead(FrozenPromptHead):
    demo_modality = "image_title"

    def predict(self, v, t, task="6way"):
        result = super().predict(v, t, task)
        if self.demo_modality == "image_title":
            return result
        if self.demo_modality not in {"image", "title"}:
            raise ValueError("Unsupported modality")
        index = 0 if self.demo_modality == "image" else 1
        result["alpha"] = np.tile([1, 0, 0] if index == 0 else [0, 1, 0], (len(v), 1))
        result["logits"] = result["branches"][:, index]
        return result
