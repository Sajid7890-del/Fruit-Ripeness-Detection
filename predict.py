"""
predict.py
-----------
Loads the trained model once (cached by Streamlit) and exposes a single
`predict_image` function used by app.py for both file-upload and webcam
prediction flows.

The model outputs a combined "Fruit_Ripeness" class (e.g. "Mango_Ripe").
This module splits that back into separate `fruit` and `ripeness` fields,
and also returns a full confidence breakdown for the charts on the
dashboard.
"""

import os
import json
import numpy as np

from utils.preprocessing import preprocess_for_model, basic_quality_check, InvalidImageError

MODEL_PATH = os.path.join("models", "fruit_ripeness_model.h5")
CLASS_INDEX_PATH = os.path.join("models", "class_indices.json")

RIPENESS_LEVELS = ["Unripe", "Ripe", "Overripe"]
FRUIT_TYPES = ["Banana", "Mango", "Apple", "Orange", "Tomato"]


def _load_class_names():
    """Load class name -> index mapping saved during training, inverted to index -> name."""
    if os.path.exists(CLASS_INDEX_PATH):
        with open(CLASS_INDEX_PATH) as f:
            class_indices = json.load(f)
        return {v: k for k, v in class_indices.items()}
    # Fallback: deterministic ordering if no trained mapping exists yet
    combined = [f"{fr}_{rp}" for fr in FRUIT_TYPES for rp in RIPENESS_LEVELS]
    return {i: name for i, name in enumerate(sorted(combined))}


class RipenessPredictor:
    """
    Thin wrapper around the Keras model. Instantiated once per Streamlit
    session via @st.cache_resource in app.py.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.index_to_class = _load_class_names()
        self.model = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path)
        else:
            self.model = None  # Demo mode: no trained model present yet

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, image_array: np.ndarray) -> dict:
        """
        Run inference on a single RGB numpy image array.
        Returns a dict: {fruit, ripeness, confidence, class_probs}
        """
        ok, message = basic_quality_check(image_array)
        if not ok:
            raise InvalidImageError(message)

        batch = preprocess_for_model(image_array)

        if self.model is None:
            # Demo-mode fallback so the UI is fully explorable before training
            return self._demo_predict()

        preds = self.model.predict(batch, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        combined_label = self.index_to_class.get(top_idx, "Unknown_Unknown")
        fruit, _, ripeness = combined_label.partition("_")
        confidence = float(preds[top_idx]) * 100

        class_probs = {
            self.index_to_class.get(i, f"class_{i}"): float(p) * 100
            for i, p in enumerate(preds)
        }
        return {
            "fruit": fruit,
            "ripeness": ripeness,
            "confidence": confidence,
            "class_probs": class_probs,
        }

    @staticmethod
    def _demo_predict() -> dict:
        """
        Used only when fruit_ripeness_model.h5 has not been trained yet, so the
        rest of the dashboard (history, PDF export, charts) remains testable.
        """
        import random
        fruit = random.choice(FRUIT_TYPES)
        ripeness = random.choice(RIPENESS_LEVELS)
        confidence = round(random.uniform(78, 99), 2)
        class_probs = {f"{fruit}_{r}": (confidence if r == ripeness else round((100 - confidence) / 2, 2))
                       for r in RIPENESS_LEVELS}
        return {"fruit": fruit, "ripeness": ripeness, "confidence": confidence, "class_probs": class_probs}
