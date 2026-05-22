"""
Inference helpers for advanced models:
- BERT
- XLNet
- BERT + CNN + BiLSTM
"""

import os
from typing import Dict, Optional

import numpy as np
import joblib


class AdvancedModelManager:
    """Loads and serves predictions for optional advanced models."""

    def __init__(self, model_root: str = "models/advanced"):
        self.model_root = model_root
        self.bert = None
        self.xlnet = None
        self.hybrid = None

    @staticmethod
    def _prefer_fallback_first() -> bool:
        """
        Compatibility switch.
        Set ADVANCED_PRIMARY_FIRST=1 to force attempting primary models first on Windows.
        """
        if os.environ.get("ADVANCED_PRIMARY_FIRST", "").strip() == "1":
            return False
        return os.name == "nt"

    def load_models(self) -> Dict[str, bool]:
        statuses = {
            "bert": self._load_bert(),
            "xlnet": self._load_xlnet(),
            "bert_cnn_blstm": self._load_hybrid(),
        }
        return statuses

    def _load_bert(self) -> bool:
        path = os.path.join(self.model_root, "bert")
        fallback_path = os.path.join(path, "fallback_model.joblib")
        if not os.path.isdir(path) and not os.path.exists(fallback_path):
            return False
        has_primary_weights = any(
            os.path.exists(os.path.join(path, fname))
            for fname in ("model.safetensors", "pytorch_model.bin")
        )

        # If real HF weights exist, prefer the primary pipeline and only fall back on actual failure.
        if has_primary_weights:
            try:
                # Force torch-only to reduce Windows native-crash risk from TF-backed codepaths.
                os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
                os.environ.setdefault("USE_TF", "0")

                from transformers import pipeline

                self.bert = pipeline("text-classification", model=path, tokenizer=path)
                return True
            except Exception:
                if os.path.exists(fallback_path):
                    self.bert = joblib.load(fallback_path)
                    return True
                self.bert = None
                return False

        if os.path.exists(fallback_path) and self._prefer_fallback_first():
            self.bert = joblib.load(fallback_path)
            return True
        try:
            from transformers import pipeline

            self.bert = pipeline("text-classification", model=path, tokenizer=path)
            return True
        except Exception:
            if os.path.exists(fallback_path):
                self.bert = joblib.load(fallback_path)
                return True
            self.bert = None
            return False

    def _load_xlnet(self) -> bool:
        path = os.path.join(self.model_root, "xlnet")
        fallback_path = os.path.join(path, "fallback_model.joblib")
        if not os.path.isdir(path) and not os.path.exists(fallback_path):
            return False
        has_primary_weights = any(
            os.path.exists(os.path.join(path, fname))
            for fname in ("model.safetensors", "pytorch_model.bin")
        )

        # If real HF weights exist, prefer the primary pipeline and only fall back on actual failure.
        if has_primary_weights:
            try:
                # Force torch-only to reduce Windows native-crash risk from TF-backed codepaths.
                os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
                os.environ.setdefault("USE_TF", "0")

                from transformers import pipeline

                self.xlnet = pipeline("text-classification", model=path, tokenizer=path)
                return True
            except Exception:
                if os.path.exists(fallback_path):
                    self.xlnet = joblib.load(fallback_path)
                    return True
                self.xlnet = None
                return False

        if os.path.exists(fallback_path) and self._prefer_fallback_first():
            self.xlnet = joblib.load(fallback_path)
            return True
        try:
            from transformers import pipeline

            self.xlnet = pipeline("text-classification", model=path, tokenizer=path)
            return True
        except Exception:
            if os.path.exists(fallback_path):
                self.xlnet = joblib.load(fallback_path)
                return True
            self.xlnet = None
            return False

    def _load_hybrid(self) -> bool:
        hybrid_path = os.path.join(self.model_root, "bert_cnn_blstm", "hybrid_model.keras")
        fallback_path = os.path.join(self.model_root, "bert_cnn_blstm", "fallback_model.joblib")
        if not os.path.exists(hybrid_path) and not os.path.exists(fallback_path):
            return False
        # Only fallback trained (no Keras file): load it on every OS.
        if not os.path.exists(hybrid_path) and os.path.exists(fallback_path):
            self.hybrid = joblib.load(fallback_path)
            return True
        # On Windows, prefer sklearn fallback over TensorFlow (avoids native DLL crashes).
        if os.path.exists(fallback_path) and self._prefer_fallback_first():
            self.hybrid = joblib.load(fallback_path)
            return True
        try:
            import tensorflow as tf
            from transformers import BertTokenizer, TFBertModel

            tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            bert_encoder = TFBertModel.from_pretrained("bert-base-uncased")
            model = tf.keras.models.load_model(hybrid_path)
            self.hybrid = {
                "model": model,
                "tokenizer": tokenizer,
                "encoder": bert_encoder,
                "max_length": 128,
            }
            return True
        except Exception:
            if os.path.exists(fallback_path):
                self.hybrid = joblib.load(fallback_path)
                return True
            self.hybrid = None
            return False

    def predict(self, text: str, model_type: str) -> Optional[Dict]:
        model_type = (model_type or "").lower()

        if model_type == "bert" and self.bert is not None:
            return self._predict_transformer(text, self.bert)
        if model_type == "xlnet" and self.xlnet is not None:
            return self._predict_transformer(text, self.xlnet)
        if model_type == "bert_cnn_blstm" and self.hybrid is not None:
            return self._predict_hybrid(text)
        return None

    @staticmethod
    def _predict_transformer(text: str, classifier) -> Dict:
        if isinstance(classifier, dict) and classifier.get("fallback"):
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(classifier["tokenizer_name"], use_fast=True)
            vec = classifier["vectorizer"]
            clf = classifier["classifier"]
            tokenized = " ".join(tok.tokenize(str(text))[:128])
            x = vec.transform([tokenized])
            probs = clf.predict_proba(x)[0]
            pred = int(np.argmax(probs))
            dementia_prob = float(probs[1])
            non_dementia_prob = float(probs[0])
            prediction = "Dementia" if pred == 1 else "Non-Dementia"
            confidence = max(dementia_prob, non_dementia_prob)
            return {
                "prediction": prediction,
                "confidence": round(confidence * 100, 2),
                "probabilities": {
                    "Non-Dementia": round(non_dementia_prob * 100, 2),
                    "Dementia": round(dementia_prob * 100, 2),
                },
                "model_type": "fallback-tokenizer-classifier",
            }

        result = classifier(text, truncation=True, max_length=128)[0]
        label = str(result.get("label", "LABEL_0"))
        score = float(result.get("score", 0.0))

        is_dementia = label.endswith("1")
        dementia_prob = score if is_dementia else 1.0 - score
        non_dementia_prob = 1.0 - dementia_prob
        prediction = "Dementia" if dementia_prob >= non_dementia_prob else "Non-Dementia"
        confidence = max(dementia_prob, non_dementia_prob)

        return {
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "Non-Dementia": round(non_dementia_prob * 100, 2),
                "Dementia": round(dementia_prob * 100, 2),
            },
            "model_type": label,
        }

    def _predict_hybrid(self, text: str) -> Dict:
        if isinstance(self.hybrid, dict) and self.hybrid.get("fallback"):
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.hybrid["tokenizer_name"], use_fast=True)
            vec = self.hybrid["vectorizer"]
            clf = self.hybrid["classifier"]
            tokenized = " ".join(tok.tokenize(str(text))[:128])
            x = vec.transform([tokenized])
            probs = clf.predict_proba(x)[0]
            pred = int(np.argmax(probs))
            dementia_prob = float(probs[1])
            non_dementia_prob = float(probs[0])
            prediction = "Dementia" if pred == 1 else "Non-Dementia"
            confidence = max(dementia_prob, non_dementia_prob)

            return {
                "prediction": prediction,
                "confidence": round(confidence * 100, 2),
                "probabilities": {
                    "Non-Dementia": round(non_dementia_prob * 100, 2),
                    "Dementia": round(dementia_prob * 100, 2),
                },
                "model_type": "bert_cnn_blstm-fallback-tokenizer-classifier",
            }

        tokenizer = self.hybrid["tokenizer"]
        encoder = self.hybrid["encoder"]
        model = self.hybrid["model"]
        max_length = self.hybrid["max_length"]

        encoded = tokenizer(
            [text],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="tf",
        )
        bert_embeddings = encoder(encoded)[0]
        prob = float(model.predict(bert_embeddings, verbose=0)[0][0])
        dementia_prob = prob
        non_dementia_prob = 1.0 - prob
        prediction = "Dementia" if prob >= 0.5 else "Non-Dementia"
        confidence = max(prob, 1.0 - prob)

        return {
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "Non-Dementia": round(non_dementia_prob * 100, 2),
                "Dementia": round(dementia_prob * 100, 2),
            },
            "model_type": "bert_cnn_blstm",
        }
