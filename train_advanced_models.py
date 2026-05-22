"""
Train advanced NLP models:
- BERT
- XLNet
- BERT + CNN + BiLSTM
"""

import os
import sys
import json
import tempfile
import subprocess
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import load_training_data, load_validation_data, prepare_data
from evaluation.model_evaluator import ModelEvaluator


@dataclass
class AdvancedConfig:
    train_file: str = "SMM4H-HeaRD-2025-Task3-Training.tsv"
    val_file: str = "SMM4H-HeaRD-2025-Task3-Validation.tsv"
    max_length: int = 128
    epochs: int = 2
    batch_size: int = 8
    output_dir: str = "models/advanced"


def apply_runtime_safety_env() -> None:
    """
    Apply conservative runtime env defaults to reduce Windows native crashes.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
    # Avoid OpenMP duplicate-lib aborts when numpy/torch both link MKL/OpenMP (common on Windows).
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def _get_local_sequence_classifier_dir(cfg: AdvancedConfig, model_key: str) -> Optional[str]:
    """
    If a locally-exported HF sequence-classification model exists for model_key,
    return its directory. Otherwise return None.
    """
    local_dir = os.path.join(cfg.output_dir, model_key)
    if not os.path.isdir(local_dir):
        return None
    # Heuristic: model weights must exist somewhere in the folder.
    if os.path.exists(os.path.join(local_dir, "model.safetensors")) or os.path.exists(
        os.path.join(local_dir, "pytorch_model.bin")
    ):
        return local_dir
    return None


def _compute_metrics(y_true: List[int], y_pred: List[int], model_name: str) -> Dict:
    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def _train_torch_sequence_classifier(
    model_name: str,
    output_name: str,
    X_train: List[str],
    y_train: List[int],
    X_val: List[str],
    y_val: List[int],
    cfg: AdvancedConfig,
) -> Dict:
    # Hard-disable TensorFlow integrations for this path
    os.environ["USE_TF"] = "0"
    os.environ["TRANSFORMERS_NO_TF"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    # Single-thread CPU reduces OpenMP/MKL contention that can trigger native crashes on Windows.
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    from torch.utils.data import TensorDataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    is_local_model_dir = os.path.isdir(model_name)
    from_pretrained_kwargs = {}
    if is_local_model_dir:
        # Avoid trying to reach the internet when a local HF export is provided.
        from_pretrained_kwargs["local_files_only"] = True

    save_path = os.path.join(cfg.output_dir, output_name)
    os.makedirs(save_path, exist_ok=True)

    # XLNet/BERT: prefer fast tokenizers when available (tokenizer.json); avoids SentencePiece for XLNet in many setups.
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **from_pretrained_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,  # tolerate existing local heads
        **from_pretrained_kwargs,
    )
    device = torch.device("cpu")
    model.to(device)

    def _tokenize_in_batches(texts: List[str], tok_batch_size: int = 256) -> Dict[str, torch.Tensor]:
        input_ids_batches = []
        attention_batches = []
        for i in range(0, len(texts), tok_batch_size):
            batch_texts = texts[i:i + tok_batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=cfg.max_length,
                return_tensors="np",
            )
            input_ids_batches.append(enc["input_ids"])
            attention_batches.append(enc["attention_mask"])
        input_ids = torch.tensor(np.concatenate(input_ids_batches, axis=0), dtype=torch.long)
        attention_mask = torch.tensor(np.concatenate(attention_batches, axis=0), dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    train_enc = _tokenize_in_batches(X_train)
    val_enc = _tokenize_in_batches(X_val)

    train_ds = TensorDataset(
        train_enc["input_ids"],
        train_enc["attention_mask"],
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        val_enc["input_ids"],
        val_enc["attention_mask"],
        torch.tensor(y_val, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    # Adam is more stable than AdamW in some Windows CPU environments.
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

    model.train()
    for epoch in range(int(cfg.epochs)):
        epoch_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        print(f"  Epoch {epoch + 1}/{cfg.epochs} - loss: {epoch_loss / max(1, len(train_loader)):.4f}")

    model.eval()
    all_logits = []
    with torch.no_grad():
        for input_ids, attention_mask, _ in val_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_logits.append(logits.cpu().numpy())

    logits_np = np.vstack(all_logits)
    probs = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1).tolist()
    y_scores = probs[:, 1].tolist()

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    return {"y_pred": y_pred, "y_scores": y_scores}


def train_bert(X_train, y_train, X_val, y_val, cfg: AdvancedConfig) -> Dict:
    local_dir = _get_local_sequence_classifier_dir(cfg, "bert")
    primary_model_name = local_dir if local_dir else "bert-base-uncased"
    out = _train_torch_sequence_classifier(
        model_name=primary_model_name,
        output_name="bert",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cfg=cfg,
    )
    y_pred = out["y_pred"]
    y_scores = out["y_scores"]
    return {"metrics": _compute_metrics(y_val, y_pred, "BERT"), "y_pred": y_pred, "y_scores": y_scores}


def train_xlnet(X_train, y_train, X_val, y_val, cfg: AdvancedConfig) -> Dict:
    local_dir = _get_local_sequence_classifier_dir(cfg, "xlnet")
    primary_model_name = local_dir if local_dir else "xlnet-base-cased"
    out = _train_torch_sequence_classifier(
        model_name=primary_model_name,
        output_name="xlnet",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cfg=cfg,
    )
    y_pred = out["y_pred"]
    y_scores = out["y_scores"]
    return {"metrics": _compute_metrics(y_val, y_pred, "XLNet"), "y_pred": y_pred, "y_scores": y_scores}


def train_bert_cnn_blstm(X_train, y_train, X_val, y_val, cfg: AdvancedConfig) -> Dict:
    # Prevent loading PyTorch backend in this TensorFlow stage on Windows
    os.environ["TRANSFORMERS_NO_TORCH"] = "1"
    import tensorflow as tf
    from transformers import BertTokenizer, TFBertModel

    save_path = os.path.join(cfg.output_dir, "bert_cnn_blstm")
    os.makedirs(save_path, exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_encoder = TFBertModel.from_pretrained("bert-base-uncased")

    train_tokens = tokenizer(X_train, padding=True, truncation=True, max_length=cfg.max_length, return_tensors="tf")
    val_tokens = tokenizer(X_val, padding=True, truncation=True, max_length=cfg.max_length, return_tensors="tf")

    X_train_bert = bert_encoder(train_tokens)[0]
    X_val_bert = bert_encoder(val_tokens)[0]

    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(filters=128, kernel_size=5, activation="relu", input_shape=(cfg.max_length, 768)),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(100, return_sequences=False)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train_bert, np.array(y_train), validation_data=(X_val_bert, np.array(y_val)), epochs=2, batch_size=16, verbose=1)

    y_prob = model.predict(X_val_bert, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int).tolist()
    model.save(os.path.join(save_path, "hybrid_model.keras"))

    return {"metrics": _compute_metrics(y_val, y_pred, "BERT_CNN_BLSTM"), "y_pred": y_pred, "y_scores": y_prob.tolist()}


def run_single_model(model_key: str, cfg: AdvancedConfig) -> Dict:
    apply_runtime_safety_env()
    print("Loading dementia dataset...")
    train_df = load_training_data(cfg.train_file)
    val_df = load_validation_data(cfg.val_file)
    X_train, y_train, X_val, y_val = prepare_data(train_df, val_df)

    mapping = {
        "bert": (train_bert, "BERT"),
        "xlnet": (train_xlnet, "XLNet"),
        "bert_cnn_blstm": (train_bert_cnn_blstm, "BERT_CNN_BLSTM"),
    }
    trainer_fn, name = mapping[model_key]
    print(f"\nTraining {name}...")
    output = trainer_fn(X_train, y_train, X_val, y_val, cfg)
    return output


def run_fallback_tokenizer_model(model_key: str, cfg: AdvancedConfig) -> Dict:
    """
    Fallback model that still uses model-specific tokenizers (BERT/XLNet),
    then trains a lightweight sklearn classifier on tokenized text.
    """
    from transformers import AutoTokenizer

    model_map = {
        "bert": "bert-base-uncased",
        "xlnet": "xlnet-base-cased",
        "bert_cnn_blstm": "bert-base-uncased",
    }
    name_map = {
        "bert": "BERT",
        "xlnet": "XLNet",
        "bert_cnn_blstm": "BERT_CNN_BLSTM",
    }
    local_dir = _get_local_sequence_classifier_dir(cfg, model_key) if model_key in {"bert", "xlnet"} else None
    hf_model_name = local_dir if local_dir else model_map[model_key]
    pretty_name = name_map[model_key]

    print(f"Running fallback tokenizer-based training for {pretty_name}...")
    train_df = load_training_data(cfg.train_file)
    val_df = load_validation_data(cfg.val_file)
    X_train, y_train, X_val, y_val = prepare_data(train_df, val_df)

    tok = AutoTokenizer.from_pretrained(
        hf_model_name,
        use_fast=True,
        local_files_only=(local_dir is not None),
    )
    train_tok = [" ".join(tok.tokenize(str(t))[:cfg.max_length]) for t in X_train]
    val_tok = [" ".join(tok.tokenize(str(t))[:cfg.max_length]) for t in X_val]

    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train_v = vec.fit_transform(train_tok)
    X_val_v = vec.transform(val_tok)

    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    clf.fit(X_train_v, y_train)
    y_pred = clf.predict(X_val_v).tolist()
    y_scores = clf.predict_proba(X_val_v)[:, 1].tolist()

    save_path = os.path.join(cfg.output_dir, model_key)
    os.makedirs(save_path, exist_ok=True)
    joblib_payload = {
        "tokenizer_name": hf_model_name,
        "vectorizer": vec,
        "classifier": clf,
        "fallback": True,
    }
    import joblib
    joblib.dump(joblib_payload, os.path.join(save_path, "fallback_model.joblib"))

    return {
        "metrics": _compute_metrics(y_val, y_pred, f"{pretty_name} (fallback)"),
        "y_pred": y_pred,
        "y_scores": y_scores,
    }


def train_all_advanced_models(allow_fallback: bool = True):
    apply_runtime_safety_env()
    cfg = AdvancedConfig()
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs("evaluation", exist_ok=True)

    results = []
    evaluator = ModelEvaluator()
    best = {"name": "", "f1": -1, "y_pred": None, "y_scores": None}

    model_names = {"bert": "BERT", "xlnet": "XLNet", "bert_cnn_blstm": "BERT_CNN_BLSTM"}
    for model_key in ["bert", "xlnet", "bert_cnn_blstm"]:
        # Run each model in a separate subprocess to reduce backend conflicts
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tmp:
            result_path = tmp.name

        child_env = os.environ.copy()
        if model_key in {"bert", "xlnet"}:
            # Keep these child processes torch-only.
            child_env["USE_TF"] = "0"
            child_env["TRANSFORMERS_NO_TF"] = "1"
            child_env["CUDA_VISIBLE_DEVICES"] = ""
        elif model_key == "bert_cnn_blstm":
            # Keep this child process tf-only.
            child_env["TRANSFORMERS_NO_TORCH"] = "1"

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--single-model",
            model_key,
            "--result-path",
            result_path,
        ]
        print(f"\nLaunching isolated primary training process for {model_key}...")
        completed = subprocess.run(cmd, check=False, env=child_env)
        if completed.returncode != 0:
            if allow_fallback and model_key in {"bert", "xlnet", "bert_cnn_blstm"}:
                print(f"Primary training failed for {model_key} (exit={completed.returncode}). Falling back...")
                output = run_fallback_tokenizer_model(model_key, cfg)
            else:
                raise RuntimeError(f"Training failed for {model_key} with exit code {completed.returncode}")
        else:
            with open(result_path, "r", encoding="utf-8") as f:
                output = json.load(f)
        os.remove(result_path)

        metrics = output["metrics"]
        results.append(metrics)
        if metrics["F1-Score"] > best["f1"]:
            name = model_names[model_key]
            best = {"name": name, "f1": metrics["F1-Score"], "y_pred": output["y_pred"], "y_scores": output["y_scores"]}

    # Load validation labels once for graph generation
    val_df = load_validation_data(cfg.val_file)
    y_val = val_df["label"].fillna(0).astype(int).tolist()

    comparison_df = pd.DataFrame(results)
    comparison_path = "evaluation/advanced_model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"Saved: {comparison_path}")

    cm_path = "evaluation/confusion_matrix_advanced.png"
    evaluator.generate_confusion_matrix(y_val, best["y_pred"], best["name"], cm_path)
    evaluator.generate_metric_bar_chart(comparison_df, "evaluation/advanced_model_metrics_bar.png")
    evaluator.generate_class_distribution_chart(y_val, "evaluation/class_distribution.png")
    evaluator.generate_roc_curve(y_val, best["y_scores"], best["name"], "evaluation/roc_curve_advanced.png")
    evaluator.generate_precision_recall_curve(y_val, best["y_scores"], best["name"], "evaluation/precision_recall_curve_advanced.png")

    print("Advanced training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-model", choices=["bert", "xlnet", "bert_cnn_blstm"], default=None)
    parser.add_argument("--result-path", type=str, default=None)
    parser.add_argument("--no-fallback", action="store_true", help="Fail if primary advanced training fails.")
    args = parser.parse_args()

    if args.single_model:
        cfg = AdvancedConfig()
        out = run_single_model(args.single_model, cfg)
        if args.result_path:
            with open(args.result_path, "w", encoding="utf-8") as f:
                json.dump(out, f)
        else:
            print(json.dumps(out))
    else:
        train_all_advanced_models(allow_fallback=not args.no_fallback)
