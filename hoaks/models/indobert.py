"""IndoBERT fine-tuning — the main model.

Wraps HuggingFace Trainer. Two knobs matter for the imbalanced-data story:
  * class_weight  -> weighted cross-entropy (simple, strong baseline)
  * focal_loss    -> replicate the prior-work claim that focal loss helps

Heavy deps (torch, transformers) are imported lazily so the rest of the package
(and the Django API's mock mode) works without a GPU environment installed.
Train this on Colab/Kaggle; it is not meant to run on a laptop CPU.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_name: str = "indobenchmark/indobert-base-p2"
    max_length: int = 256
    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 16
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    output_dir: str = "models/indobert-hoaks"


def _focal_loss(logits, labels, gamma: float, weight=None):
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, labels, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def train(train_df, val_df, cfg: TrainConfig | None = None):
    """Fine-tune IndoBERT. Returns the path to the saved model.

    train_df / val_df need columns: text, label.
    """
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    from hoaks.eval.metrics import compute_metrics

    cfg = cfg or TrainConfig()
    tok = AutoTokenizer.from_pretrained(cfg.model_name)

    def _tok(batch):
        return tok(batch["text"], truncation=True, max_length=cfg.max_length)

    ds_train = Dataset.from_pandas(train_df[["text", "label"]]).map(_tok, batched=True)
    ds_val = Dataset.from_pandas(val_df[["text", "label"]]).map(_tok, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2)

    # class weights from training distribution (inverse frequency)
    counts = np.bincount(train_df["label"], minlength=2)
    weights = torch.tensor((counts.sum() / (2 * counts)).astype("float32"))

    class _WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            w = weights.to(outputs.logits.device)
            if cfg.use_focal_loss:
                loss = _focal_loss(outputs.logits, labels, cfg.focal_gamma, w)
            else:
                loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    def _metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        scores = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        return compute_metrics(labels, preds, scores)

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
    )
    trainer = _WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tok),  # dynamic padding; avoids deprecated tokenizer= arg
        compute_metrics=_metrics,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)
    return cfg.output_dir


class IndoBertClassifier:
    """Inference wrapper loaded once and reused (e.g. by the Django API)."""

    def __init__(self, model_dir: str, max_length: int = 256, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_dir).eval().to(self.device)
        )
        self.max_length = max_length

    def predict_proba(self, text: str) -> float:
        """Return P(hoaks) for a single text."""
        enc = self.tok(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits
        return float(self._torch.softmax(logits, dim=-1)[0, 1])
