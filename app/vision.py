"""Train and run the optional civic image multi-task CNN.

The model has separate authenticity and severity heads. It is deliberately
review-only: a CNN score never approves a complaint or awards community credits.
"""

from __future__ import annotations

import csv
import argparse
import json
import math
import random
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from app.config import DATA_DIR

VISION_DIR = DATA_DIR / "vision"
MODEL_PATH = VISION_DIR / "civic_cnn.pt"
METRICS_PATH = VISION_DIR / "metrics.json"
LOG_PATH = VISION_DIR / "training_log.csv"
MANIFEST_PATH = VISION_DIR / "manifest.csv"
IMAGE_SIZE = 128
AUTHENTICITY_CLASSES = ("authentic", "suspicious")
SEVERITY_CLASSES = ("low", "medium", "high", "critical")
AUTH_ALIASES = {
    "real": "authentic", "genuine": "authentic", "authentic": "authentic",
    "fake": "suspicious", "ai_generated": "suspicious", "generated": "suspicious",
    "synthetic": "suspicious", "manipulated": "suspicious", "edited": "suspicious",
}
PRIORITY_BY_SEVERITY = {label: label.title() for label in SEVERITY_CLASSES}
CONFIDENCE_THRESHOLD = 0.75


def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Install PyTorch to train or run the civic image CNN.") from exc
    return torch, nn, DataLoader, Dataset


def _architecture():
    torch, nn, _, _ = _torch()

    class CivicCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blocks = []
            in_channels = 3
            for out_channels in (32, 64, 128, 192):
                blocks.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ])
                in_channels = out_channels
            self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((1, 1)))
            self.shared = nn.Sequential(
                nn.Flatten(), nn.Linear(192, 128), nn.ReLU(inplace=True), nn.Dropout(0.30)
            )
            self.authenticity = nn.Linear(128, len(AUTHENTICITY_CLASSES))
            self.severity = nn.Linear(128, len(SEVERITY_CLASSES))

        def forward(self, images):
            shared = self.shared(self.features(images))
            return self.authenticity(shared), self.severity(shared)

    return CivicCNN


def _normalize_authenticity(label: str) -> str:
    return AUTH_ALIASES.get(label.strip().lower().replace(" ", "_"), "")


def _read_manifest(manifest_path: Path, image_size: int = IMAGE_SIZE):
    torch, _, _, Dataset = _torch()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Training manifest not found: {manifest_path}. For the automatic CIFAKE download, "
            "run: python -m app.vision --dataset cifake. For local photos, create a manifest.csv "
            "using data/vision/manifest.example.csv as the schema."
        )
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "split"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError("manifest.csv must contain image_path and split columns.")
        for line, raw in enumerate(reader, start=2):
            split = (raw.get("split") or "").strip().lower()
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Line {line}: split must be train, validation, or test.")
            raw_path = Path((raw.get("image_path") or "").strip())
            image_path = raw_path if raw_path.is_absolute() else manifest_path.parent / raw_path
            if not image_path.is_file():
                raise ValueError(f"Line {line}: image does not exist: {image_path}")
            raw_auth = (raw.get("authenticity") or "").strip()
            auth = _normalize_authenticity(raw_auth)
            severity = (raw.get("severity") or "").strip().lower()
            if severity in {"n/a", "na", "unknown", "none", "null"}:
                severity = ""
            if raw_auth and not auth:
                raise ValueError(f"Line {line}: unsupported authenticity label.")
            if severity and severity not in SEVERITY_CLASSES:
                raise ValueError(f"Line {line}: severity must be low, medium, high, or critical.")
            if not auth and not severity:
                raise ValueError(f"Line {line}: provide authenticity, severity, or both labels.")
            group_id = (raw.get("group_id") or "").strip()
            if not group_id:
                raise ValueError(f"Line {line}: group_id is required to prevent split leakage.")
            rows.append({"image_path": image_path, "split": split, "auth": auth, "severity": severity,
                         "group_id": group_id})
    if not rows:
        raise ValueError("The CNN training manifest is empty.")

    groups: dict[str, str] = {}
    for row in rows:
        previous = groups.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Group {row['group_id']!r} occurs in multiple splits; prevent image leakage.")

    class ImageRows(Dataset):
        def __init__(self, items: list[dict[str, Any]], training: bool) -> None:
            self.items = items
            self.training = training

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int):
            row = self.items[index]
            image = Image.open(row["image_path"]).convert("RGB")
            image = ImageOps.fit(image, (image_size, image_size), method=Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(__import__("numpy").asarray(image, dtype="float32").copy())
            pixels = pixels.permute(2, 0, 1).div_(255.0)
            auth = AUTHENTICITY_CLASSES.index(row["auth"]) if row["auth"] else -1
            severity = SEVERITY_CLASSES.index(row["severity"]) if row["severity"] else -1
            return pixels, torch.tensor(auth, dtype=torch.long), torch.tensor(severity, dtype=torch.long)

    return rows, ImageRows


def _read_cifake_dataset(image_size: int = 32):
    """Fetch CIFAKE from the public Hugging Face dataset repository and split it."""
    torch, _, _, Dataset = _torch()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the new dataset dependency first with: pip install -r requirements.txt") from exc

    repo_id = "dragonintelligence/CIFAKE-image-dataset"
    cache_dir = VISION_DIR / "huggingface_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = load_dataset(repo_id, cache_dir=str(cache_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch {repo_id} automatically. Check that PowerShell has internet access to huggingface.co. "
            f"Original download error: {exc}"
        ) from exc

    if "train" not in downloaded or "test" not in downloaded:
        raise ValueError(f"{repo_id} must provide train and test splits; found {list(downloaded.keys())}.")
    train_data = downloaded["train"]
    label_feature = train_data.features.get("label")
    label_names = getattr(label_feature, "names", None)
    if not label_names:
        raise ValueError(f"{repo_id} did not provide a labeled image column.")
    label_to_auth = {str(label).strip().lower(): ("suspicious" if str(label).strip().lower() == "fake" else "authentic")
                     for label in label_names}
    if set(label_to_auth) != {"fake", "real"}:
        raise ValueError(f"Unexpected CIFAKE classes: {label_names}.")

    train_val = train_data.train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
    dataset_splits = {
        "train": train_val["train"],
        "validation": train_val["test"],
        "test": downloaded["test"],
    }
    rows: list[dict[str, Any]] = []
    for split_name, split_data in dataset_splits.items():
        for index, label_id in enumerate(split_data["label"]):
            label = label_names[int(label_id)].strip().lower()
            rows.append({"split": split_name, "auth": label_to_auth[label], "severity": "",
                         "group_id": f"cifake:{split_name}:{index}",
                         "dataset_split": split_name, "dataset_index": index})

    class ImageRows(Dataset):
        def __init__(self, items: list[dict[str, Any]], training: bool) -> None:
            self.items = items
            self.training = training

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int):
            row = self.items[index]
            image = dataset_splits[row["dataset_split"]][row["dataset_index"]]["image"].convert("RGB")
            image = ImageOps.fit(image, (image_size, image_size), method=Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(__import__("numpy").asarray(image, dtype="float32").copy())
            pixels = pixels.permute(2, 0, 1).div_(255.0)
            auth = AUTHENTICITY_CLASSES.index(row["auth"])
            return pixels, torch.tensor(auth, dtype=torch.long), torch.tensor(-1, dtype=torch.long)

    return rows, ImageRows, repo_id


def _class_weights(rows: list[dict[str, Any]], field: str, classes: tuple[str, ...], device):
    torch, _, _, _ = _torch()
    counts = Counter(row[field] for row in rows if row[field])
    total = sum(counts.values())
    return torch.tensor([
        total / (len(classes) * counts[label]) if counts[label] else 0.0 for label in classes
    ], dtype=torch.float32, device=device)


def _task_metrics(rows: list[dict[str, Any]], predicted: list[int], field: str,
                  classes: tuple[str, ...]) -> dict[str, Any] | None:
    selected = [(row[field], pred) for row, pred in zip(rows, predicted) if row[field]]
    if not selected:
        return None
    labels = [classes.index(actual) for actual, _ in selected]
    preds = [pred for _, pred in selected]
    matrix = [[0 for _ in classes] for _ in classes]
    for actual, pred in zip(labels, preds):
        matrix[actual][pred] += 1
    class_scores = {}
    for index, name in enumerate(classes):
        tp = matrix[index][index]
        fp = sum(matrix[actual][index] for actual in range(len(classes)) if actual != index)
        fn = sum(matrix[index][pred] for pred in range(len(classes)) if pred != index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        class_scores[name] = {"precision": precision, "recall": recall,
                              "f1": (2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
                              "support": sum(matrix[index])}
    total = len(labels)
    return {
        "accuracy": sum(a == p for a, p in zip(labels, preds)) / total,
        "balanced_accuracy": sum(class_scores[name]["recall"] for name in classes) / len(classes),
        "samples": total,
        "classes": class_scores,
        "confusion_matrix": {"labels": list(classes), "counts": matrix},
    }


def train_model(*, manifest_path: Path | str | None = None, dataset_id: str | None = None,
                image_size: int | None = None, epochs: int = 20,
                batch_size: int = 32, learning_rate: float = 0.001) -> dict[str, Any]:
    """Train the supported task heads and report held-out test metrics."""
    torch, nn, DataLoader, _ = _torch()
    if dataset_id:
        if dataset_id != "cifake":
            raise ValueError("Supported automatic dataset is 'cifake'.")
        training_image_size = image_size or 32
        rows, ImageRows, dataset_source = _read_cifake_dataset(training_image_size)
    else:
        manifest = Path(manifest_path or MANIFEST_PATH).resolve()
        training_image_size = image_size or IMAGE_SIZE
        rows, ImageRows = _read_manifest(manifest, training_image_size)
        dataset_source = str(manifest)
    splits = {name: [row for row in rows if row["split"] == name]
              for name in ("train", "validation", "test")}
    if any(not values for values in splits.values()):
        raise ValueError("Provide separate non-empty train, validation, and test splits.")
    trained_heads = []
    for field, class_names in (("auth", AUTHENTICITY_CLASSES), ("severity", SEVERITY_CLASSES)):
        counts = {split: sum(bool(row[field]) for row in split_rows)
                  for split, split_rows in splits.items()}
        if any(counts.values()) and not all(counts.values()):
            raise ValueError(f"The {field} task must have labels in train, validation, and test.")
        if all(counts.values()):
            for split_name, split_rows in splits.items():
                present = {row[field] for row in split_rows if row[field]}
                missing = sorted(set(class_names) - present)
                if missing:
                    raise ValueError(f"The {field} {split_name} split is missing classes: {', '.join(missing)}.")
            trained_heads.append(field)
    if not trained_heads:
        raise ValueError("At least one task needs labeled train, validation, and test images.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    loaders = {
        "train": DataLoader(ImageRows(splits["train"], True), batch_size=batch_size, shuffle=True, num_workers=0),
        "validation": DataLoader(ImageRows(splits["validation"], False), batch_size=batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(ImageRows(splits["test"], False), batch_size=batch_size, shuffle=False, num_workers=0),
    }
    model = _architecture()().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    auth_weights = _class_weights(splits["train"], "auth", AUTHENTICITY_CLASSES, device)
    severity_weights = _class_weights(splits["train"], "severity", SEVERITY_CLASSES, device)
    history: list[dict[str, Any]] = []

    def run_epoch(loader, training: bool):
        model.train(training)
        weighted_loss = 0.0
        batches = 0
        auth_predictions: list[int] = []
        severity_predictions: list[int] = []
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for pixels, auth_y, severity_y in loader:
                pixels = pixels.to(device)
                auth_y = auth_y.to(device)
                severity_y = severity_y.to(device)
                auth_logits, severity_logits = model(pixels)
                losses = []
                if "auth" in trained_heads:
                    mask = auth_y >= 0
                    losses.append((nn.functional.cross_entropy(auth_logits[mask], auth_y[mask],
                                  weight=auth_weights, reduction="none").mean()) if mask.any() else auth_logits.sum() * 0)
                else:
                    losses.append(auth_logits.sum() * 0)
                if "severity" in trained_heads:
                    mask = severity_y >= 0
                    losses.append((nn.functional.cross_entropy(severity_logits[mask], severity_y[mask],
                                  weight=severity_weights, reduction="none").mean()) if mask.any() else severity_logits.sum() * 0)
                else:
                    losses.append(severity_logits.sum() * 0)
                loss = sum(losses)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                weighted_loss += float(loss.detach().cpu())
                batches += 1
                auth_predictions.extend(auth_logits.argmax(dim=1).detach().cpu().tolist())
                severity_predictions.extend(severity_logits.argmax(dim=1).detach().cpu().tolist())
        return weighted_loss / max(1, batches), auth_predictions, severity_predictions

    VISION_DIR.mkdir(parents=True, exist_ok=True)
    candidate_model_path = MODEL_PATH.with_name("civic_cnn.candidate.pt")
    best_loss = math.inf
    best_epoch = 0
    patience = 5
    stale_epochs = 0
    for epoch in range(1, max(1, epochs) + 1):
        train_loss, _, _ = run_epoch(loaders["train"], True)
        val_loss, val_auth, val_severity = run_epoch(loaders["validation"], False)
        scheduler.step(val_loss)
        row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
               "validation_auth_accuracy": _task_metrics(splits["validation"], val_auth, "auth", AUTHENTICITY_CLASSES),
               "validation_severity_accuracy": _task_metrics(splits["validation"], val_severity, "severity", SEVERITY_CLASSES),
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(
            f"Epoch {epoch}/{max(1, epochs)} - train loss {train_loss:.4f} - "
            f"validation loss {val_loss:.4f} - learning rate {optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "trained_heads": trained_heads,
                        "image_size": training_image_size, "authenticity_classes": AUTHENTICITY_CLASSES,
                        "severity_classes": SEVERITY_CLASSES}, candidate_model_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    checkpoint = torch.load(candidate_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test_loss, test_auth, test_severity = run_epoch(loaders["test"], False)
    trained_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    run_id = f"{trained_at}-{uuid.uuid4().hex[:8]}"
    checkpoint["run_id"] = run_id
    torch.save(checkpoint, candidate_model_path)
    report = {
        "model": "CivicAssist multi-task CNN (4 convolution blocks)",
        "run_id": run_id,
        "trained": True,
        "trained_heads": ["authenticity" if task == "auth" else "severity" for task in trained_heads],
        "image_size": training_image_size,
        "device": str(device),
        "dataset_source": dataset_source,
        "dataset_counts": {
            split: {"images": len(split_rows),
                    "authenticity": sum(bool(row["auth"]) for row in split_rows),
                    "severity": sum(bool(row["severity"]) for row in split_rows)}
            for split, split_rows in splits.items()
        },
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "early_stopping_patience": patience,
        "test_loss": test_loss,
        "test_metrics": {
            "authenticity": _task_metrics(splits["test"], test_auth, "auth", AUTHENTICITY_CLASSES),
            "severity": _task_metrics(splits["test"], test_severity, "severity", SEVERITY_CLASSES),
        },
        "history": history,
        "trained_at": trained_at,
        "human_review_required": True,
    }
    candidate_model_path.replace(MODEL_PATH)
    candidate_metrics_path = METRICS_PATH.with_name("metrics.candidate.json")
    candidate_metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    candidate_metrics_path.replace(METRICS_PATH)
    with LOG_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "validation_loss", "learning_rate"])
        writer.writeheader()
        for item in history:
            writer.writerow({key: item[key] for key in writer.fieldnames})
    return report


class CivicImageAssessor:
    """Lazy CNN loader used during complaint and proof uploads."""

    def __init__(self, model_path: Path | str = MODEL_PATH, metrics_path: Path | str = METRICS_PATH) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self._model = None
        self._checkpoint = None
        self._embedding_cache: dict[tuple[str, int], list[float]] = {}

    def _load(self) -> bool:
        if self._checkpoint is not None:
            return True
        if not self.model_path.is_file() or not self.metrics_path.is_file():
            return False
        torch, _, _, _ = _torch()
        try:
            metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not metrics.get("trained"):
            return False
        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
        if not checkpoint.get("run_id") or checkpoint.get("run_id") != metrics.get("run_id"):
            return False
        model = _architecture()()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self._model, self._checkpoint = model, checkpoint
        return True

    def duplicate_embedding(self, image_path: str | Path | None) -> list[float] | None:
        """Return a normalized CNN feature vector for conservative image matching."""
        if not image_path:
            return None
        raw_path = str(image_path).strip()
        if raw_path.startswith(("http://", "https://")):
            return None
        path = Path(raw_path)
        if not path.is_file() or not self._load():
            return None

        try:
            cache_key = (str(path.resolve()), path.stat().st_mtime_ns)
            cached = self._embedding_cache.get(cache_key)
            if cached is not None:
                return cached

            torch, _, _, _ = _torch()
            import numpy as np

            image = Image.open(path).convert("RGB")
            image = ImageOps.fit(
                image,
                (int(self._checkpoint.get("image_size", IMAGE_SIZE)),) * 2,
                method=Image.Resampling.BILINEAR,
            )
            tensor = torch.from_numpy(np.asarray(image, dtype="float32").copy())
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)
            with torch.no_grad():
                features = self._model.features(tensor).flatten(1)
                features = torch.nn.functional.normalize(features, p=2, dim=1)
            result = features[0].cpu().tolist()
            self._embedding_cache[cache_key] = result
            return result
        except Exception:
            return None

    def status(self) -> dict[str, Any]:
        trained = self._load()
        metrics = None
        if self.metrics_path.is_file():
            try:
                metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metrics = None
        if not trained:
            metrics = None
        return {
            "trained": trained,
            "status": "ready" if trained else "not_trained",
            "model": metrics.get("model") if metrics else "CivicAssist multi-task CNN",
            "trained_heads": (metrics or {}).get("trained_heads", []),
            "metrics": (metrics or {}).get("test_metrics"),
            "dataset_counts": (metrics or {}).get("dataset_counts"),
            "epochs_completed": (metrics or {}).get("epochs_completed"),
            "best_epoch": (metrics or {}).get("best_epoch"),
            "trained_at": (metrics or {}).get("trained_at"),
            "test_loss": (metrics or {}).get("test_loss"),
            "history": (metrics or {}).get("history", []),
            "message": "No trained CNN checkpoint yet. Add labeled data and run the training command." if not trained else
                       "Scores are advisory only and require human review.",
        }

    def assess(self, image_path: str | Path | None) -> dict[str, Any] | None:
        if not image_path:
            return None
        path = Path(image_path)
        result: dict[str, Any] = {"status": "not_assessed", "review_required": True,
                                  "authenticity": None, "severity": None}
        if not self._load():
            result["message"] = "CNN not trained; image is queued for human review."
            return result
        try:
            torch, _, _, _ = _torch()
            image = Image.open(path).convert("RGB")
            image = ImageOps.fit(image, (int(self._checkpoint.get("image_size", IMAGE_SIZE)),) * 2,
                                 method=Image.Resampling.BILINEAR)
            import numpy as np
            tensor = torch.from_numpy(np.asarray(image, dtype="float32").copy()).permute(2, 0, 1).unsqueeze(0).div_(255.0)
            with torch.no_grad():
                auth_logits, severity_logits = self._model(tensor)
            trained_heads = set(self._checkpoint.get("trained_heads", []))
            result["status"] = "assessed"
            if "auth" in trained_heads:
                probabilities = torch.softmax(auth_logits[0], dim=0).tolist()
                index = int(torch.argmax(auth_logits[0]))
                confidence = float(probabilities[index])
                raw_label = AUTHENTICITY_CLASSES[index]
                result["authenticity"] = {
                    "label": raw_label if confidence >= CONFIDENCE_THRESHOLD else "inconclusive",
                    "predicted_class": raw_label,
                    "verdict": ("plausible_authentic" if raw_label == "authentic" else "suspicious")
                               if confidence >= CONFIDENCE_THRESHOLD else "inconclusive",
                    "confidence": confidence,
                    "probabilities": {label: float(score) for label, score in zip(AUTHENTICITY_CLASSES, probabilities)},
                }
            if "severity" in trained_heads:
                probabilities = torch.softmax(severity_logits[0], dim=0).tolist()
                index = int(torch.argmax(severity_logits[0]))
                confidence = float(probabilities[index])
                raw_label = SEVERITY_CLASSES[index]
                result["severity"] = {
                    "label": raw_label if confidence >= CONFIDENCE_THRESHOLD else "inconclusive",
                    "predicted_class": raw_label,
                    "priority": PRIORITY_BY_SEVERITY[raw_label] if confidence >= CONFIDENCE_THRESHOLD else None,
                    "confidence": confidence,
                    "probabilities": {label: float(score) for label, score in zip(SEVERITY_CLASSES, probabilities)},
                }
            result["message"] = "Advisory image scores; municipal review remains required."
            result["model"] = "CivicAssist multi-task CNN"
            return result
        except Exception as exc:
            result["message"] = f"Image could not be assessed by CNN ({type(exc).__name__}); human review required."
            return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CivicAssist image CNN from CIFAKE or a labeled manifest.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=["cifake"], help="Download CIFAKE automatically from Hugging Face.")
    source.add_argument("--manifest", help="Train from a local labeled CSV instead.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    try:
        report = train_model(manifest_path=args.manifest or MANIFEST_PATH, dataset_id=args.dataset,
                             epochs=args.epochs,
                             batch_size=args.batch_size, learning_rate=args.learning_rate)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Training setup error: {exc}\n")
    print(json.dumps({
        "trained_heads": report["trained_heads"],
        "dataset_counts": report["dataset_counts"],
        "epochs_completed": report["epochs_completed"],
        "test_metrics": report["test_metrics"],
        "metrics_file": str(METRICS_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
