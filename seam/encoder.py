"""Encode JSON value descriptions and adapt them with attribute-wise negatives.

The model can be supplied as a local SentenceTransformer directory or a Hugging
Face model identifier. Raw features and descriptions are encoded in memory;
no stored embedding files are required.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import re

import numpy as np

PERSPECTIVES = ("CORE", "INDICATOR", "PATTERN", "DISTINCTION")
_TAG = re.compile(r"\[(CORE|INDICATOR|PATTERN|DISTINCTION)\]", re.IGNORECASE)
DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


def split_perspectives(text: str) -> dict[str, str]:
    """Split a value description into the four semantic sections."""
    text = str(text)
    matches = list(_TAG.finditer(text))
    sections = {name: "" for name in PERSPECTIVES}
    if not matches:
        sections["CORE"] = text.strip()
        return sections
    preamble = text[: matches[0].start()].strip()
    for index, match in enumerate(matches):
        name = match.group(1).upper()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[name] = (sections[name] + " " + text[match.end() : end].strip()).strip()
    if preamble:
        sections["CORE"] = (preamble + " " + sections["CORE"]).strip()
    return sections


def build_pair_texts(cache: dict, descriptions: dict) -> tuple[list[str], np.ndarray]:
    """Serialize sections in the same order as the cached value embeddings.

    ``descriptions`` maps each string in ``cache['keys']`` to one tagged text.
    Missing descriptions or mismatching view masks raise an error.
    """
    keys = np.asarray(cache["keys"]).tolist()
    valid = np.asarray(cache["perspective_valid"], dtype=bool)
    if valid.shape != (len(keys), 4):
        raise ValueError("perspective_valid should have shape (number_of_values, 4)")
    texts = []
    for key_index, key in enumerate(keys):
        key = str(key)
        if key not in descriptions:
            raise KeyError(f"Description key missing: {key}")
        sections = split_perspectives(descriptions[key])
        for view, name in enumerate(PERSPECTIVES):
            texts.append(f"[{name}] {sections[name]}")
            if bool(sections[name]) != bool(valid[key_index, view]):
                raise ValueError(f"Perspective validity mismatch for {key}/{name}")
    return texts, valid


def load_sentence_encoder(model_path: str | Path = DEFAULT_MODEL,
                          device: str = "cpu", *, revision: str | None = None,
                          local_files_only: bool | None = None):
    """Load a local encoder or an explicitly named Hugging Face model.

    Existing directories and ``Path`` arguments are treated as local models.
    A model identifier can download missing files unless ``local_files_only``
    is true. The default model uses the recorded revision. Local directories
    ignore the revision argument.
    """
    path = Path(model_path).expanduser()
    local = path.is_dir()
    looks_local = (isinstance(model_path, Path) or path.is_absolute()
                   or str(model_path).startswith((".", "~"))
                   or "\\" in str(model_path))
    if not local and looks_local:
        raise FileNotFoundError(f"Local encoder model directory is missing: {path}")
    if not str(model_path).strip():
        raise ValueError("A model directory or Hugging Face identifier is required")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("Install the encoder dependencies with pip install -e .") from exc
    if local_files_only is None:
        local_files_only = local
    options = {"device": str(device), "local_files_only": bool(local_files_only)}
    if not local:
        if revision is None and str(model_path) == DEFAULT_MODEL:
            revision = DEFAULT_MODEL_REVISION
        if revision is not None:
            options["revision"] = revision
    model = SentenceTransformer(str(path.resolve()) if local else str(model_path), **options)
    model.max_seq_length = 384
    if str(device).startswith("cuda"):
        transformer = model[0].auto_model
        if bool(getattr(transformer, "supports_gradient_checkpointing", False)):
            transformer.gradient_checkpointing_enable()
        transformer.config.use_cache = False
    return model


def build_value_cache(model, features_for_sec, feature_names, descriptions: dict,
                      device: str = "cpu", *, batch_size: int = 32,
                      revision: str | None = None,
                      local_files_only: bool | None = None) -> dict:
    """Encode the used value descriptions and return in-memory feature arrays.

    Feature symbols should already follow the numerical binning used by the
    description keys. Full-description vectors have shape ``(values, d)``;
    tagged perspective vectors have shape ``(values, 4, d)``. The sample/value
    mapping is sorted by ``feature_name_value`` and uses no target labels.
    """
    features = np.asarray(features_for_sec, dtype=str)
    names = [str(name) for name in feature_names]
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError("features_for_sec should be a nonempty sample-by-field matrix")
    if len(names) != features.shape[1] or len(set(names)) != len(names):
        raise ValueError("feature_names should give one distinct name for each field")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size should be a positive integer")
    keys = sorted({f"{name}_{value}"
                   for column, name in enumerate(names)
                   for value in np.unique(features[:, column])})
    missing = [key for key in keys if key not in descriptions]
    if missing:
        raise KeyError("Description keys missing: " + ", ".join(missing[:5]))
    lookup = {key: index for index, key in enumerate(keys)}
    indices = np.empty(features.shape, dtype=np.int32)
    for column, name in enumerate(names):
        indices[:, column] = [lookup[f"{name}_{value}"] for value in features[:, column]]
    sections = [split_perspectives(descriptions[key]) for key in keys]
    valid = np.asarray([[bool(section[name]) for name in PERSPECTIVES]
                        for section in sections], dtype=bool)
    if isinstance(model, (str, Path)):
        model = load_sentence_encoder(model, device, revision=revision,
                                      local_files_only=local_files_only)
    else:
        model = model.to(device)
    model.eval()

    def encode(texts):
        return np.asarray(model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            device=str(device), normalize_embeddings=False,
            show_progress_bar=False,
        ), dtype=np.float32)

    # Preserve the frozen pathway's separate per-view calls and raw full text.
    # Missing perspectives are masked after encoding their tagged empty text.
    perspective = np.stack([
        encode([f"[{name}] {section[name]}" for section in sections])
        for name in PERSPECTIVES
    ], axis=1)
    perspective[~valid] = 0.0
    full = encode([str(descriptions[key]) for key in keys])
    return {"keys": np.asarray(keys), "index_matrix": indices,
            "perspective": perspective, "full": full,
            "perspective_valid": valid}


def encode_value_views(model, texts: list[str], pair_valid: np.ndarray) -> np.ndarray:
    """Encode valid tagged descriptions into ``(values, 4, dimension)``."""
    valid_ids = np.flatnonzero(pair_valid.reshape(-1))
    if not len(valid_ids):
        raise ValueError("At least one valid description section is required")
    encoded = model.encode(
        [texts[index] for index in valid_ids],
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32)
    output = np.zeros((len(texts), encoded.shape[-1]), dtype=np.float32)
    output[valid_ids] = encoded
    return output.reshape(pair_valid.shape[0], 4, -1)


def initial_auxiliary(value_views: np.ndarray, index_matrix: np.ndarray,
                      pair_valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Compute initial auxiliary vectors and fixed standardization statistics."""
    indices = np.asarray(index_matrix, dtype=np.int64)
    chosen = np.asarray(value_views, dtype=np.float32)[indices]
    mask = np.asarray(pair_valid, dtype=bool)[indices]
    counts = np.maximum(mask.sum(axis=2, keepdims=True), 1)
    attributes = (chosen * mask[..., None]).sum(axis=2) / counts
    attr_means = attributes.mean(axis=0, dtype=np.float32)
    attr_stds = np.maximum(attributes.std(axis=0, dtype=np.float32), 1e-8)
    standardized = (attributes - attr_means[None]) / attr_stds[None]
    auxiliary = standardized.reshape(len(indices), -1)
    auxiliary /= np.maximum(np.linalg.norm(auxiliary, axis=1, keepdims=True), 1e-8)

    counts_view = np.maximum(mask.sum(axis=1), 1)
    view_raw = (chosen * mask[..., None]).sum(axis=1) / counts_view[..., None]
    view_means = view_raw.mean(axis=0, dtype=np.float32)
    view_stds = np.maximum(view_raw.std(axis=0, dtype=np.float32), 1e-8)
    return auxiliary.astype(np.float32), {
        "attr_means": attr_means,
        "attr_stds": attr_stds,
        "view_means": view_means,
        "view_stds": view_stds,
    }


def frozen_aggregate(value_views: np.ndarray, index_matrix: np.ndarray,
                     pair_valid: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate trained value vectors using statistics frozen at initialization."""
    indices = np.asarray(index_matrix, dtype=np.int64)
    chosen = np.asarray(value_views, dtype=np.float32)[indices]
    mask = np.asarray(pair_valid, dtype=bool)[indices]
    attributes = (chosen * mask[..., None]).sum(axis=2) / np.maximum(mask.sum(axis=2, keepdims=True), 1)
    attributes = (attributes - stats["attr_means"][None]) / stats["attr_stds"][None]
    auxiliary = attributes.reshape(len(indices), -1)
    auxiliary /= np.maximum(np.linalg.norm(auxiliary, axis=1, keepdims=True), 1e-8)
    view_raw = (chosen * mask[..., None]).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)[..., None]
    views = (view_raw - stats["view_means"][None]) / stats["view_stds"][None]
    views /= np.maximum(np.linalg.norm(views, axis=2, keepdims=True), 1e-8)
    valid = mask.any(axis=1)
    views *= valid[..., None]
    return auxiliary.astype(np.float32), views.astype(np.float32), valid


def _training_forward(model, texts: list[str], device: str):
    import torch

    features = model.tokenize(texts)
    features = {name: value.to(device) for name, value in features.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=str(device).startswith("cuda")):
        return model(features)["sentence_embedding"]


def _contrastive_loss(model, texts: list[str], pair_valid: np.ndarray,
                      values: list[int], device: str, temperature: float = 0.05):
    import torch

    text_ids, value_ids = [], []
    for value in values:
        for view in range(4):
            if pair_valid[value, view]:
                text_ids.append(value * 4 + view)
                value_ids.append(value)
    selected = [texts[index] for index in text_ids]
    first = _training_forward(model, selected, device)
    second = _training_forward(model, selected, device)
    embeddings = torch.nn.functional.normalize(torch.cat([first, second], dim=0), p=2, dim=1, eps=1e-8)
    labels = torch.as_tensor(value_ids + value_ids, dtype=torch.long, device=device)
    logits = embeddings @ embeddings.T / temperature
    identity = torch.eye(len(embeddings), dtype=torch.bool, device=device)
    positive = (labels[:, None] == labels[None, :]) & ~identity
    denominator = torch.logsumexp(logits.masked_fill(identity, -torch.inf), dim=1)
    numerator = torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=1)
    return -(numerator - denominator).mean(), len(selected)


def train_value_encoder(model, cache: dict, descriptions: dict,
                        feature_names=None, device: str = "cpu", seed: int = 42,
                        epochs: int = 3, *, revision: str | None = None,
                        local_files_only: bool | None = None
                        ) -> tuple[np.ndarray, list[np.ndarray], list[dict]]:
    """Fit the full value encoder and return per-epoch sample-level outputs.

    Parameters
    ----------
    model
        A local model directory, Hugging Face model identifier, or
        SentenceTransformer-compatible object. An object is updated in place.
        A model path or identifier is loaded after seeding.
    cache
        Frozen ``keys``, ``index_matrix``, ``perspective``, ``full`` and
        ``perspective_valid`` arrays. The model's initial value vectors should
        match ``perspective`` within the original ``1e-5`` tolerance.
    descriptions
        Value-key to tagged four-section description mapping.
    feature_names
        Optional column names, checked against ``index_matrix``. Value keys
        themselves determine which descriptions are encoded.

    Returns
    -------
    initial_aux, snapshots, trace
        Auxiliary arrays have shape ``(samples, attributes * dimension)``.
        The snapshots list contains one array per completed encoder epoch.
        Training uses no ground-truth labels or provisional assignments.
    """
    import torch

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs should be a positive integer")
    indices = np.asarray(cache["index_matrix"], dtype=np.int64)
    if indices.ndim != 2 or not indices.size:
        raise ValueError("index_matrix should be a nonempty sample-by-attribute matrix")
    if feature_names is not None and len(feature_names) != indices.shape[1]:
        raise ValueError("feature_names does not match the number of attributes")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    texts, pair_valid = build_pair_texts(cache, descriptions)
    if isinstance(model, (str, Path)):
        model = load_sentence_encoder(model, device, revision=revision,
                                      local_files_only=local_files_only)
    else:
        model = model.to(device)
    model.eval()
    initial_values = encode_value_views(model, texts, pair_valid)
    cached = np.asarray(cache["perspective"], dtype=np.float32)
    if initial_values.shape != cached.shape:
        raise ValueError("The local encoder dimension does not match the frozen input cache")
    initial_error = float(np.max(np.abs(initial_values[pair_valid] - cached[pair_valid])))
    if not np.isfinite(initial_error) or initial_error >= 1e-5:
        raise ValueError(f"Initial encoder and frozen value cache differ by {initial_error}")
    initial_aux, stats = initial_auxiliary(initial_values, indices, pair_valid)
    groups = []
    for attribute in range(indices.shape[1]):
        values = sorted(int(value) for value in np.unique(indices[:, attribute]))
        values = [value for value in values if bool(np.any(pair_valid[value]))]
        if len(values) >= 2:
            groups.append(values)
    if not groups:
        raise ValueError("InfoNCE fitting needs two described values within at least one attribute")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    generator = np.random.default_rng(seed)
    snapshots, trace = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(groups)))
        generator.shuffle(order)
        losses, gradients, text_counts = [], [], []
        for group in order:
            values = list(groups[group])
            generator.shuffle(values)
            chunks = [values[start : start + 4] for start in range(0, len(values), 4)]
            if len(chunks) > 1 and len(chunks[-1]) == 1:
                chunks[-1].append(chunks[-2][0])
            for chunk in chunks:
                if len(set(chunk)) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss, text_count = _contrastive_loss(model, texts, pair_valid, chunk, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite value InfoNCE loss at epoch {epoch}")
                loss.backward()
                gradient_square = 0.0
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        gradient_square += float(torch.sum(parameter.grad.detach().float() ** 2).cpu())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                gradients.append(math.sqrt(gradient_square))
                text_counts.append(text_count)
        model.eval()
        values = encode_value_views(model, texts, pair_valid)
        auxiliary, _, _ = frozen_aggregate(values, indices, pair_valid, stats)
        snapshots.append(auxiliary)
        trace.append({
            "epoch": epoch,
            "contrastive_loss": float(np.mean(losses)),
            "encoder_gradient_norm": float(np.mean(gradients)),
            "optimizer_batches": len(losses),
            "mean_descriptions_per_batch": float(np.mean(text_counts)),
            "initial_cache_max_abs": initial_error,
        })
    return initial_aux, snapshots, trace
