"""Save local fine-tuning weights without Keras whole-model serialization."""

import hashlib
from pathlib import Path


def save_checkpoint(model, path, source_checkpoint):
    import torch

    path, source_checkpoint = Path(path), Path(source_checkpoint).resolve()
    weights = {variable.path: variable.value.detach().cpu().clone() for variable in model.weights}
    if len(weights) != len(model.weights):
        raise ValueError("Model weight paths must be unique.")
    payload = {
        "format": "meye_keras_torch_weights_v1",
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": hashlib.sha256(source_checkpoint.read_bytes()).hexdigest(),
        "weights": weights,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    import keras

    path = Path(path)
    if path.suffix != ".pt":
        return keras.models.load_model(path, compile=False)
    if keras.backend.backend() != "torch":
        raise ValueError("Experimental .pt checkpoints require the torch backend.")
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "meye_keras_torch_weights_v1":
        raise ValueError("Unsupported experimental MEYE checkpoint format.")
    source = Path(payload["source_checkpoint"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != payload["source_checkpoint_sha256"]:
        raise ValueError("Source MEYE architecture checkpoint hash differs.")
    model = keras.models.load_model(source, compile=False)
    weights = payload["weights"]
    if set(weights) != {v.path for v in model.weights}:
        raise ValueError("Saved weight names differ from the original architecture.")
    with torch.no_grad():
        for variable in model.weights:
            value = weights[variable.path]
            if tuple(value.shape) != tuple(variable.shape):
                raise ValueError(f"Saved weight shape differs: {variable.path}")
            variable.value.copy_(value.to(variable.value.device))
    return model
