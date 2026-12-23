"""Checkpoints repris d'une session à l'autre (Colab coupe les sessions).

Un checkpoint contient tout ce qu'il faut pour continuer comme si rien ne s'était arrêté :
modèle, optimiseur, scheduler, GradScaler, epoch terminée, configuration, historique des
métriques, identifiant du run MLflow et états des générateurs aléatoires. Écriture atomique
(fichier temporaire puis renommage) : une coupure pendant l'écriture laisse l'ancien intact.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

LAST, BEST = "last.pt", "best.pt"


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, *, model, epoch: int, config: dict, optimizer=None, scheduler=None,
                    scaler=None, history: list | None = None, best: float | None = None,
                    mlflow_run_id: str | None = None) -> Path:
    """`epoch` : nombre d'epochs terminées (la reprise commence à cet indice)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "config": config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "history": history or [],
        "best": best,
        "mlflow_run_id": mlflow_run_id,
        "rng": _rng_state(),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: Path, *, model, optimizer=None, scheduler=None, scaler=None,
                    map_location="cpu", restore_rng: bool = True) -> dict:
    """Recharge les états en place ; renvoie le reste (epoch, config, history, best, run MLflow)."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
        if obj is not None and payload.get(key) is not None:
            obj.load_state_dict(payload[key])
    if restore_rng and payload.get("rng"):
        _set_rng_state(payload["rng"])
    return {k: payload.get(k) for k in ("epoch", "config", "history", "best", "mlflow_run_id")}


def config_differences(saved: dict, current: dict,
                       ignore=("train.epochs", "run", "stop_after", "infer")) -> list[str]:
    """Clés dont la valeur diffère entre la config du checkpoint et la config courante (une clé de `ignore`
    couvre aussi ses sous-clés : `infer` ne règle que l'inférence, pas l'entraînement)."""
    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            key = f"{prefix}{k}"
            out.update(flat(v, key + ".") if isinstance(v, dict) else {key: v})
        return out
    a, b = flat(saved or {}), flat(current or {})
    return sorted(k for k in set(a) | set(b)
                  if not any(k == i or k.startswith(i + ".") for i in ignore) and json.dumps(a.get(k), sort_keys=True, default=str)
                  != json.dumps(b.get(k), sort_keys=True, default=str))
