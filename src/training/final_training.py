# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 12:55:05 2026

@author: Theop
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryConfusionMatrix,
)
from ignite.engine import Engine, Events
from ignite.handlers import EarlyStopping, Checkpoint, DiskSaver

# ============================================================
# HYPERPARAMETRES
# ============================================================
WINDOW = 1024
WPS = 512
BATCH_SIZE = 16
POS_WEIGHT = 1.0

LR = 3e-4
MAX_STEPS = 30_000
LOG_EVERY = 500
EVAL_EVERY = 2000          # on valide toutes les 2000 itérations
PATIENCE = 3
MIN_DELTA = 1e-3

VAL_N_SERIES = 30
VAL_WPS = 20
VAL_BATCH_WINDOWS = 128

BEST_DIR = "/kaggle/working"
BEST_NAME = "best_har_cnn1d"

THRESHOLD = 0.7            # seuil pour accuracy / F1 / confusion matrix

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ============================================================
# LABEL
# ============================================================
def label_sleep_fast(steps, ivals):
    y = np.zeros(len(steps), dtype=np.float32)
    for s, e in ivals:
        y[(steps >= s) & (steps < e)] = 1.0
    return y

# ============================================================
# TRAIN DATASET
# ============================================================
class TrainWindowDataset(IterableDataset):
    def __init__(self, series_ids, window=1024, wps=512, seed=42):
        self.series_ids = list(series_ids)
        self.window = window
        self.wps = wps
        self.seed = seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)

        while True:
            sid = rng.choice(self.series_ids)
            df = load_series_by_id(sid)

            if len(df) < self.window:
                continue

            Xall = df[["anglez", "enmo"]].to_numpy(np.float32)
            Xall = (Xall - MEAN) / STD
            steps = df["step"].to_numpy(np.int64)
            ivals = intervals.get(sid, [])

            for _ in range(self.wps):
                st = int(rng.integers(0, len(df) - self.window))
                X = Xall[st:st + self.window]
                y = label_sleep_fast(steps[st:st + self.window], ivals)
                yield torch.from_numpy(X), torch.from_numpy(y)

# ============================================================
# BUILD FIXED VAL (ONCE)
# ============================================================
rng = np.random.default_rng(123)
val_series = list(rng.choice(val_ids, size=min(VAL_N_SERIES, len(val_ids)), replace=False))

val_by_series = {}
for sid in val_series:
    df = load_series_by_id(sid, columns=("step",))
    if len(df) < WINDOW:
        continue

    starts = [int(rng.integers(0, len(df) - WINDOW)) for _ in range(VAL_WPS)]
    starts.sort()
    val_by_series[sid] = starts

print(
    "VAL series:", len(val_by_series),
    "| total windows:", sum(len(v) for v in val_by_series.values())
)

# ============================================================
# PRELOAD VAL CACHE
# ============================================================
val_cache = {}
t0 = time.perf_counter()

for sid in val_by_series:
    df = load_series_by_id(sid)
    Xall = df[["anglez", "enmo"]].to_numpy(np.float32)
    Xall = (Xall - MEAN) / STD
    steps = df["step"].to_numpy(np.int64)
    val_cache[sid] = (Xall, steps)

print(f"VAL cache loaded in {(time.perf_counter() - t0):.1f}s")

# ============================================================
# MODEL / OPT / LOSS
# ============================================================
model = HAR_CNN1D(in_channels=2).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([POS_WEIGHT], device=device)
)

# ============================================================
# TRAIN LOADER
# ============================================================
train_loader = DataLoader(
    TrainWindowDataset(train_ids, window=WINDOW, wps=WPS),
    batch_size=BATCH_SIZE,
    pin_memory=(device == "cuda"),
)

# ============================================================
# VALIDATION FUNCTION
# ============================================================
def evaluate_fixed_val(model):
    """
    Retourne un dict avec:
    - val_loss
    - accuracy
    - f1
    - confusion_matrix
    """
    model.eval()

    losses = []

    acc_metric = BinaryAccuracy(threshold=THRESHOLD).to(device)
    f1_metric = BinaryF1Score(threshold=THRESHOLD).to(device)
    cm_metric = BinaryConfusionMatrix(threshold=THRESHOLD).to(device)

    with torch.no_grad():
        for sid, starts in val_by_series.items():
            Xall, steps_all = val_cache[sid]
            ivals = intervals.get(sid, [])

            X_list = []
            y_list = []

            for st in starts:
                X_list.append(Xall[st:st + WINDOW])
                y_list.append(label_sleep_fast(steps_all[st:st + WINDOW], ivals))

            X_stack = np.stack(X_list)
            y_stack = np.stack(y_list)

            for i in range(0, len(starts), VAL_BATCH_WINDOWS):
                xb = torch.from_numpy(X_stack[i:i + VAL_BATCH_WINDOWS]).to(device)
                yb = torch.from_numpy(y_stack[i:i + VAL_BATCH_WINDOWS]).to(device)

                logits = model(xb).squeeze(-1)       # (B, WINDOW)
                loss = criterion(logits, yb)
                losses.append(loss.item())

                probs = torch.sigmoid(logits)

                # on aplatit tout pour les métriques binaires globales
                acc_metric.update(probs.reshape(-1), yb.reshape(-1).int())
                f1_metric.update(probs.reshape(-1), yb.reshape(-1).int())
                cm_metric.update(probs.reshape(-1), yb.reshape(-1).int())

    metrics = {
        "val_loss": float(np.mean(losses)),
        "accuracy": float(acc_metric.compute().item()),
        "f1": float(f1_metric.compute().item()),
        "confusion_matrix": cm_metric.compute().detach().cpu().numpy(),
    }

    model.train()
    return metrics

# ============================================================
# IGNITE ENGINES
# ============================================================
def train_step(engine, batch):
    model.train()

    X, y = batch
    X = X.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)

    logits = model(X).squeeze(-1)     # (B, WINDOW)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()

    return {"loss": float(loss.item())}

trainer = Engine(train_step)

def val_step(engine, batch):
    # batch inutilisé ici: on évalue toujours toute la validation fixe d'un coup
    return evaluate_fixed_val(model)

evaluator = Engine(val_step)

# ============================================================
# LOG TRAIN
# ============================================================
running_losses = []
t0_all = time.perf_counter()

@trainer.on(Events.ITERATION_COMPLETED)
def log_training(engine):
    running_losses.append(engine.state.output["loss"])

    if engine.state.iteration % LOG_EVERY == 0:
        avg = np.mean(running_losses[-LOG_EVERY:])
        elapsed = (time.perf_counter() - t0_all) / 60
        print(f"step {engine.state.iteration:5d} | train_avg={avg:.4f} | elapsed={elapsed:.1f} min")

# ============================================================
# VALIDATION À LA FIN DE CHAQUE EPOCH
# ============================================================
@trainer.on(Events.EPOCH_COMPLETED)
def run_validation(engine):
    t0 = time.perf_counter()
    evaluator.run([None])   # un seul "batch" factice
    dt = time.perf_counter() - t0

    m = evaluator.state.output
    cm = m["confusion_matrix"]

    print(
        f"         | FIXED val_loss={m['val_loss']:.4f}"
        f" | acc={m['accuracy']:.4f}"
        f" | f1={m['f1']:.4f}"
        f" | eval_time={dt:.1f}s"
    )
    print("         | confusion_matrix =")
    print(cm)

# ============================================================
# CHECKPOINT DU MEILLEUR MODÈLE
# ============================================================
def score_function(engine):
    # Ignite maximise le score, donc on met -val_loss pour minimiser la loss
    return -engine.state.output["val_loss"]

best_model_handler = Checkpoint(
    to_save={"model": model},
    save_handler=DiskSaver(BEST_DIR, create_dir=True, require_empty=False),
    filename_prefix=BEST_NAME,
    n_saved=1,
    global_step_transform=lambda *_: trainer.state.iteration,
    score_function=score_function,
    score_name="neg_val_loss",
)

evaluator.add_event_handler(Events.COMPLETED, best_model_handler)

# ============================================================
# EARLY STOPPING (IGNITE)
# ============================================================
early_stopping = EarlyStopping(
    patience=PATIENCE,
    score_function=score_function,
    trainer=trainer,
    min_delta=MIN_DELTA,
)

evaluator.add_event_handler(Events.COMPLETED, early_stopping)

# ============================================================
# TRAIN
# ============================================================
steps_per_epoch = EVAL_EVERY
max_epochs = int(np.ceil(MAX_STEPS / steps_per_epoch))

print(">>> START TRAINING")
trainer.run(train_loader, max_epochs=max_epochs, epoch_length=steps_per_epoch)
print(">>> END TRAINING")
print("Best model saved in:", BEST_DIR)