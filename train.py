# ############################################################### #
# TASK 3: Model Training pipeline                                 #
# ############################################################### #
# This file contains full training pipeline for the UNet model. See additional justification on the REPORT.md file.
# It was prepared as part of GISTDA's Take-Home Examination – Part 4.
# **Author**: Parinda Pannoon (ปะรินดา พานนูน)

# this script uses Python version 3.12.10
import os
import time
import json
import math
import sys
from contextlib import redirect_stderr, redirect_stdout

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import UNet
from dataset import create_dataloaders

CPU_THREADS = os.cpu_count() or 1
torch.set_num_threads(CPU_THREADS)

try:
    torch.set_num_interop_threads(CPU_THREADS)
except RuntimeError:
    pass

# Use the NVIDIA GeForce GPU when CUDA is available.
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    DEVICE = torch.device("cuda:0")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

else:
    DEVICE = torch.device("cpu")

EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 3
LOG_INTERVAL = 50
USE_AMP = DEVICE.type == "cuda"

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "outputs"
)

class TeeStream:
    """Write console output to both the terminal and a log file."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()

# Using 2 loss functions for comparison and evaluation: "BCE" and "BCE+Dice loss"
class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probs = torch.sigmoid(logits)

        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probs.sum() + targets.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combination of BCEWithLogitsLoss and Dice Loss.
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        loss = (
            self.bce_weight * bce_loss
            +
            self.dice_weight * dice_loss
        )

        return loss


def segmentation_stats(logits, targets, threshold=0.5):
    """
    Calculate True Positives(TP), True Negatives(TN), False Positives(FP) and False Negatives(FN) for binary segmentation.
    """

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    logit_threshold = math.log(threshold / (1.0 - threshold))
    predictions = logits >= logit_threshold

    predictions = predictions.view(-1)
    targets = targets.view(-1).bool()

    return torch.stack((
        (predictions & targets).sum(),
        ((~predictions) & (~targets)).sum(),
        (predictions & (~targets)).sum(),
        ((~predictions) & targets).sum(),
    ))


def calculate_metrics(tp, tn, fp, fn):
    """
    Calculate IoU, F1, accuracy, precision and recall.
    """

    eps = 1e-7

    iou = tp / (
        tp + fp + fn + eps
    )

    precision = tp / (
        tp + fp + eps
    )

    recall = tp / (
        tp + fn + eps
    )

    f1 = (
        2 * precision * recall
    ) / (
        precision + recall + eps
    )

    accuracy = (
        tp + tn
    ) / (
        tp + tn + fp + fn + eps
    )

    return {
        "iou": iou,
        "f1": f1,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall
    }


def run_epoch(
    model,
    dataloader,
    loss_fn,
    optimizer=None,
    scaler=None,
    training=True
):

    if training:
        model.train()
    else:
        model.eval()

    running_loss = torch.zeros((), device=DEVICE)
    total_stats = torch.zeros(4, dtype=torch.int64, device=DEVICE)

    total_batches = len(dataloader)

    for step, (images, masks) in enumerate(
        dataloader,
        start=1
    ):

        images = images.to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True
        ).contiguous(memory_format=torch.channels_last)

        masks = masks.to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True
        )

        masks = (masks > 0).float()

        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        if training:
            optimizer.zero_grad(set_to_none=True)

        grad_context = torch.enable_grad() if training else torch.inference_mode()
        with grad_context, torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP,
        ):

            outputs = model(images)

            if isinstance(outputs, dict):
                outputs = outputs["out"]

            if outputs.ndim == 3:
                outputs = outputs.unsqueeze(1)

            loss = loss_fn(
                outputs,
                masks
            )

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)

        running_loss += loss.detach() * batch_size

        batch_stats = segmentation_stats(
            outputs.detach(),
            masks
        )
        total_stats += batch_stats

        if step % LOG_INTERVAL == 0 or step == total_batches:
            tp, tn, fp, fn = batch_stats.cpu().tolist()
            batch_metrics = calculate_metrics(tp, tn, fp, fn)

            phase = "Train" if training else "Valid"

            print(
                f"{phase} | Batch {step}/{total_batches} | "
                f"Loss: {loss.item():.4f} | "
                f"IoU: {batch_metrics['iou']:.4f} | "
                f"F1: {batch_metrics['f1']:.4f}",
                flush=True
            )

    epoch_loss = (running_loss / len(dataloader.dataset)).item()

    total_tp, total_tn, total_fp, total_fn = total_stats.cpu().tolist()
    metrics = calculate_metrics(total_tp, total_tn, total_fp, total_fn)

    return epoch_loss, metrics


def plot_training_curves(
    history,
    save_path
):

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    fig, ax1 = plt.subplots(
        figsize=(9, 5)
    )

    ax1.plot(
        epochs,
        history["train_loss"],
        label="Train Loss"
    )

    ax1.plot(
        epochs,
        history["valid_loss"],
        label="Validation Loss"
    )

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    ax2 = ax1.twinx()

    ax2.plot(
        epochs,
        history["train_iou"],
        "--",
        label="Train IoU"
    )

    ax2.plot(
        epochs,
        history["valid_iou"],
        "--",
        label="Validation IoU"
    )

    ax2.set_ylabel("IoU")

    lines1, labels1 = (
        ax1.get_legend_handles_labels()
    )

    lines2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right"
    )

    plt.title(
        "Training Loss and IoU"
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def train_model(
    model,
    train_dl,
    valid_dl,
    loss_fn,
    loss_name,
    epochs=10,
    learning_rate=1e-4,
    weight_decay=1e-4,
    patience=5
):

    print()
    print("=" * 60)
    print(f"Training experiment: {loss_name}")
    print("=" * 60)

    experiment_dir = os.path.join(
        OUTPUT_DIR,
        loss_name
    )

    os.makedirs(
        experiment_dir,
        exist_ok=True
    )

    checkpoint_path = os.path.join(
        experiment_dir,
        "best_model.pth"
    )

    curve_path = os.path.join(
        experiment_dir,
        "training_curves.png"
    )

    history_path = os.path.join(
        experiment_dir,
        "history.json"
    )

    model = model.to(DEVICE)
    if DEVICE.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    history = {
        "train_loss": [],
        "valid_loss": [],
        "train_iou": [],
        "valid_iou": [],
        "train_f1": [],
        "valid_f1": []
    }

    best_validation_iou = -1.0
    best_validation_loss = float("inf")

    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(epochs):

        print()
        print(
            f"Epoch {epoch + 1}/{epochs}"
        )

        print("-" * 60)

        train_loss, train_metrics = run_epoch(
            model=model,
            dataloader=train_dl,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scaler=scaler,
            training=True
        )

        print(
            f"Train | "
            f"Loss: {train_loss:.4f} | "
            f"IoU: {train_metrics['iou']:.4f} | "
            f"F1: {train_metrics['f1']:.4f}"
        )

        valid_loss, valid_metrics = run_epoch(
            model=model,
            dataloader=valid_dl,
            loss_fn=loss_fn,
            optimizer=None,
            scaler=scaler,
            training=False
        )

        print(
            f"Valid | "
            f"Loss: {valid_loss:.4f} | "
            f"IoU: {valid_metrics['iou']:.4f} | "
            f"F1: {valid_metrics['f1']:.4f}"
        )

        history[
            "train_loss"
        ].append(train_loss)

        history[
            "valid_loss"
        ].append(valid_loss)

        history[
            "train_iou"
        ].append(
            train_metrics["iou"]
        )

        history[
            "valid_iou"
        ].append(
            valid_metrics["iou"]
        )

        history[
            "train_f1"
        ].append(
            train_metrics["f1"]
        )

        history[
            "valid_f1"
        ].append(
            valid_metrics["f1"]
        )

        scheduler.step(
            valid_loss
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Learning rate: {current_lr:.8f}"
        )
        
        #save check point/the best model based on validation IoU
        if valid_metrics["iou"] > best_validation_iou:

            best_validation_iou = valid_metrics["iou"]

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print(
                "Best model saved | "
                f"Validation IoU: "
                f"{best_validation_iou:.4f}"
            )

        # Early stopping if the Val loss does not improve for 3 patience epochs
        if valid_loss < best_validation_loss:

            best_validation_loss = valid_loss

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

            print(
                "Validation loss did not improve | "
                f"{epochs_without_improvement}/"
                f"{patience}"
            )

        if (
            epochs_without_improvement
            >= patience
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    elapsed = time.time() - start_time

    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print()
    print("=" * 60)

    print(
        f"Training completed in "
        f"{minutes}m {seconds}s"
    )

    print(
        f"Best validation IoU: "
        f"{best_validation_iou:.4f}"
    )

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )

    print("=" * 60)

    plot_training_curves(
        history,
        curve_path
    )

    with open(
        history_path,
        "w"
    ) as f:

        json.dump(
            history,
            f,
            indent=4
        )

    result = {
        "loss_function": loss_name,
        "best_validation_iou":
            best_validation_iou,
        "best_validation_f1":
            max(history["valid_f1"]),
        "minimum_validation_loss":
            min(history["valid_loss"]),
        "checkpoint":
            checkpoint_path
    }

    return result, history


def plot_loss_comparison(
    histories,
    save_path="outputs/loss_comparison.png"
):

    plt.figure(
        figsize=(8, 5)
    )

    for loss_name, history in histories.items():

        epochs = range(
            1,
            len(history["valid_iou"]) + 1
        )

        plt.plot(
            epochs,
            history["valid_iou"],
            label=loss_name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation IoU")

    plt.title(
        "Loss Function Comparison"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def run_training():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(
        "Device:",
        DEVICE
    )

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: CUDA unavailable; using CPU")
    print("CPU threads:", CPU_THREADS)

    train_dl, valid_dl = create_dataloaders()

    print(
        "Train samples:",
        len(train_dl.dataset)
    )

    print(
        "Validation samples:",
        len(valid_dl.dataset)
    )

    loss_functions = {

        "bce":
            nn.BCEWithLogitsLoss(),

        "bce_dice":
            BCEDiceLoss(
                bce_weight=0.5,
                dice_weight=0.5
            )
    }

    experiment_results = {}
    histories = {}

    for loss_name, loss_fn in loss_functions.items():
        model = UNet(4,1)

        result, history = train_model(

            model=model,

            train_dl=train_dl,

            valid_dl=valid_dl,

            loss_fn=loss_fn,

            loss_name=loss_name,

            epochs=EPOCHS,

            learning_rate=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY,

            patience=PATIENCE
        )

        experiment_results[
            loss_name
        ] = result

        histories[
            loss_name
        ] = history

    plot_loss_comparison(
        histories
    )

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "experiment_results.json"
    )

    with open(
        comparison_path,
        "w"
    ) as f:

        json.dump(
            experiment_results,
            f,
            indent=4
        )

    best_loss = max(
        experiment_results,
        key=lambda name:
        experiment_results[name][
            "best_validation_iou"
        ]
    )

    print()
    print("=" * 60)

    print(
        "Best loss function:",
        best_loss
    )

    print(
        "Best validation IoU:",
        experiment_results[
            best_loss
        ][
            "best_validation_iou"
        ]
    )

    print(
        "Best model:",
        experiment_results[
            best_loss
        ][
            "checkpoint"
        ]
    )

    print("=" * 60)

    best_model_info = {

        "selected_loss":
            best_loss,

        "checkpoint":
            experiment_results[
                best_loss
            ][
                "checkpoint"
            ],

        "validation_iou":
            experiment_results[
                best_loss
            ][
                "best_validation_iou"
            ],

        "validation_f1":
            experiment_results[
                best_loss
            ][
                "best_validation_f1"
            ]
    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "best_model.json"
        ),
        "w"
    ) as f:

        json.dump(
            best_model_info,
            f,
            indent=4
        )

    print()
    print(
        "Training finished successfully."
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(OUTPUT_DIR, f"log_training_{run_timestamp}.log")

    with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
        stdout_tee = TeeStream(sys.stdout, log_file)
        stderr_tee = TeeStream(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print("Training log:", log_path)
            run_training()


if __name__ == "__main__":
    main()
