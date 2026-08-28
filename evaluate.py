# ############################################################### #
# TASK 4: Evaluation pipeline                                 #
# ############################################################### #
# This file contains metric correctness, qualitative analysis, test set usage. See additional justification on the REPORT.md file.
# It was prepared as part of GISTDA's Take-Home Examination – Part 4.
# **Author**: Parinda Pannoon (ปะรินดา พานนูน)

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader

from dataset import CloudDataset
from model import UNet


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = 384
BATCH_SIZE = 32
NUM_WORKERS = 4

# Using the following selected scene IDs for visualizations
VISUALIZATION_PATCH_IDS = (
    "90_5_by_6_LC08_L1TP_034033_20160520_20170223_01_T1",
    "249_11_by_19_LC08_L1TP_064012_20160420_20170223_01_T1",
    "122_6_by_17_LC08_L1TP_050024_20160520_20170324_01_T1",
    "126_7_by_6_LC08_L1TP_032037_20160420_20170223_01_T1",
    "198_10_by_9_LC08_L1TP_050024_20160520_20170324_01_T1",
    "269_13_by_17_LC08_L1TP_029041_20160720_20170222_01_T1",
    "342_17_by_6_LC08_L1TP_050024_20160520_20170324_01_T1",
    "215_11_by_5_LC08_L1TP_050024_20160520_20170324_01_T1",
    "112_6_by_7_LC08_L1TP_034037_20160520_20170223_01_T1",
    "100_5_by_16_LC08_L1TP_029032_20160720_20170222_01_T1"
    
)

TEST_ROOT = Path("Dataset/38-Cloud_test")
TEST_RED_DIR = TEST_ROOT / "test_red"
TEST_GREEN_DIR = TEST_ROOT / "test_green"
TEST_BLUE_DIR = TEST_ROOT / "test_blue"
TEST_NIR_DIR = TEST_ROOT / "test_nir"
# A new folder is created (test_gt) to store the sliced the test ground truth patches from the entire scene masks
TEST_GT_DIR = TEST_ROOT / "test_gt"
ENTIRE_SCENE_GT_DIR = TEST_ROOT / "Entire_scene_gts"

OUTPUT_DIR = Path("outputs")
DEFAULT_CHECKPOINT_PATH = OUTPUT_DIR / "bce" / "best_model.pth"
BEST_MODEL_INFO_PATH = OUTPUT_DIR / "best_model.json"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
VISUALIZATIONS_DIR = OUTPUT_DIR / "predictions" 

PATCH_FILENAME_PATTERN = re.compile(
    r"^red_patch_(?P<number>\d+)_(?P<row>\d+)_by_"
    r"(?P<column>\d+)_(?P<scene>LC08_.+)\.TIF$"
)


def parse_patch_info(red_path):
    match = PATCH_FILENAME_PATTERN.match(red_path.name)
    if match is None:
        raise ValueError(f"Unexpected test patch filename: {red_path.name}")
    info = match.groupdict()
    for key in ("number", "row", "column"):
        info[key] = int(info[key])
    return info


def ground_truth_patch_name(red_path):
    return red_path.name.replace("red_patch_", "gt_patch_", 1)


def patch_id_from_info(info):
    """Build the complete collision-free patch identifier."""
    return (
        f"{info['number']}_{info['row']}_by_{info['column']}_"
        f"{info['scene']}"
    )


def slice_ground_truth_patches(overwrite=False):
    """Create test_gt patch masks from the entire scene masks."""
    red_paths = sorted(TEST_RED_DIR.glob("red_patch_*.TIF"))
    if not red_paths:
        raise FileNotFoundError(f"No test patches found in {TEST_RED_DIR}")

    TEST_GT_DIR.mkdir(parents=True, exist_ok=True)
    patches_by_scene = defaultdict(list)
    for red_path in red_paths:
        patches_by_scene[parse_patch_info(red_path)["scene"]].append(red_path)

    written = skipped = 0
    for scene, scene_red_paths in sorted(patches_by_scene.items()):
        scene_path = ENTIRE_SCENE_GT_DIR / f"edited_corrected_gts_{scene}.TIF"
        if not scene_path.exists():
            raise FileNotFoundError(f"Ground-truth scene not found: {scene_path}")
        patch_records = [
            (red_path, parse_patch_info(red_path)) for red_path in scene_red_paths
        ]

        with rasterio.open(scene_path) as source:
            grid_rows = max(info["row"] for _, info in patch_records)
            grid_columns = max(info["column"] for _, info in patch_records)
            pad_top = (grid_rows * PATCH_SIZE - source.height) // 2
            pad_left = (grid_columns * PATCH_SIZE - source.width) // 2
            if pad_top < 0 or pad_left < 0:
                raise ValueError(
                    f"Ground truth {scene_path.name} is larger than its patch grid"
                )

            for red_path, info in patch_records:
                output_path = TEST_GT_DIR / ground_truth_patch_name(red_path)
                if output_path.exists() and not overwrite:
                    skipped += 1
                    continue

                row_offset = (info["row"] - 1) * PATCH_SIZE - pad_top
                column_offset = (info["column"] - 1) * PATCH_SIZE - pad_left
                window = Window(
                    column_offset, row_offset, PATCH_SIZE, PATCH_SIZE
                )
                mask = source.read(
                    1, window=window, boundless=True, fill_value=0
                )

                # Find offset padding on the patches that extend beyond the scene boundary
                
                padding_pixels = np.ones(
                    (PATCH_SIZE, PATCH_SIZE), dtype=bool
                )
                row_start = max(0, -row_offset)
                row_end = min(PATCH_SIZE, source.height - row_offset)
                column_start = max(0, -column_offset)
                column_end = min(PATCH_SIZE, source.width - column_offset)
                if row_start < row_end and column_start < column_end:
                    padding_pixels[
                        row_start:row_end, column_start:column_end
                    ] = False

                # The value with 0 will be reassigned to 255(white), nonzero is 0, and pixels beyond the scene boundary is also 0
                mask = np.where(mask == 0, 255, 0).astype(np.uint8)
                mask[padding_pixels] = 0

                profile = {
                    "driver": "GTiff",
                    "height": PATCH_SIZE,
                    "width": PATCH_SIZE,
                    "count": 1,
                    "dtype": "uint8",
                    "crs": source.crs,
                    "transform": source.window_transform(window),
                    "nodata": None,
                    "compress": "lzw",
                }
                with rasterio.open(output_path, "w", **profile) as destination:
                    destination.write(mask, 1)
                written += 1

    print(
        f"Ground-truth patches ready: {written} written, "
        f"{skipped} already existed in {TEST_GT_DIR}"
    )


class TestCloudDataset(CloudDataset):
    """Load matching four-band test patches and sliced test_gt masks."""

    def __init__(self):
        self.red_dir = TEST_RED_DIR
        self.green_dir = TEST_GREEN_DIR
        self.blue_dir = TEST_BLUE_DIR
        self.nir_dir = TEST_NIR_DIR
        self.mask_dir = TEST_GT_DIR
        self.red_files = sorted(self.red_dir.glob("red_patch_*.TIF"))
        if not self.red_files:
            raise FileNotFoundError(f"No test patches found in {self.red_dir}")
        self.patch_info = [parse_patch_info(path) for path in self.red_files]
        self.preprocessed = False

    def __len__(self):
        return len(self.red_files)

    @staticmethod
    def _read_band(directory, prefix, patch_suffix):
        path = directory / f"{prefix}{patch_suffix}"
        if not path.exists():
            raise FileNotFoundError(f"Test band not found: {path}")
        with rasterio.open(path) as source:
            return torch.from_numpy(source.read(1)).float()

    def _read_image(self, index):
        patch_suffix = self.red_files[index].name.replace("red_patch_", "", 1)
        return torch.stack(
            [
                self._read_band(self.red_dir, "red_patch_", patch_suffix),
                self._read_band(self.green_dir, "green_patch_", patch_suffix),
                self._read_band(self.blue_dir, "blue_patch_", patch_suffix),
                self._read_band(self.nir_dir, "nir_patch_", patch_suffix),
            ]
        )

    def _read_mask(self, index):
        mask_path = self.mask_dir / ground_truth_patch_name(self.red_files[index])
        if not mask_path.exists():
            raise FileNotFoundError(f"Sliced ground truth not found: {mask_path}")
        with rasterio.open(mask_path) as source:
            mask = source.read(1)
        return torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)

    def final_preprocessing(self):
        valid_red_files = []
        valid_patch_info = []
        for index, red_path in enumerate(self.red_files):
            image = self._read_image(index)
            if any(band.mean().item() == 0 for band in image):
                continue
            valid_red_files.append(red_path)
            valid_patch_info.append(self.patch_info[index])
        self.red_files = valid_red_files
        self.patch_info = valid_patch_info
        self.preprocessed = True
        return self

    def __getitem__(self, index):
        if not self.preprocessed:
            raise RuntimeError("Call final_preprocessing() before loading samples")
        image = self.normalize_image(self._read_image(index))
        return image, self._read_mask(index), self.patch_info[index]


def calculate_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn
    return {
        "pixel_accuracy": (tp + tn) / total if total else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "f1_dice_score": (
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        ),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def save_visualization(image, target, prediction, info, output_dir):
    patch_id = patch_id_from_info(info)
    rgb = image[:3].permute(1, 2, 0).numpy()
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(rgb)
    axes[0].set_title("Input RGB")
    axes[1].imshow(target.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")
    axes[2].imshow(prediction.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Prediction")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"patch_{patch_id}")
    figure.tight_layout()
    figure.savefig(
        output_dir / f"prediction_patch_{patch_id}.png", dpi=150
    )
    plt.close(figure)


def evaluate(checkpoint_path, output_dir):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    dataset = TestCloudDataset()
    original_test_samples = len(dataset)
    dataset.final_preprocessing()
    print(
        "Test samples after preprocessing:",
        len(dataset),
        "of",
        original_test_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )

    model = UNet(4, 1).to(DEVICE)
    state_dict = torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    tp = tn = fp = fn = 0
    requested_visualizations = set(VISUALIZATION_PATCH_IDS)
    saved_visualization_ids = set()
    with torch.inference_mode():
        for images, masks, infos in loader:
            logits = model(images.to(DEVICE, non_blocking=True))
            predictions = (logits >= 0).cpu()
            targets = masks.bool()
            tp += (predictions & targets).sum().item()
            tn += ((~predictions) & (~targets)).sum().item()
            fp += (predictions & (~targets)).sum().item()
            fn += ((~predictions) & targets).sum().item()

            for image, target, prediction, sample_index in zip(
                images, masks, predictions, range(images.size(0))
            ):
                sample_info = {
                    key: (
                        values[sample_index].item()
                        if isinstance(values[sample_index], torch.Tensor)
                        else values[sample_index]
                    )
                    for key, values in infos.items()
                }
                patch_id = patch_id_from_info(sample_info)
                if (
                    patch_id not in requested_visualizations
                    or patch_id in saved_visualization_ids
                ):
                    continue
                save_visualization(
                    image, target, prediction, sample_info, output_dir
                )
                saved_visualization_ids.add(patch_id)

    missing_visualizations = sorted(
        requested_visualizations - saved_visualization_ids
    )
    if missing_visualizations:
        print(
            "WARNING: requested visualizations not found after preprocessing:",
            missing_visualizations,
        )

    metrics = calculate_metrics(tp, tn, fp, fn)
    metrics.update(
        {
            "original_test_samples": original_test_samples,
            "test_samples": len(dataset),
            "visualizations_saved": len(saved_visualization_ids),
            "visualization_patch_ids": sorted(saved_visualization_ids),
            "missing_visualization_patch_ids": missing_visualizations,
            "checkpoint": str(checkpoint_path),
            "device": str(DEVICE),
            "ground_truth_directory": str(TEST_GT_DIR),
        }
    )
    return metrics


def get_checkpoint_path():
    if BEST_MODEL_INFO_PATH.exists():
        with BEST_MODEL_INFO_PATH.open(encoding="utf-8") as file:
            return Path(json.load(file)["checkpoint"])
    return DEFAULT_CHECKPOINT_PATH


def main():
    slice_ground_truth_patches(overwrite=False)
    metrics = evaluate(get_checkpoint_path(), VISUALIZATIONS_DIR)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
