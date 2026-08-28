# ############################################################### #
# TASK1: Data Loading                                             #
# ############################################################### #
# This file mainly contains the CloudDataset class for loading and preprocessing data. The DataLoaders is for training and validation.
# It was prepared as part of GISTDA's Take-Home Examination – Part 4.
# **Author**: Parinda Pannoon (ปะรินดา พานนูน)


from pathlib import Path
import json
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class CloudDataset(Dataset):
    

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

        self.red_dir = self.data_dir / "train_red"
        self.green_dir = self.data_dir / "train_green"
        self.blue_dir = self.data_dir / "train_blue"
        self.nir_dir = self.data_dir / "train_nir"
        self.mask_dir = self.data_dir / "train_gt"
        self.processed_samples = None
        self.sample_specs = None

        # Use the red folder to get the list of patch names
        self.red_files = sorted(self.red_dir.glob("*.TIF"))
        if len(self.red_files) == 0:
            raise FileNotFoundError(f"No TIF files were found in {self.red_dir}")

    def __len__(self):
        if self.sample_specs is not None:
            return len(self.sample_specs)

        return len(self.red_files)

    def read_tif(self, file_path):
        """Read one TIF file and return its first band."""
        with rasterio.open(file_path) as tif_file:
            array = tif_file.read(1)
        return array.astype(np.float32)

    def get_raw_data(self, index):
        """Return the original four-band image and original mask."""
        red_path = self.red_files[index]
        patch_name = red_path.name.replace("red_patch_", "")

        red = self.read_tif(self.red_dir / f"red_patch_{patch_name}")
        green = self.read_tif(self.green_dir / f"green_patch_{patch_name}")
        blue = self.read_tif(self.blue_dir / f"blue_patch_{patch_name}")
        nir = self.read_tif(self.nir_dir / f"nir_patch_{patch_name}")

        # The matrix shape is (4, height, width).
        image = np.stack([red, green, blue, nir], axis=0)

        # Read the masks
        mask_path = self.mask_dir / f"gt_patch_{patch_name}"
        mask = self.read_tif(mask_path)
        mask = np.expand_dims(mask, axis=0)

        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()
        return image, mask

    def __getitem__(self, index):
        """Load, normalize, and optionally augment one sample on demand."""
        if self.sample_specs is None:
            return self.get_raw_data(index)

        source_index, transform = self.sample_specs[index]
        image, mask = self.get_raw_data(source_index)
        image = self.normalize_image(image)

        if transform == "flip":
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])
        elif transform == "rotate":
            image = torch.rot90(image, k=1, dims=[1, 2])
            mask = torch.rot90(mask, k=1, dims=[1, 2])

        return image, mask

    # Preprocessing, data augmentation and exclude mean zero functions
    def normalize_image(self, image):
        
        image = image.float()
        minimum = image.amin(dim=(1, 2), keepdim=True)
        maximum = image.amax(dim=(1, 2), keepdim=True)
        scale = maximum - minimum
        return torch.where(scale > 0, (image - minimum) / scale, 0.0)

    def augment_raw_data(self, image, mask):
        
        cloud_coverage_percentage = (
            (mask > 0).float().mean().item() * 100
        )

        if (
            cloud_coverage_percentage < 85
            or cloud_coverage_percentage >= 95
        ):
            return None

        # Flip the width direction for all four bands and the mask.
        flipped_image = torch.flip(image, dims=[2])
        flipped_mask = torch.flip(mask, dims=[2])

        # Rotate all four bands and the mask by 90 degrees.
        rotated_image = torch.rot90(image, k=1, dims=[1, 2])
        rotated_mask = torch.rot90(mask, k=1, dims=[1, 2])

        return (
            flipped_image,
            flipped_mask,
            rotated_image,
            rotated_mask,
        )

    def get_non_zero_file_lists(self):
        
        filtered_red_files = []
        filtered_green_files = []
        filtered_blue_files = []
        filtered_nir_files = []
        filtered_mask_files = []

        for red_file in self.red_files:
            patch_name = red_file.name.replace("red_patch_", "")

            green_file = self.green_dir / f"green_patch_{patch_name}"
            blue_file = self.blue_dir / f"blue_patch_{patch_name}"
            nir_file = self.nir_dir / f"nir_patch_{patch_name}"
            mask_file = self.mask_dir / f"gt_patch_{patch_name}"

            red = self.read_tif(red_file)
            green = self.read_tif(green_file)
            blue = self.read_tif(blue_file)
            nir = self.read_tif(nir_file)

            # Exclude the patches if any image band has mean 0.
            if (
                red.mean() == 0
                or green.mean() == 0
                or blue.mean() == 0
                or nir.mean() == 0
            ):
                continue

            filtered_red_files.append(red_file)
            filtered_green_files.append(green_file)
            filtered_blue_files.append(blue_file)
            filtered_nir_files.append(nir_file)
            filtered_mask_files.append(mask_file)

        return (
            filtered_red_files,
            filtered_green_files,
            filtered_blue_files,
            filtered_nir_files,
            filtered_mask_files,
        )

    def exclude_zero_mean_images(self):
        
        self.processed_samples = None
        filtered_file_lists = self.get_non_zero_file_lists()

        # The red list controls the dataset length and patch names.
        self.red_files = filtered_file_lists[0]

        return filtered_file_lists

    # FINAL PREPROCESSING FUNCTION
    def final_preprocessing(self):
        
        cache_path = self.data_dir / ".cloud_dataset_index.json"
        cache = None
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if cache.get("source_count") != len(self.red_files):
                    cache = None
            except (OSError, ValueError):
                cache = None

        if cache is None:
            valid_names = []
            augment_names = set()
            total_files = len(self.red_files)
            for scan_index, red_file in enumerate(self.red_files, start=1):
                if scan_index % 500 == 0 or scan_index == total_files:
                    print(
                        f"Indexing dataset: {scan_index}/{total_files}",
                        flush=True,
                    )
                patch_name = red_file.name.replace("red_patch_", "")
                band_paths = (
                    red_file,
                    self.green_dir / f"green_patch_{patch_name}",
                    self.blue_dir / f"blue_patch_{patch_name}",
                    self.nir_dir / f"nir_patch_{patch_name}",
                )
                if any(self.read_tif(path).mean() == 0 for path in band_paths):
                    continue

                valid_names.append(red_file.name)
                mask = self.read_tif(self.mask_dir / f"gt_patch_{patch_name}")
                coverage = float(np.count_nonzero(mask)) / mask.size * 100.0
                if 85.0 <= coverage < 95.0:
                    augment_names.add(red_file.name)

            cache = {
                "source_count": len(self.red_files),
                "valid_names": valid_names,
                "augment_names": sorted(augment_names),
            }
            cache_path.write_text(json.dumps(cache), encoding="utf-8")

        self.red_files = [self.red_dir / name for name in cache["valid_names"]]
        augment_names = set(cache["augment_names"])
        self.sample_specs = []
        for index, red_file in enumerate(self.red_files):
            self.sample_specs.append((index, "original"))
            if red_file.name in augment_names:
                self.sample_specs.append((index, "flip"))
                self.sample_specs.append((index, "rotate"))

        return self


def create_dataloaders(
    data_dir="Dataset/38-Cloud_training",
    batch_size=32,
    validation_size=0.20,
    random_seed=42,
    num_workers=4,
):
    """Make DataLoaders from the fully preprocessed dataset."""

    if validation_size <= 0 or validation_size >= 1:
        raise ValueError("validation_size must be between 0 and 1")

    full_dataset = CloudDataset(data_dir)
    full_dataset.final_preprocessing()

    validation_count = int(len(full_dataset) * validation_size)
    training_count = len(full_dataset) - validation_count

    generator = torch.Generator().manual_seed(random_seed)
    train_dataset, validation_dataset = random_split(
        full_dataset,
        [training_count, validation_count],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return train_loader, validation_loader
