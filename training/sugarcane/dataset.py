import os
import logging
import pandas as pd
from PIL import Image
from typing import List, Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Dataset")


class SugarcaneDataset(Dataset):
    """
    PyTorch Dataset for Sugarcane Leaf Disease Classification.
    Loads RGB images and corresponding class indices.
    """
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[transforms.Compose] = None):
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            with Image.open(path) as img:
                image = img.convert("RGB")
        except Exception as e:
            logger.error(f"Error opening image at {path}: {e}")
            raise RuntimeError(f"Unreadable image detected at {path}: {e}")

        if self.transform is not None:
            image = self.transform(image)

        return image, label, path


def verify_dataset_integrity(data_dir: str, classes: List[str]) -> Tuple[List[str], List[str], List[Dict]]:
    """
    Scans the dataset directory, validates image read integrity with PIL,
    and returns verified image paths, string labels, and any corrupted file reports.
    Corrupted files are explicitly reported and logged (never silently deleted).
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found at: {data_dir}")

    verified_paths = []
    verified_labels = []
    corrupted_files = []

    logger.info(f"Initiating dataset integrity verification across {len(classes)} classes in '{data_dir}'...")

    for class_name in classes:
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_folder):
            logger.warning(f"Expected class directory '{class_folder}' does not exist!")
            continue

        file_list = sorted(os.listdir(class_folder))
        valid_count = 0

        for file_name in file_list:
            file_path = os.path.join(class_folder, file_name)
            if not os.path.isfile(file_path):
                continue

            try:
                with Image.open(file_path) as img:
                    img.verify()  # Check for file corruption
                # Second pass to ensure decoding works
                with Image.open(file_path) as img:
                    img.convert("RGB")
                verified_paths.append(file_path)
                verified_labels.append(class_name)
                valid_count += 1
            except Exception as err:
                logger.error(f"Corrupted / unreadable image found: {file_path} - Reason: {err}")
                corrupted_files.append({"file_path": file_path, "class": class_name, "error": str(err)})

        logger.info(f"Class '{class_name}': {valid_count} valid images verified.")

    logger.info(f"Integrity check complete: {len(verified_paths)} verified images, {len(corrupted_files)} corrupted files.")
    return verified_paths, verified_labels, corrupted_files


def create_stratified_splits(
    image_paths: List[str],
    labels: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    save_dir: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Creates reproducible, stratified train/validation/test splits (70/15/15).
    Saves CSV manifests for reproducibility.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    df = pd.DataFrame({"image_path": image_paths, "class_name": labels})
    
    # Map class name to integer index
    unique_classes = sorted(df["class_name"].unique())
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    df["label"] = df["class_name"].map(class_to_idx)

    # First split: Train (70%) vs Temp (30%)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        stratify=df["label"],
        random_state=random_seed,
        shuffle=True
    )

    # Second split: Temp (30%) split equally into Val (15%) and Test (15%)
    val_rel_ratio = val_ratio / (val_ratio + test_ratio)  # 0.15 / 0.30 = 0.50
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_rel_ratio,
        stratify=temp_df["label"],
        random_state=random_seed,
        shuffle=True
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        train_df.to_csv(os.path.join(save_dir, "train_split.csv"), index=False)
        val_df.to_csv(os.path.join(save_dir, "val_split.csv"), index=False)
        test_df.to_csv(os.path.join(save_dir, "test_split.csv"), index=False)
        logger.info(f"Split manifests successfully saved to '{save_dir}'.")

    logger.info(f"Data partitioning: Train={len(train_df)} ({len(train_df)/len(df):.1%}), "
                f"Val={len(val_df)} ({len(val_df)/len(df):.1%}), "
                f"Test={len(test_df)} ({len(test_df)/len(df):.1%})")

    return train_df, val_df, test_df


def get_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns train and evaluation transforms.
    Train: Resize, RandomHorizontalFlip, RandomVerticalFlip, ColorJitter, Normalize.
    Eval: Deterministic Resize, Normalize.
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return train_transform, eval_transform


def get_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Constructs PyTorch DataLoaders for train, validation, and test datasets.
    """
    train_transform, eval_transform = get_transforms(image_size=image_size, mean=mean, std=std)

    train_dataset = SugarcaneDataset(
        image_paths=train_df["image_path"].tolist(),
        labels=train_df["label"].tolist(),
        transform=train_transform
    )
    val_dataset = SugarcaneDataset(
        image_paths=val_df["image_path"].tolist(),
        labels=val_df["label"].tolist(),
        transform=eval_transform
    )
    test_dataset = SugarcaneDataset(
        image_paths=test_df["image_path"].tolist(),
        labels=test_df["label"].tolist(),
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader
