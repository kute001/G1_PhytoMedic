"""
PhytoMedic Soybean Dataset Ingestion, Extraction, Verification & Stratified Split Pipeline
========================================================================================
Steps executed:
1. Copy raw 6 ZIP files from c:\\sugarcane_model\\soyabean\\ to C:\\PhytoMedicData\\soyabean\\
2. Verify all 6 ZIP files in C:\\PhytoMedicData\\soyabean\\
3. Extract each ZIP to C:\\PhytoMedicData\\soyabean\\extracted\\ with standardized class folders:
   - healthy/
   - rust/
   - mosaic_virus/
   - septoria_brown_spot/
   - frogeye_leaf_spot/
   - pest_attack/
4. Audit & Verification:
   - Detect corrupted / unreadable images
   - Compute exact duplicate images (SHA-256)
   - Compute near-duplicate images (dHash perceptual hash, Hamming distance <= 3)
   - Measure dimensions (min, max, mean width/height)
   - Check class imbalance
   - Write datasets/soybean/metadata/dataset_summary.csv & class_mapping.json
5. Stratified Group Split (70% Train, 15% Val, 15% Test, Seed 42):
   - Group duplicate / near-duplicate clusters together so no group leaks across splits
   - Write train.csv, validation.csv, test.csv
"""

import os
import sys
import shutil
import zipfile
import hashlib
import json
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# Ensure output encoding handles characters cleanly
sys.stdout.reconfigure(encoding='utf-8')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

SRC_ZIP_DIR = r"c:\sugarcane_model\soyabean"
TARGET_DATA_DIR = r"C:\PhytoMedicData\soyabean"
EXTRACTED_DIR = os.path.join(TARGET_DATA_DIR, "extracted")
METADATA_DIR = r"c:\sugarcane_model\datasets\soybean\metadata"

ZIP_TO_CLASS = {
    "Healthy_Soyabean.zip": {
        "folder": "healthy",
        "id": 0,
        "name": "Healthy"
    },
    "Soyabean_Rust.zip": {
        "folder": "rust",
        "id": 1,
        "name": "Rust"
    },
    "Soyabean_Mosaic.zip": {
        "folder": "mosaic_virus",
        "id": 2,
        "name": "Mosaic Virus"
    },
    "Soyabean_Spectoria_Brown_Spot.zip": {
        "folder": "septoria_brown_spot",
        "id": 3,
        "name": "Septoria Brown Spot"
    },
    "Soyabean_Frog_Leaf_Eye.zip": {
        "folder": "frogeye_leaf_spot",
        "id": 4,
        "name": "Frogeye Leaf Spot"
    },
    "Caterpillar and Semilooper Pest Attack.zip": {
        "folder": "pest_attack",
        "id": 5,
        "name": "Caterpillar/Semilooper Pest Attack"
    }
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file for exact duplicate detection."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """
    Computes difference perceptual hash (dHash) for near-duplicate detection.
    Compares adjacent pixels across rows on a grayscale resized image.
    """
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(resized.getdata())
    diff = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            diff.append(pixels[offset + col] > pixels[offset + col + 1])
    hash_val = 0
    for idx, val in enumerate(diff):
        if val:
            hash_val |= 1 << idx
    return hash_val


def hamming_distance(h1: int, h2: int) -> int:
    """Returns the Hamming distance between two 64-bit integer hashes."""
    return bin(h1 ^ h2).count('1')


def step1_copy_zips():
    print("=" * 60)
    print("STEP 1: COPYING ZIP FILES TO LOCAL DATA LOCATION")
    print(f"Target directory: {TARGET_DATA_DIR}")
    print("=" * 60)

    os.makedirs(TARGET_DATA_DIR, exist_ok=True)

    for zip_name in ZIP_TO_CLASS.keys():
        src_path = os.path.join(SRC_ZIP_DIR, zip_name)
        dst_path = os.path.join(TARGET_DATA_DIR, zip_name)

        if not os.path.exists(src_path):
            raise FileNotFoundError(f"Source ZIP file not found: {src_path}")

        src_size = os.path.getsize(src_path)
        if os.path.exists(dst_path) and os.path.getsize(dst_path) == src_size:
            print(f"  [OK] Already copied: {zip_name} ({src_size / (1024*1024):.1f} MB)")
        else:
            print(f"  Copying {zip_name} ({src_size / (1024*1024):.1f} MB)...")
            shutil.copy2(src_path, dst_path)
            print(f"  [DONE] Copied: {zip_name}")

    # Verify all 6 ZIP files exist and are non-empty
    print("\nVerifying all six ZIP files in target directory:")
    for zip_name in ZIP_TO_CLASS.keys():
        p = os.path.join(TARGET_DATA_DIR, zip_name)
        if not os.path.exists(p):
            raise RuntimeError(f"Verification FAILED: {p} does not exist.")
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"  VERIFIED: {zip_name} -> {size_mb:.2f} MB")
    print("STEP 1 COMPLETE: All 6 ZIP files safely copied and verified.\n")


def step2_extract_dataset():
    print("=" * 60)
    print("STEP 2: EXTRACTING ZIP FILES INTO STANDARDIZED CLASS FOLDERS")
    print(f"Destination: {EXTRACTED_DIR}")
    print("=" * 60)

    os.makedirs(EXTRACTED_DIR, exist_ok=True)

    for zip_name, meta in ZIP_TO_CLASS.items():
        zip_path = os.path.join(TARGET_DATA_DIR, zip_name)
        target_class_dir = os.path.join(EXTRACTED_DIR, meta["folder"])
        os.makedirs(target_class_dir, exist_ok=True)

        print(f"\nProcessing {zip_name} -> {meta['folder']}/")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            namelist = zf.namelist()
            extracted_count = 0
            for member in namelist:
                # Skip directories and mac metadata
                if member.endswith('/') or member.startswith('__MACOSX') or 'Thumbs.db' in member:
                    continue
                ext = os.path.splitext(member)[1].lower()
                if ext not in VALID_EXTENSIONS:
                    continue

                filename = os.path.basename(member)
                dest_file_path = os.path.join(target_class_dir, filename)

                # Handle potential filename collisions within the same class
                if os.path.exists(dest_file_path):
                    # Check if contents match
                    existing_size = os.path.getsize(dest_file_path)
                    member_size = zf.getinfo(member).file_size
                    if existing_size != member_size:
                        base, ext_part = os.path.splitext(filename)
                        dest_file_path = os.path.join(target_class_dir, f"{base}_{extracted_count}{ext_part}")

                if not os.path.exists(dest_file_path):
                    with zf.open(member) as src_f, open(dest_file_path, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                extracted_count += 1

            print(f"  Extracted {extracted_count} valid image files into {target_class_dir}")

    print("\nSTEP 2 COMPLETE: All classes extracted.\n")


def step3_and_5_verify_and_split():
    print("=" * 60)
    print("STEP 3 & 5: DATASET AUDIT, DEDUPLICATION & STRATIFIED SPLIT")
    print("=" * 60)

    os.makedirs(METADATA_DIR, exist_ok=True)

    # 1. Audit every class directory
    records = []
    corrupted_records = []
    class_stats = {}

    sha256_to_first = {}  # sha256 -> record
    dhash_clusters = []   # list of (dhash, cluster_id)

    print("\nScanning extracted images for corruption and duplicates...")

    for zip_name, meta in ZIP_TO_CLASS.items():
        folder_name = meta["folder"]
        class_id = meta["id"]
        display_name = meta["name"]
        class_dir = os.path.join(EXTRACTED_DIR, folder_name)

        files = sorted(os.listdir(class_dir))
        total_in_class = 0
        corrupted_in_class = 0
        exact_dups_in_class = 0
        near_dups_in_class = 0

        widths = []
        heights = []

        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTENSIONS:
                continue

            total_in_class += 1
            fpath = os.path.join(class_dir, fname)
            file_size = os.path.getsize(fpath)

            # Verification: Test PIL readability and integrity
            try:
                with Image.open(fpath) as img:
                    img.verify()
                # Re-open for actual processing (verify closes/invalidates the image)
                with Image.open(fpath) as img:
                    img = img.convert("RGB")
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                    dhash_val = compute_dhash(img)
            except Exception as e:
                corrupted_in_class += 1
                corrupted_records.append({
                    "file_path": fpath,
                    "class_name": display_name,
                    "error": str(e)
                })
                continue

            sha256_val = compute_sha256(fpath)
            is_exact_dup = False
            dup_of = None

            if sha256_val in sha256_to_first:
                is_exact_dup = True
                exact_dups_in_class += 1
                dup_of = sha256_to_first[sha256_val]["file_path"]
            else:
                sha256_to_first[sha256_val] = {
                    "file_path": fpath,
                    "class_id": class_id
                }

            # Check near duplicate against existing dhashes in same class
            is_near_dup = False
            assigned_cluster_id = None

            for cluster_hash, c_id, c_class in dhash_clusters:
                if c_class == class_id and hamming_distance(dhash_val, cluster_hash) <= 3:
                    is_near_dup = True
                    assigned_cluster_id = c_id
                    break

            if not is_near_dup:
                assigned_cluster_id = len(dhash_clusters)
                dhash_clusters.append((dhash_val, assigned_cluster_id, class_id))
            else:
                near_dups_in_class += 1

            records.append({
                "file_path": fpath,
                "file_name": fname,
                "folder": folder_name,
                "class_id": class_id,
                "class_name": display_name,
                "file_size": file_size,
                "width": w,
                "height": h,
                "sha256": sha256_val,
                "dhash": dhash_val,
                "is_exact_dup": is_exact_dup,
                "is_near_dup": is_near_dup,
                "cluster_id": assigned_cluster_id
            })

        valid_in_class = total_in_class - corrupted_in_class
        class_stats[display_name] = {
            "class_name": display_name,
            "folder": folder_name,
            "class_id": class_id,
            "image_count": total_in_class,
            "valid_images": valid_in_class,
            "corrupted_images": corrupted_in_class,
            "duplicate_images": exact_dups_in_class,
            "near_duplicate_images": near_dups_in_class,
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "avg_width": round(sum(widths) / len(widths), 1) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "avg_height": round(sum(heights) / len(heights), 1) if heights else 0,
        }

    # Save dataset_summary.csv
    summary_df = pd.DataFrame(list(class_stats.values()))
    summary_csv_path = os.path.join(METADATA_DIR, "dataset_summary.csv")
    summary_df[["class_name", "image_count", "valid_images", "corrupted_images", "duplicate_images"]].to_csv(
        summary_csv_path, index=False
    )
    print(f"\nSaved dataset summary to: {summary_csv_path}")
    print("\nDataset Summary Table:")
    print(summary_df[["class_id", "class_name", "image_count", "valid_images", "corrupted_images", "duplicate_images", "avg_width", "avg_height"]].to_string(index=False))

    # Save class_mapping.json
    class_mapping = {
        0: "Healthy",
        1: "Rust",
        2: "Mosaic Virus",
        3: "Septoria Brown Spot",
        4: "Frogeye Leaf Spot",
        5: "Caterpillar/Semilooper Pest Attack"
    }
    mapping_json_path = os.path.join(METADATA_DIR, "class_mapping.json")
    with open(mapping_json_path, "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=4)
    print(f"Saved class mapping to: {mapping_json_path}")

    # =========================================================================
    # Stratified Split (70% Train, 15% Val, 15% Test) with Cluster Grouping
    # =========================================================================
    print("\n" + "=" * 60)
    print("CREATING STRATIFIED TRAIN (70%) / VAL (15%) / TEST (15%) SPLITS")
    print("=" * 60)

    # Use only valid images
    valid_records = [r for r in records if not r["is_exact_dup"]]
    print(f"Total valid non-exact-duplicate images: {len(valid_records)}")

    # Group records by class_id and cluster_id
    # All records belonging to the same cluster_id MUST go into the same split
    train_records = []
    val_records = []
    test_records = []

    for cid in range(6):
        c_records = [r for r in valid_records if r["class_id"] == cid]
        # Group by cluster_id
        cluster_map = defaultdict(list)
        for r in c_records:
            cluster_map[r["cluster_id"]].append(r)

        clusters = list(cluster_map.values())
        random.seed(RANDOM_SEED + cid)
        random.shuffle(clusters)

        total_images_in_c = len(c_records)
        target_train = int(round(0.70 * total_images_in_c))
        target_val = int(round(0.15 * total_images_in_c))
        # remainder to test

        cur_train, cur_val, cur_test = [], [], []
        for cluster in clusters:
            if len(cur_train) < target_train:
                cur_train.extend(cluster)
            elif len(cur_val) < target_val:
                cur_val.extend(cluster)
            else:
                cur_test.extend(cluster)

        train_records.extend(cur_train)
        val_records.extend(cur_val)
        test_records.extend(cur_test)

        print(f"  Class {cid} ({class_mapping[cid]}): Total={total_images_in_c} -> Train={len(cur_train)}, Val={len(cur_val)}, Test={len(cur_test)}")

    # Convert to DataFrames and save
    train_df = pd.DataFrame(train_records)
    val_df = pd.DataFrame(val_records)
    test_df = pd.DataFrame(test_records)

    # Format for downstream PyTorch training
    for split_name, df, path in [
        ("train", train_df, os.path.join(METADATA_DIR, "train.csv")),
        ("validation", val_df, os.path.join(METADATA_DIR, "validation.csv")),
        ("test", test_df, os.path.join(METADATA_DIR, "test.csv"))
    ]:
        out_df = df[["file_path", "class_id", "class_name", "folder", "width", "height", "cluster_id"]]
        out_df.to_csv(path, index=False)
        print(f"Saved {split_name} split ({len(df)} images) to {path}")

    # Verify zero cluster leak between splits
    train_clusters = set(train_df["cluster_id"].unique())
    val_clusters = set(val_df["cluster_id"].unique())
    test_clusters = set(test_df["cluster_id"].unique())

    overlap_tv = train_clusters.intersection(val_clusters)
    overlap_tt = train_clusters.intersection(test_clusters)
    overlap_vt = val_clusters.intersection(test_clusters)

    print("\nSplit Leakage Verification:")
    print(f"  Train-Val cluster overlap: {len(overlap_tv)}")
    print(f"  Train-Test cluster overlap: {len(overlap_tt)}")
    print(f"  Val-Test cluster overlap: {len(overlap_vt)}")
    if len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0:
        print("  [SUCCESS] ZERO cluster leakage verified across Train, Validation, and Test splits.")
    else:
        raise RuntimeError("Cluster leakage detected between splits!")

    total_split_images = len(train_df) + len(val_df) + len(test_df)
    print(f"\nOverall Split Totals: Train={len(train_df)} ({len(train_df)/total_split_images*100:.1f}%), "
          f"Val={len(val_df)} ({len(val_df)/total_split_images*100:.1f}%), "
          f"Test={len(test_df)} ({len(test_df)/total_split_images*100:.1f}%) | Total: {total_split_images}")


if __name__ == "__main__":
    step1_copy_zips()
    step2_extract_dataset()
    step3_and_5_verify_and_split()
    print("\nALL PREPARATION STEPS COMPLETED SUCCESSFULLY!")
