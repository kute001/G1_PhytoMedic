"""
PhytoMedic Cotton Disease Dataset Verification & Stratified Split Pipeline
========================================================================
Performs:
1. Recursive file enumeration for valid image extensions (.jpg, .jpeg, .png, .webp, .gif)
2. Integrity validation, corrupted image detection, and dimension measurement
3. Exact (SHA-256) and near-duplicate (dHash perceptual hash) detection
4. Group-aware stratified train (70%) / validation (15%) / test (15%) splitting (Seed=42)
   ensuring NO duplicate or near-duplicate leaks across splits
5. Output metadata generation:
   - datasets/metadata/dataset_summary.csv
   - datasets/metadata/duplicate_images.csv
   - datasets/metadata/class_mapping.json
   - datasets/metadata/train.csv
   - datasets/metadata/validation.csv
   - datasets/metadata/test.csv
6. Copying / organizing processed split folders in datasets/processed/
"""

import os
import shutil
import hashlib
import json
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Supported image extensions
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# Raw folder to class mapping
RAW_FOLDER_MAPPING = {
    "bacterial_blight": {"id": 0, "display_name": "Bacterial Blight"},
    "healthy": {"id": 1, "display_name": "Healthy"},
    "fussarium_wilt": {"id": 2, "display_name": "Fusarium Wilt"},
    "curl_virus": {"id": 3, "display_name": "Curl Virus"}
}


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """
    Computes difference perceptual hash (dHash) for an image.
    Resizes image to (hash_size + 1, hash_size) grayscale and compares adjacent pixels.
    """
    # Convert to grayscale and resize to (width=9, height=8)
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(resized.getdata())
    
    # Compare adjacent pixels in each row
    difference = []
    for row in range(hash_size):
        row_offset = row * (hash_size + 1)
        for col in range(hash_size):
            pixel_left = pixels[row_offset + col]
            pixel_right = pixels[row_offset + col + 1]
            difference.append(pixel_left > pixel_right)
            
    # Convert bool array to 64-bit integer
    decimal_val = 0
    for idx, val in enumerate(difference):
        if val:
            decimal_val |= 1 << idx
    return decimal_val


def hamming_distance(hash1: int, hash2: int) -> int:
    """Returns the Hamming distance between two 64-bit integers."""
    x = hash1 ^ hash2
    return bin(x).count('1')


def main():
    random.seed(42)
    np.random.seed(42)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_cotton_dir = os.path.join(project_root, "datasets", "raw", "cotton")
    metadata_dir = os.path.join(project_root, "datasets", "metadata")
    processed_dir = os.path.join(project_root, "datasets", "processed")

    os.makedirs(metadata_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    print(f"[1/6] Scanning raw images in: {raw_cotton_dir}")
    
    all_records = []
    class_stats = defaultdict(lambda: {
        "total": 0, "corrupted": 0, "widths": [], "heights": []
    })

    # 1. Enumerate and check images
    for folder_name, meta in RAW_FOLDER_MAPPING.items():
        folder_path = os.path.join(raw_cotton_dir, folder_name)
        if not os.path.exists(folder_path):
            print(f"[WARNING] Folder {folder_path} does not exist!")
            continue

        for root, _, files in os.walk(folder_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext not in VALID_EXTENSIONS:
                    continue

                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, project_root).replace("\\", "/")
                class_stats[meta["display_name"]]["total"] += 1

                # Check readability and dimensions
                is_corrupt = False
                width, height = 0, 0
                sha256_hash = ""
                dhash_val = None

                try:
                    with Image.open(full_path) as img:
                        img.verify()
                    # Reopen to get dimensions and compute dHash (verify() closes file)
                    with Image.open(full_path) as img:
                        width, height = img.size
                        class_stats[meta["display_name"]]["widths"].append(width)
                        class_stats[meta["display_name"]]["heights"].append(height)
                        sha256_hash = compute_sha256(full_path)
                        dhash_val = compute_dhash(img)
                except Exception as e:
                    print(f"[CORRUPT] Failed reading {rel_path}: {e}")
                    is_corrupt = True
                    class_stats[meta["display_name"]]["corrupted"] += 1

                all_records.append({
                    "file_name": file,
                    "rel_path": rel_path,
                    "full_path": full_path,
                    "class_id": meta["id"],
                    "class_name": meta["display_name"],
                    "folder_name": folder_name,
                    "is_corrupt": is_corrupt,
                    "width": width,
                    "height": height,
                    "sha256": sha256_hash,
                    "dhash": dhash_val
                })

    print(f"  Scanned {len(all_records)} total images.")
    for cname, s in class_stats.items():
        print(f"  - {cname}: {s['total']} images (Corrupted: {s['corrupted']})")

    # Filter out corrupted images
    valid_records = [r for r in all_records if not r["is_corrupt"]]
    print(f"[2/6] Identifying exact and near-duplicates on {len(valid_records)} valid images...")

    # Exact duplicates via SHA-256
    sha_map = defaultdict(list)
    for r in valid_records:
        sha_map[r["sha256"]].append(r)

    # Near duplicates via dHash (Hamming distance <= 2 within same class)
    # Build graph of duplicate relationships to partition into connected components
    parent = {}
    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]
    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(len(valid_records)):
        parent[i] = i

    duplicate_pairs = []

    # Check exact duplicates
    for sha, group in sha_map.items():
        if len(group) > 1:
            first_idx = valid_records.index(group[0])
            for other in group[1:]:
                other_idx = valid_records.index(other)
                union(first_idx, other_idx)
                duplicate_pairs.append({
                    "img1": group[0]["rel_path"],
                    "img2": other["rel_path"],
                    "class_name": group[0]["class_name"],
                    "type": "exact_sha256",
                    "hash_diff": 0
                })

    # Check near duplicates within each class using dHash
    class_grouped_records = defaultdict(list)
    for idx, r in enumerate(valid_records):
        class_grouped_records[r["class_id"]].append((idx, r))

    for cid, items in class_grouped_records.items():
        n = len(items)
        for i in range(n):
            idx1, r1 = items[i]
            for j in range(i + 1, n):
                idx2, r2 = items[j]
                if r1["sha256"] == r2["sha256"]:
                    continue  # already handled
                dist = hamming_distance(r1["dhash"], r2["dhash"])
                if dist <= 2:  # perceptual near-duplicate threshold
                    union(idx1, idx2)
                    duplicate_pairs.append({
                        "img1": r1["rel_path"],
                        "img2": r2["rel_path"],
                        "class_name": r1["class_name"],
                        "type": "near_duplicate_dhash",
                        "hash_diff": dist
                    })

    # Assign group IDs
    group_map = defaultdict(list)
    for idx, r in enumerate(valid_records):
        grp = find(idx)
        r["group_id"] = grp
        group_map[grp].append(r)

    duplicate_groups = {g: items for g, items in group_map.items() if len(items) > 1}
    total_duplicate_images = sum(len(items) for items in duplicate_groups.values())
    print(f"  Found {len(duplicate_pairs)} duplicate relationships.")
    print(f"  Total duplicate groups: {len(duplicate_groups)}, containing {total_duplicate_images} images.")

    # Save duplicate_images.csv
    dup_rows = []
    for grp_id, items in duplicate_groups.items():
        primary = items[0]
        for idx, item in enumerate(items):
            dup_rows.append({
                "group_id": grp_id,
                "image_path": item["rel_path"],
                "class_name": item["class_name"],
                "duplicate_type": "exact_or_near",
                "role": "representative" if idx == 0 else "duplicate",
                "sha256": item["sha256"],
                "dhash": item["dhash"]
            })
    pd.DataFrame(dup_rows).to_csv(os.path.join(metadata_dir, "duplicate_images.csv"), index=False)
    print(f"  [SAVED] {os.path.join(metadata_dir, 'duplicate_images.csv')}")

    # Compute duplicate count per class
    dup_count_per_class = defaultdict(int)
    for grp_id, items in duplicate_groups.items():
        for item in items[1:]:  # count non-representatives as duplicates
            dup_count_per_class[item["class_name"]] += 1

    # Save dataset_summary.csv
    summary_rows = []
    for folder_name, meta in RAW_FOLDER_MAPPING.items():
        cname = meta["display_name"]
        st = class_stats[cname]
        widths = st["widths"] or [0]
        heights = st["heights"] or [0]
        summary_rows.append({
            "class_name": cname,
            "image_count": st["total"],
            "corrupted_count": st["corrupted"],
            "duplicate_count": dup_count_per_class[cname],
            "minimum_width": min(widths),
            "maximum_width": max(widths),
            "minimum_height": min(heights),
            "maximum_height": max(heights)
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(metadata_dir, "dataset_summary.csv"), index=False)
    print(f"[3/6] [SAVED] {os.path.join(metadata_dir, 'dataset_summary.csv')}")
    print(summary_df.to_string(index=False))

    # Save class_mapping.json
    class_mapping = {
        str(meta["id"]): meta["display_name"]
        for meta in RAW_FOLDER_MAPPING.values()
    }
    with open(os.path.join(metadata_dir, "class_mapping.json"), "w") as f:
        json.dump(class_mapping, f, indent=2)
    print(f"[4/6] [SAVED] {os.path.join(metadata_dir, 'class_mapping.json')}: {class_mapping}")

    # 4. Stratified Split with Group Leakage Prevention
    print("[5/6] Performing group-aware stratified 70/15/15 split...")
    # Group unique items by class
    # For each class, we have a list of groups (where each group is a list of records)
    class_to_groups = defaultdict(list)
    for grp_id, items in group_map.items():
        c_id = items[0]["class_id"]
        class_to_groups[c_id].append(items)

    train_records = []
    val_records = []
    test_records = []

    # Split group lists per class to ensure stratification and 0 leakage
    for c_id, groups in class_to_groups.items():
        # Deterministic shuffle using seed 42
        groups.sort(key=lambda g: g[0]["sha256"])  # reproducible base sort
        rng = random.Random(42 + c_id)
        rng.shuffle(groups)

        total_images_in_class = sum(len(g) for g in groups)
        target_train = int(round(total_images_in_class * 0.70))
        target_val = int(round(total_images_in_class * 0.15))
        # remaining is test

        curr_train_count = 0
        curr_val_count = 0

        for g in groups:
            g_size = len(g)
            if curr_train_count + g_size <= target_train or (curr_train_count < target_train and curr_val_count >= target_val):
                train_records.extend(g)
                curr_train_count += g_size
            elif curr_val_count + g_size <= target_val:
                val_records.extend(g)
                curr_val_count += g_size
            else:
                test_records.extend(g)

    print(f"  Split counts:")
    print(f"    Train:      {len(train_records)} images ({len(train_records)/len(valid_records)*100:.1f}%)")
    print(f"    Validation: {len(val_records)} images ({len(val_records)/len(valid_records)*100:.1f}%)")
    print(f"    Test:       {len(test_records)} images ({len(test_records)/len(valid_records)*100:.1f}%)")

    # Verify no group leaks across splits
    train_groups = set(r["group_id"] for r in train_records)
    val_groups = set(r["group_id"] for r in val_records)
    test_groups = set(r["group_id"] for r in test_records)

    leak_train_val = train_groups.intersection(val_groups)
    leak_train_test = train_groups.intersection(test_groups)
    leak_val_test = val_groups.intersection(test_groups)

    assert len(leak_train_val) == 0, f"Leakage detected between train and val: {leak_train_val}"
    assert len(leak_train_test) == 0, f"Leakage detected between train and test: {leak_train_test}"
    assert len(leak_val_test) == 0, f"Leakage detected between val and test: {leak_val_test}"
    print("  [LEAKAGE CHECK] PASSED! Zero group/duplicate leakage across splits.")

    # 5. Populate datasets/processed/ and save split CSVs
    print("[6/6] Writing split CSVs and organizing datasets/processed/ ...")

    def format_records(recs, split_name):
        formatted = []
        for r in recs:
            # Target path in datasets/processed/<split>/<class_name>/<file_name>
            target_class_dir = os.path.join(processed_dir, split_name, r["class_name"].lower().replace(" ", "_"))
            os.makedirs(target_class_dir, exist_ok=True)
            target_path = os.path.join(target_class_dir, r["file_name"])
            shutil.copy2(r["full_path"], target_path)
            
            proc_rel_path = os.path.relpath(target_path, project_root).replace("\\", "/")
            formatted.append({
                "image_path": proc_rel_path,
                "raw_image_path": r["rel_path"],
                "class_id": r["class_id"],
                "class_name": r["class_name"],
                "source_dataset": "cotton"
            })
        return formatted

    train_fmt = format_records(train_records, "train")
    val_fmt = format_records(val_records, "validation")
    test_fmt = format_records(test_records, "test")

    # Prompt specified columns: image_path, class_id, class_name, source_dataset
    cols = ["image_path", "class_id", "class_name", "source_dataset"]
    pd.DataFrame(train_fmt)[cols].to_csv(os.path.join(metadata_dir, "train.csv"), index=False)
    pd.DataFrame(val_fmt)[cols].to_csv(os.path.join(metadata_dir, "validation.csv"), index=False)
    pd.DataFrame(test_fmt)[cols].to_csv(os.path.join(metadata_dir, "test.csv"), index=False)

    print(f"  [SAVED] {os.path.join(metadata_dir, 'train.csv')}")
    print(f"  [SAVED] {os.path.join(metadata_dir, 'validation.csv')}")
    print(f"  [SAVED] {os.path.join(metadata_dir, 'test.csv')}")

    # Per class breakdown table
    breakdown = []
    for meta in RAW_FOLDER_MAPPING.values():
        cname = meta["display_name"]
        tr_c = sum(1 for r in train_fmt if r["class_name"] == cname)
        va_c = sum(1 for r in val_fmt if r["class_name"] == cname)
        te_c = sum(1 for r in test_fmt if r["class_name"] == cname)
        breakdown.append({
            "Class": cname,
            "Train": tr_c,
            "Validation": va_c,
            "Test": te_c,
            "Total": tr_c + va_c + te_c
        })
    print("\n[SPLIT DISTRIBUTION SUMMARY]")
    print(pd.DataFrame(breakdown).to_string(index=False))


if __name__ == "__main__":
    main()
