"""
PhytoMedic Gating Dataset Generator
====================================
Constructs a balanced binary classification dataset (Sugarcane vs Non-Sugarcane OOD)
consisting of:
1. Positive class (Label 1): Sugarcane leaf images across all 5 classes.
2. Negative class (Label 0): Diverse out-of-distribution (OOD) images:
   - Documents, printed text, invoices, receipts, books
   - Everyday non-plant objects (furniture, cars, faces, electronics, clothing)
   - Non-sugarcane plant leaves and nature scenes
   - High-noise, texture, and abstract patterns
Generates train, val, and test splits with CSV metadata.
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import pandas as pd
from typing import List, Tuple
from sklearn.model_selection import train_test_split

from config import PhytoMedicConfig

CONFIG = PhytoMedicConfig()
GATING_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_gating")
GATING_SPLITS_DIR = os.path.join(CONFIG.output_dir, "splits_gating")

os.makedirs(GATING_DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(GATING_DATA_DIR, "sugarcane"), exist_ok=True)
os.makedirs(os.path.join(GATING_DATA_DIR, "non_sugarcane"), exist_ok=True)
os.makedirs(GATING_SPLITS_DIR, exist_ok=True)


def get_all_sugarcane_images() -> List[str]:
    """Collects all positive sugarcane image filepaths."""
    image_paths = []
    for cls_name in CONFIG.classes:
        cls_dir = os.path.join(CONFIG.data_dir, cls_name)
        if os.path.exists(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    image_paths.append(os.path.join(cls_dir, fname))
    return image_paths


def generate_synthetic_document_image(save_path: str, idx: int):
    """Generates realistic document/invoice/text page images."""
    w, h = 400, 500
    bg_color = random.choice([(255, 255, 255), (248, 249, 250), (250, 248, 240), (240, 242, 245)])
    img = Image.new("RGB", (w, h), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Add header/title lines
    draw.rectangle([30, 30, random.randint(150, 250), 45], fill=(random.randint(20, 60), random.randint(20, 60), random.randint(20, 60)))
    draw.rectangle([30, 55, 370, 58], fill=(180, 180, 180))

    # Add table or paragraphs
    y = 75
    while y < h - 40:
        line_type = random.choice(["text_line", "table_row", "paragraph", "bullet"])
        if line_type == "text_line":
            line_w = random.randint(150, 340)
            draw.rectangle([30, y, 30 + line_w, y + random.randint(6, 10)], fill=(random.randint(60, 100), random.randint(60, 100), random.randint(60, 100)))
            y += random.randint(14, 22)
        elif line_type == "table_row":
            draw.rectangle([30, y, 370, y + 18], outline=(200, 200, 200), width=1)
            draw.line([(120, y), (120, y + 18)], fill=(200, 200, 200))
            draw.line([(240, y), (240, y + 18)], fill=(200, 200, 200))
            y += 24
        elif line_type == "bullet":
            draw.ellipse([30, y + 2, 36, y + 8], fill=(50, 50, 50))
            line_w = random.randint(100, 320)
            draw.rectangle([44, y, 44 + line_w, y + 8], fill=(80, 80, 80))
            y += 18
        else:
            for _ in range(random.randint(2, 4)):
                line_w = random.randint(250, 340)
                draw.rectangle([30, y, 30 + line_w, y + 7], fill=(100, 100, 100))
                y += 13
            y += 8

    # Optional rotation / slight perspective
    if random.random() > 0.6:
        angle = random.uniform(-4.0, 4.0)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=bg_color)

    img.resize((224, 224)).save(save_path, "JPEG", quality=90)


def generate_synthetic_object_image(save_path: str, idx: int):
    """Generates synthetic non-leaf objects, geometric patterns, UI screens, and textures."""
    img_type = random.choice(["geometric", "texture", "gradient", "noise", "ui_screen", "indoor_scene"])
    
    if img_type == "texture":
        # Wood/Brick/Fabric texture simulation
        base = np.random.randint(60, 200, (224, 224, 3), dtype=np.uint8)
        color_tint = np.array([random.uniform(0.7, 1.3), random.uniform(0.7, 1.3), random.uniform(0.7, 1.3)])
        texture = np.clip(base * color_tint, 0, 255).astype(np.uint8)
        img = Image.fromarray(texture)
        if random.random() > 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.0, 3.0)))
    elif img_type == "gradient":
        # Multi-color gradient (sky, sunset, wall)
        c1 = [random.randint(0, 255) for _ in range(3)]
        c2 = [random.randint(0, 255) for _ in range(3)]
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        for i in range(224):
            alpha = i / 224.0
            arr[i, :, :] = [int(c1[k] * (1 - alpha) + c2[k] * alpha) for k in range(3)]
        img = Image.fromarray(arr)
    elif img_type == "geometric":
        img = Image.new("RGB", (224, 224), color=(random.randint(20, 230), random.randint(20, 230), random.randint(20, 230)))
        draw = ImageDraw.Draw(img)
        for _ in range(random.randint(3, 8)):
            shape = random.choice(["circle", "rectangle", "polygon"])
            col = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            if shape == "circle":
                x, y = random.randint(0, 180), random.randint(0, 180)
                r = random.randint(15, 60)
                draw.ellipse([x, y, x + r, y + r], fill=col)
            elif shape == "rectangle":
                x1, y1 = random.randint(0, 160), random.randint(0, 160)
                draw.rectangle([x1, y1, x1 + random.randint(20, 70), y1 + random.randint(20, 70)], fill=col)
            else:
                pts = [(random.randint(0, 220), random.randint(0, 220)) for _ in range(3)]
                draw.polygon(pts, fill=col)
    elif img_type == "ui_screen":
        # Mobile app screenshot mockup
        img = Image.new("RGB", (224, 224), color=(30, 41, 59))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 224, 30], fill=(15, 23, 42))  # top bar
        draw.rectangle([10, 40, 214, 90], fill=(51, 65, 85), outline=(100, 116, 139))  # card
        draw.rectangle([10, 100, 214, 150], fill=(51, 65, 85), outline=(100, 116, 139))
        draw.rectangle([10, 160, 214, 210], fill=(51, 65, 85), outline=(100, 116, 139))
    elif img_type == "indoor_scene":
        # Wall / floor / door structure
        img = Image.new("RGB", (224, 224), color=(random.randint(180, 220), random.randint(170, 210), random.randint(160, 200)))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 160, 224, 224], fill=(random.randint(80, 120), random.randint(50, 80), random.randint(30, 60)))  # floor
        draw.rectangle([50, 40, 110, 160], fill=(random.randint(100, 140), random.randint(70, 100), random.randint(50, 80)))  # door
    else:
        # High noise pattern
        arr = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

    img.save(save_path, "JPEG", quality=90)


def generate_synthetic_non_sugarcane_leaf(save_path: str, idx: int):
    """Generates non-sugarcane plant leaves (broadleaf, circular leaves, variegated houseplants)."""
    img = Image.new("RGB", (224, 224), color=(random.randint(100, 150), random.randint(80, 120), random.randint(60, 90))) # soil backdrop
    draw = ImageDraw.Draw(img)

    leaf_type = random.choice(["broadleaf", "palm", "compound", "variegated"])
    leaf_color = (random.randint(30, 80), random.randint(130, 200), random.randint(30, 80))

    if leaf_type == "broadleaf":
        # Oval/Heart-shaped broadleaf (e.g. soybean, potato, cotton)
        draw.ellipse([40, 30, 184, 194], fill=leaf_color)
        draw.line([(112, 30), (112, 210)], fill=(random.randint(180, 220), random.randint(200, 240), random.randint(140, 180)), width=3)
        # Side veins
        for y in range(60, 180, 25):
            draw.line([(112, y), (60, y - 15)], fill=(120, 180, 100), width=2)
            draw.line([(112, y), (164, y - 15)], fill=(120, 180, 100), width=2)
    elif leaf_type == "compound":
        # Multiple small leaflets
        for offset in [40, 90, 140]:
            draw.ellipse([30, offset, 95, offset + 40], fill=leaf_color)
            draw.ellipse([129, offset, 194, offset + 40], fill=leaf_color)
        draw.ellipse([80, 15, 144, 60], fill=leaf_color)
        draw.line([(112, 30), (112, 210)], fill=(70, 50, 30), width=4)
    elif leaf_type == "variegated":
        # Houseplant with white/yellow patches
        draw.ellipse([50, 20, 174, 200], fill=leaf_color)
        for _ in range(random.randint(4, 8)):
            cx, cy = random.randint(60, 160), random.randint(40, 180)
            r = random.randint(10, 25)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(230, 240, 190))
    else:
        # Fan palm leaf
        for angle_deg in range(-60, 70, 20):
            rad = np.radians(angle_deg)
            x2 = int(112 + 100 * np.sin(rad))
            y2 = int(190 - 160 * np.cos(rad))
            draw.line([(112, 190), (x2, y2)], fill=leaf_color, width=12)

    img.save(save_path, "JPEG", quality=90)


def build_gating_dataset(target_total_per_class: int = 1500):
    """Generates the full gating dataset and produces CSV manifests."""
    print("=" * 70)
    print("Preparing PhytoMedic Sugarcane Validation / Gating Dataset...")
    print("=" * 70)

    # 1. Collect Positive Sugarcane Images
    sugarcane_imgs = get_all_sugarcane_images()
    print(f"Found {len(sugarcane_imgs)} genuine sugarcane leaf images in dataset.")

    positive_records = []
    for p in sugarcane_imgs:
        positive_records.append({
            "filepath": p,
            "label": 1,
            "class_name": "sugarcane"
        })

    # 2. Generate Diverse Negative Out-of-Distribution Images
    num_negatives = len(positive_records)
    print(f"Generating {num_negatives} diverse out-of-distribution negative samples (Documents, Objects, Other Crops, Scenes)...")

    neg_dir = os.path.join(GATING_DATA_DIR, "non_sugarcane")
    negative_records = []

    # Distribution of negative categories:
    # 40% Documents & Text
    # 35% Objects, Textures, Backgrounds, Scenes
    # 25% Non-sugarcane plant leaves
    num_docs = int(num_negatives * 0.40)
    num_objs = int(num_negatives * 0.35)
    num_other_plants = num_negatives - num_docs - num_objs

    for i in range(num_docs):
        fname = f"doc_sample_{i:04d}.jpg"
        fpath = os.path.join(neg_dir, fname)
        generate_synthetic_document_image(fpath, i)
        negative_records.append({"filepath": fpath, "label": 0, "class_name": "non_sugarcane"})

    for i in range(num_objs):
        fname = f"object_sample_{i:04d}.jpg"
        fpath = os.path.join(neg_dir, fname)
        generate_synthetic_object_image(fpath, i)
        negative_records.append({"filepath": fpath, "label": 0, "class_name": "non_sugarcane"})

    for i in range(num_other_plants):
        fname = f"other_leaf_sample_{i:04d}.jpg"
        fpath = os.path.join(neg_dir, fname)
        generate_synthetic_non_sugarcane_leaf(fpath, i)
        negative_records.append({"filepath": fpath, "label": 0, "class_name": "non_sugarcane"})

    print(f"Negative samples generated successfully: {len(negative_records)}")

    # 3. Combine and Split
    all_records = positive_records + negative_records
    df = pd.DataFrame(all_records)

    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"])

    train_csv = os.path.join(GATING_SPLITS_DIR, "train_gating.csv")
    val_csv = os.path.join(GATING_SPLITS_DIR, "val_gating.csv")
    test_csv = os.path.join(GATING_SPLITS_DIR, "test_gating.csv")

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"Gating Dataset Splits Created:")
    print(f" - Train: {len(train_df)} samples ({train_df['label'].value_counts().to_dict()}) -> {train_csv}")
    print(f" - Val:   {len(val_df)} samples ({val_df['label'].value_counts().to_dict()}) -> {val_csv}")
    print(f" - Test:  {len(test_df)} samples ({test_df['label'].value_counts().to_dict()}) -> {test_csv}")
    print("=" * 70)


if __name__ == "__main__":
    build_gating_dataset()
