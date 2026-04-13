"""
Data Setup Script
Downloads PlantVillage dataset from Kaggle and sets up data directories.
Run this ONCE before training: python utils/download_data.py
"""

import os
import sys
import subprocess
import zipfile
import shutil


def check_kaggle():
    """Check if kaggle CLI is configured."""
    kaggle_dir = os.path.expanduser("~/.kaggle")
    cred_file  = os.path.join(kaggle_dir, "kaggle.json")
    if not os.path.exists(cred_file):
        print("❌ Kaggle credentials not found!")
        print("\nTo fix this:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Click 'Create New Token' under API section")
        print("3. Place downloaded kaggle.json in ~/.kaggle/")
        print("   Windows: C:\\Users\\YourName\\.kaggle\\")
        print("   Mac/Linux: ~/.kaggle/")
        sys.exit(1)
    print("✅ Kaggle credentials found")


def download_plantvillage():
    """Download PlantVillage dataset from Kaggle."""
    data_dir = "data/plantvillage"

    if os.path.exists(data_dir) and len(os.listdir(data_dir)) > 5:
        print("✅ PlantVillage data already exists, skipping download")
        return

    print("📥 Downloading PlantVillage dataset (54,000 images, ~2.5GB)...")
    os.makedirs(data_dir, exist_ok=True)

    result = subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "abdallahalidev/plantvillage-dataset",
        "-p", "data/",
        "--unzip"
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"❌ Download failed: {result.stderr}")
        print("\nAlternative: Download manually from:")
        print("https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print(f"Extract to: {os.path.abspath(data_dir)}")
        sys.exit(1)

    print("✅ PlantVillage downloaded")
    return data_dir


def organize_train_val(data_dir: str, val_split: float = 0.2):
    """
    Organize dataset into train/val splits.
    Creates: data/plantvillage/train/ and data/plantvillage/val/
    """
    import random
    random.seed(42)

    source_dir = os.path.join(data_dir, "plantvillage dataset", "color")
    if not os.path.exists(source_dir):
        # Try other common unzip structures
        for candidate in ["plantvillage dataset", "PlantVillage", "color"]:
            candidate_path = os.path.join(data_dir, candidate)
            if os.path.exists(candidate_path):
                source_dir = candidate_path
                break

    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    if os.path.exists(train_dir):
        print("✅ Train/val split already exists")
        return

    print("📂 Organizing dataset into train/val splits...")

    for cls in os.listdir(source_dir):
        cls_path = os.path.join(source_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)

        split = int(len(images) * (1 - val_split))
        train_imgs = images[:split]
        val_imgs   = images[split:]

        # Create dirs
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        # Copy files
        for img in train_imgs:
            shutil.copy2(
                os.path.join(cls_path, img),
                os.path.join(train_dir, cls, img)
            )
        for img in val_imgs:
            shutil.copy2(
                os.path.join(cls_path, img),
                os.path.join(val_dir, cls, img)
            )

    n_train = sum(len(os.listdir(os.path.join(train_dir, c)))
                  for c in os.listdir(train_dir))
    n_val   = sum(len(os.listdir(os.path.join(val_dir, c)))
                  for c in os.listdir(val_dir))
    print(f"✅ Split complete: {n_train} train | {n_val} val images")


def create_sample_weather_csv():
    """
    Create a sample weather/yield CSV for yield forecasting.
    In production: replace with actual data.gov.in data.
    """
    csv_path = "data/crop_yield_weather.csv"
    if os.path.exists(csv_path):
        print("✅ Weather/yield CSV already exists")
        return

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.yield_forecaster import generate_synthetic_data

    df = generate_synthetic_data(years=12)
    os.makedirs("data", exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"✅ Created sample yield data: {csv_path} ({len(df)} rows)")
    print("   Replace with actual data from data.gov.in for production")


if __name__ == "__main__":
    print("🌾 SmartCrop Data Setup")
    print("=" * 40)

    # Always create sample data
    create_sample_weather_csv()

    # Optional: download PlantVillage (requires kaggle credentials)
    if "--plantvillage" in sys.argv:
        check_kaggle()
        data_dir = download_plantvillage()
        organize_train_val(data_dir)
    else:
        print("\n📝 Note: To download PlantVillage for training:")
        print("   python utils/download_data.py --plantvillage")
        print("\n   The app works without training using ImageNet weights.")
        print("   Train for >92% accuracy on disease detection.\n")
