"""
Training Script
Run disease detection model training from command line.

Usage:
    python utils/train.py --data-dir data/plantvillage --epochs 20
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_disease_model(data_dir, epochs, lr):
    from models.disease_detector import train_model
    os.makedirs("models", exist_ok=True)
    print(f"\n🌿 Training disease detection model")
    print(f"   Data: {data_dir}")
    print(f"   Epochs: {epochs} | LR: {lr}")
    print("=" * 50)
    train_model(data_dir, epochs=epochs, lr=lr,
                save_path="models/disease_model.pth")
    print("\n✅ Model saved to models/disease_model.pth")


def train_yield_model(crop, state, tune):
    from models.yield_forecaster import YieldForecaster
    print(f"\n📈 Training yield forecaster")
    print(f"   Crop: {crop} | State: {state} | Optuna tuning: {tune}")
    print("=" * 50)
    forecaster = YieldForecaster("data/crop_yield_weather.csv")
    result = forecaster.run_pipeline(crop=crop, state=state, tune=tune)
    print(f"\n✅ Best model: {result['best_model']}")
    print(f"   RMSE: {result['metrics'][result['best_model']]['rmse']:.2f}")
    print(f"   R²:   {result['metrics'][result['best_model']]['r2']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SmartCrop AI models"
    )
    parser.add_argument("--module", choices=["disease", "yield", "all"],
                        default="yield", help="Which module to train")
    parser.add_argument("--data-dir", default="data/plantvillage",
                        help="PlantVillage dataset directory")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs for disease model")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--crop", default="Rice",
                        help="Crop for yield model")
    parser.add_argument("--state", default="Kerala",
                        help="State for yield model")
    parser.add_argument("--tune", action="store_true",
                        help="Run Optuna hyperparameter tuning")
    args = parser.parse_args()

    if args.module in ("disease", "all"):
        if not os.path.exists(args.data_dir):
            print(f"❌ Data directory not found: {args.data_dir}")
            print("   Run: python utils/download_data.py --plantvillage")
        else:
            train_disease_model(args.data_dir, args.epochs, args.lr)

    if args.module in ("yield", "all"):
        train_yield_model(args.crop, args.state, args.tune)
