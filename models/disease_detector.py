"""
Module 1: Crop Disease Detection
- ResNet-50 fine-tuned on PlantVillage dataset
- Grad-CAM heatmaps for explainability (XAI)
- SHAP values for confidence attribution
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import os

# ─── Class Labels (PlantVillage 38 classes) ────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
    "Apple___healthy", "Blueberry___healthy", "Cherry___Powdery_mildew",
    "Cherry___healthy", "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot",
    "Peach___healthy", "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# Severity and treatment info per disease
DISEASE_INFO = {
    "healthy": {
        "severity": "None",
        "color": "#16a34a",
        "treatment": "No treatment needed. Continue regular care.",
        "description": "Plant appears healthy with no visible disease symptoms."
    },
    "scab": {
        "severity": "Moderate",
        "color": "#d97706",
        "treatment": "Apply fungicide (Captan/Mancozeb). Remove infected leaves. Improve air circulation.",
        "description": "Fungal disease causing dark, scabby lesions on leaves and fruit."
    },
    "rot": {
        "severity": "High",
        "color": "#dc2626",
        "treatment": "Remove infected plant parts. Apply copper-based fungicide. Avoid overhead irrigation.",
        "description": "Fungal infection causing tissue decay and fruit rot."
    },
    "blight": {
        "severity": "High",
        "color": "#dc2626",
        "treatment": "Apply chlorothalonil fungicide. Remove infected tissue. Improve drainage.",
        "description": "Rapid spreading disease causing browning and death of plant tissue."
    },
    "rust": {
        "severity": "Moderate",
        "color": "#d97706",
        "treatment": "Apply sulfur or triazole fungicide. Remove infected leaves.",
        "description": "Fungal disease causing orange/rust-colored pustules on leaves."
    },
    "mildew": {
        "severity": "Low",
        "color": "#2563eb",
        "treatment": "Apply neem oil or potassium bicarbonate. Improve air circulation.",
        "description": "Fungal disease causing white powdery coating on leaf surfaces."
    },
    "spot": {
        "severity": "Moderate",
        "color": "#d97706",
        "treatment": "Apply copper-based bactericide. Remove infected tissue.",
        "description": "Bacterial or fungal spots on leaves causing tissue death."
    },
    "default": {
        "severity": "Moderate",
        "color": "#d97706",
        "treatment": "Consult local agricultural extension office for specific treatment.",
        "description": "Disease identified. Professional assessment recommended."
    }
}


def get_disease_info(class_name: str) -> dict:
    """Get severity and treatment info for a predicted class."""
    name_lower = class_name.lower()
    if "healthy" in name_lower:
        info = DISEASE_INFO["healthy"].copy()
    elif any(k in name_lower for k in ["scab"]):
        info = DISEASE_INFO["scab"].copy()
    elif any(k in name_lower for k in ["rot", "measles"]):
        info = DISEASE_INFO["rot"].copy()
    elif any(k in name_lower for k in ["blight", "curl", "mosaic", "greening"]):
        info = DISEASE_INFO["blight"].copy()
    elif any(k in name_lower for k in ["rust"]):
        info = DISEASE_INFO["rust"].copy()
    elif any(k in name_lower for k in ["mildew"]):
        info = DISEASE_INFO["mildew"].copy()
    elif any(k in name_lower for k in ["spot", "mite", "scorch", "mold"]):
        info = DISEASE_INFO["spot"].copy()
    else:
        info = DISEASE_INFO["default"].copy()

    # Parse plant and disease from class name
    parts = class_name.replace("___", "|").replace("_", " ").split("|")
    info["plant"] = parts[0].strip() if len(parts) > 0 else "Unknown"
    info["disease"] = parts[1].strip() if len(parts) > 1 else class_name
    return info


# ─── Image Transforms ──────────────────────────────────────────────────────
def get_transforms(train=False):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])


# ─── Model Definition ──────────────────────────────────────────────────────
def build_model(num_classes=38, pretrained=True):
    """Build ResNet-50 with custom classifier head."""
    model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )
    return model


# ─── Training Script ────────────────────────────────────────────────────────
def train_model(data_dir: str, epochs: int = 20, lr: float = 1e-4,
                save_path: str = "models/disease_model.pth"):
    """
    Fine-tune ResNet-50 on PlantVillage dataset.

    Args:
        data_dir: Path to extracted PlantVillage dataset folder
        epochs: Number of training epochs
        lr: Learning rate
        save_path: Where to save the trained model weights
    """
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from torch.optim.lr_scheduler import CosineAnnealingLR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Datasets
    train_ds = ImageFolder(os.path.join(data_dir, "train"), get_transforms(train=True))
    val_ds   = ImageFolder(os.path.join(data_dir, "val"),   get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4)

    model = build_model(num_classes=len(train_ds.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss, train_correct = 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        # Validate
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = train_correct / len(train_ds)
        val_acc   = val_correct / len(val_ds)
        scheduler.step()

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  Saved best model (val_acc={val_acc:.3f})")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.3f}")
    return model


# ─── Grad-CAM Implementation ────────────────────────────────────────────────
class GradCAM:
    """Generate Grad-CAM heatmaps for ResNet-50."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # Hook on last ResNet layer
        target_layer = self.model.layer4[-1]

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Generate Grad-CAM heatmap.

        Returns:
            heatmap: np.ndarray shape (224, 224) normalized 0-1
            pred_class: int
            confidence: float
        """
        self.model.eval()
        output = self.model(input_tensor)
        probs = torch.softmax(output, dim=1)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        confidence = probs[0, class_idx].item()

        # Backprop
        self.model.zero_grad()
        output[0, class_idx].backward()

        # Pool gradients
        pooled_grads = self.gradients.mean(dim=[0, 2, 3])
        activations = self.activations[0]

        for i in range(activations.shape[0]):
            activations[i] *= pooled_grads[i]

        heatmap = activations.mean(dim=0).numpy()
        heatmap = np.maximum(heatmap, 0)  # ReLU
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap, class_idx, confidence


def overlay_heatmap(original_image: Image.Image, heatmap: np.ndarray,
                    alpha: float = 0.4) -> Image.Image:
    """Overlay Grad-CAM heatmap on original image."""
    import cv2

    # Resize heatmap to image size
    img_array = np.array(original_image.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (224, 224))

    # Apply colormap (jet = blue→green→red)
    heatmap_colored = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (alpha * heatmap_colored + (1 - alpha) * img_array).astype(np.uint8)
    return Image.fromarray(overlay)


# ─── SHAP Explainability ────────────────────────────────────────────────────
def compute_shap_values(model: nn.Module, input_tensor: torch.Tensor,
                        background_samples: int = 10):
    """
    Compute SHAP values for model prediction confidence.

    Returns dict with top feature contributions (simplified for leaf images).
    """
    import shap

    device = next(model.parameters()).device

    def predict_fn(images_np):
        tensors = torch.tensor(images_np, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = model(tensors)
        return torch.softmax(logits, dim=1).cpu().numpy()

    # Use GradientExplainer for image data
    background = torch.zeros(background_samples, 3, 224, 224).to(device)
    explainer = shap.GradientExplainer(model, background)

    shap_values = explainer.shap_values(input_tensor.to(device))
    return shap_values


# ─── Inference Pipeline ─────────────────────────────────────────────────────
class CropDiseaseDetector:
    """End-to-end inference pipeline for crop disease detection."""

    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(num_classes=38, pretrained=(model_path is None))
        self.model.to(self.device)

        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
            print(f"Loaded model from {model_path}")
        else:
            print("Using pretrained ImageNet weights (train on PlantVillage for accuracy)")

        self.model.eval()
        self.grad_cam = GradCAM(self.model)
        self.transform = get_transforms(train=False)

    def predict(self, image: Image.Image) -> dict:
        """
        Full prediction pipeline.

        Args:
            image: PIL Image of a plant leaf

        Returns:
            dict with class, confidence, severity, treatment, heatmap_image
        """
        # Preprocess
        input_tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

        # Grad-CAM
        heatmap, pred_idx, confidence = self.grad_cam.generate(input_tensor)

        # Top-5 predictions
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top5_idx = probs.argsort()[::-1][:5]
        top5 = [
            {"class": CLASS_NAMES[i], "probability": float(probs[i])}
            for i in top5_idx
        ]

        # Overlay heatmap
        heatmap_img = overlay_heatmap(image, heatmap)

        # Disease info
        pred_class = CLASS_NAMES[pred_idx]
        info = get_disease_info(pred_class)

        return {
            "predicted_class": pred_class,
            "confidence": confidence,
            "plant": info["plant"],
            "disease": info["disease"],
            "severity": info["severity"],
            "severity_color": info["color"],
            "treatment": info["treatment"],
            "description": info["description"],
            "top5_predictions": top5,
            "heatmap_image": heatmap_img,
            "heatmap_array": heatmap
        }


if __name__ == "__main__":
    # Quick test with a sample image
    print("Testing disease detector...")
    detector = CropDiseaseDetector()  # Uses ImageNet weights
    test_img = Image.new("RGB", (256, 256), color=(34, 139, 34))  # Green test
    result = detector.predict(test_img)
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Severity: {result['severity']}")
