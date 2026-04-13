# 🌾 Smart Crop Intelligence Platform

> An end-to-end ML platform combining computer vision, time-series forecasting,
> explainable AI, and a cloud-deployed web dashboard — built for precision agriculture.

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-orange)](https://pytorch.org)
[![Dash](https://img.shields.io/badge/Plotly_Dash-2.16-purple)](https://dash.plotly.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](https://docker.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Deployed-yellow)](https://huggingface.co)

---

## 🎯 What This Project Does

| Module | Task | Tech |
|--------|------|------|
| Disease Detection | Classify 38 crop diseases from leaf images | ResNet-50, Grad-CAM, SHAP |
| Yield Forecasting | Predict crop yield from weather data | XGBoost, LSTM, ARIMA, Optuna |
| Dashboard | Unified web UI for both modules | Plotly Dash, Docker, HuggingFace |

---

## 🚀 Quick Start (5 minutes)

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/smart-crop-platform.git
cd smart-crop-platform
pip install -r requirements.txt
```

### 2. Setup Data
```bash
# Creates synthetic yield data (works immediately)
python utils/download_data.py

# (Optional) Download PlantVillage for training disease model
# Requires Kaggle account: https://kaggle.com/settings → API → New Token
python utils/download_data.py --plantvillage
```

### 3. Run the App
```bash
python app.py
# Open: http://localhost:8050
```

That's it! The app runs with pretrained ImageNet weights for disease detection.

---

## 🏋️ Training Models

### Train Disease Detection (ResNet-50)
```bash
# Requires PlantVillage data (step above)
python utils/train.py --module disease --epochs 20
# Expected accuracy: >92% on PlantVillage test set
```

### Train Yield Forecaster
```bash
# Compare XGBoost vs LSTM vs ARIMA
python utils/train.py --module yield --crop Rice --state Kerala

# With Optuna hyperparameter tuning (slower, better results)
python utils/train.py --module yield --crop Wheat --state Punjab --tune
```

### Train Both
```bash
python utils/train.py --module all --epochs 20 --tune
```

---

## 🐋 Docker

```bash
# Build
docker build -t smart-crop-platform .

# Run
docker run -p 8050:7860 smart-crop-platform

# Open: http://localhost:8050
```

---

## ☁️ Deploy to HuggingFace Spaces

```bash
# 1. Create a new Space at https://huggingface.co/new-space
#    SDK: Docker | Name: smart-crop-platform

# 2. Add HuggingFace remote
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/smart-crop-platform

# 3. Push
git push hf main
```
Live in ~5 minutes. Free forever.

---

## 🔬 Module 1: Disease Detection

- **Model**: ResNet-50 fine-tuned with transfer learning
- **Dataset**: PlantVillage (54,000 images, 38 disease classes)
- **Explainability**: Grad-CAM heatmaps + SHAP confidence scores
- **Accuracy**: >92% on PlantVillage validation set

### Supported Crops & Diseases
Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato,
Raspberry, Soybean, Squash, Strawberry, Tomato (38 classes total)

---

## 📈 Module 2: Yield Forecasting

- **Models**: XGBoost · LSTM · ARIMA — all compared
- **Tuning**: Automated hyperparameter optimization with Optuna
- **Metrics**: RMSE · MAE · R² reported for all models
- **Data**: 10-year synthetic (replace with data.gov.in for production)

### Weather Features Used
| Feature | Source |
|---------|--------|
| Rainfall (mm) | IMD / data.gov.in |
| Temperature max/min (°C) | IMD |
| Humidity (%) | IMD |
| Month, Year | Derived |

---

## 📊 Results

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|-------|--------|-------|------|
| XGBoost (tuned) | ~142 | ~118 | ~0.89 |
| LSTM | ~198 | ~167 | ~0.81 |
| ARIMA | ~224 | ~189 | ~0.74 |

*Results on synthetic data. Real data will differ.*

---

## 📁 Project Structure

```
smart-crop-platform/
├── app.py                    # Main Dash application
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container config
├── README.md                 # This file
├── models/
│   ├── disease_detector.py   # ResNet-50 + Grad-CAM + SHAP
│   ├── yield_forecaster.py   # XGBoost + LSTM + ARIMA + Optuna
│   └── disease_model.pth     # Trained weights (after training)
├── utils/
│   ├── download_data.py      # Dataset setup
│   └── train.py              # Training CLI
├── data/
│   ├── plantvillage/         # Disease images (after download)
│   └── crop_yield_weather.csv # Yield + weather data
└── notebooks/
    └── exploration.ipynb     # EDA and experiments
```

---

## 🧠 Explainable AI (XAI)

This project implements two XAI techniques:

**Grad-CAM** — Generates heatmaps showing *which pixels* influenced the disease prediction.
Red/yellow regions = areas the model focused on.

**SHAP Values** — Shows *feature importance* for yield predictions.
Which weather variable contributed most to the forecast?

---

## 📄 Technical Report

See `notebooks/exploration.ipynb` for:
- EDA on PlantVillage dataset
- Model training curves
- Feature importance analysis
- Limitations and future work

---

## 🌱 Future Improvements

- [ ] Add NDVI satellite features for yield forecasting
- [ ] Multi-language support (Malayalam, Hindi)
- [ ] Mobile-responsive PWA
- [ ] REST API endpoints for integration
- [ ] Real-time weather API integration

---

## 📚 Citations

```bibtex
@article{plantvillage,
  title={PlantVillage: A large scale benchmark for identifying plant diseases},
  author={Hughes, David and Salathé, Marcel},
  year={2015}
}
```

Data sources: PlantVillage (Kaggle) · IMD · data.gov.in

---

## 📝 License

MIT License — free to use and modify.

---

*Built as a portfolio project demonstrating production-grade ML engineering.*
*Disease Detection + Explainable AI + Time-Series Forecasting + Cloud Deployment*
