"""
Module 2: Crop Yield Forecasting
- XGBoost, LSTM, ARIMA models compared
- Optuna hyperparameter tuning
- RMSE, MAE, R² evaluation metrics
- Uses synthetic data (replace with data.gov.in CSV for production)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# ─── Data Generation / Loading ─────────────────────────────────────────────
def generate_synthetic_data(years: int = 12, crops=None) -> pd.DataFrame:
    """
    Generate realistic synthetic crop yield + weather data.
    Replace with actual data.gov.in / IMD dataset for production.

    Columns: year, month, crop, state, rainfall_mm, temp_max_c,
             temp_min_c, humidity_pct, yield_kg_per_hectare
    """
    if crops is None:
        crops = ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton"]

    states = ["Kerala", "Punjab", "Maharashtra", "Uttar Pradesh",
              "Karnataka", "Tamil Nadu", "Gujarat"]

    np.random.seed(42)
    rows = []
    base_year = 2013

    for crop in crops:
        for state in states:
            # Base yield varies by crop and state
            base_yield = {
                "Rice": 2800, "Wheat": 3100, "Maize": 2400,
                "Sugarcane": 65000, "Cotton": 450
            }.get(crop, 2500)

            for year in range(years):
                for month in range(1, 13):
                    # Seasonal patterns
                    season = np.sin(2 * np.pi * month / 12)
                    rainfall = max(0, 80 + 120 * season + np.random.normal(0, 25))
                    temp_max  = 28 + 8 * season + np.random.normal(0, 2)
                    temp_min  = 18 + 6 * season + np.random.normal(0, 2)
                    humidity  = 60 + 20 * season + np.random.normal(0, 5)

                    # Yield with trend + weather influence + noise
                    trend    = 0.02 * year
                    rain_eff = 0.3 * (rainfall - 80) / 120
                    temp_eff = -0.2 * abs(temp_max - 30) / 10
                    yield_val = base_yield * (1 + trend + rain_eff + temp_eff
                                              + np.random.normal(0, 0.05))
                    yield_val = max(0, yield_val)

                    rows.append({
                        "year": base_year + year,
                        "month": month,
                        "crop": crop,
                        "state": state,
                        "rainfall_mm": round(rainfall, 1),
                        "temp_max_c": round(temp_max, 1),
                        "temp_min_c": round(temp_min, 1),
                        "humidity_pct": round(min(100, max(0, humidity)), 1),
                        "yield_kg_per_hectare": round(yield_val, 1)
                    })

    return pd.DataFrame(rows)


def load_or_generate_data(csv_path: str = None) -> pd.DataFrame:
    """Load from CSV if available, else generate synthetic data."""
    if csv_path and __import__("os").path.exists(csv_path):
        print(f"Loading data from {csv_path}")
        return pd.read_csv(csv_path)
    print("Generating synthetic crop data (replace with data.gov.in CSV for production)")
    return generate_synthetic_data()


def prepare_features(df: pd.DataFrame, crop: str, state: str) -> tuple:
    """Prepare feature matrix for a specific crop/state combination."""
    subset = df[(df["crop"] == crop) & (df["state"] == state)].copy()
    subset = subset.sort_values(["year", "month"]).reset_index(drop=True)

    features = ["rainfall_mm", "temp_max_c", "temp_min_c",
                "humidity_pct", "month", "year"]
    X = subset[features].values
    y = subset["yield_kg_per_hectare"].values

    return X, y, subset


# ─── XGBoost Model ──────────────────────────────────────────────────────────
def train_xgboost(X_train, y_train, params: dict = None):
    """Train XGBoost regression model."""
    import xgboost as xgb

    default_params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42
    }
    if params:
        default_params.update(params)

    model = xgb.XGBRegressor(**default_params)
    model.fit(X_train, y_train, verbose=False)
    return model


# ─── LSTM Model ─────────────────────────────────────────────────────────────
def train_lstm(X_train, y_train, seq_len: int = 12, epochs: int = 50,
               hidden_size: int = 64):
    """Train LSTM for time-series yield forecasting."""
    import torch
    import torch.nn as nn

    class LSTMForecaster(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers=2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size,
                                num_layers=num_layers, batch_first=True,
                                dropout=0.2)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :]).squeeze()

    # Scale
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X_train)
    y_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    # Create sequences
    def make_sequences(X, y, seq_len):
        Xs, ys = [], []
        for i in range(len(X) - seq_len):
            Xs.append(X[i:i + seq_len])
            ys.append(y[i + seq_len])
        return np.array(Xs), np.array(ys)

    if len(X_scaled) <= seq_len:
        seq_len = max(1, len(X_scaled) // 2)

    X_seq, y_seq = make_sequences(X_scaled, y_scaled, seq_len)

    if len(X_seq) == 0:
        return None, scaler_X, scaler_y, seq_len

    X_t = torch.tensor(X_seq, dtype=torch.float32)
    y_t = torch.tensor(y_seq, dtype=torch.float32)

    model = LSTMForecaster(X_train.shape[1], hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()

    return model, scaler_X, scaler_y, seq_len


# ─── ARIMA Model ────────────────────────────────────────────────────────────
def train_arima(y_train, order=(2, 1, 2)):
    """Train ARIMA time-series model."""
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(y_train, order=order)
    return model.fit()


# ─── Optuna Hyperparameter Tuning ───────────────────────────────────────────
def tune_xgboost_optuna(X_train, y_train, X_val, y_val,
                        n_trials: int = 30) -> dict:
    """
    Optimize XGBoost hyperparameters with Optuna.

    Returns best params dict.
    """
    import optuna
    import xgboost as xgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": 42
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, verbose=False)
        preds = model.predict(X_val)
        return mean_squared_error(y_val, preds, squared=False)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"Best RMSE: {study.best_value:.2f} | Params: {study.best_params}")
    return study.best_params


# ─── Metrics ────────────────────────────────────────────────────────────────
def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray,
                   model_name: str) -> dict:
    """Compute RMSE, MAE, R² for a model."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"{model_name:10s} | RMSE: {rmse:.1f} | MAE: {mae:.1f} | R²: {r2:.3f}")
    return {"model": model_name, "rmse": rmse, "mae": mae, "r2": r2}


# ─── Full Forecasting Pipeline ──────────────────────────────────────────────
class YieldForecaster:
    """
    End-to-end yield forecasting pipeline.
    Trains XGBoost, LSTM, ARIMA and selects the best model.
    """

    def __init__(self, data_path: str = None):
        self.df = load_or_generate_data(data_path)
        self.models = {}
        self.metrics = []
        self.scaler = MinMaxScaler()
        self.best_model_name = None
        self.best_xgb = None

    def run_pipeline(self, crop: str = "Rice", state: str = "Kerala",
                     tune: bool = False) -> dict:
        """
        Train all models, compare metrics, return best predictions.

        Args:
            crop: Crop name (e.g. 'Rice', 'Wheat')
            state: State name (e.g. 'Kerala', 'Punjab')
            tune: Whether to run Optuna tuning (slower)

        Returns:
            dict with metrics, predictions, and chart data
        """
        X, y, subset = prepare_features(self.df, crop, state)

        if len(X) < 20:
            return {"error": f"Insufficient data for {crop} in {state}"}

        # Train/test split (80/20)
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        results = {}

        # 1. XGBoost
        print("\n--- XGBoost ---")
        if tune:
            best_params = tune_xgboost_optuna(
                X_train, y_train, X_test, y_test, n_trials=20
            )
        else:
            best_params = None

        xgb_model = train_xgboost(X_train, y_train, best_params)
        xgb_pred  = xgb_model.predict(X_test)
        self.best_xgb = xgb_model
        results["XGBoost"] = {
            **evaluate_model(y_test, xgb_pred, "XGBoost"),
            "predictions": xgb_pred.tolist()
        }

        # 2. LSTM
        print("--- LSTM ---")
        lstm_model, scaler_X, scaler_y, seq_len = train_lstm(
            X_train, y_train, seq_len=12, epochs=30
        )
        if lstm_model is not None:
            import torch
            lstm_model.eval()
            X_test_scaled = scaler_X.transform(X_test)
            # Simple sliding window prediction
            X_seq = X_test_scaled[np.newaxis, :min(seq_len, len(X_test_scaled)), :]
            X_t = torch.tensor(X_seq, dtype=torch.float32)
            with torch.no_grad():
                y_scaled_pred = lstm_model(X_t).numpy().flatten()
            lstm_pred = scaler_y.inverse_transform(
                y_scaled_pred.reshape(-1, 1)
            ).flatten()
            # Pad to test length
            lstm_pred = np.pad(
                lstm_pred, (0, len(y_test) - len(lstm_pred)),
                mode="edge"
            )
        else:
            lstm_pred = np.full_like(y_test, y_train.mean())

        results["LSTM"] = {
            **evaluate_model(y_test, lstm_pred, "LSTM"),
            "predictions": lstm_pred.tolist()
        }

        # 3. ARIMA
        print("--- ARIMA ---")
        try:
            arima_model = train_arima(y_train)
            arima_pred  = arima_model.forecast(steps=len(y_test))
            results["ARIMA"] = {
                **evaluate_model(y_test, arima_pred, "ARIMA"),
                "predictions": arima_pred.tolist()
            }
        except Exception as e:
            print(f"ARIMA failed: {e}")
            results["ARIMA"] = {
                "model": "ARIMA", "rmse": 9999, "mae": 9999, "r2": -1,
                "predictions": y_train[-len(y_test):].tolist()
            }

        # Best model
        self.best_model_name = min(
            results, key=lambda k: results[k]["rmse"]
        )
        print(f"\nBest model: {self.best_model_name}")

        # Future forecast (next 12 months)
        last_row = X[-1].copy()
        future_preds = []
        for m in range(1, 13):
            last_row[4] = m  # month
            future_preds.append(float(xgb_model.predict([last_row])[0]))

        return {
            "crop": crop,
            "state": state,
            "metrics": results,
            "best_model": self.best_model_name,
            "y_test": y_test.tolist(),
            "dates": subset["year"].astype(str).str.cat(
                subset["month"].astype(str).str.zfill(2), sep="-"
            )[split:].tolist(),
            "future_months": [
                f"Month {i}" for i in range(1, 13)
            ],
            "future_forecast": future_preds,
            "historical": {
                "dates": subset["year"].astype(str).str.cat(
                    subset["month"].astype(str).str.zfill(2), sep="-"
                ).tolist(),
                "yield": y.tolist()
            }
        }

    def predict_yield(self, crop: str, state: str,
                      rainfall: float, temp_max: float,
                      temp_min: float, humidity: float,
                      month: int, year: int) -> float:
        """Predict yield for given conditions using best XGBoost model."""
        if self.best_xgb is None:
            self.run_pipeline(crop, state)

        features = np.array([[rainfall, temp_max, temp_min,
                               humidity, month, year]])
        return float(self.best_xgb.predict(features)[0])


if __name__ == "__main__":
    forecaster = YieldForecaster()
    results = forecaster.run_pipeline(crop="Rice", state="Kerala")
    print("\nForecast complete!")
    print(f"Best model: {results['best_model']}")
    print(f"Next month predicted yield: {results['future_forecast'][0]:.0f} kg/ha")
