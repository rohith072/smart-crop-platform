"""
Smart Crop Intelligence Platform
Main Plotly Dash Application — Beautiful light theme UI
Module 3: Dashboard + Cloud Deployment
"""

import base64
import io
import os
import sys
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

# ─── App Init ──────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap"
    ],
    title="SmartCrop AI | Intelligent Farming Platform",
    suppress_callback_exceptions=True
)
server = app.server  # For gunicorn

# ─── Color Palette ──────────────────────────────────────────────────────────
COLORS = {
    "primary":      "#1a6b3c",
    "primary_light":"#e8f5ee",
    "accent":       "#f59e0b",
    "accent_light": "#fef3c7",
    "danger":       "#dc2626",
    "text_dark":    "#111827",
    "text_muted":   "#6b7280",
    "bg_white":     "#ffffff",
    "bg_gray":      "#f9fafb",
    "border":       "#e5e7eb",
    "teal":         "#0d9488",
    "purple":       "#7c3aed",
}

CROPS     = ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton"]
STATES    = ["Kerala", "Punjab", "Maharashtra", "Uttar Pradesh",
             "Karnataka", "Tamil Nadu", "Gujarat"]


# ─── Layout Helpers ─────────────────────────────────────────────────────────
def stat_card(label, value, color=COLORS["primary"], icon=""):
    return html.Div([
        html.Div(f"{icon} {value}", className="metric-value",
                 style={"color": color}),
        html.Div(label, className="metric-label")
    ], className="metric-card")


def section_header(title, subtitle=""):
    return html.Div([
        html.Div(title, className="section-title"),
        html.Div(subtitle, className="section-sub") if subtitle else None
    ])


# ─── Page 1: Disease Detection ───────────────────────────────────────────────
def disease_detection_layout():
    return html.Div([
        dbc.Row([
            # Left: Upload
            dbc.Col([
                html.Div([
                    section_header(
                        "Upload Leaf Image",
                        "Supports JPG, PNG. For best results use a clear photo of a single leaf."
                    ),
                    dcc.Upload(
                        id="upload-image",
                        children=html.Div([
                            html.Div("📷", style={"fontSize": "40px", "marginBottom": "12px"}),
                            html.Div("Drag & drop leaf image here",
                                     style={"fontWeight": "600", "color": "#111827", "marginBottom": "6px"}),
                            html.Div("or click to browse files",
                                     style={"color": "#6b7280", "fontSize": "13px"}),
                            html.Div("JPG, PNG up to 10MB",
                                     style={"color": "#9ca3af", "fontSize": "12px", "marginTop": "8px"})
                        ]),
                        className="upload-zone",
                        accept="image/*",
                        max_size=10 * 1024 * 1024
                    ),
                    html.Div(id="uploaded-image-preview", style={"marginTop": "20px"}),
                    html.Div([
                        html.Button("🔍 Analyze Disease",
                                    id="analyze-btn",
                                    className="btn-primary-custom",
                                    n_clicks=0,
                                    style={"width": "100%", "marginTop": "16px",
                                           "padding": "14px"})
                    ]),
                    # Sample images note
                    html.Div([
                        html.Div("Try with sample crops:",
                                 style={"fontSize": "12px", "color": "#6b7280",
                                        "marginTop": "16px", "marginBottom": "8px"}),
                        html.Div([
                            html.Button(c, id=f"sample-{c.lower()}", n_clicks=0,
                                        style={"background": "#f3f4f6",
                                               "border": "1px solid #e5e7eb",
                                               "borderRadius": "8px",
                                               "padding": "4px 12px",
                                               "fontSize": "12px",
                                               "cursor": "pointer",
                                               "marginRight": "6px"})
                            for c in ["Tomato", "Potato", "Corn"]
                        ])
                    ])
                ], className="card-custom")
            ], width=4),

            # Right: Results
            dbc.Col([
                html.Div(id="disease-results", children=[
                    html.Div([
                        html.Div("🌿", style={"fontSize": "48px", "marginBottom": "16px"}),
                        html.Div("Upload a leaf image to begin analysis",
                                 style={"color": "#6b7280", "fontSize": "16px"}),
                        html.Div("Our AI will detect diseases, generate heatmaps, and recommend treatments",
                                 style={"color": "#9ca3af", "fontSize": "13px",
                                        "marginTop": "8px"})
                    ], style={"textAlign": "center", "padding": "60px 20px"})
                ], className="card-custom")
            ], width=8)
        ], style={"marginBottom": "24px"}),

        # Bottom row: Grad-CAM + SHAP
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("Grad-CAM Heatmap",
                                   "Regions highlighted in red indicate disease hotspots"),
                    html.Div(id="gradcam-display",
                             children=html.Div("Heatmap will appear after analysis",
                                               style={"textAlign": "center",
                                                      "color": "#9ca3af",
                                                      "padding": "40px"}))
                ], className="card-custom")
            ], width=6),
            dbc.Col([
                html.Div([
                    section_header("Top Predictions",
                                   "Confidence scores for most likely diagnoses"),
                    dcc.Graph(id="top5-chart",
                              config={"displayModeBar": False},
                              style={"height": "220px"})
                ], className="card-custom")
            ], width=6)
        ])
    ], style={"padding": "24px"})


# ─── Page 2: Yield Forecasting ───────────────────────────────────────────────
def yield_forecasting_layout():
    return html.Div([
        dbc.Row([
            # Controls
            dbc.Col([
                html.Div([
                    section_header("Forecast Settings",
                                   "Configure parameters for yield prediction"),
                    html.Div("Crop", style={"fontSize": "13px", "fontWeight": "500",
                                            "marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="crop-select",
                        options=[{"label": c, "value": c} for c in CROPS],
                        value="Rice",
                        clearable=False,
                        style={"marginBottom": "16px"}
                    ),
                    html.Div("State", style={"fontSize": "13px", "fontWeight": "500",
                                             "marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="state-select",
                        options=[{"label": s, "value": s} for s in STATES],
                        value="Kerala",
                        clearable=False,
                        style={"marginBottom": "16px"}
                    ),
                    html.Div("Rainfall (mm)", style={"fontSize": "13px",
                                                      "fontWeight": "500",
                                                      "marginBottom": "6px"}),
                    dcc.Slider(id="rainfall-slider", min=0, max=400, value=120,
                               step=10, marks={0: "0", 200: "200", 400: "400"},
                               tooltip={"placement": "bottom"}),
                    html.Div(style={"marginBottom": "16px"}),
                    html.Div("Temperature (°C)", style={"fontSize": "13px",
                                                         "fontWeight": "500",
                                                         "marginBottom": "6px"}),
                    dcc.Slider(id="temp-slider", min=10, max=45, value=28,
                               step=1, marks={10: "10°", 28: "28°", 45: "45°"},
                               tooltip={"placement": "bottom"}),
                    html.Div(style={"marginBottom": "24px"}),
                    html.Button("📊 Run Forecast",
                                id="run-forecast-btn",
                                className="btn-primary-custom",
                                n_clicks=0,
                                style={"width": "100%", "padding": "14px"}),
                    html.Div(id="forecast-loading",
                             style={"textAlign": "center",
                                    "color": "#6b7280",
                                    "fontSize": "13px",
                                    "marginTop": "12px"})
                ], className="card-custom")
            ], width=3),

            # Main chart
            dbc.Col([
                html.Div([
                    section_header("Yield Forecast",
                                   "Historical data and 12-month prediction"),
                    dcc.Graph(id="yield-chart",
                              config={"displayModeBar": False},
                              style={"height": "340px"})
                ], className="card-custom")
            ], width=9)
        ], style={"marginBottom": "24px"}),

        # Model comparison
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("Model Comparison",
                                   "XGBoost vs LSTM vs ARIMA — all metrics"),
                    html.Div(id="model-metrics-display",
                             children=html.Div(
                                 "Run forecast to see model comparison",
                                 style={"color": "#9ca3af", "textAlign": "center",
                                        "padding": "20px"}
                             ))
                ], className="card-custom")
            ], width=6),
            dbc.Col([
                html.Div([
                    section_header("Model Performance Radar",
                                   "Normalized comparison across metrics"),
                    dcc.Graph(id="metrics-radar",
                              config={"displayModeBar": False},
                              style={"height": "280px"})
                ], className="card-custom")
            ], width=6)
        ])
    ], style={"padding": "24px"})


# ─── Page 3: About / Tech Stack ──────────────────────────────────────────────
def about_layout():
    tech = [
        ("🤖", "PyTorch + ResNet-50", "Transfer learning for disease detection"),
        ("👁️", "Grad-CAM + SHAP", "Explainable AI — see why the model decides"),
        ("📈", "XGBoost + LSTM + ARIMA", "Three-model ensemble for yield prediction"),
        ("⚙️", "Optuna", "Automated hyperparameter optimization"),
        ("📊", "Plotly Dash", "Interactive web dashboard"),
        ("🐋", "Docker", "Containerized for reproducibility"),
        ("☁️", "HuggingFace Spaces", "Free cloud deployment"),
        ("🌾", "PlantVillage", "54,000 labeled leaf images, 38 classes"),
    ]
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.Div("Smart Crop Intelligence Platform",
                             style={"fontFamily": "'DM Serif Display', serif",
                                    "fontSize": "28px", "marginBottom": "12px"}),
                    html.Div(
                        "An end-to-end ML platform combining computer vision, "
                        "time-series forecasting, and explainable AI — purpose-built "
                        "for precision agriculture.",
                        style={"color": "#6b7280", "lineHeight": "1.7",
                               "marginBottom": "24px", "maxWidth": "600px"}
                    ),
                    dbc.Row([
                        dbc.Col(stat_card("Model Accuracy", "92%+",
                                          COLORS["primary"]), width=4),
                        dbc.Col(stat_card("Disease Classes", "38",
                                          COLORS["teal"]), width=4),
                        dbc.Col(stat_card("Forecast Models", "3",
                                          COLORS["purple"]), width=4),
                    ], style={"marginBottom": "24px"}),
                    html.Div("Tech Stack", className="section-title",
                             style={"marginBottom": "16px"}),
                    dbc.Row([
                        dbc.Col([
                            html.Div([
                                html.Div([
                                    html.Span(icon, style={"fontSize": "20px",
                                                            "marginRight": "12px"}),
                                    html.Div([
                                        html.Div(name, style={"fontWeight": "600",
                                                               "fontSize": "14px"}),
                                        html.Div(desc, style={"color": "#6b7280",
                                                               "fontSize": "12px"})
                                    ])
                                ], style={"display": "flex", "alignItems": "center",
                                          "padding": "14px",
                                          "background": "#f9fafb",
                                          "borderRadius": "10px",
                                          "marginBottom": "8px",
                                          "border": "1px solid #e5e7eb"})
                            for icon, name, desc in tech
                            ])
                        ], width=8)
                    ])
                ], className="card-custom")
            ])
        ])
    ], style={"padding": "24px"})


# ─── Main Layout ─────────────────────────────────────────────────────────────
app.layout = html.Div([
    # Inject CSS


    # Header
    html.Div([
        html.Div([
            html.Div([
                html.Span("🌾 SmartCrop", className="logo-text"),
                html.Span("AI Platform", className="logo-badge")
            ], style={"display": "flex", "alignItems": "center"}),
            html.Div([
                html.Span("Disease Detection", className="header-pill"),
                html.Span("Yield Forecast", className="header-pill"),
                html.Span("Explainable AI", className="header-pill"),
            ], className="header-pills")
        ], className="header-inner")
    ], className="main-header"),

    # Navigation tabs
    html.Div([
        dcc.Tabs(
            id="main-tabs",
            value="tab-disease",
            children=[
                dcc.Tab(label="🔬 Disease Detection",
                        value="tab-disease",
                        className="nav-tabs-custom"),
                dcc.Tab(label="📈 Yield Forecasting",
                        value="tab-yield",
                        className="nav-tabs-custom"),
                dcc.Tab(label="ℹ️ About & Tech Stack",
                        value="tab-about",
                        className="nav-tabs-custom"),
            ],
            colors={"border": "#e5e7eb", "primary": "#1a6b3c",
                    "background": "white"}
        )
    ], style={"background": "white", "borderBottom": "1px solid #e5e7eb",
               "paddingLeft": "16px"}),

    # Tab content
    html.Div(id="tab-content"),

    # Hidden stores
    dcc.Store(id="image-store"),
    dcc.Store(id="forecast-store"),

    # Footer
    html.Div([
        "Smart Crop Intelligence Platform • Built with PyTorch, Plotly Dash, XGBoost, "
        "Grad-CAM, SHAP • Deployed on HuggingFace Spaces"
    ], className="footer")
])


# ─── Callbacks ───────────────────────────────────────────────────────────────
@app.callback(Output("tab-content", "children"),
              Input("main-tabs", "value"))
def render_tab(tab):
    if tab == "tab-disease":
        return disease_detection_layout()
    elif tab == "tab-yield":
        return yield_forecasting_layout()
    return about_layout()


@app.callback(
    Output("uploaded-image-preview", "children"),
    Output("image-store", "data"),
    Input("upload-image", "contents"),
    State("upload-image", "filename")
)
def show_preview(contents, filename):
    if not contents:
        return None, None
    return html.Div([
        html.Img(src=contents,
                 style={"width": "100%", "maxHeight": "220px",
                        "objectFit": "contain", "borderRadius": "10px",
                        "border": "1px solid #e5e7eb"}),
        html.Div(f"📎 {filename}",
                 style={"fontSize": "12px", "color": "#6b7280",
                        "marginTop": "8px", "textAlign": "center"})
    ]), contents


@app.callback(
    Output("disease-results", "children"),
    Output("gradcam-display", "children"),
    Output("top5-chart", "figure"),
    Input("analyze-btn", "n_clicks"),
    State("image-store", "data"),
    prevent_initial_call=True
)
def run_disease_analysis(n_clicks, image_data):
    if not image_data:
        return (
            html.Div("Please upload an image first",
                     style={"color": "#dc2626", "textAlign": "center",
                            "padding": "40px"}),
            html.Div(), go.Figure()
        )

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from models.disease_detector import CropDiseaseDetector

        # Decode image
        content_type, content_string = image_data.split(",")
        img_bytes = base64.b64decode(content_string)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Run detection
        detector = CropDiseaseDetector()
        result = detector.predict(image)

        # Encode heatmap for display
        heatmap_img = result["heatmap_image"]
        buf = io.BytesIO()
        heatmap_img.save(buf, format="PNG")
        heatmap_b64 = base64.b64encode(buf.getvalue()).decode()

        # Build results panel
        sev = result["severity"]
        sev_colors = {
            "None": ("#16a34a", "#dcfce7"),
            "Low":  ("#2563eb", "#dbeafe"),
            "Moderate": ("#d97706", "#fef3c7"),
            "High": ("#dc2626", "#fee2e2")
        }
        fg, bg = sev_colors.get(sev, ("#6b7280", "#f3f4f6"))

        results_panel = html.Div([
            # Header
            html.Div([
                html.Div([
                    html.Div(result["plant"],
                             style={"fontSize": "22px", "fontWeight": "600"}),
                    html.Div(result["disease"],
                             style={"color": "#6b7280", "fontSize": "14px",
                                    "marginTop": "2px"}),
                ]),
                html.Div([
                    html.Span(f"⚠️ {sev} severity",
                              className="severity-badge",
                              style={"color": fg, "background": bg})
                ])
            ], style={"display": "flex", "justifyContent": "space-between",
                      "alignItems": "flex-start", "marginBottom": "20px"}),

            # Stats row
            dbc.Row([
                dbc.Col(stat_card("Confidence",
                                  f"{result['confidence']:.1%}",
                                  COLORS["primary"]), width=4),
                dbc.Col(stat_card("Disease Class",
                                  result["disease"][:12] + "…"
                                  if len(result["disease"]) > 12
                                  else result["disease"],
                                  COLORS["teal"]), width=4),
                dbc.Col(stat_card("Severity", sev, fg), width=4),
            ], style={"marginBottom": "20px"}),

            # Description
            html.Div(result["description"],
                     style={"color": "#374151", "fontSize": "14px",
                             "lineHeight": "1.6", "marginBottom": "16px"}),

            # Treatment
            html.Div([
                html.Div("💊 Recommended Treatment",
                         style={"fontWeight": "600", "fontSize": "14px",
                                "marginBottom": "8px"}),
                html.Div(result["treatment"])
            ], className="treatment-box"),
        ])

        # Grad-CAM display
        gradcam_display = html.Div([
            html.Img(
                src=f"data:image/png;base64,{heatmap_b64}",
                style={"width": "100%", "borderRadius": "10px",
                       "border": "1px solid #e5e7eb"}
            ),
            html.Div("Red/yellow regions = disease hotspots detected by AI",
                     style={"fontSize": "12px", "color": "#6b7280",
                             "textAlign": "center", "marginTop": "8px"})
        ])

        # Top-5 chart
        top5 = result["top5_predictions"]
        names = [p["class"].split("___")[-1].replace("_", " ")[:25]
                 for p in top5]
        probs = [p["probability"] * 100 for p in top5]
        colors_bar = [COLORS["primary"]] + ["#d1fae5"] * 4

        fig = go.Figure(go.Bar(
            x=probs,
            y=names,
            orientation="h",
            marker_color=colors_bar,
            marker_line_width=0,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside"
        ))
        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(showgrid=False, showticklabels=False,
                       title="", range=[0, 110]),
            yaxis=dict(showgrid=False),
            margin=dict(l=10, r=50, t=10, b=10),
            showlegend=False,
            font=dict(family="DM Sans, sans-serif", size=12)
        )

        return results_panel, gradcam_display, fig

    except Exception as e:
        return (
            html.Div(f"Error during analysis: {str(e)}. "
                     "Make sure all dependencies are installed.",
                     style={"color": "#dc2626", "padding": "20px"}),
            html.Div(), go.Figure()
        )


@app.callback(
    Output("yield-chart", "figure"),
    Output("model-metrics-display", "children"),
    Output("metrics-radar", "figure"),
    Output("forecast-loading", "children"),
    Input("run-forecast-btn", "n_clicks"),
    State("crop-select", "value"),
    State("state-select", "value"),
    State("rainfall-slider", "value"),
    State("temp-slider", "value"),
    prevent_initial_call=True
)
def run_yield_forecast(n_clicks, crop, state, rainfall, temp):
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from models.yield_forecaster import YieldForecaster

        forecaster = YieldForecaster()
        result = forecaster.run_pipeline(crop=crop, state=state)

        if "error" in result:
            return go.Figure(), html.Div(result["error"]), go.Figure(), ""

        # Yield chart
        hist = result["historical"]
        fig = go.Figure()

        # Historical line
        fig.add_trace(go.Scatter(
            x=hist["dates"], y=hist["yield"],
            name="Historical yield",
            line=dict(color=COLORS["primary"], width=2),
            fill="tozeroy",
            fillcolor="rgba(26,107,60,0.08)"
        ))

        # Future forecast
        fig.add_trace(go.Scatter(
            x=[f"Future {i}" for i in range(1, 13)],
            y=result["future_forecast"],
            name="12-month forecast",
            line=dict(color=COLORS["accent"], width=2, dash="dash"),
            marker=dict(size=6, color=COLORS["accent"])
        ))

        fig.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(showgrid=True, gridcolor="#f3f4f6",
                       title="Yield (kg/ha)"),
            legend=dict(orientation="h", y=1.02),
            margin=dict(l=10, r=10, t=30, b=10),
            font=dict(family="DM Sans, sans-serif", size=12),
            hovermode="x unified"
        )

        # Model metrics table
        metrics = result["metrics"]
        best   = result["best_model"]
        rows = []
        for mname, mdata in metrics.items():
            is_best = (mname == best)
            rows.append(
                html.Div([
                    html.Div(mname,
                             style={"fontWeight": "600", "fontSize": "14px",
                                    "minWidth": "80px"}),
                    html.Div([
                        html.Span(f"RMSE: {mdata['rmse']:.1f}",
                                  style={"marginRight": "16px",
                                         "fontSize": "13px"}),
                        html.Span(f"MAE: {mdata['mae']:.1f}",
                                  style={"marginRight": "16px",
                                         "fontSize": "13px"}),
                        html.Span(f"R²: {mdata['r2']:.3f}",
                                  style={"fontSize": "13px"}),
                    ]),
                    html.Div("✓ Best" if is_best else "",
                             style={"color": COLORS["primary"],
                                    "fontWeight": "600",
                                    "fontSize": "12px"})
                ], style={
                    "display": "flex", "alignItems": "center",
                    "justifyContent": "space-between",
                    "padding": "12px 16px",
                    "borderRadius": "10px",
                    "marginBottom": "8px",
                    "background": "#f0fdf4" if is_best else "#f9fafb",
                    "border": f"1px solid {'#bbf7d0' if is_best else '#e5e7eb'}"
                })
            )

        # Radar chart
        model_names = list(metrics.keys())
        # Normalize metrics (lower RMSE/MAE = better, higher R2 = better)
        all_rmse = [metrics[m]["rmse"] for m in model_names]
        all_mae  = [metrics[m]["mae"]  for m in model_names]
        all_r2   = [metrics[m]["r2"]   for m in model_names]

        radar_fig = go.Figure()
        radar_colors = [COLORS["primary"], COLORS["teal"], COLORS["accent"]]
        for i, mname in enumerate(model_names):
            rmse_norm = 1 - (metrics[mname]["rmse"] - min(all_rmse)) / (max(all_rmse) - min(all_rmse) + 1)
            mae_norm  = 1 - (metrics[mname]["mae"]  - min(all_mae))  / (max(all_mae)  - min(all_mae)  + 1)
            r2_norm   = max(0, metrics[mname]["r2"])
            radar_fig.add_trace(go.Scatterpolar(
                r=[rmse_norm, mae_norm, r2_norm, rmse_norm],
                theta=["RMSE ↓", "MAE ↓", "R² ↑", "RMSE ↓"],
                fill="toself",
                name=mname,
                line_color=radar_colors[i],
                fillcolor=radar_colors[i],
                opacity=0.3
            ))
        radar_fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1],
                                showticklabels=False)
            ),
            showlegend=True,
            paper_bgcolor="white",
            font=dict(family="DM Sans, sans-serif", size=12),
            margin=dict(l=40, r=40, t=30, b=10),
            legend=dict(orientation="h", y=-0.1)
        )

        return fig, html.Div(rows), radar_fig, f"✅ Forecast complete — best: {best}"

    except Exception as e:
        return (
            go.Figure(),
            html.Div(f"Error: {str(e)}", style={"color": "#dc2626"}),
            go.Figure(),
            f"❌ Error: {str(e)}"
        )


# ─── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    debug = os.environ.get("DEBUG", "true").lower() == "true"
    print(f"\n{'='*50}")
    print("  SmartCrop AI Platform starting...")
    print(f"  Open: http://localhost:{port}")
    print(f"{'='*50}\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
