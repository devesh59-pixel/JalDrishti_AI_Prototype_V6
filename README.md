# JalDrishti AI V6 — Uttar Pradesh Water Intelligence

JalDrishti AI V6 is a state-scale SIH prototype for forecasting water demand, water availability, and district water-stress risk across all 75 Uttar Pradesh districts.

---

## 📁 Repository Structure

```text
JalDrishti_AI_SIH_Prototype_V6/
└── JalDrishti_AI_SIH_Prototype_V6/
    └── jaldrishti_ai/
        ├── app/             # FastAPI backend services & ML inference
        ├── data/            # District catalogs & baseline datasets
        ├── frontend/        # Streamlit interactive dashboard
        ├── models/          # Trained Random Forest models (.joblib)
        ├── notebooks/       # Research and exploration notebooks
        ├── tests/           # Unit & integration test suites
        ├── README.md        # Detailed project documentation
        ├── requirements.txt # Python dependencies
        ├── run_api.ps1      # Quick launch script for backend
        └── run_dashboard.ps1# Quick launch script for frontend
```

---

## 🚀 Quick Start

### 1. Setup Environment
```bash
cd JalDrishti_AI_SIH_Prototype_V6/jaldrishti_ai
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** V6 pins `scikit-learn==1.8.0` to match the packaged Random Forest model serialization version.

### 2. Run Backend API
```bash
python -m uvicorn app.main:app --reload --port 8000
```
- API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Run Streamlit Dashboard
```bash
streamlit run frontend/dashboard.py
```
- Dashboard: [http://localhost:8501](http://localhost:8501)

---

## ⚙️ Features
- **Dual Custom ML Models:** RandomForestRegressor for future water demand and availability.
- **IMD-First Weather Observation:** Official IMD weather integration with fallback to Open-Meteo.
- **Weather Consensus:** Variance tracking and confidence scoring between multiple sources.
- **CWC-Compatible Reservoir Adapter:** Support for live storage feeds and fallback estimation.
- **75-District State Scan:** High-speed vectorized model inference for UP command-center rankings.
- **Scenario & Intervention Engine:** Interactive simulation of rainfall, temperature, agriculture, reservoir, and emergency interventions.
- **FastAPI + Streamlit Stack:** Responsive API backend with animated UI frontend.

For more details, see the documentation inside [JalDrishti_AI_SIH_Prototype_V6/jaldrishti_ai/README.md](file:///D:/JalDrishti_AI_SIH_Prototype_V6/JalDrishti_AI_SIH_Prototype_V6/jaldrishti_ai/README.md).
