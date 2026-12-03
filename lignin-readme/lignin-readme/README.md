<div align="center">

# 🌿 AI-Powered Lignin Extraction Predictor

### Deep Learning-Based Predictive Modeling for High-Dimensional Lignin Fractionation Systems

Predict how much lignin a **deep eutectic solvent (DES)** removes from biomass, using a Neural ODE (NODE) model with SHAP explainability and a full-stack web portal.

[![Live Portal](https://img.shields.io/badge/🌐_Live_Portal-lignin--portal.krishgupta.dev-2C6045)](https://lignin-portal.krishgupta.dev/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-NODE%20%7C%20DNN%20%7C%20TabNet-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)
![Blind-test R²](https://img.shields.io/badge/Blind--test%20R²-0.8726-brightgreen)

![Portal home page](images/portal_home.png)

</div>

> **BE Fourth Year Capstone Project (CPG No. 247)**, Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala.

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Highlights](#-highlights)
3. [Complete Workflow](#-complete-workflow)
4. [System Architecture](#-system-architecture)
5. [Dataset and Features](#-dataset-and-features)
6. [Models](#-models)
7. [Results](#-results)
8. [Explainability with SHAP](#-explainability-with-shap)
9. [Web Portal Screenshots](#-web-portal-screenshots)
10. [Important Terms and Concepts](#-important-terms-and-concepts)
11. [Tech Stack and Dependencies](#-tech-stack-and-dependencies)
12. [Project Structure](#-project-structure)
13. [Installation and Setup](#-installation-and-setup)
14. [Usage](#-usage)
15. [API Reference](#-api-reference)
16. [Testing](#-testing)
17. [Deployment](#-deployment)
18. [Limitations and Future Work](#-limitations-and-future-work)
19. [Team](#-team)
20. [Reference](#-reference)

---

## 🔍 Overview

**Lignin** is a tough aromatic polymer that gives plant cell walls their strength. Separating it from cellulose and hemicellulose is a key step in biorefineries that make biofuels, chemicals and polymers. Conventional acid, alkaline and organosolv methods need harsh chemicals and a lot of energy. **Deep eutectic solvents (DESs)** are a greener alternative, but how well they work depends on many interacting factors: the biomass, the solvent's molecular properties, temperature, time and liquid-to-solid ratio. Finding good conditions by trial and error is slow and costly.

This project learns that relationship from published experimental data. Given biomass composition, DES components and process conditions, it predicts **lignin removal yield** (fraction removed, 0 to 1) and a **kinetic yield curve over time**. SHAP shows which inputs drive each prediction.

> ⚠️ The tool is a **computational screening and decision-support aid**. It helps pick promising conditions to test next. It does not replace laboratory experiments.

**Objectives of the project**

1. Study existing approaches used to predict lignin removal efficiency.
2. Analyse the chemical, biomass and operational parameters that influence it.
3. Develop an efficient deep-learning model for diverse biomass feedstocks.
4. Evaluate performance, interpretability and generalisation using SHAP and an independent blind-test set.

---

## ✨ Highlights

| | |
|---|---|
| 🎯 **Best model** | NODE ensemble: blind-test **R² = 0.8726**, MAE = 0.0504, RMSE = 0.0916 |
| 📈 **Beats the benchmark** | Published XGBoost benchmark: R² = 0.8034, MAE = 0.0661 (Zhong et al.) |
| 🔒 **Zero-leakage protocol** | 467 development records for training and selection; 42 blind-test records used once at the end |
| 🔬 **Explainable** | SHAP global and local explanations; HBD acidity/basicity is the top driver |
| 🧪 **4 models** | NODE, NODE Augmented, DNN and TabNet, runnable singly or side by side |
| 🌐 **Full-stack portal** | React + FastAPI + MongoDB with OTP login, history, comparison and PDF/CSV reports |

---

## 🔄 Complete Workflow

### Project workflow (data to deployed portal)

![Project workflow](images/workflow.png)
*Researcher input → React frontend → FastAPI backend → deep-learning model → results dashboard → MongoDB → exported report.*

```mermaid
flowchart TD
    A[(Published data<br/>Zhong et al.)] --> B[(MongoDB Atlas<br/>467 dev + 42 blind-test records)]
    B --> C[Feature engineering<br/>LogR0, interactions, DES descriptors]
    C --> D[Leakage-controlled preprocessing<br/>impute + RobustScaler fit on dev set only<br/>90/10 train/validation split]
    D --> E[Train DNN, TabNet, FT-Transformer, NODE<br/>Optuna search, early stopping]
    E --> F[Select by validation loss only<br/>average best 5 NODE models]
    F --> G[Blind test on 42 samples<br/>evaluated once]
    F --> H[SHAP explanation]
    G --> I[Save .pt checkpoints + .pkl scalers]
    I --> J[FastAPI loads 4 models]
    K[React portal] -- HTTPS + JWT --> J
    J --> L[Yield, kinetic curve,<br/>rating, confidence]
    L --> M[(MongoDB: users, predictions, reports)]
    L --> K
    K --> N[PDF / CSV report]
```

### Step by step

| Step | What happens |
|---|---|
| 1. Data ingestion | Experimental records, compounds and molecular descriptors are loaded into MongoDB Atlas |
| 2. Feature engineering | Severity and interaction features are computed; HBA/HBD descriptors are joined to each record |
| 3. Leakage-controlled preprocessing | Imputation and scaling are fitted on the development set only, then a 90/10 train/validation split |
| 4. Model training | DNN, TabNet, FT-Transformer and NODE are trained under the same protocol |
| 5. Model selection | Candidates are ranked by **validation loss only**; the five best NODE models are averaged |
| 6. Blind test | The frozen ensemble is evaluated once on the 42 blind-test samples |
| 7. Explanation | SHAP values are computed for the final model |
| 8. Deployment | Models and scalers are loaded by the FastAPI backend and served through the React portal |

---

## 🏗 System Architecture

![System architecture](images/system_architecture.png)
*Proposed system architecture: users, frontend, backend, ML service, database and external services.*

![Portal architecture](images/portal_architecture.png)
*Implemented portal architecture: React 19 + Vite frontend, FastAPI backend, PyTorch inference and MongoDB (Motor async).*

<details>
<summary><b>More design diagrams (data flow, modular design)</b></summary>

![Data flow diagram](images/data_flow_diagram.png)
*Use-case diagram and use-case templates of the prediction system.*

![Modular design](images/modular_design.png)
*Modular design of the prediction framework.*

</details>

<details>
<summary><b>Work breakdown structure and timeline</b></summary>

![Work breakdown structure](images/wbs_timeline.png)

</details>

---

## 🗄 Dataset and Features

The dataset comes from the published study of **Zhong et al.** It was migrated into MongoDB Atlas and used in two parts that never mix.

| Property | Value |
|---|---|
| Development records (train, validation, model selection) | **467** |
| Blind-test records (used once) | **42** |
| Distinct feedstocks | 18 (herbaceous biomass) |
| Distinct HBAs / HBDs | 26 / 39 |
| Temperature range | 50 to 200 °C |
| Reaction time range | 5 min to 36 h |
| Target | Lignin removal yield, fraction (0.002 to 0.985) |
| Input features used by the final model | **42** |

**The 42 input features**

| Group | Features |
|---|---|
| Biomass (4) | Cellulose %, hemicellulose %, lignin %, particle size (mm) |
| Process (5) | Temperature, time, HBD:HBA molar ratio, liquid-to-solid ratio, LogR0 |
| DES molecular descriptors (20) | pKa/pKb, molecular weight, topological polar surface area, H-bond acceptor/donor counts, SLogP, SlogP_VSA1, aromatic atoms, rotatable bonds, basic groups, carbon count (HBA and/or HBD) |
| Engineered (13) | LogR0², LogR0 × time, log(time), √time, temperature², temperature × LogR0, 1/(T + 273.15), log(LSR), LSR × LogR0, LSR², ratio × LogR0, lignin × LogR0, SLogP sum of HBA and HBD |

**Severity factor:** `LogR0 = log10( t · exp((T − 100) / 14.75) )`, with temperature T in °C and time t in hours. It combines time and temperature into one number.

**Preprocessing:** missing descriptors are filled with development-set column means; inputs and target use `RobustScaler` fitted on the development set only; the development set is split 90/10 into 420 training and 47 validation records.

---

## 🧠 Models

| Model | Idea |
|---|---|
| **NODE** (proposed) | Neural ODE: the hidden state evolves continuously according to a learnable differential equation |
| NODE Augmented | NODE trained with about 10% synthetic records made by adding Gaussian noise |
| DNN | Fully connected network, 2 to 4 hidden layers (128/256/512 units), dropout, AdamW, Optuna (100 trials) |
| TabNet | Attention-based tabular model that selects features step by step |
| FT-Transformer | Turns each feature into a token and models interactions with self-attention (evaluated in the study, not served in the portal) |

### NODE architecture

![NODE architecture](images/node_architecture.png)
*An encoder maps the 42 inputs to a 64-dimensional hidden state, which evolves by dh/dt = f(h, t) from t = 0 to 1 (RK4 solver), then a linear decoder gives the predicted lignin removal.*

<details>
<summary><b>NODE training configuration</b></summary>

| Parameter | Value |
|---|---|
| Optimiser | AdamW |
| Loss | Huber loss (δ = 0.20) |
| Learning rate | 0.006 (selected from 0.002 to 0.008) |
| LR schedule | Cosine annealing to 1e-7 |
| Weight decay / dropout | 0.00942 / 0.314 |
| Batch size / hidden dimension | 128 / 64 |
| ODE solver | RK4, step 0.10, t ∈ [0, 1] |
| Max epochs / early-stopping patience | 2000 / 300 |
| Gradient clipping | max norm 1.0 |
| Seeds | 46 (learning-rate grid), 40 to 55 (seed search) |
| Ensemble | Mean of the 5 models with the lowest validation loss |

Selection ran in two phases: phase 1 trained seed 46 with seven learning rates; phase 2 trained sixteen seeds with the best rate. All 23 candidates were ranked by validation loss alone.

</details>

![NODE v14 training results](images/node_v14_training_results.png)
*Training diagnostics from the NODE v14 run: parity plots, learning-rate and seed selection, loss curves and feature importance. The ensemble run shown here (R² 0.8951) is from an earlier experiment; the figures below use the final reported results.*

---

## 📊 Results

### Blind-test comparison

| Model | Blind-test R² | MAE | RMSE |
|---|---|---|---|
| XGBoost (published benchmark) | 0.8034 | 0.0661 | n/a |
| DNN | 0.8574 | n/a | n/a |
| TabNet | 0.6038 | n/a | n/a |
| FT-Transformer | 0.3988 | n/a | n/a |
| **NODE (proposed)** | **0.8726** | **0.0504** | **0.0916** |
| NODE + 10% Gaussian augmentation | 0.8335 | 0.0565 | 0.0987 |

![Blind-test R² comparison](images/blind_test_r2_comparison.png)
*Blind-test R² of all evaluated models. The dashed line marks the published XGBoost benchmark (0.8034).*

![Parity plots](images/parity_plots.png)
*Development (R² = 0.9685) and blind-test (R² = 0.8726, MAE = 0.0504) parity plots for NODE. Most points lie near the ideal line; the largest errors (about 0.15) occur for a few samples with high measured lignin removal.*

![Augmentation effect](images/augmentation_effect.png)
*Adding about 10% Gaussian synthetic records lowered blind-test R² from 0.8726 to 0.8335 and shifted errors upward.*

### Key findings

- Deep tabular learning **can exceed the published XGBoost benchmark**: NODE gave R² 0.8726 and 23.8% lower MAE.
- A plain **DNN is close behind** (0.8574). Careful feature engineering and validation-based selection explain much of the gain; the NODE adds a smaller extra improvement.
- **TabNet and FT-Transformer struggle** because attention models usually need far more than 467 records.
- **Simple Gaussian augmentation hurt accuracy.** Random noise adds samples but not the real relationships between biomass, solvent and process variables.
- **Strict leakage control matters.** An earlier augmented version reached development R² 0.965 but only 0.785 on the blind test; selection by validation loss alone fixed this.

> **Fair-comparison note:** the XGBoost figures are from the literature and were not retrained here, so this is a benchmark and not a controlled head-to-head. The NODE and DNN gap is small, so repeated runs and significance tests are needed before claiming NODE is better in general.

---

## 🔬 Explainability with SHAP

![SHAP feature importance](images/shap_importance.png)
*Mean absolute SHAP value per feature for the NODE model.*

- **HBD-pKa/pKb** (acidity/basicity of the hydrogen-bond donor) is by far the most influential feature (about 0.11).
- Next come **LSR × LogR0** (about 0.05), cellulose content, severity factor **LogR0**, ratio × LogR0, lignin × LogR0 and HBD SLogP.
- This matches DES chemistry: HBD acidity controls the hydrogen bonds that break lignin-carbohydrate links, and solvent quantity and reaction severity act together.
- SHAP shows how the **model** uses each feature; it does not prove a causal effect.

---

## 🖥 Web Portal Screenshots

Live at **https://lignin-portal.krishgupta.dev/**

**1. Choose a model.** Four architectures with their blind-test R² shown on each card, plus a "Compare All 4 Models" switch and a six-step prediction pipeline.

![Predict page: model selection](images/portal_predict_models.png)

**2. Set experimental parameters.** Feedstock and composition, HBA/HBD and molar ratio, temperature, solid-to-liquid ratio and reaction time range (yield predicted every 10 min).

![Predict page: parameters](images/portal_predict_parameters.png)

**3. Sign in / create an account.** Email OTP verification, JWT sessions and password-strength rules.

| Login | Sign up |
|---|---|
| ![Login](images/portal_login.png) | ![Sign up](images/portal_signup.png) |

**Portal features**

- Guest mode: run predictions and explore charts (nothing is saved)
- Researcher accounts: save history, filter, compare runs (overlay), generate reports and export PDF/CSV
- Per-user preferences (default model, temperature unit), password reset by email

---

## 📚 Important Terms and Concepts

| Term | Plain-language meaning |
|---|---|
| **Lignocellulosic biomass** | Plant material made mainly of cellulose, hemicellulose and lignin |
| **Lignin** | Rigid aromatic polymer in cell walls; removing it frees cellulose for further processing |
| **Lignin removal yield** | Fraction of lignin removed (the predicted value, 0 to 1) |
| **DES (Deep Eutectic Solvent)** | Mixture of an HBA and an HBD that melts far below either part alone; a greener solvent |
| **HBA / HBD** | Hydrogen-bond acceptor / donor, the two DES components |
| **HBD:HBA molar ratio** | Proportion of the two components in the DES |
| **LSR (liquid-to-solid ratio)** | Amount of solvent per unit of biomass |
| **LogR0 (severity factor)** | Single number combining time and temperature: `log10(t·exp((T−100)/14.75))` |
| **pKa / pKb** | Acid / base strength of a compound |
| **SLogP, TopoPSA** | Molecular descriptors for lipophilicity and polar surface area |
| **COSMO-RS** | Quantum-chemistry-based solvent model used in related research |
| **XGBoost** | Tree-based boosting algorithm; the published benchmark here |
| **DNN** | Deep neural network made of stacked layers |
| **NODE (Neural ODE)** | Network whose hidden state changes continuously by a learnable differential equation |
| **RK4** | Fourth-order Runge-Kutta, the numerical method used to solve the ODE |
| **TabNet** | Attention-based neural network for tabular data |
| **FT-Transformer** | Transformer that treats each feature as a token |
| **RobustScaler** | Scaling by median and IQR, less affected by outliers |
| **Optuna** | Library for automatic hyperparameter search |
| **Huber loss** | Behaves like MSE for small errors and MAE for large ones, so noisy points matter less |
| **Early stopping** | Stop training when validation loss stops improving |
| **Data leakage** | Test information accidentally influencing training, which inflates scores |
| **Blind-test set** | Samples kept hidden until one final evaluation |
| **R² / MAE / RMSE** | R²: share of variance explained (1 is perfect). MAE: average absolute error. RMSE: error that weights large mistakes more |
| **SHAP / XAI** | Explainable AI method showing how much each feature pushed a prediction up or down |
| **JWT / OTP** | Signed login token / one-time code emailed for verification |

---

## 🛠 Tech Stack and Dependencies

### Backend (`portal/backend/requirements.txt`)

| Package | Version | Used for |
|---|---|---|
| fastapi | 0.115.0 | REST API |
| uvicorn[standard] | 0.30.0 | ASGI server |
| python-jose[cryptography] | 3.3.0 | JWT |
| passlib[bcrypt], bcrypt | 1.7.4, 4.0.1 | Password hashing |
| pydantic[email] | 2.9.0 | Validation |
| motor, pymongo | 3.6.0, ≥ 4.6.0 | Async MongoDB |
| python-dotenv | 1.0.1 | Environment settings |
| python-multipart | 0.0.12 | Form parsing |
| torch (CPU), torchdiffeq | latest | Model inference, ODE solver |
| numpy, pandas, scikit-learn, joblib | latest | Features and scalers |
| httpx | latest | Email API calls |
| pytest, pytest-asyncio | latest | Tests |

### Frontend (`portal/package.json`)

| Package | Version | Used for |
|---|---|---|
| react, react-dom | ^19.2.6 | UI |
| react-router-dom | ^7.16.0 | Routing |
| recharts | ^3.8.1 | Charts |
| framer-motion | ^13.1.0 | Animation |
| three, @react-three/fiber, @react-three/drei | ^0.185.1, ^9.7.0, ^10.7.8 | 3D visuals |
| jspdf, jspdf-autotable | ^4.2.1, ^5.0.8 | PDF reports |
| lucide-react, @phosphor-icons/react | ^1.17.0, ^2.1.10 | Icons |
| vite, @vitejs/plugin-react | ^8.0.12, ^6.0.1 | Build tool |

### Model training (repo root scripts)

`torch`, `torchdiffeq`, `pytorch-tabnet`, `transformers`, `optuna`, `shap`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, `joblib`, `pymongo`

---

## 📁 Project Structure

```
Lignin_Extraction_DL/
├── lignin_node.py                  # NODE training: seed search, ensemble, SHAP
├── lignin_dnn_shap.py              # DNN training with Optuna + SHAP
├── lignin_tabnet.py                # TabNet training
├── lignin_hf.py                    # FT-Transformer / ResNet-tabular (HuggingFace Trainer)
├── dnn_accelerated.ipynb           # Accelerated DNN / TabNet notebook
├── lignin_node_v14_final.pt        # Trained NODE weights
├── lignin_node_v14_scaler_x.pkl    # Input scaler
├── lignin_node_v14_scaler_y.pkl    # Target scaler
├── lignin_node_v14_shap_values.csv # SHAP values
├── images/                         # Figures used in this README
└── portal/
    ├── src/                        # React app (pages, components, context, utils)
    ├── backend/
    │   ├── main.py                 # FastAPI entry point
    │   ├── routes/                 # auth, predictions, history, compare, reports, options
    │   ├── services/               # prediction_service.py, email_service.py
    │   ├── models/                 # user, prediction, report schemas
    │   ├── utils/security.py       # bcrypt + JWT
    │   ├── lignin/                 # node/, node_augmented/, dnn/, tabnet/, feature_lookup.py
    │   └── test_api.py             # pytest suite
    ├── docs/                       # Architecture diagram
    ├── render.yaml                 # Render deployment blueprint
    └── package.json
```

---

## ⚙️ Installation and Setup

**Prerequisites:** Python 3.11, Node.js 18+, MongoDB (local or Atlas).

```bash
git clone https://github.com/divyam-puri/Lignin_Extraction_DL.git
cd Lignin_Extraction_DL/portal
```

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # fill in your values
uvicorn main:app --reload           # http://localhost:8000  (Swagger UI at /docs)
```

| `.env` variable | Purpose |
|---|---|
| `MONGODB_URL`, `DATABASE_NAME` | MongoDB connection |
| `SECRET_KEY`, `ACCESS_TOKEN_EXPIRE_MINUTES` | JWT signing |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` | Gmail SMTP for OTP emails |
| `RESEND_API_KEY`, `RESEND_FROM_EMAIL` | HTTPS email fallback |
| `CORS_ORIGINS` | Allowed frontend origins |

### Frontend

```bash
cd ..                                # portal/
npm install
echo "VITE_API_URL=http://localhost:8000" > .env.local
npm run dev                          # http://localhost:5173
```

### Retraining (optional)

Training scripts read the `engineered_features` and `validation_dataset` collections from MongoDB. Provide your own connection string through an environment variable, never in source code.

```bash
pip install torch torchdiffeq pytorch-tabnet transformers optuna shap scikit-learn pandas matplotlib joblib pymongo
python lignin_node.py
```

---

## 🚀 Usage

1. Open the portal. Continue as a **guest** (nothing saved) or **sign up** and verify with the emailed OTP.
2. Go to **Predict** and select a model, or switch on **Compare All 4 Models**.
3. Set feedstock composition, HBA/HBD pair and ratio, temperature, solid-to-liquid ratio and time range.
4. Click **Run Prediction**. You get predicted lignin removal, a kinetic curve, a performance rating and a confidence value.
5. Use **History** to review runs, **Compare** to overlay runs, and **Reports** to export PDF/CSV.

---

## 🔌 API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/auth/signup`, `/verify-otp`, `/resend-otp`, `/login` | POST | Registration, OTP verification, login |
| `/api/auth/me`, `/profile`, `/change-password`, `/forgot-password`, `/reset-password` | GET, PUT, POST | Account management |
| `/api/predict` | POST | Prediction with one selected model |
| `/api/predict-all` | POST | Prediction with all four models |
| `/api/predictions/{id}` | GET | Retrieve a saved prediction |
| `/api/history`, `/api/history/{id}` | GET, DELETE | List, search, delete predictions |
| `/api/compare` | POST | Compare saved predictions |
| `/api/reports`, `/generate`, `/{id}/details`, `/{id}` | GET, POST, DELETE | Generate, list, view, delete reports |
| `/api/options` | GET | Feedstocks, HBAs, HBDs and valid ranges |

---

## 🧪 Testing

- **47 automated tests** in `backend/test_api.py` (pytest, pytest-asyncio, HTTPX): prediction service, authentication, predictions, history, comparison and reports.
- **Model tests:** the NODE ensemble's blind-test R² (0.8726) exceeds the XGBoost benchmark (0.8034), and a code review confirmed the blind-test set is used only after model selection is complete.
- The 13 prediction-service unit tests passed. The API tests need a live MongoDB database; run them against a separate test database to avoid writing test records to shared data.

```bash
cd portal/backend
pytest test_api.py -v
```

---

## ☁️ Deployment

`portal/render.yaml` defines two Render services: the FastAPI backend as a Python 3.11 web service with CPU-only PyTorch, and the Vite frontend as a static site. Secrets (database URL, JWT key, email credentials) are supplied as environment variables.

---

## 🔮 Limitations and Future Work

- The dataset is small (467 development records), which limits attention-based models and causes some overfitting (development R² 0.9685 vs blind-test 0.8726).
- Predictions are for screening and need experimental confirmation.
- The NODE and DNN gap is small; repeated runs and significance tests are needed.
- Future ideas: more experimental data, realistic data augmentation that preserves chemistry, SHAP explanations inside the portal, and CI for tests.

---

## 👥 Team

| Name | Roll No. |
|---|---|
| Daksh Sharma | 102483019 |
| [Divyam Puri](https://github.com/divyam-puri) | 102483023 |
| Krish Gupta | 102483037 |
| Lavish Arora | 102483041 |
| Lavkush Vashistha | 102483042 |

**Mentors:** Dr. Palika Chopra and Dr. Sumit Bansal, Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala.

---

## 📖 Reference

Dataset and XGBoost benchmark: Zhong et al., published study on machine-learning prediction of lignin removal with deep eutectic solvents. See the project report for the full reference list.

---

<div align="center">

If this project helps you, consider giving it a ⭐

</div>
