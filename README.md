# Lignin Extraction Predictor

**A browser-based tool for exploring lignin-removal predictions during biomass pretreatment.**

This repository combines deep-learning experiments and saved model artifacts with a React web portal and a FastAPI service. It helps screen how biomass, solvent, and process settings may affect lignin removal before choosing conditions for laboratory evaluation. Given those inputs, the service predicts a yield curve over a requested time range and identifies the time point with the highest predicted yield.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite 8](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)

The repository does not currently include a license file or CI workflow, so license and build-status badges are omitted.

![Lignin Portal project banner](portal/public/og-image.png)

*Existing social preview image shipped with the portal.*

## Table of Contents

- [Key Features](#key-features)
- [Complete Workflow](#complete-workflow)
- [Project Structure](#project-structure)
- [Important Terms and Concepts](#important-terms-and-concepts)
- [Tech Stack and Dependencies](#tech-stack-and-dependencies)
- [Images, Graphs, and Results](#images-graphs-and-results)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)
- [Questions for You](#questions-for-you)

## Key Features

- Predicts lignin-removal yield from biomass, solvent, and process inputs.
- Sweeps the requested treatment-time interval in 10-minute steps and returns a yield curve and the time with the highest predicted yield.
- Provides single-model inference and a four-model comparison endpoint for NODE Augmented, NODE, DNN, and TabNet.
- Uses saved PyTorch checkpoints and input/output scalers included with the backend.
- Supports guest predictions; signed-in users can save prediction history, compare runs, and create reports.
- Includes email OTP account flows, JWT-based sessions, MongoDB persistence, charts, and PDF/CSV export utilities.
- Contains separate training and analysis scripts for NODE, DNN, TabNet, and tabular-model experiments, plus SHAP output from the NODE v14 run.

The SHAP CSV and saved results graphic are offline analysis artifacts. The backend prediction response does not include per-request SHAP values; the portal's SHAP-style home-page graphic is a presentation visualization.

## Complete Workflow

### End-to-end flow

1. A user selects a feedstock and solvent and enters temperature, time range, ratio, and pH. Optional biomass composition and size values can also be supplied.
2. The React/Vite frontend sends these values as JSON to the FastAPI backend.
3. The backend maps the selected feedstock and solvent to a model feature vector, loads the selected checkpoint and scalers, and caches the model for later requests.
4. For a time-range request, the backend evaluates the model at 10-minute intervals. The internal time input is converted from minutes to hours.
5. The service returns the predicted yield curve, the maximum predicted yield, its time point, a performance label, and a model-level score shown as confidence.
6. Guest requests return directly without being written to history. Signed-in requests are stored in MongoDB and become available to history, comparison, and reports.
7. The frontend displays the result and charts; users can export or organize saved runs.

`/api/predict-all` runs the same inputs through all four serving models. Its `ensemble_yield` is the arithmetic mean of their returned yields, and `best_model` is the model with the highest yield for that request.

~~~mermaid
flowchart LR
    A[Biomass, solvent, process inputs] --> B[React and Vite form]
    B --> C[FastAPI prediction endpoint]
    C --> D[Feature lookup and feature vector]
    D --> E[Selected PyTorch model and saved scalers]
    E --> F[10-minute time sweep]
    F --> G[Yield curve and maximum-yield time]
    G --> H{Signed in?}
    H -- Yes --> I[Save run in MongoDB]
    H -- No --> J[Return without saving]
    I --> K[JSON response]
    J --> K
    K --> L[Result cards and charts]
    L --> M[PDF or CSV export]
~~~

The `confidence` field is currently calculated from hard-coded model R² values in the prediction service. It is not a per-input probability or a calibrated prediction interval.

## Project Structure

~~~text
.
├── README.md
├── lignin_node.py                         # NODE model training/evaluation pipeline
├── lignin_dnn_shap.py                     # DNN training, tuning, and SHAP analysis
├── lignin_tabnet.py                       # TabNet training, tuning, and analysis
├── lignin_hf.py                           # Hugging Face-compatible tabular experiments
├── dnn_accelerated.ipynb                  # DNN v5 source text; currently not valid .ipynb JSON
├── lignin_backup.zip                      # MongoDB BSON dump with Lignin project collections
├── lignin_node_v14_final.pt               # Top-level NODE v14 checkpoint
├── lignin_node_v14_scaler_x.pkl           # Top-level NODE input scaler
├── lignin_node_v14_scaler_y.pkl           # Top-level NODE target scaler
├── lignin_node_v14_shap_values.csv        # Top-level NODE SHAP values
├── lignin_node_v14_results.png            # Top-level NODE evaluation/importance figure
└── portal/
    ├── package.json                       # Frontend scripts and dependency ranges
    ├── package-lock.json                  # Locked frontend dependency versions
    ├── render.yaml                        # Render frontend/backend service configuration
    ├── .env.production                    # Frontend production API setting
    ├── pipeline.py / migrate.py / fix.py / update_timeline.py
    │                                        # One-off source-editing helpers, not app entry points
    ├── docs/
    │   ├── lignin-portal-architecture.png  # Existing portal architecture graphic
    │   ├── lignin-portal-architecture.svg  # Editable/vector architecture graphic
    │   └── lignin-portal-architecture.excalidraw
    ├── public/
    │   ├── og-image.png                   # Portal social preview graphic
    │   └── team/                          # Team portraits used by the About page
    ├── src/
    │   ├── pages/                         # Home, prediction, auth, history, compare, reports, About
    │   ├── components/                    # Forms, charts, UI, home, and layout components
    │   ├── services/api.js                # Frontend API client
    │   ├── context/                       # Auth, preferences, and notification state
    │   ├── utils/                         # Export, time, temperature, and password helpers
    │   └── data/options.js                # Frontend feedstock and solvent options
    └── backend/
        ├── requirements.txt               # Backend Python dependencies
        ├── .env.example                   # Backend configuration template
        ├── main.py                        # FastAPI app, lifecycle, CORS, and router setup
        ├── config.py / database.py        # Environment configuration and MongoDB connection
        ├── routes/                        # Auth, prediction, history, compare, reports, options
        ├── models/                        # Pydantic request/response and database models
        ├── services/                      # Prediction and email services
        ├── lignin/                        # Feature mapping, loaders, checkpoints, and scalers
        └── test_api.py                    # Existing API test suite
~~~

The archive contains a MongoDB dump rather than a flat training CSV. Its collection files include `engineered_features`, `validation_dataset`, `molecular_features`, `compounds`, and `experiments`. The top-level training scripts query MongoDB; the archive is separate from the portal's user/prediction database.

## Important Terms and Concepts

| Term | Beginner-friendly explanation |
|---|---|
| Biomass | Plant material such as straw or bamboo that can be processed into useful products. |
| Lignin removal yield | The target value named `Lignin_remove_yield` in the training code. The serving API converts the model output to a percentage. |
| Deep eutectic solvent (DES) | A mixture of chemicals used here as a solvent for biomass pretreatment. |
| HBA and HBD | Hydrogen-bond acceptor and hydrogen-bond donor: the two chemical roles used to describe DES ingredients. |
| Liquid-to-solid ratio (LSR) | The amount of liquid solvent relative to the amount of solid biomass. |
| log R₀ | A process-severity measure that combines treatment temperature and time; the project code uses it in engineered features. |
| DNN | Deep neural network; here, a multilayer neural network used for tabular process data. |
| NODE | Neural Oblivious Decision Ensembles, a neural architecture that learns tree-like decision rules for tabular data. |
| TabNet | A neural network for tables that uses attention to select useful input features. |
| Feature engineering | Creating model inputs from raw values, such as combining process severity with a solvent or biomass descriptor. |
| Scaler | A saved preprocessing object that transforms inputs or targets into the numeric ranges used when training a model. |
| SHAP | A method for estimating how much each input contributes to a model prediction. The repository has saved SHAP analysis, but it is not returned by the live prediction API. |
| Optuna | A Python tool used by the training scripts to search for model settings. |
| Blind validation set | A held-out dataset intended for final evaluation, separate from the data used to fit the model. The scripts refer to a `validation_dataset` collection. |
| R² | A score describing how closely predictions follow observed values; values closer to 1 indicate a closer fit on the evaluated data. |
| MAE | Mean absolute error: the average absolute difference between predicted and observed values. |
| MongoDB / Motor | MongoDB stores accounts and saved portal runs; Motor is the asynchronous MongoDB driver used by the backend. |
| JWT | A signed token the frontend sends to the API to identify an authenticated session. |

## Tech Stack and Dependencies

Versions below come from `portal/package.json`, `portal/package-lock.json`, and `portal/backend/requirements.txt`. A version marked **unpinned** has no exact version specified in the backend requirements file.

| Name | Declared version | Why it is used |
|---|---:|---|
| Python | 3.11.0 in `render.yaml` | Backend runtime configured for deployment. |
| FastAPI | `0.115.0` | Defines the JSON API and route validation. |
| Uvicorn | `0.30.0` | Runs the FastAPI application. |
| Pydantic | `2.9.0` | Validates API requests and serializes responses. |
| Motor | `3.6.0` | Async MongoDB access for the web backend. |
| PyMongo | `>=4.6.0` | MongoDB driver dependency and synchronous access in training scripts. |
| python-jose | `3.3.0` | JWT token handling. |
| Passlib / bcrypt | `1.7.4` / `4.0.1` | Password hashing and verification. |
| python-dotenv | `1.0.1` | Loads backend settings from the dotenv file. |
| certifi | Not listed explicitly | Imported by the MongoDB connection code for TLS CA certificates with Atlas URLs; add it explicitly or confirm it is available in the installed environment. |
| python-multipart | `0.0.12` | Multipart form support for FastAPI dependencies/routes. |
| PyTorch / torchdiffeq | Unpinned | Loads and runs saved neural models; the ODE solver library supports NODE-related code. The requirements file selects the PyTorch CPU wheel index. |
| NumPy, pandas, scikit-learn, joblib | Unpinned | Numeric arrays, tabular data, preprocessing/metrics, and saved scalers. |
| httpx, pytest, pytest-asyncio | Unpinned | Async HTTP client and existing backend API tests. |
| React / React DOM | `^19.2.6` | Frontend component framework and browser rendering. |
| Vite | `^8.0.12` (lock resolves `8.0.14`) | Frontend development server and production build. Vite's lockfile engine range is Node `^20.19.0` or `>=22.12.0`. |
| React Router | `^7.16.0` | Client-side page navigation. |
| Recharts | `^3.8.1` | Prediction and comparison charts. |
| Three.js, React Three Fiber, Drei | `^0.185.1`, `^9.7.0`, `^10.7.8` | 3D scenes and visual elements on the frontend. |
| Framer Motion | `^13.1.0` | UI transitions and animations. |
| jsPDF / jsPDF AutoTable | `^4.2.1` / `^5.0.8` | PDF report generation and tabular report output. |
| Lucide / Phosphor icons | `^1.17.0` / `^2.1.10` | Interface icons. |
| @vitejs/plugin-react | `^6.0.1` | JSX/React integration for Vite. |
| @eslint/js / ESLint | `^10.0.1` / `^10.3.0` | JavaScript linting. |
| eslint-plugin-react-hooks / eslint-plugin-react-refresh | `^7.1.1` / `^0.5.2` | React hook and refresh lint rules. |
| @types/react / @types/react-dom | `^19.2.14` / `^19.2.3` | React type definitions. |
| globals | `^17.6.0` | Global names for ESLint configuration. |

The backend requirements file does not pin the scientific Python packages. The top-level training files also use packages such as SHAP, Optuna, Matplotlib, pytorch-tabnet, XGBoost, LightGBM, and (optionally) Hugging Face Transformers. These are not captured in a separate, fully pinned training requirements file.

## Images, Graphs, and Results

### Existing project visuals

![Lignin portal architecture](portal/docs/lignin-portal-architecture.png)

*Architecture graphic included in the portal docs. The editable SVG and Excalidraw source are alongside it.*

![NODE v14 results and feature importance](lignin_node_v14_results.png)

*Saved NODE v14 results figure. As printed in the image, it reports blind-test R² = 0.8951, MAE = 0.0443, and development R² = 0.9723.*

The image values are annotations in a saved plot, not a result reproduced during this README update. The plotted axes and training code use a fractional target scale while the serving API converts yield to percent. The image metrics also differ from the portal's About-page copy and inference-service mapping, which show NODE R² = 0.8726 and MAE = 0.0504. The architecture graphic and inference-service constants also show different DNN and TabNet scores. Confirm the checkpoint, split, and units before presenting one number as the project's definitive score.

### Team photos

The following portraits are already in `portal/public/team/` and are referenced by the portal's About page.

| Daksh Sharma | Divyam Puri | Krish Gupta | Lavkush Vashistha |
|:---:|:---:|:---:|:---:|
| ![Daksh Sharma](portal/public/team/daksh-sharma.png) | ![Divyam Puri](portal/public/team/divyam-puri.png) | ![Krish Gupta](portal/public/team/krish-gupta.png) | ![Lavkush Vashistha](portal/public/team/lavkush-vashistha.jpg) |

### Screenshots to add

The repository has no captured portal screenshots. After starting the app, capture these browser views and save them under `portal/docs/screenshots/`:

1. Home page: `home.png`
2. Prediction inputs: `prediction-form.png`
3. Prediction result and yield-time chart: `prediction-result.png`
4. Multi-model comparison: `model-comparison.png`
5. Saved history or report export: `history-report.png`

Use the browser's screenshot feature or the operating system's snipping tool, then add the files at the paths below. The following image links are placeholders until those files exist:

![Home page screenshot](portal/docs/screenshots/home.png)

![Prediction form screenshot](portal/docs/screenshots/prediction-form.png)

![Prediction result and yield-time chart screenshot](portal/docs/screenshots/prediction-result.png)

![Multi-model comparison screenshot](portal/docs/screenshots/model-comparison.png)

![Saved history and report screenshot](portal/docs/screenshots/history-report.png)

## Installation and Setup

### Prerequisites

- Git
- Python 3.11 (the Render configuration uses 3.11.0)
- Node.js `^20.19.0` or `>=22.12.0` and npm (Vite's declared engine range)
- MongoDB for account, history, and report persistence. The backend defaults to `mongodb://localhost:27017`.

### Clone the repository

~~~bash
git clone https://github.com/divyam-puri/Lignin_Extraction_DL.git
cd Lignin_Extraction_DL
~~~

### Configure and start the backend

~~~bash
cd portal/backend
python -m venv .venv
~~~

Activate the environment:

~~~bash
# Windows PowerShell
.venv/Scripts/Activate.ps1

# macOS or Linux
source .venv/bin/activate
~~~

Install the declared backend packages:

~~~bash
pip install -r requirements.txt
~~~

From `portal/backend`, copy the example environment file:

~~~bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS or Linux
cp .env.example .env
~~~

Then set the values you need in `.env`. At minimum, use a local or cloud MongoDB URL and replace the development JWT secret:

~~~dotenv
MONGODB_URL=mongodb://localhost:27017
DATABASE_NAME=lignin_predictor
SECRET_KEY=replace-with-a-long-random-secret
ACCESS_TOKEN_EXPIRE_MINUTES=43200
~~~

To send verification or password-reset email, also configure SMTP (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD) or the supported email API settings (RESEND_API_KEY, RESEND_FROM_EMAIL, and, if used, GMAIL_WEBHOOK_URL). The sample email values are not production credentials.

Start the API from `portal/backend`:

~~~bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
~~~

The API documentation is then available at `http://localhost:8000/docs`.

The backend includes four serving model folders under `portal/backend/lignin/`: NODE v14, NODE Augmented v16, DNN v8, and TabNet v6. Their checkpoints and scalers are loaded locally by the API.

### Configure and start the frontend

In a second terminal:

~~~bash
cd portal
npm ci
npm run dev
~~~

Open the local URL printed by Vite (normally `http://localhost:5173`). In development, `src/services/api.js` defaults to `http://localhost:8000`; set VITE_API_URL only if the backend is hosted elsewhere. The Render configuration connects the deployed frontend to the deployed backend.

For a production frontend bundle, run `npm run build`. To preview the built files locally, run `npm run preview`.

### Training and data notes

Training scripts are separate from the web app and read MongoDB collections rather than a local CSV. The `lignin_backup.zip` archive contains BSON data; restore it to a local MongoDB instance with MongoDB Database Tools if you need the archived training collections. The top-level scripts have their own MongoDB connection settings and do not automatically use `portal/backend/.env`. Some contain MongoDB URI literals in source; replace them with your own secure settings before running or sharing those scripts. Training dependencies are not completely pinned in the repository.

## Usage

### Use the web interface

1. Start the backend and frontend as above.
2. Open the Vite URL in a browser.
3. Choose a feedstock and chemical system, then enter process settings.
4. Run a single prediction or the multi-model comparison.
5. Sign in if you want runs stored in history and available to compare or include in reports. Guest predictions are returned but are not saved.

### Call the prediction API

The following request uses feedstock and chemical keys present in the frontend options:

#### Bash, macOS, or Linux

~~~bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "plant": "rice_straw",
    "chemical": "choline_chloride_urea",
    "temperature": 120,
    "time_range": "10-180",
    "ratio": "1:20",
    "ph": 7.0,
    "model": "node_augmented"
  }'
~~~

#### Windows PowerShell

~~~powershell
$body = @{
  plant = 'rice_straw'
  chemical = 'choline_chloride_urea'
  temperature = 120
  time_range = '10-180'
  ratio = '1:20'
  ph = 7.0
  model = 'node_augmented'
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://localhost:8000/api/predict' -Method Post -ContentType 'application/json' -Body $body
~~~

The request can also include cellulose_percent, hemicellulose_percent, lignin_percent, size_mm, hbd_hba_ratio, and liquid_solid_ratio.

To run the four serving models for the same request, send the same JSON to POST /api/predict-all.

Response shape (placeholder values only; the returned numbers depend on the selected model and inputs):

~~~json
{
  "id": null,
  "plant": "rice_straw",
  "chemical": "choline_chloride_urea",
  "model": "node_augmented",
  "lignin_yield": "<number>",
  "recommended_time": "<minutes>",
  "performance": "<Better | Good | Average | Poor>",
  "confidence": "<model-level score from code>",
  "yield_curve": [
    {"time": "<minutes>", "yield_value": "<number>"}
  ],
  "user_id": null,
  "created_at": "<ISO 8601 timestamp>"
}
~~~

For a guest request, id and user_id are null and the run is not persisted. For a signed-in request, the API stores the result in MongoDB and returns its ID.

### Training scripts

The top-level scripts are standalone experiments rather than commands needed to run the portal. After configuring their database access and installing each script's additional dependencies, the entry points are:

~~~bash
python lignin_node.py
python lignin_dnn_shap.py
python lignin_tabnet.py
python lignin_hf.py
~~~

`dnn_accelerated.ipynb` currently begins with Python source text instead of Jupyter notebook JSON, so it may need to be renamed to `.py` or converted to a valid notebook before opening with Jupyter.

## Future Improvements

- Add a pinned training dependency file and document the exact MongoDB collection setup.
- Move training-script database connection settings to environment variables.
- Record a single, checkpoint-specific source for the metrics shown in the app, diagrams, and saved result plots.
- Add portal screenshots and data/model citations.
- Add automated build checks and a license after the maintainer chooses the project terms.

## Contributing

There is no `CONTRIBUTING.md` in the repository yet. For a change, open an issue or pull request with a short description of the affected area, the reason for the change, and any relevant verification details. Keep credentials and private dataset access details out of commits.

## License

No license file is present in the repository. Reuse and redistribution terms are therefore not specified; confirm the intended license with the project owner before reusing the code or data.

## Contact

The portal's About page contains the current research-team and faculty contact links: [About page source](portal/src/pages/About.jsx). The repository is configured with the GitHub remote [divyam-puri/Lignin_Extraction_DL](https://github.com/divyam-puri/Lignin_Extraction_DL).

## Questions for You

- Which NODE v14 result should be treated as canonical: the saved figure's R² = 0.8951 / MAE = 0.0443, or the portal's R² = 0.8726 / MAE = 0.0504? Are they from different checkpoints or validation splits?
- Should content, citations, or photos from the two linked Google Docs be added? This workspace could not read them because Google Drive access is disabled by the administrator; an exported copy or enabled access would let me incorporate them.
- What license should be added to the repository?
- The About page lists Lavish Arora in its roster, but no matching portrait file is present. Should a photo be added?
- Is `dnn_accelerated.ipynb` intended to be a Python script or a Jupyter notebook?
