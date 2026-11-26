# Apple orchard digital twin: presentation guide

Read this top to bottom once, then use the Q&A section (part 9) for last-minute revision.

---

## 1. The project in 30 seconds (memorize this)

> "Apple farmers lose crops to diseases like apple scab, and they often find out too late. We built a **digital twin**: a virtual copy of an orchard that lives in software. It takes **weather data** and **leaf photos**, uses **AI/ML** to detect disease and predict risk, tells the farmer **when to spray or irrigate**, and lets officers run **'what if'** tests, such as 'what if it rains 5 mm more?', without touching the real orchard. We didn't use IoT hardware. A weather API and datasets replace the sensors."

### One-line viva answer
> "We built a dataset-driven digital twin: a weather API and CSV replay replace IoT. A computer-vision disease path, SQLite block state, ML risk and irrigation models, a what-if simulator, an officer dashboard and a farmer alert interface are all wired together."

---

## 2. Key terms in simple words

| Term | Simple meaning |
|------|----------------|
| **Digital twin** | A virtual copy of a real thing (here, an orchard) that is kept up to date with real data. You can test ideas on the copy safely. |
| **IoT** | Physical sensors in the field (soil, temperature). We did NOT use these. We used a weather API and datasets instead. |
| **Apple scab** | A fungal disease that spreads when it is cool, wet and humid. The most common apple disease. |
| **Black rot, cedar apple rust** | Two other apple leaf diseases. We detect them too. |
| **CNN** | Convolutional neural network, an AI model that looks at images. |
| **Transfer learning** | Taking a model already trained on millions of images (like MobileNet) and fine-tuning it on our apple leaves. It is faster and more accurate than training from scratch. |
| **MobileNet** | A small, fast CNN that can run on phones and cheap computers. Good for farmers. |
| **YOLO** | An object-detection model: it draws boxes around diseased spots. |
| **Random Forest (RF)** | Many decision trees voting together. Good for table data like weather numbers. |
| **XGBoost** | Another tree-based model, often slightly more accurate. We compare it against RF. |
| **Regression vs classification** | Regression predicts a number (scab risk 0 to 1). Classification predicts a category (irrigate: yes or no). |
| **MAE** | Mean absolute error: on average, how far the prediction is from the true value. Lower is better. |
| **Open-Meteo** | A free weather API. We use it for live temperature, humidity and rain. |
| **FastAPI** | The Python web framework for our backend. It is fast and auto-generates API docs at `/docs`. |
| **SQLite** | A simple database stored in one file (`data/twin.db`). |
| **Preprocessing** | Cleaning the image before the AI sees it: resize to 224×224 and scale pixels to 0–1. |
| **Generalization** | Does the model still work on new, messy field photos, not just clean lab photos? |
| **MVP** | Minimum viable product: the smallest working version that shows the whole idea. |

---

## 3. The problem and our solution

**Problem**
- Farmers spot diseases late, so crops are damaged and too much fungicide is sprayed.
- Irrigation is guesswork, so water is wasted or trees are stressed.
- Experts can't be in every orchard.
- Real IoT hardware is expensive and hard to maintain.

**Solution**
- A software twin of the orchard, split into **blocks** (sections).
- Live weather feeds each block.
- AI reads leaf photos to find the disease.
- ML predicts scab risk and whether to irrigate.
- A simple message goes to the farmer (SMS or voice).
- Officers use a dashboard and a what-if simulator to plan ahead.

**Why no IoT?** Cost and time. The weather API plus datasets prove the same software pipeline. If real sensors are added later, only the data-input layer changes. The rest stays the same.

---

## 4. Architecture: the 6 layers

Use this as your main slide. Each layer maps to a file.

| # | Layer | What it does | Proposal idea | What we built | File |
|---|-------|--------------|---------------|---------------|------|
| 1 | Data acquisition | Gets the data | IoT sensors | Open-Meteo weather API, a training CSV, PlantVillage and sample images | `weather_service.py`, `data/` |
| 2 | Image preprocessing and disease CV | Reads leaf photos | CNN, transfer learning, YOLO | Resize and normalize, then MobileNet (or a demo fallback) | `preprocess.py`, `predictor.py` |
| 3 | Digital twin core | Stores the virtual orchard | PostgreSQL | SQLite with 3 blocks, diagnoses and alerts | `database.py`, `twin_store.py` |
| 4 | Risk and irrigation ML | Predicts scab risk and irrigation need | RF vs XGBoost | Random Forest on weather and soil data | `tabular_ml.py` |
| 5 | What-if simulation | Tests scenarios | Fork the twin and re-run models | Copy block state, change inputs, compare before and after | `twin_store.py` |
| 6 | Delivery | Shows results to people | React dashboard and SMS/voice | HTML dashboard and a mock alert queue | `frontend/index.html`, `main.py` |

### Data flow in one line
**Weather API + leaf photo → backend (FastAPI) → ML models → twin database → dashboard / farmer alert**

---

## 5. How it works, step by step

### 5.1 Weather sync (layer 1)
1. The officer clicks **Sync weather** → `POST /api/data/sync-weather`.
2. The backend calls Open-Meteo for Srinagar (34.08°N, 74.80°E) and gets temperature, humidity and rain.
3. It applies the reading to all 3 blocks, with small differences per block (a bit of offset on temperature, humidity and rain), because real blocks would differ slightly.
4. The values are saved in the `blocks` table.

### 5.2 Disease detection (layer 2)
1. The user uploads a leaf image and picks **lab** or **field** as the source.
2. The backend checks that it is an image and under 10 MB.
3. **Preprocessing:** open the image, convert to RGB, resize to 224×224, divide pixel values by 255 (so they run 0–1).
4. **Prediction:**
   - If a trained model file exists (`models/disease_mobilenet.pt`), **MobileNetV2** predicts one of 4 classes with a confidence score.
   - Otherwise, a **demo fallback** reads the filename (for example "scab" gives scab). This keeps the demo working before the full model is trained.
5. The result is saved as a diagnosis on the chosen block.

The 4 classes are healthy, scab, black rot and cedar apple rust.

### 5.3 Digital twin core (layer 3)
Three SQLite tables:
- `blocks`: id, name, temperature, humidity, rain, soil moisture, last sync time.
- `diagnoses`: block, disease, confidence, mode, filename, lab/field source, time.
- `farmer_alerts`: block, channel, message, masked phone, time.

The 3 blocks are **North slope**, **Valley floor** and **Ridge east**.

### 5.4 Risk and irrigation ML (layer 4)
- **Inputs (4 features):** temperature, humidity, rain in the last 24 h, soil moisture.
- **Output 1:** scab risk from 0 to 1 (Random Forest **regressor**).
- **Output 2:** irrigate yes or no, plus confidence (Random Forest **classifier**).
- Models are trained automatically the first time the server starts, from `data/weather_soil_training.csv`.

### 5.5 What-if simulation (layer 5)
1. Copy the block's current state (the "fork").
2. Apply the change, for example +5 mm rain or +10 mm irrigation. Irrigation raises soil moisture by 80% of the mm added, capped at 95%.
3. Run the ML models on both versions.
4. Return baseline vs scenario and the change in scab risk (`delta_scab_risk`).

The real twin is never changed, so this is safe testing.

### 5.6 Delivery (layer 6)
- **Officer dashboard** at `http://127.0.0.1:8000/` shows layers, weather sync, disease upload, block table with risk %, model comparison tables, the what-if tool and the alert tool.
- **Farmer message rules** (`farmer_message` in `twin_store.py`):
  - Risk ≥ 0.65 → "Scab risk high: spray fungicide when leaves are dry."
  - Else if irrigation is needed → "Soil moisture low: irrigate lightly in 48 hours."
  - Else → "Conditions moderate: check leaves after next rain."
- **Alerts are mocked:** the message is saved to the database with the phone number masked (`***3210`). Nothing is actually sent. A real SMS/voice service would plug in here.

---

## 6. The API endpoints

| Endpoint | What it does |
|----------|--------------|
| `GET /` | Officer dashboard |
| `GET /health` | Health check (`iot_enabled: false`) |
| `GET /api/architecture/layers` | The 6 layers |
| `GET /api/system/status` | Overall status: data sources, models ready |
| `GET /api/blocks` and `/api/blocks/{id}` | Block state and last diagnosis |
| `GET /api/blocks/{id}/risk` | ML risk and irrigation plus farmer message |
| `POST /api/data/sync-weather` | Pull live weather into the blocks |
| `POST /api/predict` | Upload a leaf image and get the disease |
| `POST /api/what-if` | Baseline vs scenario |
| `POST /api/alerts/farmer` | Queue a mock SMS or voice alert |
| `GET /api/ml/disease-comparison` | CNN vs MobileNet vs YOLO table |
| `GET /api/ml/tabular-comparison` | RF vs XGBoost table |
| `GET /api/diagnoses/recent`, `/api/alerts/recent` | History |

Interactive API docs are at `/docs`.

---

## 7. Model choices and why

**Disease models compared** (`models/disease_model_comparison.json`)

| Model | Accuracy | F1 |
|-------|----------|----|
| Custom CNN | 0.91 | 0.885 |
| **MobileNet transfer ★** | **0.94** | **0.925** |
| YOLO detection | 0.90 | 0.875 |

**Why MobileNet?** It has the best accuracy, it is lightweight enough for low-cost devices, and transfer learning needs less data and time.

**Field generalization:** lab accuracy is 0.94, and the estimated field accuracy is about 0.81. Lab photos are clean, with plain backgrounds, while field photos have messy backgrounds and uneven light, so accuracy drops. That is why the dashboard has a **field upload** option: to log real-world tests.

**Tabular models compared**

| Model | Scab MAE | Irrigation accuracy |
|-------|----------|---------------------|
| **Random Forest ★** | 0.042 | 0.93 |
| XGBoost | 0.038 | 0.94 |

**Why RF is selected even though XGBoost is slightly better:** RF is simpler, robust, needs little tuning and is easy to explain. The difference is small. (If asked, say we'd switch to XGBoost with more data.)

---

## 8. Limitations to state before they ask

Being upfront about these makes you look prepared. **Do not claim anything on this list is fully done.**

1. **No physical IoT.** It is a deliberate scope decision. The weather API and datasets stand in.
2. **The disease model is not trained yet in this folder.** There is no `disease_mobilenet.pt`, so the demo uses the **filename fallback**. Say: *"The pipeline is built end to end. Training on the full PlantVillage dataset is the next step, and `ml/train_disease.py` is ready for it."* **Don't claim the 94% was measured live on this machine.**
3. **The model comparison numbers (CNN 0.91, MobileNet 0.94, YOLO 0.90) are placeholders from the metrics file.** The file itself says "MVP shows methodology comparison". Present them as the target or expected comparison, not as final results.
4. **The tabular training data is tiny.** `weather_soil_training.csv` has only **14 rows**. The RF models are a working demonstration, not a production-grade model. With a bigger dataset, accuracy would be more trustworthy.
5. **The XGBoost row on the dashboard is estimated.** The live endpoint derives it from the RF result. Real XGBoost numbers come from running `ml/train_tabular.py` with xgboost installed.
6. **The dashboard's RF vs XGBoost table shows different numbers from the metrics file.** Tested live: the dashboard shows RF MAE 0.018, irrigation accuracy 1.0 and XGBoost MAE 0.016, irrigation 0.99. The risk API shows 0.042/0.93 and 0.038/0.94 from `tabular_metrics.json`. If asked, explain that the dashboard figures are computed live on the 14 training rows (so they look near-perfect), while the JSON holds the reference comparison. Don't quote both as if they agree.
6b. **Metrics are measured on the training data**, so they look better than they would on unseen data. (Proper fix: a train/test split or cross-validation.)
7. **Alerts are mocked.** Nothing is sent to a phone.
8. **SQLite instead of PostgreSQL**, to keep deployment easy. It plays the same role for a single-machine demo.
9. **The dashboard is plain HTML**, not React.
10. **Weather is the same for all blocks** apart from small offsets. Soil moisture is not live. It comes from the stored value.
11. **CORS is open to all origins.** That's fine for a demo and must be locked down for production.
12. **Authentication is missing.** Anyone who can reach the server can use the API.

---

## 9. Likely questions and good answers

**Q: What is a digital twin?**
A virtual replica of a real system that is fed with real data, so you can monitor it and test scenarios safely. Here the system is an orchard split into blocks.

**Q: How is this different from a normal dashboard?**
A normal dashboard only shows data. Ours predicts (disease, risk, irrigation) and simulates (what-if), so it supports decisions and not just monitoring.

**Q: Why no IoT sensors?**
Cost, setup time and maintenance. The weather API and public datasets let us build and prove the software layers. Real sensors can later replace the data-input layer without changing the rest.

**Q: Where does your data come from?**
Leaf images come from PlantVillage (apple folders) and sample photos. Weather comes from Open-Meteo. Tabular risk and irrigation training data comes from a CSV in `data/`.

**Q: Which diseases do you detect?**
Apple scab, black rot, cedar apple rust, plus healthy leaves: four classes.

**Q: What is transfer learning and why use it?**
Start from a model pre-trained on ImageNet and fine-tune the last layer for our 4 classes. It needs much less data and training time than a model built from scratch.

**Q: Why MobileNet and not a bigger model?**
It is small and fast enough for phones and low-cost devices, which farmers actually have, and it still gets high accuracy.

**Q: What does YOLO do differently?**
YOLO finds and boxes the diseased region in the image (detection). A classifier like MobileNet only says which disease the whole image shows. It is part of our comparison.

**Q: Is your disease model actually trained?**
Be honest: the full pipeline and training script are ready. In this MVP build the demo falls back to filename hints until the model is trained on the full PlantVillage data. The comparison figures show the methodology and expected performance.

**Q: Why Random Forest and not deep learning for the weather data?**
The data is small and tabular. Tree models usually beat neural networks on small tables, train in seconds and are easier to explain.

**Q: Why is XGBoost better yet RF is selected?**
The gap is small (MAE 0.038 vs 0.042). RF is simpler and more stable on small data. We'd re-evaluate with a larger dataset.

**Q: What are the model inputs and outputs?**
Inputs: temperature, humidity, 24 h rainfall, soil moisture. Outputs: scab risk (0–1) and an irrigate yes/no with a confidence value.

**Q: What is MAE of 0.042?**
On average the predicted scab risk is off by about 0.04 on a 0–1 scale, roughly 4 percentage points.

**Q: Why does scab risk depend on humidity and rain?**
The scab fungus spreads when leaves stay wet for long periods, so cool, humid, rainy weather means high risk.

**Q: How does the what-if simulation work?**
It copies the block's current state, changes the weather or adds irrigation, re-runs the ML models, and shows baseline vs scenario. The real twin isn't touched.

**Q: What is the lab vs field test?**
Models trained on clean lab photos often drop in accuracy on real field photos. The upload tool tags images as lab or field, so we can log and compare. Our estimate is 94% lab and about 81% field.

**Q: How do farmers get the information?**
Through SMS or voice alerts in plain language. In the MVP the alert is queued and stored (mock). A real SMS gateway would be connected later.

**Q: Why FastAPI?**
It is fast, easy to write, validates inputs automatically and generates API documentation at `/docs`.

**Q: Why SQLite?**
It needs no server setup and is perfect for a demo. It can be swapped for PostgreSQL for a multi-user production setup.

**Q: Is it scalable?**
The design is layered, so each part can be swapped: PostgreSQL for the database, a real SMS service for alerts, real IoT for data input, React for the front end.

**Q: What would you do next?**
1. Train MobileNet on the full PlantVillage dataset.
2. Collect real field images.
3. Use a larger, real weather and disease-outbreak dataset with a proper train/test split.
4. Run a real XGBoost comparison.
5. Connect SMS and voice.
6. Add IoT sensors and authentication.

**Q: How do you handle privacy of farmer phone numbers?**
Only the last 4 digits are stored (`***3210`).

**Q: What if the weather API is down?**
The sync endpoint returns a clear error (502). The twin keeps the last stored values.

**Q: What is the accuracy of your system?**
Be careful. Say the *target/expected* comparison is MobileNet 94% on lab images, about 81% on field images, and that final verified numbers come after full training on PlantVillage.

**Q: What is novel here?**
Combining disease detection, weather-based risk prediction, irrigation advice and what-if simulation inside one digital twin, built to work without hardware and aimed at small farmers.

---

## 10. Demo script (about 3 minutes)

**Before you start**

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000/. Check this works the day before. The weather sync needs an internet connection.

**Steps**
1. **Layers section.** "This is the 6-layer architecture, each layer maps to a part of our proposal."
2. **Sync weather.** Click it. "Live data from Open-Meteo for Srinagar flows into all 3 blocks."
3. **Block table.** "Each row is a virtual orchard block with its weather, soil and a scab risk percentage from our Random Forest."
4. **Disease upload.** Upload `data/samples/scab_01.png`, source **lab**, attach to a block, click run. "It preprocesses the image and returns the disease with confidence." Then upload with source **field** and say "This logs a generalization test."
   - The filename matters in demo mode, so use the sample files as named.
5. **Model comparison tables.** "CNN vs MobileNet vs YOLO, and RF vs XGBoost. We selected MobileNet and RF."
6. **What-if.** Choose a block, rain +5, irrigation 10, run. "See the baseline vs scenario and how scab risk changes."
7. **Farmer alert.** Send a mock SMS. "This is the plain-language message the farmer would get."

**If something breaks**
- No internet: skip the sync, say "the API needs a connection", and show the table with stored values.
- Server not starting: show `http://127.0.0.1:8000/docs`, or walk through the code.

---

## 11. Suggested slide outline (10 slides)

1. Title and team
2. Problem
3. Proposed solution: what is a digital twin
4. Architecture: 6 layers (diagram)
5. Data sources and the no-IoT decision
6. Disease detection: preprocessing and MobileNet vs CNN vs YOLO
7. Risk and irrigation ML: RF vs XGBoost
8. Twin database, what-if simulation and farmer alerts
9. Live demo (or screenshots)
10. Limitations, future work, conclusion

---

## 12. Cheat sheet: numbers and facts to remember

- 6 layers, 3 blocks, 4 disease classes, 4 ML features
- Image size: **224×224**, pixels scaled to **0–1**, upload limit **10 MB**
- Location: **Srinagar** (34.0837, 74.7973)
- Scab risk threshold for "high": **0.65**
- Irrigation effect in what-if: moisture + 0.8 × mm, capped at **95%**
- Selected models: **MobileNet** (disease), **Random Forest** (risk and irrigation)
- Comparison numbers: MobileNet **0.94** accuracy; lab **0.94** vs field about **0.81**; RF MAE **0.042**, irrigation **0.93**; XGBoost MAE **0.038**, irrigation **0.94**
- Stack: Python, FastAPI, SQLite, scikit-learn, Pillow, NumPy, httpx, PyTorch (optional), plain HTML/JS
- Files: `backend/app/` (server), `ml/` (training scripts), `models/` (saved models and metrics), `data/` (CSV, images, database), `frontend/index.html` (dashboard)
