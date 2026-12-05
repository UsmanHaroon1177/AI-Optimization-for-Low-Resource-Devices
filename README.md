# SkinSense

AI-assisted dermatological screening for low-income, low-connectivity settings. Patients upload a skin photo and (optionally) describe symptoms by voice in Urdu or English. A lightweight distilled model predicts the likely condition and produces a Grad-CAM heatmap. Clinicians can review cases through a separate portal.

It runs in two ways:
- **PC / server:** Docker Compose stack (PostgreSQL, Express API, FastAPI inference on ONNX Runtime, Caddy with HTTPS). See [deploy/README.md](deploy/README.md).
- **Phone:** the web app installs as a PWA and runs **both** the skin model and our Urdu Whisper **on the device**, offline. Screenings done offline are kept on the phone and upload to the account when the connection returns.

**Current model (`skin-v6`, 2026-12-02):** MobileNetV3-Large, 320×320 input, distilled from an EfficientNet-B3 teacher, CLIP and EmbeddingGemma 2. On the corrected (v2) labels it scores **75.40 %** on the test split (the previous model: 74.08 % on the same images) and 73.16 % on validation; the recipe averages 74.55 ± 1.20 % over 3 seeds, top-3 96.5 %, macro-F1 69.9. It also has an 8th output, *not a skin lesion*: photos of animals, objects, scenes or textures are rejected with a "please retake" message instead of getting a diagnosis (about 4.3 % of held-out non-lesion photos, including close-up pets and faces, still get through). The patient's symptom description (typed or spoken; Urdu, Roman Urdu or English) now shifts the result, on the server and on the phone (offline, after a one-time 250 MB download), and the photo-only result is shown beside it. How the model was chosen, what the text adds (75.4 → 79.8 % with a clear Urdu description, −1.8 pt with a vague one) and its limits are in [documentation/TEXT_FUSION.md](documentation/TEXT_FUSION.md); the October weekend that produced the previous model is in [documentation/WEEKEND_REPORT.md](documentation/WEEKEND_REPORT.md).

> **Disclaimer:** SkinSense is a screening aid, not a diagnostic tool. It does not replace a qualified clinician.

## Target Conditions
Vitiligo, Melasma, Psoriasis, Eczema, Tinea, Contact Dermatitis, Seborrheic Dermatitis.

## Architecture

```mermaid
flowchart LR
    U[Patient / Clinician<br/>Browser] -->|HTTP| C[React + Vite<br/>:5173]
    C -->|/api proxy| S[Express API<br/>:5000]
    S -->|SQL| DB[(PostgreSQL)]
    S -->|/predict, /transcribe| I[FastAPI Inference<br/>:5001]
    I --> M[MobileNetV3-Large<br/>distilled student]
    I --> G[Grad-CAM heatmap]
    I --> W[Whisper Urdu ASR]
    S -->|telemetry| DB
    D[Streamlit dashboard<br/>:8501] -->|read-only SQL| DB
    S -.->|service down, dev only| F[Mock prediction fallback]
    C -.->|phone / offline| O[On-device: ONNX student + Grad-CAM,<br/>Whisper int8 via transformers.js]
    O -.->|sync when online| S
```

### Screening flow

```mermaid
sequenceDiagram
    actor P as Patient
    participant C as React Client
    participant S as Express API
    participant I as Inference Service
    participant D as PostgreSQL

    P->>C: Start screening
    C->>S: POST /api/screening/create
    S->>D: Create case
    P->>C: Upload skin image
    C->>S: POST /api/screening/:id/upload-image
    S->>D: Save image path
    P->>C: Record voice note (optional)
    C->>S: POST /api/screening/:id/voice
    S->>I: POST /transcribe
    I-->>S: Urdu/English transcript
    C->>S: POST /api/screening/:id/inference
    S->>I: POST /predict (image)
    I-->>S: Top condition, confidence, heatmap
    S->>D: Save prediction
    C->>S: GET /api/screening/:id/results
    S-->>C: Prediction + heatmap + symptoms
    C-->>P: Results page
```

If the inference service is unreachable, the Express server falls back to **mock predictions** in development (`model_version` contains "mock"). In production (`NODE_ENV=production`) it returns 503 instead, and the PWA runs the model on the device. The server and the phone run the same ONNX files, but only predictions made on a phone carry a `model_version` ending in `-onnx`, because the app reads that as "this ran on the device".

## Tech Stack
| Layer | Tech |
|---|---|
| Frontend | React 19, Vite 7, Tailwind 4, react-router, i18next (English/Urdu), Leaflet |
| Backend | Node.js, Express 4, PostgreSQL, JWT auth, multer |
| Inference | FastAPI, ONNX Runtime (no PyTorch at serving time), MobileNetV3-Large (student model distilled from a teacher), closed-form Grad-CAM, Whisper Urdu int8 |
| On-device (PWA) | ONNX Runtime Web (student + closed-form Grad-CAM, 13 MB), transformers.js (whisper-small Urdu, int8, 330 MB), Workbox service worker, IndexedDB outbox |
| Training and export | PyTorch notebooks (`notebooks/`), `inference/requirements-dev.txt` |

## Repository Layout
```
client/          React web app (patient + clinician portals)
server/          Express API, migrations, tests
dashboard/       Streamlit runtime-monitoring console
inference/       FastAPI ML service, model weights, tests, ONNX export (export_mobile.py, export_server.py)
deploy/          Docker Compose production stack, Caddyfile, deployment guide
models/          Trained checkpoints (teacher, student, fine-tuned)
notebooks/       Data exploration, preprocessing, training
documentation/   Setup, ML integration and testing guides
```

## Datasets
DermaCon-IN, SCIN, SkinDisNet.

## Quick Start
Prerequisites: Node.js 20.19+, Python 3.10+, PostgreSQL, Git + Git LFS.

Full instructions: [documentation/SETUP_INSTRUCTIONS.md](documentation/SETUP_INSTRUCTIONS.md)

```bash
git clone <repo-url> && cd <repo>
git lfs install && git lfs pull        # model weights are stored in Git LFS

# Terminal 1 - inference (5001)
cd inference && pip install -r requirements.txt && python server.py

# Terminal 2 - backend (5000)
cd server && npm install && cp .env.example .env && npm run dev

# Terminal 3 - frontend (5173)
cd client && npm install && npm run dev
```

## Production Deployment
- **PC / server:** `cd deploy && cp .env.example .env` (fill in the secrets), then `docker compose up -d --build`. Full guide, HTTPS options and sizing: [deploy/README.md](deploy/README.md).
- **Phone:** open the site over HTTPS and use the browser's *Install app* / *Add to Home screen*. The first on-device screening downloads the skin model (13 MB); the first voice note downloads Whisper (330 MB, once). After that, screening works with no connection.
- **Rebuilding the models** (needs `inference/requirements-dev.txt`): `python inference/export_mobile.py` (skin model) and the Whisper export steps in [documentation/WEEKEND_REPORT.md](documentation/WEEKEND_REPORT.md#10-production-deployment-pc--mobile-pwa), then `python inference/export_server.py` to give the server the same files.

## Runtime Validation and Monitoring
- **Input guards** (inference service): rejects empty or oversized files, images with no skin tones, and blurry photos; low-confidence or near-uniform predictions are reported as *Inconclusive* instead of a forced diagnosis.
- **Honest model status:** `/health` reports whether the model is loaded, and `/predict` returns 503 `MODEL_NOT_LOADED` if it is not, so a missing model can never produce a diagnosis.
- **Device telemetry:** the browser reports coarse capabilities (cores, rounded RAM, JS heap, network tier) and the inference service reports per-stage latency, memory and GPU usage. Everything is stored per screening in `device_telemetry`.
- **Dashboard:** `streamlit run dashboard/app.py` shows median / p95 latency, stage breakdown and low-resource device share.

## Testing
```bash
cd server && npm test
cd client && npm test
cd inference && pip install -r requirements-dev.txt && python -m pytest tests/ -v
cd dashboard && python -m pytest tests/ -v
```

End-to-end tests of the PWA (on-device screening, offline sync, not-a-lesion rejection, in-browser Whisper) run against a running stack: see [e2e/README.md](e2e/README.md).
See [documentation/TESTING.md](documentation/TESTING.md).

## Documentation
- [Setup instructions](documentation/SETUP_INSTRUCTIONS.md)
- [ML integration guide](documentation/ML_INTEGRATION_GUIDE.md)
- [Testing guide](documentation/TESTING.md)
- [Production deployment](deploy/README.md)
- [Weekend report (2–5 Oct 2026): everything tested, changed, kept and dropped](documentation/WEEKEND_REPORT.md)
- [Accuracy experiments](documentation/ACCURACY_EXPERIMENTS.md)
- [ONNX migration: why, what changed and the measured results](documentation/ONNX_MIGRATION.md)
- [Symptom text + image, and EmbeddingGemma 2 as a teacher (Dec 2026)](documentation/TEXT_FUSION.md)

## Project Status
Deployable: server-side inference for PCs, and an installable PWA with fully on-device inference (image + speech) for phones. Open items (label clean-up, group-aware split, branches B/C benchmark rows) are listed at the end of the [weekend report](documentation/WEEKEND_REPORT.md#open-issues-and-next-steps).

## Team

**FAST NUCES, Islamabad** - Final Year Project

| Name | Roll No. |
|---|---|
| Usman Haroon | 22i-1177 |
| Ayan Asif | 22i-1097 |
| Ibrahim Azhar | 22i-0928 |

**Supervisor:** Ma'am Azka Atiq
