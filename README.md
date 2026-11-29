# Imbalance Sensor Lab

Our own Sensor Lab Studio for the capacitive MEMS accelerometer used in
"Vibration Monitoring for Early Detection of Rotor Imbalance in Industrial Motors".

Team: Omar Sameh (58-18326), Mazen Motawie (58-5481), Ali El Din Mokhtar (58-3664)

## Files
- `app.py` – Streamlit interface (9 tabs)
- `sensor_model.py` – physics: MEMS dynamics, electrostatic softening, readout, noise, calibration, run-up demo, sweeps
- `market.py` – market advisor: 8 curated accelerometers evaluated with our application model
- `digikey.py` – Digi-Key Product Information API v4 client (live price, stock, status, part discovery)

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Live market data (optional)
Without keys the Market advisor uses the 29 Nov 2026 snapshot. To switch on live Digi-Key data:
1. Sign up at https://developer.digikey.com, create an Organization and a **Production App**
   with the **Product Information V4** API enabled (OAuth "client credentials" / 2-legged).
2. Copy its Client ID and Client Secret into Streamlit secrets (see `.streamlit/secrets.toml.example`):
   - Streamlit Cloud: App → ⋮ → Settings → **Secrets**, paste the `[digikey]` block.
   - Local: create `.streamlit/secrets.toml` (git-ignored).
3. Reload the app. The advisor tab shows "🟢 Live prices …", refreshes every 6 h, and enables
   "Discover more accelerometers on Digi-Key" (enter a part's datasheet noise density to rank it).
Only KeywordSearch is used, so no Digi-Key account ID is needed. Never commit the secret to GitHub.

## Deploy on Streamlit Community Cloud (free)
1. Create a public GitHub repository and upload all files of this folder
   (including `.streamlit/config.toml`; do NOT upload a real `secrets.toml`).
2. https://share.streamlit.io → sign in with GitHub → **Create app** → choose the repo, branch `main`, file `app.py`.
3. Optional: Advanced settings → Secrets → paste the `[digikey]` block. Click **Deploy**.
