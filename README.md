# Imbalance Sensor Lab

Our own Sensor Lab Studio for the capacitive MEMS accelerometer used in
"Vibration Monitoring for Early Detection of Rotor Imbalance in Industrial Motors".

Team: Omar Sameh (58-18326), Mazen Motawie (58-5481), Ali El Din Mokhtar (58-3664)

## Files
- `app.py` – Streamlit interface (9 tabs)
- `sensor_model.py` – physics: MEMS dynamics, electrostatic softening, readout, noise, calibration, run-up demo, sweeps
- `market.py` – market advisor: 8 real accelerometers (specs/prices snapshot 29 Nov 2026) evaluated with our application model
- `requirements.txt`, `.streamlit/config.toml`

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud (free)
1. Create a new **public** GitHub repository (e.g. `imbalance-sensor-lab`) and upload all files of this
   folder to its root (GitHub web: "Add file" → "Upload files"; make sure `.streamlit/config.toml` is included).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → "Deploy a public app from GitHub", choose the repository, branch `main`,
   main file path `app.py`, optionally pick a custom URL such as `imbalance-sensor-lab`.
4. Click **Deploy**. The first build takes 2–3 minutes; later pushes to GitHub redeploy automatically.

Designs can be opened from the URL, e.g. `.../?preset=Final&zeta=0.3`
(presets: Final, Milestone, Soft, High, Consumer).
