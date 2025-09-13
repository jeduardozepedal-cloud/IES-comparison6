# Quick Photometric Composer (Streamlit)

**4 presets with shared lux scale** + manual heatmap range override.

## Run locally
```bash
pip install -r requirements.txt
streamlit run quick_photometric_composer_app.py
```

## Deploy on Streamlit Cloud
1. Push these three files to a repo (e.g. GitHub).
2. In Streamlit Cloud, set the **entrypoint** to `quick_photometric_composer_app.py`.
3. Make sure `requirements.txt` is present (will auto-install).

## Notes
- IES: LM-63, TILT=NONE.
- Heatmap uses `E = I(θ,C) * cos(θ) / d²`. Visual aid, not a full calc engine.
- If Matplotlib isn't available, the app will render charts with Plotly.
