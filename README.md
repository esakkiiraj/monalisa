# IPL Hawk-Eye Analytics (2022–2026)
Streamlit app: Overview · Batter Lab · Bowler Lab · Head-to-Head · Ball Tracking · Leaderboards · Data export.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py
(To rebuild data from the raw CSV: `python prep_data.py ipl_hawkeye_22-26.csv`)

## Host free (Streamlit Community Cloud)
1. Push this folder to a GitHub repo (data/balls.parquet is only ~3 MB).
2. share.streamlit.io -> New app -> pick repo, main file `app.py`.
3. Login (optional): App settings -> Secrets -> paste the `[users]` block from `.streamlit/secrets.toml.example`.
   No `[users]` block = fully public app.
