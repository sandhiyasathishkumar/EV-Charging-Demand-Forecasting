# ⚡ EV Charging Planner

Forecast EV charging demand at each station, then plan where extra cars can go when a station is too full.
Project title: *Electric Vehicle Charging Demand Forecasting and Multi-Station Recourse Optimization Using Machine Learning*.

## Folder structure
```
app.py                 main file (run this)
requirements.txt       packages the app needs
requirements-train.txt extra packages to retrain the models
views/                 one file per page (overview, forecast, planner, models, insights, assistant, about)
src/                   core.py (optimizer), data.py (loading), ui.py (look), maps.py (station map), assistant.py (chatbot)
pipeline/train.py      builds all CSV files in data/ from the Excel dataset
data/                  ready-made CSV files the app reads
assets/                logo and line drawing (SVG)
```

## Run on your laptop
```
python -m venv venv
venv\Scripts\activate          (Windows)
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repository and upload this whole folder (keep the folder structure).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository, branch `main`, main file `app.py`.
4. Click **Deploy**. In 2 to 3 minutes you get a public link.

## Retrain (optional)
Put `EV_dataset.xlsx` in `data/raw/`, then:
```
pip install -r requirements-train.txt
python pipeline/train.py
```
