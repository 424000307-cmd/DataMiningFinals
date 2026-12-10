# Product Return Risk Prediction

Fundamentals of Data Mining 1 project. A Random Forest classifier predicts `Return_Status` from customer purchase history, product characteristics and return behavior, and a Chart.js dashboard presents the results.

## Project structure

```
.
├── main.py                      data inspection, preprocessing, model, JSON export
├── requirements.txt             Python dependencies
├── data/
│   └── returns_sustainability_dataset.csv
├── outputs/
│   └── figures/                 PNG charts created by main.py
└── dashboard/
    ├── index.html
    ├── style.css
    ├── script.js
    ├── dashboard_data.json      created by main.py
    └── vendor/chart.umd.js      Chart.js 4.4.7 (bundled, works offline)
```

## Quick start

Requires Python 3.9+ and Git.

```
git clone https://github.com/424000307-cmd/DataMiningFinals.git
cd DataMiningFinals

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python main.py

cd dashboard
python -m http.server 8000
```

A few things to check:

Test it once from scratch. Clone the repo into a new empty folder, such as your Desktop, and run exactly these commands. If it works there, it will work for anyone. If your repo is Private, other people will get a "repository not found" error when cloning unless you add them under Settings → Collaborators, so make it Public if you want classmates or your instructor to clone without that step.
PowerShell may block .venv\Scripts\activate. If you see "running scripts is disabled on this system", run this once in that terminal, then activate again:
```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
On macOS or Linux, activate the environment with `source .venv/bin/activate`.

Open http://localhost:8000 in a browser. Keep the terminal running while you use the page.

## What main.py does

1. Prints dataset inspection: shape, info, head, missing values, duplicates, class balance and summary statistics.
2. Checks anomalies, cleans the data and engineers features (customer history, product history, pricing and timing).
3. Trains a Random Forest on the oldest 80% of orders and evaluates it on the newest 20%.
4. Prints the confusion matrix, accuracy, precision, recall, F1-score, ROC-AUC and feature importances.
5. Saves figures to `outputs/figures/` and writes `dashboard/dashboard_data.json`.

Post-return columns (`Return_Reason`, `Days_to_Return`, `Return_Cost`, `Profit_Loss`, `CO2_Saved`, `Waste_Avoided`) are excluded from the model to prevent leakage.

## Notes

- Opening `index.html` by double-clicking will not work, because browsers block `fetch()` on `file://`. Serve the `dashboard` folder over HTTP or use the VS Code Live Server extension.
- After changing `main.py`, rerun it and refresh the page to update the dashboard.
- The dataset carries limited signal about returns (ROC-AUC about 0.59), so treat predictions as indicative only.
