# Steel Industry Energy Consumption Prediction Dashboard

This project turns a trained steel industry energy model into a small web application built with FastAPI. It predicts `Usage_kWh` using the saved `model.joblib`, which already contains the full preprocessing and model pipeline:

- `StandardScaler`
- `PCA` with 95% variance retained
- `RandomForestRegressor`

The goal here is simple: give users a clean place to explore the dataset, view the key charts, and make predictions without needing to open a notebook.

## What’s Inside

- A polished home page with a short project introduction
- A dashboard with three EDA charts
- A prediction form wired directly to the trained model features
- Friendly validation messages and a custom 404 page
- A lightweight session history table for recent predictions

## Features

- FastAPI backend with Jinja2 templates
- Bootstrap 5 layout with a responsive navbar, cards, tables, and footer
- Static file handling for CSS and generated charts
- Dynamic form fields that match the training features
- Prediction execution from a single artifact: `model.joblib`
- Chart generation with matplotlib and seaborn
- Current date and time shown in the footer
- Graceful error handling for invalid inputs and missing pages

## Folder Structure

```text
week3_fastapi/
|
|-- main.py
|-- model.joblib
|-- requirements.txt
|-- README.md
|-- generate_charts.py
|
|-- templates/
|   |-- base.html
|   |-- home.html
|   |-- dashboard.html
|   |-- predict.html
|   |-- 404.html
|
|-- static/
|   |-- style.css
|   |-- energy_by_hour.png
|   |-- energy_by_loadtype.png
|   |-- correlation_heatmap.png
|   |-- logo.png (optional)
```

## Installation

1. Open a terminal in the project folder.

   ```bash
   cd week3_fastapi
   ```

2. Create and activate a virtual environment.

   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

3. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure these files are available in the project root:

   - `model.joblib`
   - `Processed_Engineered_Dataset.xlsx` (needed only for generating the charts)

## Dependencies

The project uses:

- fastapi
- uvicorn
- jinja2
- python-multipart
- joblib
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- openpyxl

## Generating Charts

Before opening the dashboard, run the chart generation script:

```bash
python generate_charts.py
```

That will create these files inside `static/`:

- `energy_by_hour.png`
- `energy_by_loadtype.png`
- `correlation_heatmap.png`

## Running FastAPI

Start the application with:

```bash
uvicorn main:app --reload
```


## Prediction Workflow

1. Go to the **Prediction** page.
2. Fill in the numeric fields, dropdowns, and checkboxes.
3. Submit the form.
4. The app validates the input and sends the data through the saved pipeline in `model.joblib`.
5. The predicted `Usage_kWh` value is shown in a Bootstrap alert.
6. Recent predictions stay visible in the current session history table.

## Screenshots Section

Add screenshots here once you run the app locally:

- Home page
- Dashboard page
- Prediction page with output

Suggested filenames:

- `screenshots/home.png`
- `screenshots/dashboard.png`
- `screenshots/predict.png`


