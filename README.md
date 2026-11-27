# Food_Delivery_Time_Predictor
A Machine Learning-based Food Delivery Time Predictor built using Python, Scikit-learn, and Streamlit. Predicts estimated delivery time based on distance, preparation time, traffic conditions, weather severity, and rider experience. Features data generation, data analysis, model training, evaluation, and an interactive web application.

<div align="center">

# 🍔 Food Delivery Time Predictor

### Estimate how long a food delivery will take, using machine learning.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![Model](https://img.shields.io/badge/Model-Linear%20Regression-124C3B)
![Data](https://img.shields.io/badge/Data-Synthetic-F5C15D)

An end-to-end beginner-friendly ML project: **generate data → explore it → train a model → predict from the terminal or a web app.**

</div>

---

## 📑 Table of Contents

- [✨ Features](#-features)
- [🧭 How It Works](#-how-it-works)
- [🧰 Tech Stack](#-tech-stack)
- [📂 Project Structure](#-project-structure)
- [🧮 The Data](#-the-data)
- [🚀 Getting Started (Step by Step)](#-getting-started-step-by-step)
- [🧠 About the Model](#-about-the-model)
- [🖥️ Using the Web App](#️-using-the-web-app)
- [⌨️ Using the Command-Line Predictor](#️-using-the-command-line-predictor)
- [🛠️ Troubleshooting](#️-troubleshooting)
- [⚠️ Limitations](#️-limitations)
- [🗺️ Ideas for Improvement](#️-ideas-for-improvement)
- [📄 License](#-license)

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎲 | **Reproducible dataset** | 1,500 synthetic deliveries generated with a fixed random seed. |
| 🔍 | **Data exploration** | A script *and* a Jupyter notebook for summary stats, correlations and a scatter plot. |
| 🤖 | **Linear Regression model** | Trained with an 80/20 train/test split and evaluated with MAE, MSE, RMSE and R². |
| ⌨️ | **CLI predictor** | Answer five prompts and get an instant estimate in your terminal. |
| 🌐 | **Streamlit web app** | A polished, responsive UI with a preparation vs. travel breakdown bar. |
| 🛡️ | **Safety checks** | Validates missing files, missing columns, NaNs and feature-order mismatches. |

---

## 🧭 How It Works

```mermaid
flowchart LR
    A["01_create_data.py<br/>Generate data"] --> B[("delivery_data.csv")]
    B --> C["02_explore_data.py / .ipynb<br/>Explore & visualize"]
    B --> D["03_train_model.py<br/>Train & evaluate"]
    D --> E[("delivery_model.pkl")]
    E --> F["04_predict.py<br/>CLI prediction"]
    E --> G["app.py<br/>Streamlit web app"]
```

Every script imports its paths and column names from a single shared file, `project_utils.py`, so the whole pipeline stays consistent.

---

## 🧰 Tech Stack

| Tool | Used for |
|---|---|
| **Python** | All application and model code |
| **NumPy** | Synthetic data generation |
| **Pandas** | Loading and analysing data |
| **Matplotlib** | Visualisation |
| **scikit-learn** | Linear Regression, train/test split, metrics |
| **Pickle** | Saving the trained model locally |
| **Streamlit** | Interactive web interface |
| **Jupyter** | Notebook-based exploration |

---

## 📂 Project Structure

```text
Food-Delivery-Time-Predictor/
├── app.py                  # 🌐 Streamlit web application
├── project_utils.py        # 🔧 Shared paths and feature definitions
├── 01_create_data.py       # 🎲 Step 1: generate synthetic data
├── 02_explore_data.py      # 🔍 Step 2: explore data (script)
├── 02_explore_data.ipynb   # 📓 Step 2: explore data (notebook)
├── 03_train_model.py       # 🤖 Step 3: train, evaluate, save model
├── 04_predict.py           # ⌨️ Step 4: command-line prediction
├── delivery_data.csv       # 📊 Generated dataset (1,500 rows)
├── delivery_model.pkl      # 📦 Trained model artifact
├── requirements.txt        # 📋 Dependencies
└── README.md
```

---

## 🧮 The Data

### Input features

| Feature | Meaning | Values in the dataset | Allowed in the app / CLI |
|---|---|---|---|
| `distance_km` | Delivery distance | 1 – 15 km | 0.1 – 50 |
| `preparation_time_min` | Time the restaurant takes to prepare the food | 5 – 30 min | 1 – 120 |
| `traffic_level` | Traffic intensity | 1 (low) – 4 (severe) | 1 – 4 |
| `weather_severity` | Weather conditions | 0 (clear) – 3 (severe) | 0 – 3 |
| `rider_experience_years` | Rider experience | 0 – 10 years | 0 – 50 |

### Target

| Column | Meaning |
|---|---|
| `delivery_time_min` | Total delivery time in minutes (what the model predicts) |

### How the data is generated

The dataset is **synthetic**. Each delivery time is built from this formula plus random noise:

```text
delivery_time =   5
                + 3   × distance_km
                + 1   × preparation_time_min
                + 4   × traffic_level
                + 2   × weather_severity
                - 0.4 × rider_experience_years
                + random_delay        # normal noise, mean 0, std 3
```

A fixed seed (`42`) means you get the same 1,500 rows every time.

---

## 🚀 Getting Started (Step by Step)

> 💡 **Tip:** run every command from the project root, which is the folder that contains `app.py`.

### ✅ Prerequisites

- **Python 3.11 or newer** (the project was developed with Python 3.13)
- **pip** (comes with Python)
- A terminal (PowerShell, Command Prompt, Terminal, etc.)

---

### Step 1 · Get the project

Download the project as a ZIP and extract it, or clone it:

```bash
git clone <your-repository-url>
cd Food-Delivery-Time-Predictor
```

---

### Step 2 · Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of your system.

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

✅ You should now see `(.venv)` at the start of your terminal prompt.

---

### Step 3 · Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### Step 4 · Generate the dataset 🎲

```bash
python 01_create_data.py
```

**What it does:** creates `delivery_data.csv` with 1,500 synthetic deliveries.

**You should see:**

```text
Dataset created: delivery_data.csv
Records: 1,500
 distance_km  preparation_time_min  traffic_level  ...  delivery_time_min
        ...
```

---

### Step 5 · Explore the data 🔍

Choose either option:

**Option A: Script**

```bash
python 02_explore_data.py
```

**Option B: Jupyter notebook**

```bash
jupyter notebook 02_explore_data.ipynb
```

**What it shows:**

- The first five rows and the dataset shape
- Column types and a check for missing values
- A statistical summary (`describe()`)
- Each feature's correlation with delivery time
- A scatter plot of **distance vs. delivery time**

---

### Step 6 · Train the model 🤖

```bash
python 03_train_model.py
```

**What it does:**

1. Loads and validates `delivery_data.csv`
2. Splits the data 80% training / 20% testing
3. Trains a Linear Regression model
4. Prints evaluation metrics and learned coefficients
5. Saves the model and its feature order to `delivery_model.pkl`

**Example output (values will be close to these):**

```text
Training records: 1200
Testing records: 300

MODEL EVALUATION
----------------
MAE:      ~2.4 minutes
RMSE:     ~3.0 minutes
R² score: ~0.96

LEARNED COEFFICIENTS
distance_km: ~3.0
preparation_time_min: ~1.0
traffic_level: ~4.0
weather_severity: ~2.0
rider_experience_years: ~-0.4
Intercept: ~5.0
```

> 🎯 The learned coefficients land very close to the formula used to create the data. That is a good sign the model has learned the pattern correctly.

---

### Step 7 · Predict from the terminal ⌨️

```bash
python 04_predict.py
```

Answer the five prompts:

```text
Enter delivery details:
Distance (km) [0.1-50]: 5
Preparation time (min) [1-120]: 15
Traffic level [1-4]: 2
Weather severity [0-3]: 1
Rider experience (years) [0-50]: 3

DELIVERY PREDICTION
-------------------
Estimated delivery time: 43.8 minutes
```

---

### Step 8 · Launch the web app 🌐

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually **http://localhost:8501**).

> If the `streamlit` command isn't found, use `python -m streamlit run app.py`.

---

## 🧠 About the Model

| Setting | Value |
|---|---|
| Algorithm | Linear Regression (`sklearn.linear_model.LinearRegression`) |
| Train / test split | 80% / 20% |
| Random state | `42` |
| Saved file | `delivery_model.pkl` (a dictionary holding the `model` and its `features` list) |

### Evaluation metrics

| Metric | What it tells you |
|---|---|
| **MAE** | Average absolute error, in minutes. Easy to interpret. |
| **MSE** | Average squared error. Penalises large mistakes more. |
| **RMSE** | Square root of MSE, in minutes. |
| **R²** | Share of the variation in delivery time the model explains (closer to 1 is better). |

### Built-in safety checks

- ❌ Stops with a clear message if the dataset or model file is missing
- ❌ Stops if required columns are missing or contain empty values
- ❌ Stops if the saved model's feature order doesn't match the project
- ✅ Never shows a negative delivery time (predictions are clamped at 0)

---

## 🖥️ Using the Web App

1. Enter the **distance**, **preparation time** and **rider experience**.
2. Pick a **traffic level** and **weather severity** from the dropdowns.
3. Click **Estimate delivery time**.
4. Read your estimate, plus a colour bar splitting the time into **preparation** and **travel / other**.

| Traffic level | Meaning | | Weather severity | Meaning |
|:-:|---|---|:-:|---|
| 1 | Low | | 0 | Clear |
| 2 | Moderate | | 1 | Light adverse |
| 3 | High | | 2 | Bad |
| 4 | Severe | | 3 | Severe |

> ℹ️ The preparation/travel breakdown is **illustrative only**. The model predicts just the total time.

---

## ⌨️ Using the Command-Line Predictor

`04_predict.py` asks for the same five inputs as the web app and validates each one. If you type a value outside the allowed range, it asks again instead of crashing.

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `delivery_data.csv` not found | Run `python 01_create_data.py` from the project root. |
| `delivery_model.pkl` not found | Run `python 03_train_model.py`. |
| `ModuleNotFoundError` | Activate your virtual environment, then run `pip install -r requirements.txt`. |
| Model feature-order error | Retrain with `python 03_train_model.py`. |
| Model fails to load after upgrading packages | Retrain the model in the same environment where you run the app. |
| `streamlit` command not found | Use `python -m streamlit run app.py`. |
| Plot window doesn't appear | Run the notebook version (`02_explore_data.ipynb`) instead. |
| PowerShell blocks activating the venv | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again. |

---

## ⚠️ Limitations

- 📊 The data is **synthetic**, not from a real delivery company.
- 🧪 The model learns the assumptions built into the data formula, so its high accuracy mostly shows that linear regression can recover a linear formula.
- 🌍 Real delivery times depend on many other factors (time of day, order size, restaurant, road layout and more).
- 🔐 `delivery_model.pkl` is a **pickle file**. Only load pickle files you trust, because they can run code when loaded.
- 📈 The app accepts values beyond the training range (for example 50 km), where predictions are extrapolations and less reliable.

---

## 🗺️ Ideas for Improvement

- [ ] Try non-linear models such as Random Forest or Gradient Boosting
- [ ] Add feature scaling and cross-validation
- [ ] Add more features (time of day, order size, vehicle type)
- [ ] Save the model with `joblib` or ONNX instead of pickle
- [ ] Add automated tests for the data and model
- [ ] Add a chart of feature importance to the web app
- [ ] Deploy the app on Streamlit Community Cloud

---

## 📄 License

No license is currently specified. Add a `LICENSE` file (for example MIT) before sharing or redistributing the project.

---

<div align="center">

**Built for learning 🎓 · Powered by Python 🐍 · Estimates are not delivery guarantees 🚴**

⭐ If this project helped you, consider giving it a star!

</div>

