# 🌲 Green Vision – Forest Cover Type Prediction

## 📌 Overview

**Green Vision** is a machine learning project that predicts forest cover types using only cartographic variables—without remote sensing data. It leverages the **Covertype Dataset** from the UCI Machine Learning Repository to classify 30×30 meter forest cells into **7 distinct cover types**, based on features like elevation, slope, aspect, soil type, and distances to water bodies, roads, and fire points.

---

## 🎯 Problem Statement

The task is to predict the **forest cover type** for a given area using purely spatial and environmental attributes. The dataset represents four wilderness areas of the Roosevelt National Forest in Colorado, USA, and includes over **581,000 observations**.

**Key points:**

* **No remotely sensed data** used — only cartographic features.
* Includes binary variables for **wilderness areas (4)** and **soil types (40)**.
* Objective: Build a model to **classify forest cover types** into one of 7 categories.

---

## 📊 Dataset Information

* **Source:** [UCI Machine Learning Repository – Covertype Dataset](https://archive.ics.uci.edu/ml/datasets/covertype)
* **Instances:** 581,012
* **Features:** 54 (categorical & integer)
* **Target Variable:** `Cover_Type` (7 classes)
* **Missing Values:** None

**Feature Groups:**

* **Topographic Variables:** Elevation, Aspect, Slope
* **Hydrology:** Horizontal & Vertical distances to hydrology
* **Roadway & Fire Proximity:** Distances to roadways and fire points
* **Hillshade Indices:** Morning, Noon, Afternoon hillshade values
* **Wilderness Areas:** 4 binary columns
* **Soil Types:** 40 binary columns

**Class Labels:**

1. Spruce/Fir
2. Lodgepole Pine
3. Ponderosa Pine
4. Cottonwood/Willow
5. Aspen
6. Douglas-fir
7. Krummholz

---

## 🔄 Machine Learning Workflow

1. **Understanding the Problem Statement**
2. **Data Collection**
3. **Data Cleaning & Preprocessing**
4. **Exploratory Data Analysis (EDA)**
5. **Feature Engineering**
6. **Model Training** – Various algorithms tested
7. **Model Evaluation** – Accuracy, precision, recall, F1-score
8. **Model Selection** – Choosing the best-performing model

---

## 🛠 Tech Stack

* **Languages:** Python
* **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost
* **Version Control:** Git, GitHub
* **Environment:** Jupyter Notebook / IDE
* **Deployment:** *(Optional)* Streamlit / Flask

---

## 📂 Project Structure

```
Green_Vision/
│
├── data/                # Dataset files (if applicable)
├── notebooks/           # Jupyter notebooks for EDA and modeling
├── src/                 # Source code for pipeline
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
└── LICENSE              # License file
```

---

## ⚙️ Installation & Usage

```bash
# Clone the repository
git clone https://github.com/Gauravsin522/Green_Vision.git
cd Green_Vision

# Install dependencies
pip install -r requirements.txt

# Run the training script
python src/train.py

# Run the prediction script
python src/predict.py
```

---

## 📈 Results

* **Best Model:** XGBoost *(example)*
* **Accuracy:** \~XX%
* **F1-score:** \~XX%
* **Key insight:** Elevation was the most important predictor, followed by soil type and hillshade features.

---

## 🚀 Future Improvements

* Hyperparameter optimization with Optuna
* Incorporation of ensemble learning techniques
* Model deployment as an interactive web app

---

## 📜 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
