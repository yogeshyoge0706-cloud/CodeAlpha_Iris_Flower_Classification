# 🌸 Iris Flower Classification – Machine Learning Project

## Project Overview

Iris Flower Classification is a Machine Learning project that predicts the species of an Iris flower based on its physical measurements.

The project uses supervised Machine Learning classification algorithms to identify three Iris species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

An interactive Streamlit application allows users to enter flower measurements and obtain predictions.

## Dataset

**Source:** [Kaggle – Iris Dataset](https://www.kaggle.com/datasets/saurabh00007/iriscsv)

- Total records: 150
- Total features: 4
- Target variable: Species
- Number of classes: 3
- Missing values: 0

### Input Features

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Algorithms

Three classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

### Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 93.33% |
| Decision Tree | 93.33% |
| Random Forest | 90.00% |

Logistic Regression was selected as the best model based on the test accuracy. Decision Tree achieved the same accuracy.

## Project Workflow

1. Dataset collection
2. Data exploration and preprocessing
3. Exploratory Data Analysis
4. Feature selection
5. Train-test splitting
6. Machine Learning model training
7. Model evaluation and comparison
8. Interactive prediction application

## Application Features

- Interactive Iris species prediction
- Four flower measurement inputs
- Prediction probability visualization
- Model performance dashboard
- Confusion matrix visualization
- Prediction history
- Downloadable prediction reports

## Project Structure

```text
Iris_Flower_Classification/
│
├── data/
│   └── Iris.csv
│
├── outputs/
│   ├── best_iris_model.pkl
│   ├── model_comparison.csv
│   └── confusion_matrix.png
│
├── main.py
├── eda.py
├── model.py
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Iris_Flower_Classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the model

```bash
python model.py
```

### 7. Launch the application

```bash
streamlit run app.py
```

## Conclusion

This project demonstrates the implementation of supervised Machine Learning classification using the Iris dataset.

It compares multiple classification algorithms, evaluates their performance and provides an interactive application for predicting Iris flower species.

**Project Type:** Data Science / Machine Learning Internship Project