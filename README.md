# 📩 SMS Spam Detection Using Machine Learning

## 📌 Project Overview

SMS Spam Detection is a Machine Learning classification project that identifies whether an SMS message is **Spam** or **Ham (Not Spam)**.

The project uses Natural Language Processing (NLP), TF-IDF feature extraction, and multiple Machine Learning classification algorithms to classify messages.

The project is developed using Object-Oriented Programming (OOP) principles in Python, with a modular architecture that separates data processing, preprocessing, model training, evaluation, and prediction.

A Streamlit application provides an interactive interface where users can enter SMS messages and receive real-time predictions.

---

## 🎯 Project Objectives

- Understand and implement an end-to-end Machine Learning workflow.
- Perform data cleaning and exploratory data analysis.
- Apply NLP techniques to process textual messages.
- Convert text data into numerical features using TF-IDF.
- Handle class imbalance using different sampling techniques.
- Train and compare multiple classification algorithms.
- Evaluate models using different performance metrics.
- Save and reuse the best-performing trained model.
- Build an interactive SMS classification application using Streamlit.
- Implement reusable and modular code using OOP.

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms and evaluation |
| NLTK | Natural Language Processing |
| Imbalanced-learn | Handling class imbalance |
| XGBoost | Gradient boosting classification |
| Joblib | Saving and loading trained models |
| Streamlit | Building the interactive application |
| Jupyter Notebook | Data exploration and experimentation |

---

## 📂 Project Structure

```text
SMS-Spam-Detection/
│
├── data/
│   ├── raw/
│   │   └── SMSSPAMCOLLECTION.csv
│   │
│   ├── interim/
│   │   └── cleaned_data.csv
│   │
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Outlier_Analysis.ipynb
│   ├── 03_Imbalance_Analysis.ipynb
│   └── 04_Model_Experimentation.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── data_cleaner.py
│   ├── data_exploration.py
│   ├── outlier_analyzer.py
│   ├── preprocessing.py
│   ├── train_split.py
│   ├── feature_extraction.py
│   ├── imbalance_handler.py
│   ├── model_trainer.py
│   ├── model_evaluation.py
│   └── predict.py
│
├── models/
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── config.py
├── prepare.py
├── apply_preprocessing.py
├── main.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Information

The project uses the SMS Spam Collection dataset.

**Original dataset:**
- Total records: 5,572
- Total columns: 2
- Features: `label` and `message`
- Target variable: `label`

### Class Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Ham | 4,825 | 86.59% |
| Spam | 747 | 13.41% |
| Total | 5,572 | 100% |

### Data Cleaning

- Checked missing values.
- Identified duplicate records.
- Removed 403 duplicate records.
- Final cleaned dataset: 5,169 records.
- No missing values were found in the original dataset.

### Class Distribution After Cleaning

| Class | Records | Percentage |
|---|---:|---:|
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |

---

## 🔍 Exploratory Data Analysis

EDA was performed to understand the dataset and identify patterns.

The analysis included:

- Dataset information and structure.
- Missing value analysis.
- Duplicate record analysis.
- Class distribution analysis.
- Message length analysis.
- Comparison of message lengths between spam and ham messages.
- Data visualization using Matplotlib and Seaborn.

---

## 🧹 Natural Language Processing

Text preprocessing was implemented using NLTK and Python regular expressions.

The following operations were performed:

1. Lowercase conversion.
2. Punctuation removal.
3. Special character removal.
4. Tokenization.
5. Stopword removal.
6. Lemmatization.

Important words such as `no`, `not`, `nor`, and `now` were preserved during stopword removal.

The original message column was retained, and the processed text was stored in a separate `cleaned_message` column.

---

## 🔢 Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) was used to convert textual messages into numerical features.

Configuration:

```python
TfidfVectorizer(max_features=5000)
```

- Maximum features: 5,000.
- Training data was used to fit the vectorizer.
- Testing data was transformed using the already-fitted vectorizer.

This prevents information leakage from the test dataset.

---

## ⚖️ Handling Class Imbalance

The dataset contains significantly more ham messages than spam messages.

Three techniques were implemented and explored:

1. Random Oversampling
2. Random Undersampling
3. SMOTE (Synthetic Minority Over-sampling Technique)

These techniques were designed to balance the training data while keeping the test dataset unchanged.

---

## 🤖 Machine Learning Algorithms

Eight classification algorithms were implemented and compared.

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Naive Bayes
4. Decision Tree
5. Random Forest
6. Support Vector Machine (SVM)
7. XGBoost
8. Voting Classifier

All models were evaluated using the same held-out test dataset.

---

## 📈 Model Evaluation

The following evaluation metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Model Comparison Results

Results obtained using the original imbalanced training dataset:

| Algorithm | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| SVM | 97.87% | 96.58% | 86.26% | **91.13%** |
| Random Forest | 97.58% | 99.07% | 81.68% | 89.54% |
| XGBoost | 97.00% | 99.02% | 77.10% | 86.70% |
| Voting Classifier | 97.00% | 100.00% | 76.34% | 86.58% |
| Naive Bayes | 96.81% | 100.00% | 74.81% | 85.59% |
| Logistic Regression | 95.74% | 96.77% | 68.70% | 80.36% |
| Decision Tree | 94.49% | 78.91% | 77.10% | 77.99% |
| KNN | 90.43% | 97.06% | 25.19% | 40.00% |

### Best Performing Model: SVM

SVM achieved the highest F1-score of **91.13%** among the eight evaluated models.

It was selected because it provided a good balance between precision and recall on the test dataset.

---

## 💾 Model Saving

The best-performing model and fitted TF-IDF vectorizer are saved using Joblib.

```text
models/
    best_model.pkl
    tfidf_vectorizer.pkl
```

These saved objects are reused during prediction without retraining the model.

---

## 🔮 Prediction Workflow

The `SpamPredictor` class handles predictions for new SMS messages.

Workflow:

```text
User Input
    |
    v
Text Preprocessing
    |
    v
TF-IDF Transformation
    |
    v
Saved SVM Model
    |
    v
Prediction
    |
    +----------------+
    |                |
    v                v
   SPAM             HAM
```

The same text preprocessing logic used during training is applied to new messages.

---

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd SMS-Spam-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```bash
venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download NLTK resources

Run Python:

```bash
python
```

Then execute:

```python
import nltk

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")
```

---

## ▶️ Running the Project

### Step 1: Prepare the dataset

```bash
python prepare.py
```

This loads the raw dataset, checks data quality, removes duplicate records, and saves the cleaned dataset.

### Step 2: Apply text preprocessing

```bash
python apply_preprocessing.py
```

This processes the messages and updates the cleaned dataset with the `cleaned_message` column.

### Step 3: Train and evaluate models

```bash
python main.py
```

This executes the Machine Learning pipeline:

- Loads the cleaned dataset.
- Splits the data into training and testing sets.
- Applies TF-IDF.
- Trains eight classification models.
- Evaluates model performance.
- Compares the models.
- Selects the best-performing model based on F1-score.
- Saves the selected model and TF-IDF vectorizer.

### Step 4: Launch the Streamlit application

```bash
streamlit run app.py
```

Enter an SMS message in the application and click **Check Message** to receive a prediction.

---

## 💡 Key Learnings

Through this project, I gained practical experience in:

- Implementing an end-to-end Machine Learning pipeline.
- Understanding and applying NLP techniques.
- Performing exploratory data analysis.
- Understanding class imbalance and sampling techniques.
- Implementing multiple classification algorithms.
- Comparing models using evaluation metrics.
- Applying OOP principles to Machine Learning projects.
- Building reusable Python classes.
- Saving and loading trained Machine Learning models.
- Integrating Machine Learning models with Streamlit.

---

## 🔮 Future Improvements

- Hyperparameter tuning using GridSearchCV and RandomizedSearchCV.
- Experiment with different NLP preprocessing strategies.
- Improve spam recall through class weighting and sampling experiments.
- Deploy the application online.
- Add additional evaluation visualizations.
- Experiment with advanced NLP and deep learning techniques.

---

## 👩‍💻 Author

**Shravani Bondre**

Machine Learning Project | Python | NLP | Classification

---

⭐ If you find this project useful, consider giving the repository a star!