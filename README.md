# 🏙️ UAE Real Estate Price Prediction – Machine Learning Project

This project focuses on predicting UAE real estate property prices using advanced machine learning and explainability techniques.  
The workflow follows a structured 3-phase pipeline involving data preprocessing, ensemble model design, and robustness evaluation.

---

## 📊 Dataset
**Name:** UAE Real Estate 2024 Dataset  
**Source:** [Kaggle](https://www.kaggle.com/)  
**Size:** ~1,000+ samples, 10+ features  
**Description:** The dataset contains property attributes such as location, size, number of rooms, price, and more.  
**Goal:** Predict property prices and identify the most influential features impacting real estate value.

---

## 🚀 Phase 1 – Dataset Selection, Preprocessing & Feature Construction
- Handled **missing values** using mean, median, and mode imputation  
- Detected and capped **outliers** using **IQR and z-score** methods  
- Performed **encoding** using `LabelEncoder` and `OneHotEncoder`  
- Created **derived features** such as price per square meter and area ratio  
- Checked **multicollinearity** using correlation heatmaps and **VIF**  
- Standardized features using `StandardScaler`

---

## 🤖 Phase 2 – Ensemble Model Design, Optimization & Explainability
- Implemented an **end-to-end pipeline** using `Pipeline()`  
- Trained a **RandomForestClassifier** with hyperparameter tuning via **nested cross-validation**
- Hyperparameters tuned:
  - `n_estimators`: {200, 400, 800}  
  - `max_depth`: {10, 20, None}  
  - `max_features`: {"sqrt", "log2"}  
  - `min_samples_split`: {2, 4, 8}  
  - `class_weight`: {"balanced", None}  
- Optimized for **macro-averaged F1-score** and **ROC-AUC**  
- Implemented **Permutation Importance** and **SHAP** for explainability  
  - Global interpretation: SHAP summary plot  
  - Local interpretation: SHAP waterfall plot

---

## 📈 Phase 3 – Evaluation, Robustness & Error Analysis
- Evaluated performance on test data using:
  - Accuracy, Precision, Recall, F1-score, and ROC-AUC  
  - Confusion Matrix and ROC Curve (for train/test)  
- Conducted **robustness check** by introducing **10% label noise**  
- Re-evaluated performance degradation and discussed:
  - Overfitting/Underfitting  
  - Bias and fairness considerations  

---

## 🧰 Tools & Libraries
- **Python**, **Jupyter Notebook**
- **Pandas**, **NumPy**
- **Scikit-learn**, **SHAP**, **Matplotlib**
- **Seaborn**, **Joblib**

---

## 📂 Project Structure
```
MLproject/
├── uae_real_estate_2024.csv        # Dataset
├── Prathviraj_240970159.ipynb      # Main notebook
├── README.md                       # Project documentation
└── requirements.txt                 # Libraries used
```

---

## 📊 Results
| Metric | Train | Test |
|---------|--------|------|
| Accuracy | ~0.93 | ~0.89 |
| F1-score | ~0.91 | ~0.86 |
| ROC-AUC | ~0.94 | ~0.90 |

---

## 💡 Key Insights
- SHAP analysis revealed **size** and **location** as the top predictors  
- Introducing **10% label noise** caused a slight F1-score drop (~3%)  
- Pipeline ensures reproducibility and scalability for new datasets  

---

## 👨‍💻 Author
**Prathviraj Shetty**  
Master of Computer Applications (MCA), Manipal Institute of Technology, MAHE  
📧 [shettyprathviraj784@gmail.com]  
🔗 [GitHub: Prathvi-co](https://github.com/Prathvi-co)

---

## 🧾 How to Run
```bash
git clone https://github.com/Prathvi-co/uae-real-estate-prediction.git
cd uae-real-estate-prediction
pip install -r requirements.txt
jupyter notebook Prathviraj_240970159.ipynb
```
