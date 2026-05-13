# SMART CROP RECOMMENDATION SYSTEM (FINAL CLEAN VERSION)

# =============================
# IMPORT LIBRARIES
# =============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

# =============================
# LOAD DATASET
# =============================
print("[INFO] Loading dataset...")
data = pd.read_csv("crop_recommendation.csv")
print("[INFO] Dataset loaded successfully")

# =============================
# FEATURES AND TARGET
# =============================
X = data.drop('label', axis=1)
y = data['label']

# Encode labels (for XGBoost)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# =============================
# TRAIN-TEST SPLIT
# =============================
X_train, X_test, y_train, y_test, y_train_enc, y_test_enc = train_test_split(
    X, y, y_encoded, test_size=0.2, random_state=42
)

# =============================
# DEFINE MODELS
# =============================
models = {
    "Logistic Regression": Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=500))
    ]),
    
    "Naive Bayes": Pipeline([
        ('scaler', StandardScaler()),
        ('model', GaussianNB())
    ]),
    
    "KNN": Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsClassifier())
    ]),
    
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    
    "XGBoost": XGBClassifier(eval_metric='mlogloss')
}

# =============================
# MODEL EVALUATION (CROSS VALIDATION)
# =============================
results = {}

print("\n[INFO] Model Performance (Cross-Validation):\n")

for name, model in models.items():
    if name == "XGBoost":
        scores = cross_val_score(model, X, y_encoded, cv=5)
    else:
        scores = cross_val_score(model, X, y, cv=5)
    
    accuracy = scores.mean()
    results[name] = accuracy
    
    print(f"{name}: {round(accuracy * 100, 2)}%")

# =============================
# HYPERPARAMETER TUNING (RF)
# =============================
print("\n[INFO] Tuning Random Forest...")

rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20]
}

rf_grid = GridSearchCV(RandomForestClassifier(), rf_params, cv=3)
rf_grid.fit(X_train, y_train)

best_rf = rf_grid.best_estimator_

rf_acc = accuracy_score(y_test, best_rf.predict(X_test))
results["Tuned Random Forest"] = rf_acc

print("Best RF Parameters:", rf_grid.best_params_)
print("Tuned Random Forest Accuracy:", round(rf_acc * 100, 2), "%")

# =============================
# ENSEMBLE MODEL
# =============================
ensemble = VotingClassifier(
    estimators=[
        ('lr', models['Logistic Regression']),
        ('knn', models['KNN']),
        ('rf', best_rf)
    ],
    voting='hard'
)

ensemble.fit(X_train, y_train)
ensemble_acc = accuracy_score(y_test, ensemble.predict(X_test))

results["Ensemble"] = ensemble_acc

print("Ensemble Accuracy:", round(ensemble_acc * 100, 2), "%")

# =============================
# CONFUSION MATRIX
# =============================
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred = ensemble.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

import matplotlib.pyplot as plt
plt.figure(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ensemble.classes_)
disp.plot(cmap='Blues', xticks_rotation=90)

plt.title("Confusion Matrix of Hybrid Ensemble Model")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig("confusion_matrix_hybrid.png", dpi=300)
plt.show()

# =============================
# PRECISION / RECALL / F1 GRAPH
# =============================
from sklearn.metrics import classification_report
import pandas as pd

report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()

# Remove last rows (accuracy, avg)
report_df = report_df.iloc[:-3, :]

plt.figure(figsize=(12, 6))
report_df[['precision', 'recall', 'f1-score']].plot(kind='bar')

plt.title("Precision, Recall, F1-score for Each Crop (Hybrid Model)")
plt.xlabel("Crop Type")
plt.ylabel("Score")
plt.xticks(rotation=90)

plt.tight_layout()
plt.savefig("precision_recall_f1.png", dpi=300)
plt.show()


# =============================
# BEST MODEL SELECTION
# =============================
best_model_name = max(results, key=results.get)

model_objects = {
    "Logistic Regression": models["Logistic Regression"],
    "Naive Bayes": models["Naive Bayes"],
    "KNN": models["KNN"],
    "Decision Tree": models["Decision Tree"],
    "Random Forest": models["Random Forest"],
    "XGBoost": models["XGBoost"],
    "Tuned Random Forest": best_rf,
    "Ensemble": ensemble
}

best_model = model_objects[best_model_name]

print("\n[RESULT] Best Model:", best_model_name)
# =============================
# CRITICAL FIX: TRAIN BEST MODEL
# =============================
print("[INFO] Training best model on full dataset...")

if best_model_name == "XGBoost":
    best_model.fit(X, y_encoded)
else:
    best_model.fit(X, y)

print("[INFO] Best model trained successfully")

# =============================
# SAVE MODEL
# =============================
with open("crop_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("[INFO] Model saved successfully")

# =============================
# ADVANCED VISUALIZATION SECTION
# =============================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# (1) Model Accuracy Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x=list(results.values()), y=list(results.keys()))
plt.title("Model Accuracy Comparison", fontsize=14)
plt.xlabel("Accuracy Score", fontsize=12)
plt.ylabel("Machine Learning Models", fontsize=12)
plt.tight_layout()
plt.savefig("accuracy_comparison.png")
plt.show()

# (2) Feature Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# (3) Feature Importance (Random Forest)
if "Random Forest" in model_objects:
    rf_model = model_objects["Random Forest"]
    rf_model.fit(X, y)
    
    importances = rf_model.feature_importances_
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances, y=X.columns)
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()

# (4) Crop Distribution
plt.figure(figsize=(10, 6))
sns.countplot(y='label', data=data)
plt.title("Crop Distribution")
plt.tight_layout()
plt.savefig("crop_distribution.png")
plt.show()

# (5) Temperature vs Rainfall
plt.figure(figsize=(8, 6))
sns.scatterplot(x='temperature', y='rainfall', hue='label', data=data)
plt.title("Temperature vs Rainfall")
plt.tight_layout()
plt.savefig("temp_vs_rainfall.png")
plt.show()

# =============================
# SAMPLE PREDICTION
# =============================
sample = np.array([[90, 40, 40, 24.0, 80.0, 6.5, 200.0]])

prediction = best_model.predict(sample)

if best_model_name == "XGBoost":
    prediction = le.inverse_transform(prediction)

print("\n[OUTPUT] Recommended Crop:", prediction[0])
