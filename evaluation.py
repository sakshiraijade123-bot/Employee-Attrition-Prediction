
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

# Load Dataset
df = pd.read_csv("dataset/employee_attrition.csv")

# Remove unnecessary columns
df = df.drop(columns=[
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "Gender",
    "MaritalStatus"
])

# Target encoding
df["Attrition"] = df["Attrition"].map({
    "Yes": 1,
    "No": 0
})

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Train-test split (same random state)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("models/employee_attrition_model.pkl")

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(6, 4))
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stayed", "Left"]
).plot(cmap="Purples", ax=ax)

plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
plt.close()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, probabilities)
auc = roc_auc_score(y_test, probabilities)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], linestyle="--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()

plt.tight_layout()
plt.savefig("models/roc_curve.png")
plt.close()

print("Evaluation Visualizations Generated Successfully!")
