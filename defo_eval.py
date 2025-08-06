import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model

# === Paths ===
DATA_DIR = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/process/"
MODEL_PATH = "/IBMSTORAGE/users/bair07/gen_ai/deforestation_model/final_model.keras"
RESULTS_DIR = "/IBMSTORAGE/users/bair07/gen_ai/deforestation_results/"

# === Load Data ===
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

# === Load Trained Model ===
model = load_model(MODEL_PATH)

# === Predict ===
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# === Accuracy ===
test_acc = accuracy_score(y_test, y_pred)
print(f"✅ Test Accuracy: {test_acc:.4f}")

# === Classification Report ===
report = classification_report(y_test, y_pred, target_names=["Forested", "Deforested"])
print("\n📋 Classification Report:\n", report)

# Save report to file
with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# === Confusion Matrix ===
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Forested", "Deforested"],
            yticklabels=["Forested", "Deforested"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close()

print(f"📊 Confusion matrix saved to {RESULTS_DIR}/confusion_matrix.png")
print(f"📄 Classification report saved to {RESULTS_DIR}/classification_report.txt")

