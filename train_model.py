import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

from feature_extraction import extract_features

DATASET_PATH = "dataset"

X = []
y = []

ai_count = 0
human_count = 0

print("\nLoading AI samples...")

ai_folder = os.path.join(DATASET_PATH, "ai")
for file in os.listdir(ai_folder):
    if file.endswith(".mp3") or file.endswith(".wav"):
        path = os.path.join(ai_folder, file)
        features = extract_features(path)

        if features is not None:
            X.append(features)
            y.append(1)  # AI = 1
            ai_count += 1

print("\nLoading Human samples...")

human_folder = os.path.join(DATASET_PATH, "human")
for file in os.listdir(human_folder):
    if file.endswith(".mp3") or file.endswith(".wav"):
        path = os.path.join(human_folder, file)
        features = extract_features(path)

        if features is not None:
            X.append(features)
            y.append(0)  # Human = 0
            human_count += 1

print("\n========================")
print("Total Samples:", len(X))
print("AI Samples:", ai_count)
print("Human Samples:", human_count)
print("========================")

# Safety check
if ai_count < 2 or human_count < 2:
    print("\nERROR: Need at least 2 AI and 2 Human samples")
    exit()

X = np.array(X)
y = np.array(y)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Save Model
joblib.dump(model, "voice_model.pkl")

print("\nModel saved as voice_model.pkl ✅")
