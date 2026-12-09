import joblib
from feature_extraction import extract_features

# Load trained model
model = joblib.load("voice_model.pkl")

# Test audio file
audio_file = "voice.mp3"

try:
    features = extract_features(audio_file)

    prediction = model.predict([features])
    probability = model.predict_proba([features])

    confidence_score = float(max(probability[0]))

    if prediction[0] == 1:
        classification = "AI_GENERATED"
        icon = "⚠️"
    else:
        classification = "HUMAN"
        icon = "✅"

    print("\n==============================")
    print(" AI VOICE DETECTION TEST ")
    print("==============================")
    print("Classification:", classification, icon)
    print("Confidence Score:", round(confidence_score, 2))
    print("==============================\n")

except Exception as e:
    print("❌ Prediction failed")
    print(str(e))

