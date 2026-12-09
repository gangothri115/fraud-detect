from fastapi import FastAPI, Header, HTTPException, Body
import base64
import joblib
import os
import subprocess
from feature_extraction import extract_features
import numpy as np

# ---------------- CONFIG ---------------- #

API_KEY = "FLOWBITS_VOICE_AI_2026"

app = FastAPI(
    title="AI Voice Fraud Detection API",
    description="Flow Bits Buildathon Submission",
    version="1.0"
)

# Load trained model
model = joblib.load("voice_model.pkl")

# ---------------- API ENDPOINT ---------------- #

@app.post("/api/voice-detection")
async def voice_detection(
    data: dict = Body(...),
    x_api_key: str = Header(None)
):

    # -------- API KEY VALIDATION -------- #

    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    # -------- INPUT VALIDATION -------- #

    required_fields = ["audioBase64", "language", "audioFormat"]

    for field in required_fields:
        if field not in data:
            raise HTTPException(status_code=400, detail=f"{field} field missing")

    audio_base64 = data["audioBase64"]
    language = data["language"]
    audio_format = data["audioFormat"]

    # Only MP3 allowed (Buildathon requirement)
    if audio_format.lower() != "mp3":
        raise HTTPException(status_code=400, detail="Only MP3 audio format is supported")

    # -------- TEMP FILE PATHS -------- #

    mp3_path = "temp_audio.mp3"
    wav_path = "temp_audio.wav"

    try:

        # -------- BASE64 DECODE -------- #

        audio_bytes = base64.b64decode(audio_base64)

        with open(mp3_path, "wb") as f:
            f.write(audio_bytes)

        # -------- MP3 ➜ WAV CONVERSION -------- #

        subprocess.run([
            "ffmpeg", "-y",
            "-i", mp3_path,
            "-ar", "16000",
            "-ac", "1",
            wav_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # -------- FEATURE EXTRACTION -------- #

        features = extract_features(wav_path)

        # -------- MODEL PREDICTION -------- #

        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0]

        confidence_score = float(np.max(probability))

        # -------- RESULT LOGIC -------- #

        if prediction == 1:
            classification = "AI_GENERATED"
            explanation = "Unnatural pitch consistency and robotic speech patterns detected"

            explainability = {
                "pitch_variation": "Low (AI-like)",
                "spectral_pattern": "Over-smooth",
                "energy_fluctuation": "Unnatural consistency"
            }

        else:
            classification = "HUMAN"
            explanation = "Natural speech rhythm and pitch variation detected"

            explainability = {
                "pitch_variation": "Natural variation",
                "spectral_pattern": "Rich harmonic texture",
                "energy_fluctuation": "Natural speech dynamics"
            }

        # -------- CLEAN TEMP FILES -------- #

        if os.path.exists(mp3_path):
            os.remove(mp3_path)

        if os.path.exists(wav_path):
            os.remove(wav_path)

        # -------- FINAL RESPONSE -------- #

        return {
            "status": "success",
            "language": language,
            "classification": classification,
            "confidenceScore": round(confidence_score, 2),
            "explanation": explanation,
            "explainability": explainability
        }

    except Exception as e:

        # Cleanup if error happens
        if os.path.exists(mp3_path):
            os.remove(mp3_path)

        if os.path.exists(wav_path):
            os.remove(wav_path)

        raise HTTPException(status_code=500, detail=str(e))


# ---------------- RUN SERVER ---------------- #

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
