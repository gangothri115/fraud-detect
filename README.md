# 🎙️ AI Voice Fraud Detector

### Detect AI-Generated Voices Using Machine Learning

## 📌 About the Project

**AI Voice Fraud Detector** is a machine learning-based application designed to distinguish between human-generated speech and AI-generated synthetic voices.

With the increasing use of AI voice cloning and synthetic speech technologies, fraudulent audio can be used for impersonation, identity misuse, and voice-based scams.

This project analyses audio signals, extracts important speech characteristics, and uses a trained machine learning model to classify audio as either:

- **HUMAN** – Natural human speech.
- **AI GENERATED** – AI-generated or synthetic speech.

The application provides an interactive interface for audio analysis, visualisation, prediction results, and report generation.

---

## 🎯 Problem Statement

AI-generated voices are becoming increasingly realistic, making it difficult to distinguish synthetic speech from genuine human voices.

This creates potential risks in:
- Voice-based identity impersonation.
- Audio-based fraud.
- Synthetic voice misuse.
- Digital communication security.

There is a need for an automated system that can analyse audio characteristics and identify potentially AI-generated speech.

## 💡 Our Solution

We developed an AI Voice Fraud Detection System that combines audio signal processing and machine learning.

The system extracts acoustic features from uploaded audio files and passes them to a trained Random Forest classification model.

The application then displays:
- Voice classification.
- Prediction confidence score.
- Audio waveform.
- Audio spectrogram.
- Explanation of the prediction.
- Prediction history.
- Downloadable PDF report.

---

## ✨ Key Features

### 1. AI Voice Detection
- Classifies uploaded audio as human or AI-generated.
- Uses a trained Random Forest classifier.
- Provides prediction confidence scores.

### 2. Audio Feature Extraction
Extracts important acoustic characteristics:
- Mel-Frequency Cepstral Coefficients (MFCC).
- Pitch variation.
- Root Mean Square (RMS) energy.
- Zero Crossing Rate (ZCR).

### 3. Audio Visualisation
- Displays audio waveforms.
- Generates spectrogram visualisations.
- Helps users understand audio signal characteristics.

### 4. Confidence Score
- Displays the model's prediction confidence.
- Provides a visual confidence indicator.

### 5. Prediction Explanation
Provides descriptive explanations based on the predicted category.

### 6. Prediction History
- Maintains prediction history during the current Streamlit session.
- Displays classification results and confidence scores.

### 7. PDF Report Generation
- Generates downloadable PDF reports.
- Includes classification, confidence, explanation, and prediction time.

### 8. REST API Integration
Provides a FastAPI endpoint for submitting Base64-encoded MP3 audio and receiving classification results in JSON format.

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Classification Algorithm | Random Forest |
| Audio Processing | Librosa |
| Numerical Processing | NumPy |
| Backend API | FastAPI |
| API Server | Uvicorn |
| Frontend | Streamlit |
| Model Serialization | Joblib |
| Data Processing | Pandas |
| Visualisation | Matplotlib |
| Scientific Computing | SciPy |
| PDF Generation | ReportLab |
| Audio Conversion | FFmpeg |
| Containerisation | Docker |

---

## 🏗️ System Architecture

```text
              USER
                |
                v
        UPLOAD AUDIO FILE
           (WAV / MP3)
                |
                v
        STREAMLIT FRONTEND
                |
                v
         AUDIO PROCESSING
                |
                v
       FEATURE EXTRACTION
                |
        +-------+-------+
        |       |       |
        v       v       v
       MFCC   PITCH   ENERGY
                |
                v
       ZERO CROSSING RATE
                |
                v
       FEATURE COMBINATION
                |
                v
       RANDOM FOREST MODEL
                |
                v
        FRAUD CLASSIFICATION
                |
          +-----+-----+
          |           |
          v           v
       HUMAN      AI GENERATED
          |           |
          +-----+-----+
                |
                v
       CONFIDENCE SCORE
                |
                v
       RESULT VISUALISATION
                |
       +--------+---------+
       |        |         |
       v        v         v
    HISTORY  WAVEFORM   PDF REPORT
             AND
          SPECTROGRAM
```

---

## 📂 Project Structure

```text
fraud-dectect/
│
├── api.py
│
├── app.py
│
├── main.py
│
├── train_model.py
│
├── predict.py
│
├── feature_extraction.py
│
├── encode_audio.py
│
├── waveform.py
│
├── voice_model.pkl
│
├── requirements.txt
│
├── Dockerfile
│
├── start.sh
│
├── .gitignore
│
└── README.md
```

### File Descriptions

| File | Description |
|---|---|
| `app.py` | Streamlit frontend for audio uploading, visualisation, classification and PDF report generation. |
| `api.py` | FastAPI application providing the voice detection REST endpoint. |
| `feature_extraction.py` | Extracts MFCC, pitch, RMS energy and Zero Crossing Rate features. |
| `train_model.py` | Trains the Random Forest classification model using labelled audio samples. |
| `predict.py` | Performs standalone audio classification using the trained model. |
| `voice_model.pkl` | Serialized trained machine learning model. |
| `encode_audio.py` | Audio encoding utility. |
| `waveform.py` | Audio waveform-related utility. |
| `requirements.txt` | Python dependency list. |
| `Dockerfile` | Docker configuration for application deployment. |
| `start.sh` | Application startup script. |
| `main.py` | Additional application entry point. |

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python 3.10 or later.
- pip.
- FFmpeg.
- Git.

### Step 1: Clone the Repository

```bash
git clone https://github.com/gangothri115/fraud-detect.git
```

### Step 2: Navigate to the Project

```bash
cd fraud-dectect
```

Use the actual folder name created when cloning your repository.

### Step 3: Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Install FFmpeg

For Ubuntu:

```bash
sudo apt update
sudo apt install ffmpeg -y
```

Verify installation:

```bash
ffmpeg -version
```

---

## 🚀 Running the Application

### Option 1: Run the Streamlit Frontend

From the project directory:

```bash
streamlit run app.py
```

Open the URL displayed in your terminal, usually:

```text
http://localhost:8501
```

### Option 2: Run the FastAPI Backend

Open another terminal, activate the virtual environment and navigate to the project directory.

Run:

```bash
python api.py
```

The API starts on:

```text
http://localhost:8000
```

### API Endpoint

**POST**

```text
/api/voice-detection
```

The endpoint expects a JSON request containing:

```json
{
    "audioBase64": "BASE64_ENCODED_AUDIO",
    "language": "English",
    "audioFormat": "mp3"
}
```

It also requires an `x-api-key` HTTP header.

Only MP3 format is accepted by this API endpoint.

### Example Response

```json
{
    "status": "success",
    "language": "English",
    "classification": "AI_GENERATED",
    "confidenceScore": 0.94,
    "explanation": "Unnatural pitch consistency and robotic speech patterns detected",
    "explainability": {
        "pitch_variation": "Low (AI-like)",
        "spectral_pattern": "Over-smooth",
        "energy_fluctuation": "Unnatural consistency"
    }
}
```

The response above illustrates the API response structure.

---

## 🧠 Machine Learning Workflow

### Step 1: Audio Dataset Preparation

The training script expects labelled audio samples organised into two directories:

```text
dataset/
│
├── ai/
│   ├── ai_sample_1.mp3
│   ├── ai_sample_2.wav
│   └── ...
│
└── human/
    ├── human_sample_1.mp3
    ├── human_sample_2.wav
    └── ...
```

The dataset directory is required for training and is not included in the repository's published file listing.

### Step 2: Feature Extraction

The system extracts four categories of audio features:

**MFCC (13 features)**

Captures important characteristics of the audio's spectral envelope.

**Pitch**

Measures average pitch information from the audio signal.

**RMS Energy**

Represents the average signal energy.

**Zero Crossing Rate**

Measures how frequently the audio waveform changes sign.

The resulting feature vector contains 16 values.

### Step 3: Model Training

The project uses a Random Forest Classifier.

The training script:
- Loads AI-generated audio samples.
- Loads human speech samples.
- Extracts audio features.
- Assigns labels to both categories.
- Splits the dataset into training and testing sets.
- Trains a Random Forest model.

The configured model uses 150 decision trees.

### Step 4: Model Prediction

The extracted audio features are passed to the trained model.

The model predicts:
- `1` – AI-generated voice.
- `0` – Human voice.

The application also obtains prediction probabilities and displays the highest probability as its confidence score.

---

## 🐳 Docker Deployment

The repository includes a Dockerfile configured with Python 3.10 and FFmpeg.

Build the Docker image:

```bash
docker build -t ai-voice-fraud-detector .
```

Run the container:

```bash
docker run -p 7860:7860 ai-voice-fraud-detector
```

The container exposes port `7860` for the Streamlit application.

---

## 🔐 Security Considerations

Before deploying the application publicly:

- Store API keys in environment variables.
- Never expose API credentials in source code.
- Validate uploaded audio files.
- Limit uploaded file sizes.
- Handle temporary audio files securely.
- Use HTTPS for public API deployment.
- Implement appropriate API authentication and rate limiting.

---

## ⚠️ Current Limitations

1. The system depends on the quality and diversity of the training dataset.
2. Prediction confidence is not necessarily equivalent to real-world detection accuracy.
3. The model uses a limited set of acoustic features.
4. The current API accepts MP3 audio only.
5. The training dataset must be provided separately.
6. Language identification is not independently implemented in the current Streamlit prediction pipeline.

---

## 🚀 Future Enhancements

- Advanced deep learning-based voice detection.
- Improved detection of cloned and manipulated voices.
- Larger and more diverse audio datasets.
- Enhanced audio feature extraction.
- Multilingual voice detection.
- Improved model explainability.
- Real-time audio analysis.
- Advanced API security.
- Cloud deployment and monitoring.

---

## 👥 Team

**Project:** AI Voice Fraud Detector

**Team:** Flow Bits

Developed collaboratively as an AI-based voice authenticity detection project.

---

## 📄 License

The source repository specifies the Apache License 2.0.

---

## ❤️ Acknowledgements

- Python and Scikit-learn for machine learning.
- Librosa for audio signal processing.
- FastAPI for backend API development.
- Streamlit for the interactive application.
- Matplotlib for audio visualisation.
- ReportLab for PDF generation.

---

**AI Voice Fraud Detector – Making Digital Audio More Trustworthy.**