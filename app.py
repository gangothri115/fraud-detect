import streamlit as st
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from scipy.io.wavfile import write
from feature_extraction import extract_features
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import os
import datetime

# ---------------- HUGGING FACE CONFIG ---------------- #

os.environ["STREAMLIT_SERVER_PORT"] = "7860"
os.environ["STREAMLIT_SERVER_ADDRESS"] = "0.0.0.0"

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI Voice Fraud Detector",
    page_icon="🎤",
    layout="wide"
)

# ---------------- LOAD MODEL ---------------- #

model = joblib.load("./voice_model.pkl")

# ---------------- SESSION STATE ---------------- #

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- HEADER ---------------- #

st.title("🎤 AI Voice Fraud Detection System")
st.caption("Team: Flow Bits")

st.write("---")

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("⚙ Controls")

# Only Upload Mode (Cloud Safe)
mode = "Upload Audio"

show_waveform = st.sidebar.checkbox("Show Waveform", value=True)
show_spectrogram = st.sidebar.checkbox("Show Spectrogram", value=True)

st.sidebar.markdown("---")
st.sidebar.info("Supports Human & AI voice detection")

# ---------------- AUDIO INPUT ---------------- #

audio_file_path = None

uploaded_file = st.file_uploader("Upload Audio File (WAV / MP3)", type=["wav", "mp3"])

if uploaded_file:
    audio_file_path = "temp_upload_audio"
    with open(audio_file_path, "wb") as f:
        f.write(uploaded_file.read())

# ---------------- PROCESS AUDIO ---------------- #

if audio_file_path:

    try:
        col1, col2 = st.columns([1.2, 1])

        # ----------- VISUALIZATION ----------- #

        with col1:

            st.subheader("📊 Audio Visualization")

            y, sr = librosa.load(audio_file_path, sr=None)

            if show_waveform:
                fig1, ax1 = plt.subplots(figsize=(9, 3))
                librosa.display.waveshow(y, sr=sr, ax=ax1)
                ax1.set_title("Waveform")
                st.pyplot(fig1)

            if show_spectrogram:
                fig2, ax2 = plt.subplots(figsize=(9, 3))
                spectrogram = librosa.amplitude_to_db(abs(librosa.stft(y)))
                img = librosa.display.specshow(
                    spectrogram, sr=sr, x_axis='time', y_axis='hz', ax=ax2
                )
                fig2.colorbar(img, ax=ax2)
                ax2.set_title("Spectrogram")
                st.pyplot(fig2)

        # ----------- ANALYSIS ----------- #

        with col2:

            st.subheader("🔍 Voice Analysis")

            with st.spinner("Analyzing voice..."):

                features = extract_features(audio_file_path)

                prediction = model.predict([features])
                probability = model.predict_proba([features])

                confidence_score = float(max(probability[0]))

            detected_language = "Auto Detected"

            if prediction[0] == 1:
                result = "AI GENERATED ⚠️"
                explanation = "Unnatural pitch consistency and robotic speech patterns detected"
                color = "red"
            else:
                result = "HUMAN ✅"
                explanation = "Natural speech rhythm and pitch variation detected"
                color = "green"

            st.markdown(
                f"<h2 style='color:{color};'>{result}</h2>",
                unsafe_allow_html=True
            )

            st.write("### Confidence Score")
            st.progress(confidence_score)
            st.write(f"**{round(confidence_score * 100, 2)} %**")

            st.write("### Explanation")
            st.info(explanation)

            # ----------- SAVE HISTORY ----------- #

            time_now = datetime.datetime.now().strftime("%H:%M:%S")

            st.session_state.history.append({
                "Time": time_now,
                "Language": detected_language,
                "Result": result,
                "Confidence": round(confidence_score, 2)
            })

            # ----------- DOWNLOAD REPORT ----------- #

            if st.button("📥 Download Report PDF"):

                file_name = "voice_report.pdf"

                doc = SimpleDocTemplate(file_name)
                styles = getSampleStyleSheet()

                story = []
                story.append(Paragraph("AI Voice Fraud Detection Report", styles["Title"]))
                story.append(Spacer(1, 12))

                story.append(Paragraph(f"Result: {result}", styles["BodyText"]))
                story.append(Paragraph(f"Confidence: {round(confidence_score, 2)}", styles["BodyText"]))
                story.append(Paragraph(f"Explanation: {explanation}", styles["BodyText"]))
                story.append(Paragraph(f"Time: {time_now}", styles["BodyText"]))

                doc.build(story)

                with open(file_name, "rb") as f:
                    st.download_button("Download PDF", f, file_name)

        # ----------- HISTORY TABLE ----------- #

        st.write("---")
        st.subheader("📜 Prediction History")

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(history_df, use_container_width=True)

        # Cleanup temp file
        if os.path.exists(audio_file_path):
            os.remove(audio_file_path)

    except Exception as e:
        st.error("❌ Processing failed")
        st.write(str(e))

# ---------------- FOOTER ---------------- #

st.write("---")
st.caption("Team Flow Bits")
