import librosa
import librosa.display
import matplotlib.pyplot as plt

audio_file = "voice.mp3"

y, sr = librosa.load(audio_file)

plt.figure(figsize=(10, 4))
librosa.display.waveshow(y, sr=sr)
plt.title("Audio Waveform Visualization")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()
