from feature_extraction import extract_features

# Put your audio file name here
audio_file = "voice.mp3"

features = extract_features(audio_file)

print("Features extracted successfully!")
print("Feature vector length:", len(features))
