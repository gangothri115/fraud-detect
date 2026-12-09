import base64

audio_file = "voice.mp3"

with open(audio_file, "rb") as f:
    audio_bytes = f.read()

encoded_audio = base64.b64encode(audio_bytes).decode("utf-8")

# Save Base64 to file
with open("audio_base64.txt", "w") as f:
    f.write(encoded_audio)

print("Base64 saved to audio_base64.txt file")
