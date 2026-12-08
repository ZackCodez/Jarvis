import sounddevice as sd
from faster_whisper  import WhisperModel

SAMPLE_RATE = 16000
SECONDS = 8
MIC = 1

print("Loading ears...")
model = WhisperModel("base.en", device="cpu", compute_type="int8")

print("Speak now...")
audio = sd.rec(SECONDS * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=MIC)
sd.wait()

print("Thinking...")
segments, info = model.transcribe(audio.flatten(), language="en", vad_filter=True)
text = " ".join(segment.text for segment in segments).strip()

print("You said:", text)
