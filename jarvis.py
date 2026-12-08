import asyncio
import av
import numpy as np
import edge_tts
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
SECONDS = 8
MIC = 1
SPEAKERS = 4
VOICE = "en-US-JennyNeural"

print("Loading ears...")
model = WhisperModel("base.en", device="cpu", compute_type="int8")


def listen():
    print("Speak now...")
    audio = sd.rec(SECONDS * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=MIC)
    sd.wait()
    print("Thinking...")
    segments, info = model.transcribe(audio.flatten(), language="en", vad_filter=True)
    return " ".join(segment.text for segment in segments).strip()

def load_voice(path):
    with av.open(path) as container:
        stream = container.streams.audio[0]
        chunks = [frame.to_ndarray() for frame in container.decode(stream)]
        return np.concatenate(chunks, axis=1)[0], stream.rate


def speak(text):
    print("JARVIS:", text)
    asyncio.run(edge_tts.Communicate(text, VOICE).save("reply.mp3"))
    voice, rate = load_voice("reply.mp3",)
    sd.play(voice,rate, device=SPEAKERS)
    sd.wait()


heard = listen()
print("You said:", heard)

if heard:
    speak("You said: " + heard)
else:
    speak("Sorry, I didn't catch that.")