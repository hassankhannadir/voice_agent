import os, tempfile
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from groq import Groq

load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this later
    allow_methods=["*"],
    allow_headers=["*"],
)

whisper = WhisperModel("tiny", device="cpu", compute_type="int8")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = "You are a friendly voice assistant for a hair and beauty salon website. Help with services, prices, opening hours and bookings. Keep answers short and clear.."

@app.get("/")
def health():
    return {"status": "voice agent running"}

@app.post("/voice")
async def voice(audio: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as f:
        f.write(await audio.read())
        path = f.name

    segments, _ = whisper.transcribe(path)
    text = " ".join(s.text for s in segments).strip()
    os.remove(path)

    if not text:
        return {"text": "", "reply": "Sorry, I didn't catch that."}

    chat = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    return {"text": text, "reply": chat.choices[0].message.content}