# app/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os

from predict_words import WordHMMRecognizer  # ✅ Import your word recognizer

app = FastAPI()

app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Load once at startup
recognizer = WordHMMRecognizer()


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <link rel="stylesheet" href="/static/style.css">
        <title>Lip Reading - ML Project</title>
    </head>
    <body>
        <h1>🎥 Lip Reading from Silent Video</h1>
        <form action="/predict" enctype="multipart/form-data" method="post">
            <input name="file" type="file" accept="video/*">
            <input type="submit" value="Predict Word">
        </form>
    </body>
    </html>
    """


from fastapi.responses import PlainTextResponse

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        words = recognizer.predict_sentence(temp_path, segments=6)
        sentence = " ".join(words)
        return HTMLResponse(f"<h2>Predicted Sentence:</h2><h3>{sentence}</h3>")

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print("❌ Internal error:\n", tb)
        return PlainTextResponse(f"Server error:\n{tb}", status_code=500)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
