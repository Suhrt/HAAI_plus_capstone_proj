import os
import uuid
import spacy
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from typing import Annotated, Dict
from processor import ConversationalMedicalAgent


# --- FastAPI App ---
app = FastAPI(title="Advanced Medical Assistant")

# Ensure directories exist
for d in ["data/text_files", "data/image_files", "data/audio_files", "data/csv_files"]:
    os.makedirs(d, exist_ok=True)

sessions: Dict[str, ConversationalMedicalAgent] = {}


def get_or_create_session(session_id: str) -> ConversationalMedicalAgent:
    if session_id not in sessions:
        sessions[session_id] = ConversationalMedicalAgent()
    return sessions[session_id]


@app.post("/session/create")
async def create_session():
    session_id = str(uuid.uuid4())
    get_or_create_session(session_id)
    return {"session_id": session_id}


@app.post("/upload_context")
async def upload_context(
    session_id: Annotated[str, Form()],
    text_file: UploadFile = File(None),
    image_file: UploadFile = File(None),
    audio_file: UploadFile = File(None),
    csv_file: UploadFile = File(None)
):
    session = get_or_create_session(session_id)
    responses = {}

    upload_targets = {
        "text_file": ("data/text_files", session.add_text_document),
        "image_file": ("data/image_files", session.set_current_image),
        "audio_file": ("data/audio_files", session.ingest_audio_document),
        "csv_file": ("data/csv_files", session.set_current_dataframe),
    }

    for file_var, (folder, handler) in upload_targets.items():
        file_obj = locals()[file_var]
        if file_obj:
            file_path = os.path.join(folder, file_obj.filename)
            with open(file_path, "wb") as f:
                f.write(await file_obj.read())
            responses[file_var] = handler(file_path)

    if not responses:
        raise HTTPException(status_code=400, detail="No file was uploaded.")

    return responses


@app.post("/query")
async def query_assistant(
    session_id: Annotated[str, Form()],
    query: Annotated[str, Form()]
):
    session = get_or_create_session(session_id)
    return session.invoke(query)

app.mount("/", StaticFiles(directory="./frontend/build", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app)
