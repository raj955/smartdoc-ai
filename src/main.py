# src/main.py - Fixed Version

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
from rag_chain import get_rag_chain, load_new_pdf

app = FastAPI(title="SmartDoc AI")

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Upload PDF
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        os.makedirs("data", exist_ok=True)
        file_path = f"data/{file.filename}"
        
        with open(file_path, "wb") as f:
            f.write(await file.read())
        
        load_new_pdf(file_path)
        return {"status": "success", "message": f"PDF '{file.filename}' loaded successfully!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# Ask Question - FIXED
@app.post("/ask")
async def ask_question(data: dict):
    try:
        question = data.get("question")
        if not question:
            return {"answer": "Please ask a question."}

        chain = get_rag_chain()
        answer = chain.invoke(
            {"question": question},
            config={"configurable": {"session_id": "web_user"}}
        )
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    print("🚀 SmartDoc AI Web Server Running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)