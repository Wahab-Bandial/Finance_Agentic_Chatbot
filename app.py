from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from chatbot import chat_with_finbot, memory
import uvicorn

# ✅ Initialize FastAPI
app = FastAPI(title="FinBot API", description="AI-powered Global Finance ChatBot", version="1.0")

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Models
class ChatRequest(BaseModel):
    input: str

class ChatResponse(BaseModel):
    response: str
    status: str = "success"

# ✅ Chat Endpoint
@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    try:
        if not request.input.strip():
            raise HTTPException(status_code=400, detail="Input cannot be empty.")
        reply = chat_with_finbot(request.input)
        return ChatResponse(response=reply)
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Error generating response.")

# ✅ Memory Reset Endpoint
@app.get("/reset")
def reset_chat():
    memory.clear()
    return {"status": "success", "message": "Conversation history cleared."}

# ✅ Health check
@app.get("/")
def home():
    return {"status": "running", "bot": "FinBot", "message": "Finance ChatBot API active!"}

if __name__ == "__main__":
    print("🚀 FinBot is running on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
