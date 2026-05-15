from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import answer_question

app = FastAPI()

#request body model
class Query(BaseModel):
    question: str   

#api route
@app.post("/ask")
def ask_question(query: Query):
    try:
        result = answer_question(query.question)
        return result
    except Exception as exc:
        print(f"Error occurred: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))