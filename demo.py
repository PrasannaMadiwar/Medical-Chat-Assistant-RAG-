from ai_assistant_llm import get_suggestion
import streamlit as st
from fastapi import  HTTPException, FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class Format(BaseModel):
    query: str = Field(description="Enter the query you have regarding your helth")

@app.post("/get_suggestion")
def suggestion(query:Format):
    req = query.query
    return get_suggestion(req)
    
