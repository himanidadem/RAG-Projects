import asyncio
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

app=FastAPI()

prompt_template=ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant"),
    ("user", "Question: {question}")
])

class QueryRequest(BaseModel):
    question:str
    engine:str= "gpt-4o-mini-2024-07-18"
    temperature:float=0.7
    max_tokens:int=250

class QueryResponse(BaseModel):
    answer:str


@app.post("/ask")
def ask(req:QueryRequest)->QueryResponse:
    llm = ChatOpenAI(model=req.engine, temperature=req.temperature, max_tokens=req.max_tokens)
    chain = prompt_template | llm | StrOutputParser()
    result = chain.invoke({"question": req.question})
    return QueryResponse(answer=result)

