from fastapi import FastAPI
from pydantic import BaseModel
import asyncio

app=FastAPI()

@app.get("/")
def root():
    return{"message":"Hello API!"}


@app.get("/hello/{username}")
def greeting(username:str):
    return {"message":f"Hello {username}"}

@app.get("/search")
def search(grade:int,section:str="A"):
    return {"Grade":grade,"Section":section}

class Validator(BaseModel):
    math:int
    sports:str
    yoga:str|None=None
    NCC:str|None=None

@app.post("/echo")
def echoResponse(validatorObj: Validator):
    return validatorObj

@app.get("/slow")
async def slow():
    await asyncio.sleep(10)
    return {"message":"done waiting"}