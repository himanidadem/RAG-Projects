from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

prompt_template=ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant"),
    ("user", "Question: {question}")
])

def generate_response(api_key,engine, user_input, temperature, max_tokens):
    llm=ChatOpenAI(model=engine,api_key=api_key,temperature=temperature,max_tokens=max_tokens)
    outut_parser=StrOutputParser()
    chain=prompt_template|llm|outut_parser
    result=chain.invoke({
        "question": user_input
    })
    st.write(result)

st.title("Q&A chatbot with OpenAI")
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter API Key",type="password")
engine=st.sidebar.selectbox("Select the model",["gpt-4.1-mini-2025-04-14","gpt-4o-mini-2024-07-18"])
temperature=st.sidebar.slider("Temperature",0.0,1.0,0.7)
max_tokens=st.sidebar.slider("Max Tokens",0,1000,250)
user_input=st.text_input("What is your question?")

if user_input and api_key:
    generate_response(api_key,engine,user_input,temperature,max_tokens)
elif user_input:
    st.warning("Please enter the API Key")
else:
    st.warning("Please enter the question")
    
