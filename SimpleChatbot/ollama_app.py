from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

prompt_template=ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant"),
    ("user", "Question: {question}")
])

def generate_response(engine, user_input, temperature, max_tokens):
    llm=Ollama(model=engine,temperature=temperature,num_predict=max_tokens)
    outut_parser=StrOutputParser()
    chain=prompt_template|llm|outut_parser
    result=chain.invoke({
        "question": user_input
    })
    st.write(result)

st.title("Q&A chatbot with OpenAI")
st.sidebar.title("Settings")
engine=st.sidebar.selectbox("Select the model",["llama3.2:latest"])
temperature=st.sidebar.slider("Temperature",0.0,1.0,0.7)
max_tokens=st.sidebar.slider("Max Tokens",0,1000,250)
user_input=st.text_input("What is your question?")

if user_input :
    generate_response(engine,user_input,temperature,max_tokens)
elif user_input:
    st.warning("Please enter the API Key")
else:
    st.warning("Please enter the question")
    
