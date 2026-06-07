from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
import time


load_dotenv()

prompt_template=ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate respone based on the question
    <context>
    {context}
    <context>
    Question:{input}

    """
    )

llm=ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"),model_name="meta-llama/llama-4-scout-17b-16e-instruct")

def create_vector_embeddings():
    if "vectordb" not in st.session_state:
        st.session_state.loader=PyPDFDirectoryLoader("research_papers")
        st.session_state.docs=st.session_state.loader.load()
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=50)
        st.session_state.chunks=st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.embedding=OpenAIEmbeddings(model="text-embedding-3-small")
        st.session_state.vectordb=FAISS.from_documents(st.session_state.chunks,st.session_state.embedding)
        

st.title("Simple RAG with Groq and OpenAI embeddings ")

if st.button("Embedd Documents"):
    create_vector_embeddings()
    st.write("Vector DB is ready!!")

user_input=st.text_input("Enter your query")

if user_input:
    if "vectordb" not in st.session_state:
        st.warning("Please Vectorize your documents first")
    #create chain
    doc_chain=create_stuff_documents_chain(llm,prompt_template)
    retriever=st.session_state.vectordb.as_retriever()
    retriever_chain=create_retrieval_chain(retriever,doc_chain)
    # start=time.perf_counter()
    response=retriever_chain.invoke({
        'input':user_input
    })
    # st.write("Wait time {start}")
    st.write(response['answer'])

    with st.expander("Retrieved Chunks"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('-'*10)








