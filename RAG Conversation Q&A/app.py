from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.documents.base import Blob
from langchain_community.document_loaders.parsers import PyPDFParser
from dotenv import load_dotenv
import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever

load_dotenv()

st.title("Conversational RAG with pdf uploads and Chatbot History")
groq_api_key=st.text_input("Enter your groq API Key",type="password")


def create_vectordb(pdf):
    if "vectordb" not in st.session_state:
        #wrap in memory bytes
        blob=Blob.from_data(pdf.getvalue())
        docs=PyPDFParser().parse(blob)
        splitter=RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=50)
        chunks=splitter.split_documents(docs)
        embedding=HuggingFaceEmbeddings(model="BAAI/bge-small-en-v1.5")
        st.session_state.vectordb=FAISS.from_documents(chunks,embedding)



if groq_api_key:
    #create a default session ID for the user
    session_id=st.text_input(label="Session Id",value="default_session")
    if "sessions" not in st.session_state:
        st.session_state.sessions={}

    #PDF uplaod interface
    pdf=st.file_uploader(label="Choose PDF Files",accept_multiple_files=False, type="pdf")
    if pdf:
        #get the Embedding Done
        create_vectordb(pdf)
        st.write("Embedding done")

        #creating the RAG chain
        qa_prompt=ChatPromptTemplate.from_messages([
            ('system','Answer the questions based on the given context {context}'),
            MessagesPlaceholder(variable_name="chat_history"),
            ('human','{input}')
        ])
        llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct",api_key=groq_api_key)

        contextualize_q_prompt=ChatPromptTemplate.from_messages([
            ('system',"""
            Given a chat history and the latest user question which might reference context in the chat history,
            formulate a standalone question which can be understood without the chat history.
            Do not answer the question, just reformulate it if needed and otherwise return it as is.
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ('human','{input}')
        ])

        #get the chat history based on the session ID 
        def get_session_history(session_id:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.sessions:
                st.session_state.sessions[session_id]=ChatMessageHistory()
            return st.session_state.sessions[session_id]
        
        #create a retriever
        retriever=st.session_state.vectordb.as_retriever()
        history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)
        qa_chain=create_stuff_documents_chain(llm,qa_prompt)
        rag_chain=create_retrieval_chain(history_aware_retriever,qa_chain)
        with_message_history=RunnableWithMessageHistory(rag_chain,get_session_history,input_messages_key="input",output_messages_key="answer",history_messages_key="chat_history")

        #take the user input
        user_input=st.text_input("Enter your question")


        response=with_message_history.invoke({
            'input':user_input},
            config={'configurable':{'session_id':session_id}})
        st.write(response['answer'])

        st.write("chat history:",get_session_history(session_id).messages)
        st.write("Sessions:",st.session_state.sessions)


