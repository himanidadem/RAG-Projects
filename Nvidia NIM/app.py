import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
import time
from dotenv import load_dotenv
load_dotenv()



def vectorembedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = NVIDIAEmbeddings()
        st.session_state.loader = PyPDFDirectoryLoader("./us_census")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:30])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
        st.write("Vector Store DB Is Ready")


prompt=ChatPromptTemplate.from_template(
    """
    Answer the question based on the context provided only.
    <context>
    {context}
    </context>
    Questions: {input}
    """
)
client=ChatNVIDIA(model="poolside/laguna-xs-2.1")
user_input=st.text_input("Ask a question")
button=st.button("Document Embedding")

if button:
    vectorembedding()

if user_input:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Document Embedding' first to initialize the vector database.")
    else:
        stuff_chain=create_stuff_documents_chain(client,prompt)
        retriever=st.session_state.vectors.as_retriever()
        retrieval_chain=create_retrieval_chain(retriever,stuff_chain)
        start=time.process_time()
        response=retrieval_chain.invoke({'input':user_input})
        print("Response time :",time.process_time()-start)
        st.write(response['answer'])
        
        with st.expander("Document Similarity Search"):
            for i,doc in enumerate(response['context']):
                st.write(doc.page_content)
                st.write("-"*20)
    
    
