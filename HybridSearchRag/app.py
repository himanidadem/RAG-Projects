import os
import streamlit as st
from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import PineconeHybridSearchRetriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

load_dotenv()

index_name="hybrid-search-langchain"
encoder_path="bm25_encoder.json"

st.title("Hybrid Search RAG")
st.write("Dense + sparse retrieval on Pinecone. Move alpha to change how the two are blended.")

st.sidebar.header("Keys")
pinecone_key=st.sidebar.text_input("Pinecone API key",type="password") or os.getenv("PINECONE_API_KEY")
groq_key=st.sidebar.text_input("Groq API key",type="password") or os.getenv("GROQ_API_KEY")

st.sidebar.header("Retrieval")
alpha=st.sidebar.slider("alpha",0.0,1.0,0.5,0.05)
st.sidebar.caption("1.0 = dense only (meaning)  ·  0.0 = sparse only (keywords)")
top_k=st.sidebar.slider("chunks to retrieve",1,8,4)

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


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")


@st.cache_resource
def load_encoder():
    return BM25Encoder().load(encoder_path)


@st.cache_resource
def load_index(key):
    return Pinecone(api_key=key).Index(index_name)


if not pinecone_key or not groq_key:
    st.warning("Add your Pinecone and Groq keys in the sidebar (or put them in .env)")
    st.stop()

if not os.path.exists(encoder_path):
    st.error(f"No {encoder_path} found. Run experiment.ipynb through Part 6 first — it builds the index and saves the fitted encoder.")
    st.stop()

retriever=PineconeHybridSearchRetriever(
    embeddings=load_embeddings(),
    sparse_encoder=load_encoder(),
    index=load_index(pinecone_key),
    top_k=top_k,alpha=alpha,namespace="papers"
)

llm=ChatGroq(groq_api_key=groq_key,model_name="llama-3.3-70b-versatile")

user_input=st.text_input("Ask something about the papers")

if user_input:
    chain=create_retrieval_chain(retriever,create_stuff_documents_chain(llm,prompt_template))
    response=chain.invoke({'input':user_input})
    st.write(response['answer'])

    with st.expander(f"Retrieved Chunks (alpha={alpha})"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('-'*10)
