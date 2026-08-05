from numpy import place
from langchain_core.runnables import RunnablePassthrough
import json
import boto3

#Data ingestion and Chunking
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#Embedding and Vector Store
from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.vectorstores import FAISS

# Llama Model call
from langchain_aws import ChatBedrock

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st

#Bedrock client
bedrock=boto3.client(service_name='bedrock-runtime',region_name='us-west-2')
embeddings=BedrockEmbeddings(client=bedrock,model_id='amazon.titan-embed-text-v2:0')

def data_ingestion():
    docs=PyPDFDirectoryLoader('research_papers').load()
    splitter=RecursiveCharacterTextSplitter(chunk_size=10000,chunk_overlap=1000)
    return splitter.split_documents(docs)

def vectorize(docs):
    vectordb=FAISS.from_documents(docs,embeddings)
    vectordb.save_local('faiss_index')

#Calling the LLM model
def get_llm(model_id):
    return ChatBedrock(client=bedrock,model=model_id,model_kwargs={"max_tokens":512})

prompt=PromptTemplate.from_template("""
Human: Use the context below to answer the question in at least 250 words
with detailed explanations. If you don't know, say so — don't make it up.
<context>
{context}
</context>

Question:{question}
""")

def get_response(llm,faiss_index,query):
    retriever=faiss_index.as_retriever()
    chain=(
        {"context":retriever,"question":RunnablePassthrough()}|
        prompt|llm|StrOutputParser()
    )
    return chain.invoke(query)


def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using AWS Bedrock")
    user_question=st.text_input("Enter your question")

    with st.sidebar:
        st.title("Update or Create a vector store")
        if st.button("Vector Update"):
            with st.spinner("Processing..."):
                vectorize(data_ingestion())
                st.success("Done")

    if st.button("Llama Output"):
        with st.spinner("Processing..."):
            faiss_index=FAISS.load_local('faiss_index',embeddings,allow_dangerous_deserialization=True)
            st.write(get_response(get_llm('meta.llama3-8b-instruct-v1:0'),faiss_index,user_question))
            st.success('done')


if __name__=="__main__":
    main()


