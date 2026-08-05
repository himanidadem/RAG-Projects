from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import streamlit as st
import boto3

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import ChatBedrock,BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

bedrock=boto3.client(service_name='bedrock-runtime',region_name='us-west-2')
bedrock_embedding=BedrockEmbeddings(client=bedrock,model_id='amazon.titan-embed-text-v2:0')

def data_ingestion():
    docs=PyPDFDirectoryLoader('research_papers').load()
    splitter=RecursiveCharacterTextSplitter(chunk_size=10000,chunk_overlap=1000)
    return splitter.split_documents(docs)

def vectorizer(docs):
    vectordb=FAISS.from_documents(docs,bedrock_embedding)
    vectordb.save_local('faiss_index_copy')

def get_llm(model_id):
    return ChatBedrock(client=bedrock,model=model_id,model_kwargs={"max_tokens":512})

prompt=PromptTemplate.from_template(
    """
Human: Use the context below to answer the question in at least 250 words
with detailed explanations. If you don't know, say so — don't make it up.
<context>
{context}
</context>

Question:{question}
"""
)

def get_response(llm,query,faiss_index):
    retriever=faiss_index.as_retriever()
    chain=(
        {"context":retriever,"question":RunnablePassthrough()}|
        prompt|llm|StrOutputParser()
    )
    return chain.invoke(query)

def main():
    st.set_page_config("Document RAG")
    st.title("Document Q&A RAG with AWS Bedrock")
    user_input=st.text_input("Enter your question")

    with st.sidebar:
        if st.button("Create or update vectorstore"):
            with st.spinner("Processing"):
                vectorizer(data_ingestion())
                st.success("Done!")

    
    if st.button("Llama output") and user_input:
        with st.spinner("Processing"):
            faiss_index=FAISS.load_local('faiss_index_copy',bedrock_embedding,allow_dangerous_deserialization=True)
            response=get_response(get_llm("meta.llama3-8b-instruct-v1:0"),user_input,faiss_index)
            st.write(response)

if __name__=="__main__":
    main()



