## Summarize Youtube and Url content 

from aiohttp import client_exceptions
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from IPython.core import guarded_eval
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import streamlit as st
load_dotenv()
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
import validators



#configure streamlit app
st.set_page_config(page_title="Text Summarization",page_icon="🦜")

st.title("🦜 Text Summarization")
st.subheader("Summarize Youtube and Url content")

groq_api_key=st.sidebar.text_input("Groq API Key")

generic_url=st.text_input(label="Enter Youtube or a Website Url",label_visibility="collapsed")


summarize_button=st.button("Summarize")

if summarize_button:
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please enter the Groq and the URL")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL")
    else:
        llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct",api_key=groq_api_key)
        prompt=ChatPromptTemplate.from_messages([
            ('system','You are an expert AI Assistant'),
            ('human','Summarize this content <context> {context} </context> with your best ability')
        ])
        chain=create_stuff_documents_chain(llm,prompt)
        try:
            # Load the content 
            with st.spinner("loading the content"):
                if "youtube.com" in generic_url:
                    docs=YoutubeLoader.from_youtube_url(generic_url).load()
                else:
                    docs=UnstructuredURLLoader(urls=[generic_url],ssl_verify=True,
                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"}).load()  
                #chunks=RecursiveCharacterTextSplitter(chunk_size=2000,chunk_ovelap=50).split_documents(docs)
                response=chain.invoke({'context':docs})
                st.write(response)
        except Exception as e:
            st.error(e)
        