import streamlit as st
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from dotenv import load_dotenv

load_dotenv()

# --- Tools the agent can choose from ---
arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200))
wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200))
search = DuckDuckGoSearchRun(name="Search")

st.title("🔎 LangChain - Chat with search")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")

# --- Chat history (survives Streamlit reruns) ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a chatbot who can search the web. How can I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# --- Handle a new user message ---
if prompt := st.chat_input(placeholder="What is machine learning?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    if not api_key:
        st.info("Please add your Groq API key in the sidebar to continue.")
        st.stop()

    llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", api_key=api_key)
    tools = [search, wiki]

    agent = create_agent(model=llm, tools=tools)

    with st.chat_message("assistant"):
        steps_box = st.container()
        answer = ""

        # Stream the agent's steps so you can SEE what it's doing live
        # (the modern replacement for StreamlitCallbackHandler's "thoughts")
        for chunk in agent.stream({"messages": st.session_state.messages}, stream_mode="updates"):
            print(chunk)
            for node_update in chunk.values():
                for m in node_update.get("messages", []):
                    if getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            steps_box.write(f"🔧 Calling **{tc['name']}** → `{tc['args']}`")
                    elif m.type == "tool":
                        steps_box.write(f"📄 Got a result from **{m.name}**")
                    elif m.type == "ai" and m.content:
                        answer = m.content

        st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})