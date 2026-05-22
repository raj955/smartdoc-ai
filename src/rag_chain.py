# src/rag_chain.py - Super Simple & Working Version

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv(override=True)

chunks = []

def load_pdf(file_path):
    global chunks
    try:
        print(f"📄 Loading PDF: {file_path}")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        
        print(f"✅ PDF Loaded! Total Chunks: {len(chunks)}")
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False

# Default
if not chunks:
    chunks = [Document(page_content="Rajendra Singh Panu is a Full Stack Developer with 7 years experience in Laravel, React, Python, AI, RAG etc.")]

llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the question using the information from the resume context given below. "
               "Give direct answers. If not found, say 'Mujhe is baare mein resume mein information nahi mili.'"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "Context: {context}\n\nQuestion: {question}")
])

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def get_context_and_question(input_data):
    question = input_data["question"]
    context = format_docs(chunks)
    return {"context": context, "question": question, "chat_history": input_data.get("chat_history", [])}

rag_chain = (
    get_context_and_question
    | prompt
    | llm
    | StrOutputParser()
)

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)

def get_rag_chain():
    return conversational_rag_chain

def load_new_pdf(file_path):
    return load_pdf(file_path)