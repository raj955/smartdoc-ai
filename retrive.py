# 09_rag_with_memory.py

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

# ========================
# Vector Store + Retriever
# ========================
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="smartdoc_collection",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ========================
# LLM
# ========================
llm = ChatGroq(model="llama-3.3-70b-versatile")

# ========================
# Prompt
# ========================
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant for TechVision Solutions company. 
Answer questions based only on the given context. 
If the user says 'my company', assume it means TechVision Solutions.
If the answer is not in the context, say 'Mujhe is baare mein abhi information nahi hai.'"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{question}")
])

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

# Input Preparation
def get_context_and_question(input_data):
    question = input_data["question"]
    context = format_docs(retriever.invoke(question))
    return {
        "context": context, 
        "question": question, 
        "chat_history": input_data.get("chat_history", [])
    }

# RAG Chain
rag_chain = (
    get_context_and_question
    | prompt
    | llm
    | StrOutputParser()
)

# ========================
# Memory Setup
# ========================
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)

print("🎉 Improved RAG with Memory Ready!\n")

while True:
    question = input("Tum: ")
    if question.lower() in ["quit", "exit", "band karo"]:
        print("Alvida! 👋")
        break
    
    answer = conversational_rag.invoke(
        {"question": question},
        config={"configurable": {"session_id": "rajendra"}}
    )
    print(f"AI: {answer}\n")