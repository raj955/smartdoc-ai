# 🤖 SmartDoc AI - Intelligent Document Assistant

**RAG-based PDF Question Answering System** | Built with LangChain + Groq + FastAPI

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1F8A70?style=for-the-badge&logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-00A3FF?style=for-the-badge&logo=groq&logoColor=white)

---

## ✨ Features

- Upload PDF and ask questions in natural language (Hindi/English)
- Retrieval Augmented Generation (RAG) for accurate & contextual answers
- Conversational Memory (AI chat history yaad rakhta hai)
- Beautiful, responsive web interface with loading animation
- Fast inference using Groq (Llama 3.3)
- Local deployment (data private rahta hai)

---

## 🛠 Tech Stack

- **Backend**: FastAPI
- **AI Framework**: LangChain
- **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)
- **LLM**: Groq (`llama-3.3-70b-versatile`)
- **Document Processing**: PyPDFLoader + RecursiveCharacterTextSplitter
- **Vector Store**: Chroma
- **Frontend**: HTML, CSS, JavaScript

---

## 🚀 How to Run

### 1. Clone the Project
```bash
git clone https://github.com/yourusername/smartdoc-ai.git
cd smartdoc-ai


2. Create Virtual Environment
Bashpython -m venv venv
venv\Scripts\activate
3. Install Dependencies
Bashpip install -r requirements.txt
4. Add Groq API Key
Create .env file in root folder:
envGROQ_API_KEY=gsk_your_actual_key_here
5. Run the Application
Bashpython src\main.py
Open browser and go to: http://127.0.0.1:8000