# 05_vector_store.py

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv()

# ========================
# 1. Sample Document
# ========================
text = """
TechVision Solutions Meerut mein located hai. 
Founder Rajendra Singh hai. 
Company mainly Laravel aur React pe kaam karti hai. 
Employees ko 22 paid leaves milte hain har saal. 
Company ka main product Pharma Management System hai.
"""

docs = [Document(page_content=text, metadata={"source": "company_info.txt"})]

# ========================
# 2. Splitting
# ========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, 
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print(f"Total Chunks: {len(chunks)}\n")

# ========================
# 3. Embeddings Model
# ========================
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ========================
# 4. Vector Store Bana Rahe Hain (Chroma)
# ========================
vectorstore = Chroma.from_documents(
    documents=chunks, 
    embedding=embedding_model,
    collection_name="smartdoc_collection"   # Yeh naam hum de rahe hain
)

print("✅ Vector Store Successfully Created!")
print(f"Total Vectors Stored: {vectorstore._collection.count()}")