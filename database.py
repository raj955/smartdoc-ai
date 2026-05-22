# 06_inspect_vectorstore.py

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Store ko permanent folder mein load/create kar rahe hain
vectorstore = Chroma(
    collection_name="smartdoc_collection",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"   # ← Yeh important hai
)

print("✅ Vector Store Loaded!\n")
print(f"Total Vectors Stored: {vectorstore._collection.count()}")

# Agar vectors 0 hain toh pehle wala data recreate karte hain
if vectorstore._collection.count() == 0:
    print("⚠️  No data found. Recreating sample data...\n")
    
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text = """
    TechVision Solutions Meerut mein located hai. 
    Founder Rajendra Singh hai. 
    Company mainly Laravel aur React pe kaam karti hai. 
    Employees ko 22 paid leaves milte hain har saal. 
    Company ka main product Pharma Management System hai.
    """

    docs = [Document(page_content=text)]
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="smartdoc_collection",
        persist_directory="./chroma_db"
    )
    
    print("✅ Sample Data Added!")
    print(f"Total Vectors Stored: {vectorstore._collection.count()}")