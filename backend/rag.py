import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Load the PDF document
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pdf_path = os.path.join(project_root, "data", "tesla.pdf")
loader = PyPDFLoader(pdf_path)
documents = loader.load()
print("Document loaded successfully.")

# Chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print("Chunks created", len(chunks))

# Embedding
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embeddings created successfully.")

# Vector Store
vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vector store created successfully.")

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    groq_api_key=GROQ_API_KEY
)
print("LLM initialized successfully.")

# Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the provided context:

<context>
{context}
</context>

Question: {question}
""")

# Helper to format docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# RAG Chain (pure LCEL)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("RAG Chain created successfully.")

# Function to answer questions
def answer_question(question):
    docs = retriever.invoke(question)
    sources = [doc.page_content[:300] for doc in docs]
    answer = rag_chain.invoke(question)
    return {
        "answer": answer,
        "sources": sources
    }