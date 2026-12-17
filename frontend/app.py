import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Page config
st.set_page_config(page_title="Financial Document Q&A", layout="wide")

# Helper to format docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Load the RAG pipeline once and cache it so it doesn't reload on every interaction
@st.cache_resource(show_spinner="Initializing AI pipeline (this may take a minute)...")
def init_rag_pipeline():
    load_dotenv()
    
    # Try to get API key from Streamlit secrets (for cloud deployment) 
    # or environment variables (for local dev)
    groq_api_key = None
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    if not groq_api_key:
        groq_api_key = os.getenv("GROQ_API_KEY")
        
    if not groq_api_key:
        st.error("Groq API key not found. Please add it to your secrets or .env file.")
        st.stop()

    # Determine PDF path based on execution location
    # If running locally from root, data/tesla.pdf exists.
    # In Streamlit Cloud, it's also in data/tesla.pdf
    pdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tesla.pdf")
    # Fallback for Streamlit Cloud flat structure if needed
    if not os.path.exists(pdf_path):
        pdf_path = "data/tesla.pdf"
        
    if not os.path.exists(pdf_path):
         st.error(f"Could not find PDF file at {pdf_path}")
         st.stop()

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # Embedding
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Vector Store
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # LLM
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3,
        groq_api_key=groq_api_key
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the provided context:

    <context>
    {context}
    </context>

    Question: {question}
    """)

    # RAG Chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return retriever, rag_chain

# Initialize the pipeline
retriever, rag_chain = init_rag_pipeline()

# UI Layout
st.title("Financial Document Q&A")
st.write("Ask questions about the financial document")

# User input
question = st.text_input("Enter your question here")

# Button
if st.button("Ask AI"):
    if question:
        with st.spinner("Generating answer..."):
            try:
                # Get relevant documents
                docs = retriever.invoke(question)
                sources = [doc.page_content[:300] for doc in docs]
                
                # Get answer
                answer = rag_chain.invoke(question)
            
                st.subheader("Answer:")
                st.write(answer)
                st.subheader("Sources:")
                for source in sources:
                    st.info(source)
            except Exception as e:
                st.error(f"❌ Unexpected error: {str(e)}")
