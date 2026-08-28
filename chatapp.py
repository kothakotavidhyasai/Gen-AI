import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import time
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Embedding model name — used for both indexing and querying, must match
EMBEDDING_MODEL = "gemini-embedding-2-preview"

# Free tier allows 100 embed_content requests/minute. Keep batches small
# and pause between them so we never hit that ceiling.
EMBED_BATCH_SIZE = 20
EMBED_BATCH_PAUSE_SECONDS = 15

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)

def _embed_with_retry(embeddings, batch, max_retries=5):
    """Call embed_documents with exponential backoff on 429 RESOURCE_EXHAUSTED."""
    delay = 20
    for attempt in range(max_retries):
        try:
            return embeddings.embed_documents(batch)
        except ResourceExhausted:
            if attempt == max_retries - 1:
                raise
            st.info(f"Rate limit hit, waiting {delay}s before retrying...")
            time.sleep(delay)
            delay *= 2  # back off further each retry

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    vector_store = None
    total_batches = (len(text_chunks) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
    progress = st.progress(0.0, text="Embedding chunks...")

    for i in range(0, len(text_chunks), EMBED_BATCH_SIZE):
        batch = text_chunks[i : i + EMBED_BATCH_SIZE]
        vectors = _embed_with_retry(embeddings, batch)

        # Build/extend the FAISS index using precomputed vectors so we
        # don't re-embed the same text twice.
        text_vector_pairs = list(zip(batch, vectors))
        if vector_store is None:
            vector_store = FAISS.from_embeddings(text_vector_pairs, embedding=embeddings)
        else:
            vector_store.add_embeddings(text_vector_pairs)

        batch_num = i // EMBED_BATCH_SIZE + 1
        progress.progress(batch_num / total_batches, text=f"Embedded batch {batch_num}/{total_batches}")

        # Pause between batches (skip after the very last one) to stay under quota.
        if i + EMBED_BATCH_SIZE < len(text_chunks):
            time.sleep(EMBED_BATCH_PAUSE_SECONDS)

    progress.empty()
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template = """
    Answer the question IN SIMPLE TERMS . If the answer is not in
    the provided context just say, "The answer is not available in the context", don't provide a wrong answer.\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    # Modern LCEL approach (Replaces load_qa_chain)
    chain = create_stuff_documents_chain(llm=model, prompt=prompt)
    return chain

def user_input(user_question):
    if not os.path.exists("faiss_index"):
        st.warning("Vector database index not found. Please upload PDF files and click 'Submit & Process' first.")
        return
        
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    
    # The modern chain uses "context" instead of "input_documents"
    response = chain.invoke(
        {"context": docs, "question": user_question}
    )
    
    st.write("Reply: ", response)

def main():
    st.set_page_config("Multi PDF Chatbot", page_icon=":scroll:")
    st.header("Multi-PDF's 📚 - Chat Agent 🤖 ")

    user_question = st.text_input("Ask a Question from the PDF Files uploaded .. ✍️📝")

    if user_question:
        user_input(user_question)

    with st.sidebar:
        robot_img_path = "img/Robot.jpg"
        if os.path.exists(robot_img_path):
            st.image(robot_img_path)
        st.write("---")
        
        st.title("📁 PDF File's Section")
        pdf_docs = st.file_uploader("Upload your PDF Files & \n Click on the Submit & Process Button ", accept_multiple_files=True)
        if st.button("Submit & Process"):
            if not pdf_docs:
                st.error("Please upload at least one PDF file first.")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    if not raw_text.strip():
                        st.error("No text could be extracted. Please check the file contents.")
                    else:
                        text_chunks = get_text_chunks(raw_text)
                        get_vector_store(text_chunks)
                        st.success("Processing complete! Vector store created successfully.")
        
        st.write("---")
        gkj_img_path = "img/gkj.jpg"
        if os.path.exists(gkj_img_path):
            st.image(gkj_img_path)
        st.write("AI App created by @ KVS")

if __name__ == "__main__":
    main()