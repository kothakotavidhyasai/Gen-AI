import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# Load environment variables (LangChain automatically finds GOOGLE_API_KEY from the .env file!)
load_dotenv()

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

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. Make sure to provide all the details. If the answer is not in
    the provided context just say, "The answer is not available in the context", don't provide a wrong answer.\n\n
    
    Previous Conversation:
    {chat_history}
    
    Context:\n {context}\n
    Question: \n{question}\n

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["chat_history", "context", "question"])
    
    # Pure LCEL: No need for langchain.chains anymore!
    chain = prompt | model | StrOutputParser()
    return chain

def user_input(user_question):
    if not os.path.exists("faiss_index"):
        st.warning("Vector database index not found. Please upload PDF files and click 'Submit & Process' first.")
        return None
        
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    docs = new_db.similarity_search(user_question)
    
    # Manually extract the text from the documents for pure LCEL
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    chain = get_conversational_chain()
    
    history_string = ""
    for msg in st.session_state.chat_history:
        history_string += f"{msg['role'].capitalize()}: {msg['content']}\n"
        
    # Pass the formatted context text directly into the prompt
    response = chain.invoke(
        {"chat_history": history_string, "context": context_text, "question": user_question}
    )
    
    return response

def main():
    st.set_page_config("Multi PDF Chatbot", page_icon=":scroll:")
    st.header("Multi-PDF's 📚 - Chat Agent 🤖 ")
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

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
        
        st.write("AI App created by @ KVS")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a Question from the PDF Files uploaded .. ✍️📝"):
        
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = user_input(prompt)
                if response:
                    st.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()