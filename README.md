# Multi-PDF Chat AI Agent 📚🤖

This is a Streamlit web application that allows users to upload multiple PDF documents and ask questions about their content in real-time. It leverages modern LangChain architecture and Google's Gemini 3.7 Flash model to provide accurate, context-aware answers by searching through the uploaded documents.

## Features & Tech Stack

* **Smart Retrieval:** Utilizes Google's `text-embedding-004` to create highly accurate semantic search indexes.
* **Conversational AI:** Powered by Gemini 3.7 Flash and LangChain LCEL for fast, detailed responses.
* **Secure Local Storage:** The FAISS vector database is saved locally, ensuring quick data retrieval.
* **Core Technologies:** Python, Streamlit, LangChain Core, Google Generative AI, FAISS, and PyPDF2.

## Installation & Setup

Follow these steps to run the project locally on your machine:

* **Clone the repository:** 
  `git clone https://github.com/kothakotavidhyasai/Gen-AI.git`
* **Set up a virtual environment:** 
  Navigate to the project folder, run `python -m venv .venv`, and activate it.
* **Install dependencies:** 
  Run `pip install streamlit PyPDF2 langchain langchain-google-genai langchain-community langchain-core faiss-cpu python-dotenv google-generativeai`.
* **Configure API Keys:** 
  Create a `.env` file in the root directory and add your Google API key: `GOOGLE_API_KEY="your_api_key_here"`.
* **Launch the app:** 
  Run `python -m streamlit run chatapp.py` to open the interface in your web browser.

---
*Developed by [Vidhya](https://github.com/kothakotavidhyasai)*
