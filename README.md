# Multi-PDF Chat AI Agent 📚🤖

An advanced, conversational AI application built with Streamlit, LangChain, and Google Gemini. This tool allows users to upload multiple PDF documents and interact with their content in real-time. 

With recent updates, the agent now features **conversational memory** and a **modern chat interface**, enabling natural, continuous conversations rather than isolated queries.

## ✨ Key Features

*   **🧠 Conversational Memory:** The agent remembers previous questions and answers in your current session, allowing for natural follow-ups without needing to repeat context.
*   **⚡ Modern LCEL Architecture:** Fully upgraded to use pure LangChain Expression Language (LCEL), bypassing legacy chains for a faster, more robust pipeline.
*   **💬 Modern Chat UI:** Replaces standard text inputs with a sleek, ChatGPT-style scrolling interface using Streamlit's native `chat_message` and `chat_input` components.
*   **🔍 High-Performance Retrieval:** Utilizes FAISS (Facebook AI Similarity Search) to securely store and rapidly query your document vectors locally.
*   **♊ Google Gemini 3.6 Flash:** Powered by Google's latest high-speed conversational model for highly accurate, context-aware reasoning.

## 🛠️ Tech Stack

*   **Frontend:** Streamlit
*   **AI/LLM:** Google Gemini 3.6 Flash (`langchain-google-genai`)
*   **Orchestration:** LangChain Core (LCEL)
*   **Vector Database:** FAISS (`faiss-cpu`)
*   **PDF Processing:** PyPDF2, LangChain Text Splitters

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/kothakotavidhyasai/Gen-AI.git
cd Gen-AI/Multi-PDFs_ChatApp_AI-Agent-main
```

### 2. Set Up Virtual Environment
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install streamlit PyPDF2 langchain-core langchain-community langchain-google-genai faiss-cpu python-dotenv
```

### 4. Environment Variables
Create a `.env` file in the project root directory and add your Google API key:
```env
GOOGLE_API_KEY="your_api_key_here"
```

### 5. Launch the Application
```bash
python -m streamlit run chatapp.py
```

## 📖 How to Use

1. Launch the app and open the Streamlit interface in your browser.
2. Open the sidebar and upload one or more PDF documents.
3. Click the **"Submit & Process"** button to extract the text and build the local FAISS index.
4. Start typing your questions in the chat box at the bottom of the screen! Ask follow-up questions to test the agent's memory.

---
*Developed by Vidhya*
