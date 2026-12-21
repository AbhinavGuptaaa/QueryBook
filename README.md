# QueryBook

**Turn your documents into conversations.**

QueryBook is an AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload a PDF, process its contents, and ask natural-language questions. Instead of relying only on the language model's general knowledge, QueryBook retrieves relevant passages from the uploaded document and uses them as context to generate answers.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-QueryBook-FF4B4B?logo=streamlit&logoColor=white)](https://querybook.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-7950F2)

**Live application:** [querybook.streamlit.app](https://querybook.streamlit.app/)

**Source code:** [AbhinavGuptaaa/QueryBook](https://github.com/AbhinavGuptaaa/QueryBook)

## Overview

Finding relevant information in lengthy textbooks, research papers, and technical documents can be time-consuming. QueryBook provides a conversational interface for exploring PDF documents without manually searching through every page.

The project demonstrates an end-to-end RAG pipeline, from document ingestion and text chunking to vector indexing, semantic retrieval, prompt engineering, and AI-generated answers. It also includes standalone experiments covering different document loaders, text splitting strategies, and retrievers.

## Features

- **PDF upload:** Process user-provided PDF books, notes, and research documents.
- **Recursive text chunking:** Divide extracted text into smaller, overlapping chunks to preserve context.
- **Semantic embeddings:** Convert document chunks and user queries into vectors using Google Gemini embeddings.
- **Vector storage:** Store document embeddings and associated text in ChromaDB.
- **Book-specific indexing:** Reuse previously indexed content when available and avoid unnecessary document embedding requests.
- **MMR retrieval:** Use Maximal Marginal Relevance to balance relevance with diversity among retrieved passages.
- **Context-aware answers:** Generate responses using relevant document passages and a carefully designed prompt.
- **Source references:** Inspect retrieved text and page information associated with answers.
- **Interactive interface:** Upload documents and ask questions through a Streamlit web application.
- **Retriever experiments:** Explore arXiv retrieval, similarity search, MMR, and multi-query retrieval in separate scripts.

## How QueryBook Works

The RAG system has two main stages: document indexing and question answering.

### System Architecture

```mermaid
flowchart TD
    subgraph Indexing["Stage 1: Document Indexing"]
        A["Upload PDF"] --> B["Extract text using PyPDFLoader"]
        B --> C["Recursive text splitting"]
        C --> D["Generate Gemini embeddings"]
        D --> E[("ChromaDB vector store")]
    end

    subgraph Answering["Stage 2: Question Answering"]
        F["User question"] --> G["Generate query embedding"]
        G --> H["MMR retriever"]
        E --> H
        H --> I["Relevant document chunks"]
        I --> J["Context-aware prompt"]
        F --> J
        J --> K["Gemini language model"]
        K --> L["Generated answer"]
        L --> M["Streamlit interface"]
        I --> M
    end
```

### 1. Document Indexing

1. The user uploads a PDF.
2. LangChain's `PyPDFLoader` extracts text and page-level metadata.
3. `RecursiveCharacterTextSplitter` splits the document into chunks.
4. Google Gemini generates vector embeddings for the chunks.
5. ChromaDB stores the embeddings, text, and associated metadata.
6. Existing indexed content can be reused while the stored database remains available.

### 2. Question Answering

1. The user enters a natural-language question.
2. The embedding model converts the question into a vector.
3. The MMR retriever selects relevant and diverse passages from the document's vector collection.
4. The retrieved passages are combined with the question in a prompt.
5. Gemini generates an answer based on the supplied context.
6. The answer and retrieved source information are displayed in the interface.

> The prompt instructs the model to acknowledge when the answer cannot be found in the supplied context. This reduces unsupported answers but does not guarantee complete factual accuracy.

## Technology Stack

| Component | Technology | Purpose |
| --- | --- | --- |
| Programming language | Python | Application and RAG pipeline |
| Web interface | Streamlit | PDF uploads and question-answering interface |
| LLM orchestration | LangChain | Integration of loaders, splitters, embeddings, retrievers, and prompts |
| Language model | Google Gemini | Context-based answer generation |
| Embedding model | Google Gemini Embeddings | Semantic vector representations |
| Vector database | ChromaDB | Embedding storage and vector retrieval |
| Document loading | PyPDFLoader / pypdf | PDF text and metadata extraction |
| Text splitting | RecursiveCharacterTextSplitter | Context-preserving chunking |
| Retrieval | Maximal Marginal Relevance (MMR) | Relevant and varied passage selection |
| Research retrieval | arXiv | Standalone research-paper retrieval experiment |
| Local embedding experiments | Hugging Face / Sentence Transformers | Experimenting with semantic retrieval |
| Configuration | python-dotenv | Local API key management |
| Hosting | Streamlit Community Cloud | Web application deployment |
| Version control | Git and GitHub | Source code management |

## RAG Components Explored

The repository documents the development of the pipeline through several experiments.

### Document Loaders

- TextLoader for plain-text documents.
- PyPDFLoader for PDF documents.
- LangChain Document objects, including page content and metadata.

### Text Splitting

- CharacterTextSplitter for character-based chunking.
- TokenTextSplitter for token-based chunking.
- RecursiveCharacterTextSplitter for splitting text at appropriate boundaries.

The main PDF workflow uses a chunk size of **1,000 characters** and a target overlap of **200 characters**. Actual chunk sizes and overlap can vary according to document structure.

### Vector Embeddings and ChromaDB

Embeddings represent text as numerical vectors so that related passages can be found by semantic similarity rather than exact keyword matches. ChromaDB stores these vectors alongside the original content and metadata.

Document indexing is separated from retrieval so that documents do not need to be re-embedded for every question. Query embedding and answer generation still require model inference.

### Retrieval Strategies

| Retriever | Purpose |
| --- | --- |
| Similarity search | Finds chunks closest to the query in embedding space. |
| MMR | Balances similarity to the question with diversity across selected chunks. |
| Multi-query | Generates alternative versions of a question and combines retrieved results. |
| arXiv | Retrieves research-paper information from an external academic source. |

The deployed PDF question-answering workflow uses MMR. Multi-query and arXiv retrieval are separate learning experiments, not required features of the deployed interface.

## Project Structure

```text
QueryBook/
├── document loaders/          # Sample documents and loader/chunking experiments
├── retrievers/
│   ├── arixv.py               # arXiv retrieval experiment
│   ├── mmr.py                 # Similarity search vs. MMR experiment
│   └── multiquery.py          # Multi-query retrieval experiment
├── vector store/
│   └── DB.py                  # Embedding and ChromaDB experiment
├── app.py                     # Streamlit web application
├── main.py                    # Terminal-based RAG application
├── create_database.py          # Local document indexing script
├── requirements.txt            # Python project dependencies
├── .env.example                # Environment configuration template
├── .gitignore                  # Excludes local data and credentials
└── README.md                   # Project documentation
```

Local folders such as `.venv/`, `chroma_db/`, and `book_chroma_db/` may be generated when running the project and are not committed to the repository.

## Getting Started

### Prerequisites

- Python (3.12 is a recommended starting point for dependency compatibility)
- Git
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- [uv](https://docs.astral.sh/uv/) (optional, but used during development)

### 1. Clone the repository

```bash
git clone https://github.com/AbhinavGuptaaa/QueryBook.git
cd QueryBook
```

### 2. Create a virtual environment

Using uv:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

For Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of the activation command above.

Alternatively, use pip:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configure the API key

Create a file named `.env` in the project root using `.env.example` as a template:

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
```

Replace the placeholder with your own API key. Never commit the actual key to GitHub.

### 4. Run QueryBook

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 5. Explore the command-line workflow (optional)

The repository also contains scripts for indexing a sample PDF and querying a local vector database.

```bash
python create_database.py
python main.py
```

Before running these scripts, verify that the configured sample PDF exists and that both scripts use the same Chroma collection, persistence directory, and embedding model. The Streamlit app handles uploaded documents independently and does not require running these scripts first.

## Using the Web Application

1. Open [QueryBook](https://querybook.streamlit.app/).
2. Upload a text-based PDF.
3. Start document processing and wait for indexing to finish.
4. Enter a question related to the document.
5. Read the AI-generated answer and inspect the retrieved sources where available.
6. Continue asking questions about the same document.

Example questions:
- What are the main ideas discussed in this document?
- Explain the concept of gradient descent in simple terms.
- What is the difference between LSTM and GRU according to this book?
- What advantages and limitations does the document mention?

The expected answers depend on the contents of the PDF being queried.

## Deployment

QueryBook is hosted on Streamlit Community Cloud.

To deploy your own copy:

1. Fork the repository to your GitHub account.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/).
3. Create an app using your repository, the `main` branch, and `app.py` as the entry point.
4. Under Advanced settings, choose a compatible Python version and add the following secret:

```toml
GOOGLE_API_KEY = "your_google_api_key_here"
```

5. Deploy the app.

Changes pushed to the connected GitHub branch are automatically picked up by Streamlit Community Cloud.

## Design Decisions

- **RAG instead of fine-tuning:** QueryBook retrieves information dynamically from uploaded documents without training a new model.
- **Recursive chunking:** Overlapping chunks help preserve surrounding context while keeping retrieval units manageable.
- **ChromaDB:** A lightweight vector store supports local indexing and semantic search.
- **Separate indexing and retrieval:** Reusing stored embeddings can reduce repeated API calls and processing time.
- **MMR:** Diversifying the retrieved passages can reduce repetitive context.
- **Gemini integration:** A single AI provider supports document embeddings and response generation.
- **Streamlit:** Provides an interactive Python-first interface without requiring a separate frontend and backend.

## Limitations

- PDF extraction works best with selectable text. Scanned documents may require OCR.
- Retrieval can miss relevant information, and model answers may be inaccurate or incomplete.
- API requests are subject to Gemini's available quota, rate limits, model availability, and applicable pricing.
- Hosted local vector storage is not guaranteed to survive application restarts or redeployments.
- Uploaded content may be sent to the embedding and language model APIs. Avoid uploading confidential or sensitive documents to the public demo.
- Large PDFs can require significant indexing time, API usage, and memory.

## Future Enhancements

These are potential improvements, not features claimed to be implemented:

- Multi-document question answering and document management.
- Conversational memory for follow-up questions.
- OCR support for scanned PDFs.
- More precise source highlighting and inline citations.
- Retrieval evaluation and automated RAG quality tests.
- Hybrid keyword and vector search with reranking.
- Persistent cloud vector storage and user-level data isolation.
- A dedicated FastAPI backend and custom web frontend.

## Author

**Abhinav Gupta**  
B.Tech Computer Science and Engineering

[GitHub Profile](https://github.com/AbhinavGuptaaa)

QueryBook was developed as a hands-on Generative AI project to explore Retrieval-Augmented Generation and build an end-to-end document intelligence application.

## Acknowledgments

- LangChain and its integration ecosystem
- Google Gemini
- ChromaDB
- Streamlit
- The open-source Python community

---

If you find this project useful, consider starring the repository.
