# Legal Document Q&A — RAG Pipeline (LangChain + Gemini)

A Retrieval-Augmented Generation (RAG) pipeline that lets you upload a legal document (or any PDF) and ask natural-language questions about it. Built with LangChain and Google's Gemini models, designed to run in Google Colab.

## How it works

1. A PDF is uploaded and parsed page by page.
2. The text is split into overlapping chunks.
3. Each chunk is embedded into a vector using Gemini's embedding model.
4. Embeddings are stored in a local Chroma vector database.
5. When you ask a question, the pipeline embeds your query, retrieves the most relevant chunks by cosine similarity, and passes them as context to a Gemini chat model.
6. The model answers strictly from the retrieved context — if the document doesn't contain the answer, it says so instead of guessing.

## Tech stack

| Component | Tool |
|---|---|
| PDF loading | `langchain_community.document_loaders.PyPDFLoader` |
| Text splitting | `langchain_text_splitters.RecursiveCharacterTextSplitter` |
| Embeddings | `langchain_google_genai.GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`) |
| Vector store | `langchain_chroma.Chroma` |
| Chat model | `langchain_google_genai.ChatGoogleGenerativeAI` (`gemini-2.5-flash`) |
| Prompting | `langchain_core.prompts.ChatPromptTemplate` (LCEL chain) |

## Setup

### 1. Get a Gemini API key
Grab one from [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Add it as a Colab secret
Open the notebook in Google Colab, click the 🔑 icon in the left sidebar, and add a secret named:

```
GEMINI_API_KEY
```

Paste your key as the value and enable notebook access for it.

**Never hardcode your API key directly in the notebook** — it's easy to accidentally commit or share it that way.

### 3. Run the notebook top to bottom
- Cell installs dependencies (`langchain`, `langchain-google-genai`, `langchain-chroma`, `chromadb`, `pypdf`, etc.)
- A file picker will prompt you to upload your PDF
- The document is chunked, embedded, and stored
- A prompt appears where you can type questions; type `exit` to stop

## Project structure (functions)

| Function | Purpose |
|---|---|
| `create_chunk(raw_text, chunk_size, chunk_overlap)` | Splits raw page text into overlapping chunks using `RecursiveCharacterTextSplitter` |
| `create_embeddings(chunks)` | Embeds a list of text chunks (or a single query string) in batches of 100 |
| `create_context(query_result)` | Formats retrieved `Document` objects into a numbered context block for the prompt |

## Known limitations

- **PDF extraction quality**: text extractors like `PyPDFLoader` can struggle with scanned documents, multi-column layouts, or embedded tables — all common in legal contracts. Test against a real sample document early and note any extraction gaps in your writeup.
- **Storage persistence**: by default, the vector store lives at `./chroma_db_storage`, which is wiped when the Colab runtime disconnects. To persist across sessions, mount Google Drive and point `persist_dir` there:
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  persist_dir = "/content/drive/MyDrive/chroma_db_storage"
  ```
- **Embedding model versioning**: if you ever change the embeddings model, old and new vectors won't be compatible in the same collection — you'll need to re-embed and rebuild it from scratch.
- **Single-document scope per collection**: the vector store's collection name is derived from a hash of the uploaded filename, so uploading a different document creates a separate collection rather than mixing content together.

## Disclaimer

This tool answers based on retrieved text similarity, not legal reasoning or verified accuracy. It is intended as a document Q&A aid for an internship/learning project, not as a substitute for professional legal advice.
