# LangChain RAG & Agent Workflows

A practical collection of Retrieval-Augmented Generation (RAG), LangChain Expression Language (LCEL), tool-calling, and ReAct agent pipelines built with **LangChain**, **FAISS**, **Chroma**, **HuggingFace**, and **Google Gemini**.

## Repository Structure

```
.
├── lacngachin_practice.py
├── youtube_rag (1).py
├── github_rag_project.py
├── README.md
├── .gitignore
└── LICENSE
```

## Projects Overview

### 1. YouTube Lecture RAG & Study Assistant (`youtube_rag (1).py`)

An end-to-end grounded RAG pipeline that extracts English transcripts from YouTube videos, indexes them locally, and routes user queries across **10 distinct study and Q&A modes** using LCEL.

* **Pipeline Architecture:**
  `YoutubeLoader` + `oEmbed` Metadata → `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`) → `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) → `FAISS` (MMR Retriever: `k=5`, `lambda_mult=0.5`) → `RunnableBranch` Router → `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`)
* **Key Highlights:**
  * **Strict Grounding Guardrail:** Enforces transcript-only responses (`"Not covered in the video."`) to prevent external hallucinations.
  * **Declarative LCEL Routing (`RunnableBranch`):** Dynamically routes between retrieval-backed modes (`Ask a Question`, `Explore Concepts`, `Explain Simply`) and full-transcript synthesis modes (`Summary`, `Key Concept`, `Study Notes`, `Key Facts and Definition`, `Resources Mentioned`, `Quiz Me`, `Flashcard`).

### 2. GitHub Repository RAG & ReAct Explainer (`github_rag_project.py`)

An agentic RAG system that ingests Python source code, Markdown documentation, and GitHub issues from a target repository and answers technical questions using specialized search tools.

* **Pipeline Architecture:**
  `GithubFileLoader` (`.py`, `.md`) + `GitHubIssuesLoader` → Language-Aware & Recursive Chunking → `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) → Persistent `FAISS` Index with `source_type` Metadata Filtering → `@tool` Retrievers (`search_code`, `search_docs`, `search_issue`) → ReAct Agent (`create_react_agent` + `AgentExecutor` with `gemini-3.5-flash-lite`)
* **Key Highlights:**
  * **Metadata-Filtered MMR Retrieval:** Separates code, documentation, and issue searches via FAISS metadata filters (`source_type`).
  * **Source-Cited Agent Responses:** Uses a multi-step ReAct loop to query relevant repository artifacts and cite file paths in answers.

### 3. Core LangChain Foundations & Experiments (`lacngachin_practice.py`)

A comprehensive hands-on script covering core LangChain building blocks across Gemini and local HuggingFace models (`Qwen/Qwen2.5-1.5B-Instruct`, `LiquidAI/LFM3-1.7B`).

* **Topics & Implementations Covered:**
  * **Prompts & Memory:** `ChatPromptTemplate`, `MessagesPlaceholder`, and file-backed chat history.
  * **Structured Outputs & Parsers:** `with_structured_output` using `TypedDict` and `Pydantic` (`BaseModel`), plus `StrOutputParser`, `JsonOutputParser`, `StructuredOutputParser`, and `PydanticOutputParser`.
  * **LCEL Composition:** Sequential chains, `RunnableParallel` + `RunnablePassthrough`, and conditional `RunnableBranch` routing.
  * **Document Splitting & Retrieval:** Character, recursive, and Python-aware text splitters; Chroma vector store; Wikipedia, similarity, MMR, and `MultiQueryRetriever`.
  * **Custom Tools & Agents:** Tool creation via `@tool`, `StructuredTool`, and `BaseTool`, tool binding with Gemini, and a DuckDuckGo-enabled ReAct agent.

## Tech Stack

* **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-2-preview`), HuggingFace (`Qwen2.5-1.5B-Instruct`, `all-MiniLM-L6-v2`)
* **Orchestration & Agents:** LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-classic`)
* **Vector Stores & Retrieval:** FAISS (`faiss-cpu`), Chroma (`langchain-chroma`), MMR, Multi-Query Retrieval
* **Loaders & Tools:** `YoutubeLoader`, `GithubFileLoader`, `GitHubIssuesLoader`, `WikipediaRetriever`, `DuckDuckGoSearchRun`

## Setup & Usage

1. **Install Dependencies:**
   ```bash
   pip install -U langchain langchain-core langchain-community langchain-classic \
     langchain-text-splitters langchain-google-genai langchain-huggingface \
     langchain-chroma faiss-cpu youtube-transcript-api pytube wikipedia ddgs pydantic
   ```
2. **Set Environment Variables:**
   Configure your API keys securely in your environment (never hardcode keys in source files):
   ```bash
   export GOOGLE_API_KEY="your_google_api_key"
   export GITHUB_TOKEN="your_github_token"
   export HF_TOKEN="your_huggingface_token"
   ```
3. **Run a Script:**
   ```bash
   python "youtube_rag (1).py"
   ```
