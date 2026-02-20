# Self-Reflective RAG Agent

A sophisticated agentic RAG (Retrieval Augmented Generation) system that uses self-reflection and iterative refinement to generate verified, high-quality answers to user queries.

## Overview

This project implements a **self-reflective agent** powered by LangGraph that combines:
- **Retrieval Augmented Generation (RAG)** for accessing domain-specific knowledge
- **Multi-stage workflow** with planning, retrieval, generation, and critical evaluation
- **Iterative refinement** through a critic-revision loop for answer verification
- **Streamlit UI** for easy interaction

The agent intelligently decomposes complex queries into sub-questions, retrieves relevant information from a knowledge base, generates draft responses, and critically evaluates them before providing final answers.

## Architecture

The system follows a state-based workflow with the following nodes:

1. **Planner Node** - Breaks down the user query into relevant sub-questions
2. **Retriever Node** - Retrieves relevant documents from the vector database based on sub-questions
3. **Generator Node** - Generates a draft response using the retrieved documents and LLM
4. **Critic Node** - Evaluates the draft response for accuracy and quality
5. **Decision Node** - Routes to either accept the answer, abstain, or revise
6. **Revision Node** - Refines the response based on critical feedback

### Workflow Flow

```
User Query → Planner → Retriever → Generator → Critic → Decision
                                                    ↓
                                            (if revision needed)
                                                 ↓
                                            Revision → Critic
```

## Project Structure

```
├── app.py                    # Streamlit application entry point
├── rag_pipeline.py          # Vector database setup and ingestion pipeline
├── requirements.txt         # Python dependencies
│
├── core/
│   └── llm.py              # LLM initialization and configuration
│
├── graph_workflow/
│   ├── state.py            # Workflow state definitions
│   └── workflow.py         # LangGraph workflow orchestration
│
├── nodes/
│   ├── planner_node.py     # Query decomposition
│   ├── retriever_node.py   # Document retrieval
│   ├── generator_node.py   # Response generation
│   ├── critic_node.py      # Response evaluation
│   ├── decision_node.py    # Routing logic
│   └── revision_node.py    # Response refinement
│
├── data/
│   ├── papers/             # PDF documents for knowledge base
│   └── websites/           # URLs for web-based knowledge extraction
│       └── urls.txt
│
└── vectorstore_db/         # FAISS vector database storage
    └── index.faiss
```

## Installation

### Prerequisites
- Python 3.8+
- Conda or pip package manager

### Setup

1. **Clone/Download the project**
   ```bash
   cd /path/to/SelfReflectiveAgent
   ```

2. **Create and activate a virtual environment**
   ```bash
   conda create -n self-reflective-agent python=3.10
   conda activate self-reflective-agent
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the project root:
   ```
   HF_TOKEN=your_huggingface_token
   GROQ_API_KEY=your_groq_api_key
   ```

## Usage

### 1. Build the Knowledge Base

First, prepare your data sources:

- **Add PDFs** to `data/papers/` directory
- **Add URLs** to `data/websites/urls.txt` (one URL per line)

Then, build and store the vector database:
```bash
python rag_pipeline.py
```

This will:
- Load all PDF documents from `data/papers/`
- Load and parse web content from URLs in `data/websites/urls.txt`
- Split documents into chunks
- Generate embeddings using HuggingFace's all-MiniLM-L6-v2 model
- Store vectorized data in FAISS database

### 2. Run the Application

Launch the Streamlit web interface:
```bash
streamlit run app.py
```

The application will start at `http://localhost:8501`

### 3. Interact with the Agent

1. Enter your query in the text input field
2. Click "Run Agent" button
3. View the results including:
   - **Final Answer** - The verified or abstained response
   - **Agent Reasoning Details** - Sub-questions decomposed from your query
   - **Critic Feedback** - Evaluation and reasoning from the critic node
   - **Iterations Used** - Number of refinement iterations performed

## Key Features

- **Query Decomposition** - Complex questions are broken into manageable sub-questions
- **Intelligent Retrieval** - Relevant documents are fetched based on semantic similarity
- **LLM-Powered Generation** - Uses Groq's LLM for high-quality response generation
- **Critical Evaluation** - Built-in critic evaluates response accuracy and quality
- **Iterative Refinement** - Automatically revises responses based on critical feedback
- **Answer Verification** - Final answers are marked as verified or abstained
- **Transparency** - Shows complete reasoning trail for user verification

## Dependencies

Key libraries used:

- **LangChain** - LLM framework and document processing
- **LangGraph** - Graph-based workflow orchestration
- **FAISS** - Vector similarity search and clustering
- **Streamlit** - Web UI framework
- **HuggingFace Transformers** - Embeddings and NLP models
- **Groq** - LLM API for inference

See `requirements.txt` for complete list.

## Configuration

### Embedding Model
Currently uses `all-MiniLM-L6-v2` from HuggingFace. To change:
- Edit line in `rag_pipeline.py`: `model_name="all-MiniLM-L6-v2"`

### LLM Model
Configure the Groq LLM in `core/llm.py` to use different models.

### Chunk Size
Adjust document chunk size in `rag_pipeline.py`:
- `chunk_size=200` - Size of text chunks
- `chunk_overlap=30` - Overlap between chunks

## Author

Nitesh Dani
