# Educational AI Agent

A LangGraph-powered AI agent specialized in educational content processing and exam question answering.

## 🚀 Features

- **LangGraph Workflow**: AI-driven decision making and routing
- **Exam Question Processing**: Specialized handling of educational content
- **PDF Extraction**: Advanced document processing with Docling
- **Educational Prompts**: Subject-specific response generation
- **FastAPI Backend**: RESTful API for integration

## 🏗️ Architecture

```
User Input → FastAPI → Decision Brain (LangGraph) → PDF Processor → Answer Generator
```

### Core Components

- **`main.py`**: FastAPI server with educational endpoints
- **`decision_brain.py`**: LangGraph-powered master agent
- **`simple_pdf_processor.py`**: PDF content extraction
- **`final_answer_generator.py`**: Educational response generation
- **`config.py`**: Configuration and API keys
- **`prompts/`**: Subject-specific educational prompts

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd PythonTut
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

## 🔧 Configuration

Create a `.env` file with:

```env
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
GEMINI_MODEL=google/gemini-2.5-flash-lite
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=your_index_name
```

## 🚀 Usage

### Start the server
```bash
uvicorn app.main:app --reload
```

### API Endpoints

- **POST `/ask`**: Complete AI agent processing (text + optional PDF)
- **POST `/query`**: Text-only queries
- **POST `/upload_pdf`**: PDF processing
- **POST `/search_questions`**: Search educational content

### Example Usage

```python
import requests

# Text query
response = requests.post("http://localhost:8000/query", 
    json={"query": "Explain Newton's laws of motion"})

# Query with PDF
files = {"file": open("exam.pdf", "rb")}
data = {"query": "Help me understand these physics questions"}
response = requests.post("http://localhost:8000/ask", files=files, data=data)
```

## 🧠 AI Agent Workflow

The system uses LangGraph for intelligent decision making:

1. **Analysis**: Classifies query type and complexity
2. **Routing**: Determines optimal processing path
3. **Processing**: Executes PDF extraction, search, or direct answering
4. **Generation**: Creates educational responses with proper context

## 📚 Educational Features

- **Subject Recognition**: Automatically detects physics, chemistry, math, etc.
- **Difficulty Assessment**: Adapts responses to student level
- **Exam Paper Processing**: Specialized handling of educational documents
- **Contextual Answers**: Provides step-by-step explanations

## 🔄 Development

### Project Structure
```
app/
├── main.py                    # FastAPI server
├── decision_brain.py          # LangGraph master agent  
├── simple_pdf_processor.py   # PDF processing
├── final_answer_generator.py # Answer generation
├── config.py                 # Configuration
└── prompts/                  # Educational prompts
```

### Adding New Features

1. **New Subjects**: Add prompts in `app/prompts/`
2. **New Processing**: Extend `decision_brain.py` workflow
3. **New Endpoints**: Add routes in `main.py`

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For issues and questions, please open a GitHub issue or contact the development team.

---

# 📋 Detailed Architectural Plan for Educational AI Agent

## 1. Introduction

This document provides a comprehensive architectural plan for the autonomous educational AI agent, focusing on its granular components, operational logic, states, nodes, and workflow. The aim is to deliver a blueprint detailed enough for direct implementation, ensuring clarity on how the agent processes queries, interacts with tools, and generates responses.

## 2. System Overview

The AI agent is a Python-based backend service designed to support a React Native mobile application and a future web application. Its core is a sophisticated reasoning engine built with LangGraph and LangChain, powered by the Gemini Large Language Model (LLM). The agent interacts with a Pinecone vector database for examination question retrieval and utilizes the FireCrawl API for dynamic web scraping.

## 3. Detailed Architectural Components

### 3.1. User Interface (UI)
- **Description**: Primary interface for users (React Native mobile app, future web version)
- **Key Functions**:
  - `send_query(text_input, pdf_upload)`: Transmits user's question and files to API Gateway
  - `display_response(response_data)`: Renders agent's output (text, images, interactive elements)

### 3.2. API Gateway
- **Description**: Entry point for all external requests
- **Key Functions**:
  - `authenticate_request(token)`: Verifies user identity and authorization
  - `route_request(endpoint, payload)`: Directs requests to appropriate backend service
  - `handle_rate_limiting()`: Prevents abuse and ensures fair resource allocation

### 3.3. Query Pre-processor
- **Description**: Initial backend component for raw user input processing
- **Key Functions**:
  - `validate_input(raw_query)`: Checks for malformed requests
  - `extract_text_from_pdf(pdf_file)`: Extracts textual content from PDFs
  - `initial_intent_detection(text_query)`: Categorizes query type (GCE query, math problem, etc.)

### 3.4. Reasoning Engine (LangGraph + Gemini)
- **Description**: The brain of the AI agent using LangGraph for complex decision-making

#### Key States:
- `START`: Initial state upon receiving pre-processed query
- `INTENT_CLASSIFICATION`: Determines primary category of user's request
- `DB_SEARCH`: Searching Pinecone database for relevant examination questions
- `WEB_SEARCH`: Initiating web search via FireCrawl
- `CODE_EXECUTION`: Executing Python code for calculations/visualizations
- `RESPONSE_GENERATION`: Formulating final answer
- `CLARIFICATION_NEEDED`: When query is ambiguous
- `VAGUE_QUERY_HANDLER`: For queries that are too broad
- `END`: Final state after response generation

#### Key Nodes:
- `classify_intent_node`: Uses Gemini to classify query categories
- `db_lookup_node`: Calls Pinecone_Retriever tool
- `web_scrape_node`: Calls FireCrawl_Scraper tool
- `chunk_and_embed_node`: Uses Gemini to chunk and embed new content
- `code_executor_node`: Calls Code_Interpreter tool
- `response_formatter_node`: Synthesizes information from various sources
- `clarification_prompt_node`: Generates clarifying questions
- `vague_response_node`: Handles vague queries

### 3.5. Tool Orchestrator
- **Description**: Central component managing external tools and utilities
- **Key Tools**:
  - `Pinecone_Retriever(query_vector, metadata_filters)`: Queries vector database
  - `Pinecone_Indexer(text_content, metadata)`: Chunks, embeds, and indexes content
  - `FireCrawl_Scraper(search_query, url_filters)`: Web searches and content scraping
  - `Code_Interpreter(python_code, libraries_available)`: Executes Python code

### 3.6. Pinecone Vector Database
- **Description**: Stores high-dimensional vector embeddings of examination questions
- **Data Structure**:
  - **Vectors**: Embeddings of question chunks (generated by Gemini)
  - **Metadata**: `exam_type`, `year`, `subject`, `paper_number`, `question_number`, etc.

### 3.7. FireCrawl Web Scraper
- **Description**: External API for web searching and content extraction
- **Operations**:
  - `search_and_scrape(query, site_filters)`: Web search with structured content return
  - `extract_structured_data(html_content, schema)`: Parses HTML for specific data

### 3.8. Code Execution Environment
- **Description**: Secure, isolated environment for Python code execution
- **Libraries**: NumPy, Matplotlib, SymPy
- **Operations**: `execute_python_script(script_content, input_data)`

## 4. Data Ingestion Workflow

1. **Raw Exam Content**: PDF files, text documents, or scraped web content
2. **Content Parser**: Extracts raw text from various formats
3. **Gemini LLM (Chunking)**: Analyzes text to identify logical boundaries
4. **Chunked Content**: Semantically coherent units
5. **Gemini LLM (Embedding)**: Generates vector embeddings
6. **Metadata Extractor**: Extracts relevant metadata
7. **Pinecone Indexer**: Inserts embeddings with metadata
8. **Pinecone Vector Database**: Stores indexed questions

## 5. Workflow Examples

### 5.1. GCE Exam Query: "Show me the 2025 Biology Paper 1 Question 7"
1. Query Pre-processor identifies `GCE_EXAM_QUERY`
2. Reasoning Engine transitions: `START` → `INTENT_CLASSIFICATION` → `DB_SEARCH`
3. If found in DB: → `RESPONSE_GENERATION` → `END`
4. If not found: → `WEB_SEARCH` → `CHUNK_AND_EMBED_NODE` → `RESPONSE_GENERATION` → `END`

### 5.2. Math Problem: "Solve 2x + 3 = 7"
1. Classified as `MATH_PROBLEM`
2. Transitions to `CODE_EXECUTION`
3. Uses SymPy to solve equation
4. Returns formatted solution with step-by-step explanation

### 5.3. Visualization: "Plot light intensity vs. photosynthesis rate"
1. Classified as `GENERAL_KNOWLEDGE` with `VISUAL_REQUEST`
2. Executes Python code using NumPy and Matplotlib
3. Generates plot and returns base64 image data
4. Provides educational explanation with visualization

### 5.4. Vague Query: "Build me an application"
1. Classified as `VAGUE_REQUEST`
2. Transitions to `VAGUE_QUERY_HANDLER`
3. Returns clarifying response asking for more specific details

## 6. Performance and Scalability Considerations

- **Asynchronous Operations**: All external tool calls implemented asynchronously
- **Caching**: Mechanisms for frequently accessed data
- **Parallel Processing**: Multiple independent searches/computations
- **LLM Optimization**: Smaller models for simple tasks, larger for complex reasoning
- **Infrastructure**: Scalable cloud deployment with auto-adjustment

## 7. Implementation Priority

### Phase 1: Core Infrastructure
- [ ] Set up LangGraph reasoning engine
- [ ] Implement basic state transitions
- [ ] Configure Gemini LLM integration
- [ ] Set up Pinecone vector database

### Phase 2: Tool Integration
- [ ] Implement Pinecone retriever and indexer
- [ ] Integrate FireCrawl web scraper
- [ ] Set up code execution environment
- [ ] Create tool orchestrator

### Phase 3: Advanced Features
- [ ] Implement intelligent chunking
- [ ] Add visualization capabilities
- [ ] Optimize for performance
- [ ] Add caching mechanisms

### Phase 4: Testing & Deployment
- [ ] Comprehensive testing of all workflows
- [ ] Performance optimization
- [ ] Security hardening
- [ ] Production deployment

This architectural plan provides the roadmap for building a sophisticated educational AI agent capable of handling diverse queries with intelligent routing and response generation.
