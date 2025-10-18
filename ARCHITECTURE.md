# ZAVA EDUCATIONAL AI - SYSTEM ARCHITECTURE

## 🎯 Overview
LangChain/LangGraph powered educational AI agent with conversation memory and automatic tool selection.

## 📄 Original Agent Plan
**Full detailed plan:** [AGENT PLAN.pdf](./docs/AGENT_PLAN.pdf)

---

## 📋 ORIGINAL DETAILED ARCHITECTURAL PLAN

### 1. Introduction
This document provides a comprehensive architectural plan for the autonomous educational AI agent, focusing on its granular components, operational logic, states, nodes, and workflow. The aim is to deliver a blueprint detailed enough for direct implementation, ensuring clarity on how the agent processes queries, interacts with tools, and generates responses. This plan addresses the need for a robust, scalable, and efficient backend system capable of handling diverse national examination questions and providing intelligent, context-aware feedback.

### 2. System Overview
The AI agent is a Python-based backend service designed to support a React Native mobile application and a future web application. Its core is a sophisticated reasoning engine built with LangGraph and LangChain, powered by the Gemini Large Language Model (LLM). The agent interacts with a Pinecone vector database for examination question retrieval and utilizes the FireCrawl API for dynamic web scraping. The architecture emphasizes parallel processing for performance and a modular design for extensibility.

### 3. Detailed Architectural Components and Workflow

#### 4.1. User Interface (UI)
**Description:** The primary interface for users, currently a React Native mobile application, with plans for a web version. It sends user queries to the backend and displays the agent's responses, including text, images (e.g., Matplotlib plots), and structured information.

**Key Functions:**
- `send_query(text_input, pdf_upload)`: Transmits user's question and any attached files to the API Gateway
- `display_response(response_data)`: Renders the agent's output, which can include formatted text, images, or interactive elements

#### 4.2. API Gateway
**Description:** The entry point for all external requests, responsible for secure and efficient communication between the UI and the backend services.

**Key Functions:**
- `authenticate_request(token)`: Verifies user identity and authorization
- `route_request(endpoint, payload)`: Directs incoming requests to the appropriate backend service (e.g., `/query`, `/upload`)
- `handle_rate_limiting()`: Prevents abuse and ensures fair resource allocation

#### 4.3. Query Pre-processor
**Description:** The initial backend component that receives raw user input, performs basic validation, and extracts preliminary information before handing it over to the Reasoning Engine.

**Key Functions:**
- `validate_input(raw_query)`: Checks for malformed requests or unsupported input types
- `extract_text_from_pdf(pdf_file)`: If a PDF is uploaded, extracts its textual content for further processing
- `initial_intent_detection(text_query)`: Uses a lightweight LLM call or rule-based system to categorize the query (e.g., GCE query, math problem, vague request, general knowledge)

#### 4.4. Reasoning Engine (LangGraph + Gemini)
**Description:** This is the brain of the AI agent, responsible for orchestrating the entire workflow. It uses LangGraph to define states, nodes, and edges, enabling complex decision-making and tool chaining. The Gemini LLM drives the reasoning process, interpreting user intent, deciding on tool usage, and formulating responses.

**Key States:**
- `START`: Initial state upon receiving a pre-processed query
- `INTENT_CLASSIFICATION`: Determines the primary category of the user's request
- `DB_SEARCH`: Actively searching the Pinecone database for relevant examination questions
- `WEB_SEARCH`: Initiating a web search via FireCrawl for information not found in the DB
- `CODE_EXECUTION`: Executing Python code for calculations or visualizations
- `RESPONSE_GENERATION`: Formulating the final answer to the user
- `CLARIFICATION_NEEDED`: When the query is ambiguous, prompting the user for more details
- `VAGUE_QUERY_HANDLER`: For queries that are too broad or nonsensical
- `END`: Final state after a response is generated or a flow is terminated

**Key Nodes:**
- `classify_intent_node`: Uses Gemini to classify the query into categories like GCE_EXAM_QUERY, MATH_PROBLEM, GENERAL_KNOWLEDGE, VAGUE_REQUEST
- `db_lookup_node`: Calls the Pinecone_Retriever tool to search the vector database
- `web_scrape_node`: Calls the FireCrawl_Scraper tool to search and extract content from the web
- `chunk_and_embed_node`: Uses Gemini to chunk and embed new content (from web or PDF) before storing in Pinecone
- `code_executor_node`: Calls the Code_Interpreter tool to run Python scripts for math or visualization
- `response_formatter_node`: Uses Gemini to synthesize information from various sources and format a user-friendly response
- `clarification_prompt_node`: Generates a clarifying question using Gemini
- `vague_response_node`: Generates a polite response indicating the query is too vague

**Example Workflow (GCE Exam Query):**
1. User Input: "Show me the 2025 Biology Paper 1 Question 7."
2. Query Pre-processor: initial_intent_detection identifies GCE_EXAM_QUERY
3. Reasoning Engine (LangGraph):
   - State: START -> INTENT_CLASSIFICATION
   - Node: classify_intent_node (Gemini) confirms GCE_EXAM_QUERY
   - Edge: Transitions to DB_SEARCH
   - State: DB_SEARCH
   - Node: db_lookup_node calls Pinecone_Retriever with query parameters (year: 2025, subject: Biology, paper: 1, question: 7)
   - **Scenario A: Question Found in DB**
     - Edge: results_found -> RESPONSE_GENERATION
     - Node: response_formatter_node (Gemini) retrieves the question text and formats it
     - State: END
   - **Scenario B: Question Not Found in DB**
     - Edge: no_results_found -> WEB_SEARCH
     - State: WEB_SEARCH
     - Node: web_scrape_node calls FireCrawl_Scraper to search for "2025 Biology Paper 1 Question 7 Cameroon GCE"
     - **Scenario B1: Content Scraped from Web**
       - Edge: content_scraped -> CHUNK_AND_EMBED_NODE
       - Node: chunk_and_embed_node (Gemini) processes the scraped text, chunks it, embeds it, and stores it in Pinecone with metadata
       - Edge: After embedding, transitions to RESPONSE_GENERATION
       - Node: response_formatter_node (Gemini) formats the scraped question
       - State: END
     - **Scenario B2: No Content Found on Web**
       - Edge: no_content_found -> CLARIFICATION_NEEDED
       - Node: clarification_prompt_node (Gemini) generates: "I couldn't find that specific question. Could you provide more details or check the year/paper number?"
       - State: END (waiting for user response)

#### 4.5. Tool Orchestrator
**Description:** A central component that manages and abstracts the interaction with various external tools and internal utilities. It provides a standardized interface for the Reasoning Engine to invoke specific functionalities.

**Key Functions/Tools:**
- `Pinecone_Retriever(query_vector, metadata_filters)`: Queries the Pinecone database for similar vectors based on the input query and applies filters (e.g., year, subject)
- `Pinecone_Indexer(text_content, metadata)`: Chunks, embeds (using Gemini), and indexes new text content into Pinecone
- `FireCrawl_Scraper(search_query, url_filters)`: Executes web searches and scrapes content from specified URLs or general web results
- `Code_Interpreter(python_code, libraries_available)`: Executes Python code in a sandboxed environment, returning output (e.g., numerical results, image paths)

#### 4.6. Pinecone Vector Database
**Description:** A specialized database for storing high-dimensional vector embeddings of examination questions. It enables efficient similarity searches and filtering based on metadata.

**Key Data Structure:**
- **Vectors:** Embeddings of question chunks (generated by Gemini)
- **Metadata:** Associated information for each chunk, such as exam_type, year, subject, paper_number, question_number, part_number, source_url, upload_timestamp, llm_chunk_id

**Key Operations:**
- `upsert_vectors(vectors, metadata)`: Adds or updates vectors and their metadata
- `query_vectors(query_embedding, top_k, filters)`: Retrieves the top k most similar vectors based on a query embedding and metadata filters

#### 4.7. FireCrawl Web Scraper
**Description:** An external API integrated for robust web searching and content extraction, particularly useful for finding examination questions not yet in the database.

**Key Operations:**
- `search_and_scrape(query, site_filters)`: Performs a web search and returns structured content (e.g., text, HTML snippets) from relevant pages
- `extract_structured_data(html_content, schema)`: Parses scraped HTML to extract specific data points (e.g., question text, diagrams)

#### 4.8. Code Execution Environment
**Description:** A secure, isolated environment for executing Python code, essential for dynamic calculations, data simulation, and generating visualizations.

**Key Libraries:**
- **NumPy:** For numerical operations and data manipulation (e.g., simulating data for graphs)
- **Matplotlib:** For generating plots and charts (e.g., photosynthesis rate graphs)
- **SymPy:** For symbolic mathematics (e.g., solving algebraic equations)

**Key Operations:**
- `execute_python_script(script_content, input_data)`: Runs a Python script and captures its output, including generated images (e.g., as base64 strings)

### 5. Data Ingestion Workflow
Populating the Pinecone database is a critical process that ensures the quality and relevance of the stored examination questions. The Gemini LLM plays a central role in intelligent chunking.

**Steps:**
1. **Raw Exam Content:** Input can be PDF files, text documents, or scraped web content containing examination questions
2. **Content Parser:** Extracts raw text from various formats (e.g., PyPDFLoader for PDFs)
3. **Gemini LLM (Chunking):** This is a crucial step. The Gemini LLM analyzes the text to identify logical boundaries for questions, sub-parts (A, B, C), and related passages. The goal is to keep all content pertaining to a single question or a set of questions linked to a passage together
4. **Chunked Content:** The output of the chunking process, where each chunk represents a semantically coherent unit
5. **Gemini LLM (Embedding):** Each chunk is then passed to the Gemini LLM to generate a high-dimensional vector embedding that captures its semantic meaning
6. **Vector Embeddings:** The numerical representations of the chunks
7. **Metadata Extractor:** Extracts relevant metadata from the chunked content (e.g., year, subject, exam type, question number) and assigns a unique llm_chunk_id to maintain the integrity of the chunking logic
8. **Pinecone Indexer:** Inserts the vector embeddings along with their metadata into the Pinecone vector database
9. **Pinecone Vector Database:** Stores the indexed examination questions, ready for retrieval

### 6. Workflow Examples

#### 6.1. Workflow: "Solve 2x + 3 = 7"
1. User Input: "Solve 2x + 3 = 7"
2. UI: Sends query to API Gateway
3. API Gateway: Routes to Query Pre-processor
4. Query Pre-processor: initial_intent_detection classifies as MATH_PROBLEM
5. Reasoning Engine (LangGraph):
   - State: START -> INTENT_CLASSIFICATION
   - Node: classify_intent_node (Gemini) confirms MATH_PROBLEM
   - Edge: Transitions to CODE_EXECUTION
   - State: CODE_EXECUTION
   - Node: code_executor_node calls Code_Interpreter with python_code and libraries_available = ['SymPy']
   - Tool Output: {'result': 'x = 2'}
   - Edge: execution_successful -> RESPONSE_GENERATION
   - State: RESPONSE_GENERATION
   - Node: response_formatter_node (Gemini) generates: "The solution to 2x + 3 = 7 is x = 2. Step-by-step: Subtract 3 from both sides (2x = 4), then divide by 2 (x = 2)."
   - State: END
6. UI: Displays the formatted response

#### 6.2. Workflow: "Plot light intensity vs. photosynthesis rate"
1. User Input: "Plot light intensity vs. photosynthesis rate"
2. Query Pre-processor: initial_intent_detection classifies as GENERAL_KNOWLEDGE with a VISUAL_REQUEST flag
3. Reasoning Engine:
   - State: START -> INTENT_CLASSIFICATION
   - Node: classify_intent_node (Gemini) confirms GENERAL_KNOWLEDGE and identifies need for visualization
   - Edge: Transitions to CODE_EXECUTION
   - State: CODE_EXECUTION
   - Node: code_executor_node calls Code_Interpreter with python_code to simulate data using NumPy and plot using Matplotlib
   - Tool Output: {'image_data': 'base64_encoded_image_string'}
   - Edge: execution_successful -> RESPONSE_GENERATION
   - State: RESPONSE_GENERATION
   - Node: response_formatter_node (Gemini) generates a teen-friendly explanation of the graph and includes the base64 image data for display
   - State: END
4. UI: Displays the explanation and the generated plot

#### 6.3. Workflow: "Build me an application" (Vague Query)
1. User Input: "Build me an application"
2. Query Pre-processor: initial_intent_detection classifies as VAGUE_REQUEST
3. Reasoning Engine:
   - State: START -> INTENT_CLASSIFICATION
   - Node: classify_intent_node (Gemini) confirms VAGUE_REQUEST
   - Edge: Transitions to VAGUE_QUERY_HANDLER
   - State: VAGUE_QUERY_HANDLER
   - Node: vague_response_node (Gemini) generates: "That's too vague! Could you please tell me more about what kind of application you have in mind?"
   - State: END
4. UI: Displays the clarifying response

### 7. Performance and Scalability Considerations
To ensure the agent is very fast and responsive, especially for complex queries and parallel searches:

- **Asynchronous Operations:** All external tool calls (Pinecone, FireCrawl, Code Execution) should be implemented asynchronously to prevent blocking the main reasoning thread
- **Caching:** Implement caching mechanisms for frequently accessed data, especially for web search results or common GCE questions, to reduce latency
- **Parallel Processing:** For queries requiring multiple independent searches or computations, the Tool Orchestrator should be capable of initiating parallel calls to the Pinecone database or FireCrawl API
- **LLM Optimization:** Optimize Gemini LLM calls for speed, potentially using smaller models for initial intent classification or simpler tasks, and larger models for complex reasoning and response generation
- **Infrastructure:** Deploy the backend on a scalable cloud infrastructure that can automatically adjust resources based on demand

### 8. Conclusion
This detailed architectural plan provides a robust framework for developing the educational AI agent. By clearly defining the functions, logic, states, nodes, and workflows, it aims to eliminate ambiguity and guide the implementation process effectively. The emphasis on Gemini as the core LLM, Pinecone for data storage, and FireCrawl for web interaction, combined with a modular and scalable design, positions this agent to be a powerful and intelligent tutor for national examination questions.

---

## 🎯 CURRENT IMPLEMENTATION STATUS

The above plan has been implemented using **LangChain/LangGraph** with the following simplifications:

---

## 📊 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER INPUT                            │
│                    (Any exam worldwide)                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Endpoint                          │
│                    /ask or /query                            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  LANGCHAIN/LANGGRAPH AGENT                   │
│                                                              │
│  ┌────────────────────────────────────────────────────┐    │
│  │         Master System Prompt                        │    │
│  │  "You are Zava, understand ANY exam worldwide..."   │    │
│  └────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌────────────────────────────────────────────────────┐    │
│  │         Conversation Memory (MemorySaver)           │    │
│  │  Remembers context across messages per user_id      │    │
│  └────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌────────────────────────────────────────────────────┐    │
│  │         AI Decision Engine (ReAct Agent)            │    │
│  │  Analyzes query → Selects tool → Executes → Answer  │    │
│  └────────────────────────────────────────────────────┘    │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                      TOOL SELECTION                          │
│              (AI automatically chooses)                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │               │
        ▼              ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ TOOL 1:      │ │ TOOL 2:      │ │ TOOL 3:      │
│ search_exam_ │ │ solve_math_  │ │ search_web   │
│ questions    │ │ problem      │ │              │
│              │ │              │ │              │
│ Pinecone DB  │ │ Code         │ │ Firecrawl    │
│ Vector       │ │ Executor     │ │ Web Scraper  │
│ Search       │ │ (SymPy)      │ │              │
└──────────────┘ └──────────────┘ └──────────────┘
        │              │               │
        └──────────────┼───────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  ANSWER GENERATION                           │
│         AI synthesizes results into educational response     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    USER RESPONSE                             │
│              Educational, context-aware answer               │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 File Structure

```
PythonTut/
├── app/
│   ├── agent.py                    # 🎯 MAIN: LangChain/LangGraph agent
│   ├── main.py                     # FastAPI endpoints
│   ├── config.py                   # API keys and configuration
│   │
│   ├── Tools (used by agent):
│   ├── pinecone_manager.py         # Vector database operations
│   ├── code_executor.py            # Math problem solving
│   ├── firecrawl_scraper.py        # Web scraping
│   │
│   ├── Legacy (not used anymore):
│   ├── decision_brain.py           # ❌ Old LangGraph workflow
│   ├── query_preprocessor.py       # ❌ Old preprocessing
│   ├── models.py                   # ❌ Old Pydantic models
│   │
│   └── Support:
│       ├── embedding_service.py    # Text embeddings
│       ├── data_ingestion.py       # Content processing
│       └── final_answer_generator.py # Answer formatting
│
├── docs/
│   └── AGENT_PLAN.pdf              # 📄 Original detailed agent plan
│
├── ARCHITECTURE.md                 # 📄 THIS FILE
├── IMPLEMENTATION_PROGRESS.md      # Prompt optimization roadmap
├── README.md                       # Project documentation
├── requirements.txt                # Dependencies
└── .env                           # API keys (not in git)
```

---

## 🔄 Request Flow (Detailed)

### Example 1: Exam Question
```
User: "WAEC 2023 Chemistry Paper 1 Question 5"
  ↓
FastAPI /ask endpoint
  ↓
Agent.process_query(query, user_id="user_123")
  ↓
LangChain Agent analyzes with system prompt
  ↓
AI Decision: "This is an exam question, use search_exam_questions tool"
  ↓
@tool search_exam_questions(exam="WAEC", year=2023, subject="Chemistry", question="5")
  ↓
Pinecone vector search
  ↓
Results returned to agent
  ↓
AI generates educational answer
  ↓
Response: "Here's WAEC 2023 Chemistry Paper 1 Question 5: [content]..."
```

### Example 2: Math Problem
```
User: "solve x² + 5x + 6 = 0"
  ↓
Agent analyzes
  ↓
AI Decision: "This is a math problem, use solve_math_problem tool"
  ↓
@tool solve_math_problem(problem="x² + 5x + 6 = 0")
  ↓
Code Executor (SymPy)
  ↓
Solution: x = -2 or x = -3
  ↓
AI explains: "To solve x² + 5x + 6 = 0, we factor: (x+2)(x+3) = 0..."
```

### Example 3: Conversation Memory
```
User (Message 1): "I'm studying for GCE A-Level Biology"
  ↓
Agent stores in memory (thread_id="user_123")
  ↓
Response: "Great! I can help with GCE A-Level Biology..."

User (Message 2): "Question 5 from 2023 paper 2"
  ↓
Agent loads memory: "User is studying GCE A-Level Biology"
  ↓
AI infers: GCE A-Level Biology 2023 Paper 2 Question 5
  ↓
Searches database with complete context
  ↓
Response: "Here's GCE A-Level Biology 2023 Paper 2 Question 5..."
```

---

## 🛠️ Core Components

### 1. Agent (agent.py)
**Purpose:** Main intelligence - handles all decisions

**Key Features:**
- LangChain `create_react_agent` (ReAct pattern)
- `MemorySaver` for conversation tracking
- Master system prompt with universal exam understanding
- Automatic tool selection

**Code:**
```python
agent = create_react_agent(
    llm=ChatOpenAI(model=GEMINI_MODEL),
    tools=[search_exam_questions, solve_math_problem, search_web],
    checkpointer=MemorySaver(),
    prompt=SYSTEM_PROMPT
)
```

### 2. Tools (LangChain @tool decorator)

#### Tool 1: search_exam_questions
```python
@tool
def search_exam_questions(exam_name: str, year: int, subject: str, question: str = None):
    """Search vector database for exam questions"""
    # Pinecone vector search
```

#### Tool 2: solve_math_problem
```python
@tool
def solve_math_problem(problem: str):
    """Solve mathematical equations"""
    # SymPy symbolic math
```

#### Tool 3: search_web
```python
@tool
def search_web(query: str, subject: str = None):
    """Search web for educational content"""
    # Firecrawl web scraping
```

### 3. Memory System
**Type:** `MemorySaver` (LangGraph)
**Storage:** In-memory (can be upgraded to Redis/PostgreSQL)
**Key:** `thread_id` (user_id)

**How it works:**
```python
config = {"configurable": {"thread_id": "user_123"}}
agent.invoke({"messages": [HumanMessage(content=query)]}, config=config)
# Agent automatically loads previous messages for this user
```

---

## 🎨 Master System Prompt

Located in: `app/agent.py`

```
You are Zava, an intelligent educational AI agent for students worldwide.

YOUR CAPABILITIES:
- Understand ANY exam system globally (IB, AP, SAT, GCSE, WAEC, GCE, BEPC, Gaokao, NEET, JEE, Abitur, Baccalauréat, etc.)
- Search vector database for exam questions
- Search the web for educational content
- Execute code for mathematical problems
- Remember conversation history across messages

EXAM QUESTION STRUCTURE:
- Required: exam_name, year, subject
- Optional: level, paper_number, question_number, sub_parts

YOUR APPROACH:
1. Check conversation history for context
2. Extract all available details from user query
3. Use appropriate tools to find information
4. Generate educational, student-friendly responses

TOOLS AVAILABLE:
- search_exam_questions: Search database for exam questions
- solve_math_problem: Solve mathematical equations and problems
- search_web: Search web for educational content when database fails

Be conversational, ask clarifying questions when needed, and provide detailed educational explanations.
```

---

## 🔧 Configuration

### Environment Variables (.env)
```
OPENROUTER_API_KEY=your_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
GEMINI_MODEL=google/gemini-2.5-flash-lite
PINECONE_API_KEY=your_key
PINECONE_INDEX_NAME=your_index
FIRECRAWL_API_KEY=your_key
```

---

## 🚀 API Endpoints

### POST /ask
**Purpose:** Main endpoint with conversation memory

**Request:**
```json
{
  "query": "WAEC 2023 Chemistry Q5",
  "user_id": "user_123"
}
```

**Response:**
```json
{
  "success": true,
  "answer": "Here's WAEC 2023 Chemistry Question 5...",
  "error": null
}
```

### POST /query
**Purpose:** Alias for /ask

### GET /health
**Purpose:** Health check

### GET /
**Purpose:** API information

---

## 🧠 AI Decision Logic

The agent uses **ReAct (Reasoning + Acting)** pattern:

1. **Reason:** Analyze user query and conversation history
2. **Act:** Select and execute appropriate tool
3. **Observe:** Process tool results
4. **Reason:** Decide if more tools needed or generate answer
5. **Respond:** Provide educational answer

**Example Internal Flow:**
```
Thought: User is asking about WAEC 2023 Chemistry Q5
Action: search_exam_questions(exam="WAEC", year=2023, subject="Chemistry", question="5")
Observation: Found question in database
Thought: I have the question content, now I can answer
Final Answer: [Educational response]
```

---

## 📊 Data Flow

```
User Query
    ↓
[FastAPI validates input]
    ↓
[Agent loads conversation memory]
    ↓
[AI analyzes query + history]
    ↓
[AI selects tool(s)]
    ↓
[Tool executes]
    ↓
[Results returned to AI]
    ↓
[AI generates answer]
    ↓
[Memory updated]
    ↓
Response to user
```

---

## 🎯 Key Advantages

### 1. **Universal Exam Support**
- No hardcoded exam types
- AI understands any exam system worldwide
- Adapts to new exams without code changes

### 2. **Conversation Memory**
- Remembers context across messages
- User can provide details incrementally
- Natural conversation flow

### 3. **Automatic Tool Selection**
- AI decides which tool to use
- Can chain multiple tools
- No manual routing logic

### 4. **Minimal Code**
- LangChain handles complexity
- One system prompt controls behavior
- Easy to maintain and update

### 5. **Scalable**
- Memory can be upgraded to persistent storage
- Tools can be added without changing core logic
- Prompt updates don't require code changes

---

## 🔄 Future Enhancements

### Phase 1: Memory Upgrade
- [ ] Replace MemorySaver with PostgreSQL
- [ ] Add Redis for caching
- [ ] Implement conversation summarization

### Phase 2: Advanced Tools
- [ ] PDF upload tool
- [ ] Image analysis tool
- [ ] Graph generation tool
- [ ] Citation tool

### Phase 3: Monitoring
- [ ] LangSmith integration for debugging
- [ ] Usage analytics
- [ ] Performance metrics
- [ ] Error tracking

### Phase 4: Production
- [ ] Docker containerization
- [ ] Load balancing
- [ ] Rate limiting
- [ ] Authentication

---

## 📝 Development Notes

### Current Status
✅ Core agent implemented  
✅ 3 tools integrated  
✅ Conversation memory working  
✅ Master system prompt defined  
⏳ Database search needs implementation  
⏳ Testing required  

### Known Limitations
- Memory is in-memory (lost on restart)
- Database search is placeholder
- No authentication
- No rate limiting

### Testing Checklist
- [ ] Test exam question queries
- [ ] Test math problems
- [ ] Test conversation memory
- [ ] Test tool chaining
- [ ] Test error handling
- [ ] Test with multiple users

---

**Last Updated:** October 15, 2025  
**Version:** 2.0.0  
**Architecture:** LangChain/LangGraph with ReAct Agent
