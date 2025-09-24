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
