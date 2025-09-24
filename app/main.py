from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from .decision_brain import QueryParser
import tempfile
import os
from typing import Optional

app = FastAPI(title="Zava Educational AI Backend")
parser = QueryParser()  # This is now the Master Agent

class QueryRequest(BaseModel):
    query: str

class SearchRequest(BaseModel):
    query: str
    subject: str = None
    exam_type: str = None
    year: int = None
    limit: int = 5

@app.post("/ask")
async def ask_question(
    query: str = Form(...),
    file: Optional[UploadFile] = File(None)
):
    """Unified endpoint - handles text + optional PDF/image files"""
    
    pdf_file_path = None
    
    try:
        # Handle file upload if provided
        if file:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
                content = await file.read()
                temp_file.write(content)
                pdf_file_path = temp_file.name
        
        # Process using Master Agent (decision_brain)
        result = parser.process_user_input(
            query=query,
            pdf_file_path=pdf_file_path,
            is_image=file and file.content_type.startswith('image/') if file else False
        )
        
        # Clean up temp file
        if pdf_file_path:
            os.unlink(pdf_file_path)
        
        return {
            "question": query,
            "answer": result["final_answer"],
            "query_type": result["query_type"],
            "success": result["success"],
            "metadata": result["metadata"],
            "errors": result.get("errors", [])
        }
        
    except Exception as e:
        # Clean up temp file on error
        if pdf_file_path and os.path.exists(pdf_file_path):
            os.unlink(pdf_file_path)
        
        return {
            "question": query,
            "answer": "I encountered an error processing your request. Please try again.",
            "success": False,
            "error": str(e)
        }

@app.post("/query")
async def process_query(request: QueryRequest):
    """Legacy endpoint - for backward compatibility"""
    result = parser.process_user_input(request.query)
    return {
        "question": request.query,
        "answer": result["final_answer"],
        "query_type": result["query_type"],
        "routing_decision": result["routing_decision"],
        "metadata": result["metadata"],
        "success": result["success"]
    }

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Legacy PDF upload endpoint"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Process PDF with the tool
        result = pdf_tool.process_and_store_pdf(temp_path)
        
        # Clean up temp file
        os.unlink(temp_path)
        
        return result
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "PDF upload and processing failed"
        }

@app.post("/search_questions")
async def search_questions(request: SearchRequest):
    """Search for similar questions in the database"""
    
    filters = {}
    if request.subject:
        filters["subject"] = request.subject
    if request.exam_type:
        filters["exam_type"] = request.exam_type
    if request.year:
        filters["year"] = request.year
    
    results = pdf_tool.search_questions(
        query=request.query,
        filters=filters,
        limit=request.limit
    )
    
    return {
        "query": request.query,
        "filters": filters,
        "results": results,
        "total_found": len(results)
    }

@app.get("/question/{question_id}")
async def get_question(question_id: str):
    """Get a specific question by ID"""
    
    question = pdf_tool.get_question_by_id(question_id)
    
    if question:
        return question
    else:
        return {"error": "Question not found"}

@app.get("/statistics")
async def get_statistics(exam_type: str = None, subject: str = None):
    """Get database statistics"""
    
    stats = pdf_tool.get_exam_statistics(exam_type=exam_type, subject=subject)
    return stats

@app.get("/")
async def root():
    return {
        "message": "Zava Educational AI Backend - Master Agent Ready",
        "endpoints": {
            "main": "/ask - Unified endpoint for text + files",
            "legacy": "/query - Text-only queries",
            "pdf": "/upload_pdf - PDF processing only",
            "search": "/search_questions - Search database",
            "stats": "/statistics - Database analytics"
        },
        "capabilities": [
            "Text question answering",
            "PDF processing and chunking", 
            "Question extraction and storage",
            "Semantic search and retrieval",
            "Subject-specific answer generation"
        ]
    }

@app.get("/")
async def root():
    return {"message": "Zava Educational AI Backend - Decision Engine Ready"}
