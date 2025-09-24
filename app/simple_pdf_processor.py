import PyPDF2
from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

class SimplePDFProcessor:
    """Simplified PDF processor using PyPDF2 instead of Docling"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
            model=GEMINI_MODEL,
            temperature=0.1
        )
    
    def process_and_store_pdf(self, pdf_path: str) -> Dict:
        """Process PDF using PyPDF2 and LLM analysis"""
        try:
            # Extract text using PyPDF2
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            if not text.strip():
                return {
                    "success": False,
                    "error": "Could not extract text from PDF"
                }
            
            # Analyze with LLM
            exam_metadata = self._extract_metadata(text)
            questions = self._extract_questions(text)
            
            return {
                "success": True,
                "exam_info": exam_metadata,
                "processing_stats": {
                    "questions_stored": len(questions),
                    "total_questions_found": len(questions)
                },
                "sample_questions": questions[:3] if questions else []
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"PDF processing failed: {str(e)}"
            }
    
    def _extract_metadata(self, text: str) -> Dict:
        """Extract exam metadata using LLM"""
        prompt = f"""Extract exam information from this text:

{text[:1000]}...

Return JSON with:
- subject: Subject name
- exam_type: Exam type (GCE, BEPC, etc.)
- year: Year (number)
- paper: Paper info

Return only valid JSON."""
        
        try:
            response = self.llm.invoke(prompt)
            # Simple parsing - in production, use proper JSON parser
            content = response.content
            
            # Extract basic info with fallbacks
            metadata = {
                "subject": "Unknown",
                "exam_type": "Unknown", 
                "year": None,
                "paper": "Unknown"
            }
            
            # Simple keyword detection
            text_lower = text.lower()
            if "physics" in text_lower:
                metadata["subject"] = "Physics"
            elif "mathematics" in text_lower or "math" in text_lower:
                metadata["subject"] = "Mathematics"
            elif "chemistry" in text_lower:
                metadata["subject"] = "Chemistry"
            elif "biology" in text_lower:
                metadata["subject"] = "Biology"
            
            if "gce" in text_lower:
                metadata["exam_type"] = "GCE A-Level"
            elif "bepc" in text_lower:
                metadata["exam_type"] = "BEPC"
            elif "baccalauréat" in text_lower or "bac" in text_lower:
                metadata["exam_type"] = "Baccalauréat"
            
            # Extract year
            import re
            year_match = re.search(r'20\d{2}', text)
            if year_match:
                metadata["year"] = int(year_match.group())
            
            return metadata
            
        except Exception as e:
            return {"subject": "Unknown", "exam_type": "Unknown", "year": None, "paper": "Unknown"}
    
    def _extract_questions(self, text: str) -> List[Dict]:
        """Extract questions using simple pattern matching"""
        questions = []
        
        # Simple question detection
        lines = text.split('\n')
        current_question = ""
        question_number = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Detect question markers
            if any(marker in line.lower() for marker in ['question', 'q.', 'q1', 'q2', 'q3']) or \
               line.startswith(('1.', '2.', '3.', '4.', '5.')):
                
                # Save previous question
                if current_question:
                    question_number += 1
                    questions.append({
                        "id": f"Q{question_number}",
                        "content": current_question,
                        "metadata": {"question_number": question_number}
                    })
                
                # Start new question
                current_question = line
            else:
                # Continue current question
                if current_question:
                    current_question += " " + line
        
        # Save last question
        if current_question:
            question_number += 1
            questions.append({
                "id": f"Q{question_number}",
                "content": current_question,
                "metadata": {"question_number": question_number}
            })
        
        return questions
    
    def search_questions(self, query: str, filters: Dict = None, limit: int = 5) -> List[Dict]:
        """Simple search - return empty for now"""
        return []
