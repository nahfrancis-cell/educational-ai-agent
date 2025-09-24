import requests
import os
from typing import Dict
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

class FinalAnswerGenerator:
    def __init__(self):
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
        self.prompts_dir = os.path.join(os.path.dirname(__file__), "prompts")
    
    def generate_answer(self, query: str, metadata: Dict) -> str:
        """Generate final answer with subject-specific prompts from files"""
        subject = metadata.get("subject", "").lower()
        
        # Build prompt from files
        prompt = self._build_prompt_from_files(query, subject, metadata)
        
        # Call LLM
        return self._call_llm(prompt)
    
    def _build_prompt_from_files(self, query: str, subject: str, metadata: Dict) -> str:
        """Build prompt by combining general and subject-specific prompt files"""
        
        # Load general prompt
        general_prompt = self._load_prompt_file("general_prompt.txt")
        
        # Load subject-specific prompt
        subject_files = {
            "mathematics": "mathematics_prompt.txt",
            "physics": "physics_prompt.txt", 
            "chemistry": "chemistry_prompt.txt",
            "biology": "biology_prompt.txt",
            "history": "history_prompt.txt"
        }
        
        subject_file = subject_files.get(subject)
        subject_prompt = ""
        if subject_file:
            subject_prompt = self._load_prompt_file(subject_file)
        
        # Exam-specific formatting
        exam_instruction = ""
        if metadata.get("exam"):
            exam_instruction = f"\nEXAM CONTEXT: Format your answer appropriately for {metadata['exam']} exam standards."
        
        # Combine all prompts
        full_prompt = f"""{general_prompt}

{subject_prompt}

{exam_instruction}

STUDENT QUESTION: {query}

Provide a complete, educational response following the above guidelines:"""
        
        return full_prompt
    
    def _load_prompt_file(self, filename: str) -> str:
        """Load prompt content from file"""
        try:
            file_path = os.path.join(self.prompts_dir, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except FileNotFoundError:
            return ""
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with the prepared prompt"""
        payload = {
            "model": GEMINI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1000
        }
        
        try:
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return "I apologize, but I'm having trouble generating a response right now. Please try again."
                
        except Exception as e:
            return "I apologize, but I encountered an error while processing your question. Please try again."
