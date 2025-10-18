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
        self._code_executor = None
    
    @property
    def code_executor(self):
        """Lazy loading of code executor"""
        if self._code_executor is None:
            from .code_executor import CodeExecutor
            self._code_executor = CodeExecutor()
        return self._code_executor
    
    def generate_answer(self, query: str, metadata: Dict) -> str:
        """Enhanced answer generation with mathematical computation capabilities"""
        subject = metadata.get("subject")
        intent = metadata.get("intent")
        
        # Fix: If subject is null, default to mathematics for solve intent
        if not subject and intent == "solve":
            subject = "mathematics"
        
        subject = subject.lower() if subject else ""
        
        # Check if this requires mathematical computation
        if self._needs_mathematical_computation(query, subject, intent, metadata):
            return self._generate_computational_answer(query, subject, metadata)
        else:
            return self._generate_text_answer(query, subject, metadata)
    
    def _needs_mathematical_computation(self, query: str, subject: str, intent: str, metadata: Dict) -> bool:
        """Determine if query needs mathematical computation"""
        # Mathematical keywords
        math_keywords = ["solve", "calculate", "compute", "find", "derive", "integrate", "differentiate", 
                        "graph", "plot", "equation", "formula", "=", "+", "-", "*", "/", "^"]
        
        # Mathematical subjects
        math_subjects = ["mathematics", "physics", "chemistry", "economics", "statistics"]
        
        # Check for mathematical content
        query_lower = query.lower()
        has_math_keywords = any(keyword in query_lower for keyword in math_keywords)
        is_math_subject = subject in math_subjects
        is_solve_intent = intent == "solve"
        
        # Check for mathematical expressions
        has_math_expressions = any(char in query for char in "=+-*/^()[]")
        
        return (has_math_keywords and is_math_subject) or is_solve_intent or has_math_expressions
    
    def _generate_computational_answer(self, query: str, subject: str, metadata: Dict) -> str:
        """Generate answer with mathematical computation"""
        try:
            # Execute mathematical computation
            computation_result = self.code_executor.execute_mathematical_problem(query, subject)
            
            if computation_result.get("success"):
                # Build comprehensive answer with computation
                answer_parts = []
                
                # Add solution
                if computation_result.get("solution"):
                    answer_parts.append(f"**Solution:** {computation_result['solution']}")
                
                # Add step-by-step explanation
                if computation_result.get("steps"):
                    answer_parts.append("**Step-by-step solution:**")
                    for i, step in enumerate(computation_result["steps"], 1):
                        answer_parts.append(f"{i}. {step}")
                
                # Add educational explanation
                if computation_result.get("explanation"):
                    answer_parts.append(f"**Explanation:** {computation_result['explanation']}")
                
                # Add verification note
                if computation_result.get("verification"):
                    answer_parts.append("✅ **Solution verified mathematically**")
                
                # Add visualization note
                if computation_result.get("visualization"):
                    answer_parts.append("📊 **Graph/visualization generated** (see image data)")
                
                # Add alternative methods
                if computation_result.get("alternative_methods"):
                    answer_parts.append("**Alternative approaches:** " + ", ".join(computation_result["alternative_methods"]))
                
                return "\n\n".join(answer_parts)
            
            else:
                # Fallback to text-based answer with computation attempt
                fallback = computation_result.get("fallback_solution", "")
                text_answer = self._generate_text_answer(query, subject, metadata)
                return f"{fallback}\n\n{text_answer}" if fallback else text_answer
                
        except Exception as e:
            # Fallback to regular text answer
            return self._generate_text_answer(query, subject, metadata)
    
    def _generate_text_answer(self, query: str, subject: str, metadata: Dict) -> str:
        """Generate regular text-based answer"""
        # Build prompt from files
        prompt = self._build_prompt_from_files(query, subject, metadata)
        
        # Call LLM with retry logic
        return self._call_llm(prompt)
    
    def _build_prompt_from_files(self, query: str, subject: str, metadata: Dict) -> str:
        """Build prompt by combining general and subject-specific prompt files"""
        
        # Fix: Special handling for math problems
        if metadata.get("intent") == "solve" and subject == "mathematics":
            return f"Solve the math problem step-by-step. Problem: {query}. Answer format: Final Answer: <result>"
        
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
        """Call the LLM with retry logic"""
        payload = {
            "model": GEMINI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1000
        }
        
        # Retry logic: Try twice
        for attempt in range(2):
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
                    print(f"LLM API Error (attempt {attempt + 1}): Status {response.status_code}")
                    if attempt == 1:  # Last attempt
                        return "Error: Unable to generate answer due to LLM failure."
                        
            except Exception as e:
                print(f"LLM Exception (attempt {attempt + 1}): {str(e)}")
                if attempt == 1:  # Last attempt
                    return "Error: Unable to generate answer due to LLM failure."
        
        return "Error: Unable to generate answer due to LLM failure."
