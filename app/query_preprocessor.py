import re
import json
import requests
import logging
from typing import Dict, List, Optional
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

logger = logging.getLogger(__name__)

class QueryPreprocessor:
    """Master AI Agent - handles all intelligence through comprehensive prompting"""
    
    def __init__(self):
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
    
    def preprocess_query(self, query: str, context: Optional[Dict] = None) -> Dict:
        """Master AI analysis - one comprehensive prompt handles everything"""
        try:
            # Clean whitespace only
            cleaned_query = query.strip()
            cleaned_query = re.sub(r'\s+', ' ', cleaned_query)
            
            # Get conversation history from context if available
            conversation_history = context.get("conversation_history", []) if context else []
            pdf_file = context.get("pdf_file_path") if context else None
            
            # Master AI analysis
            decision = self._master_analysis(cleaned_query, conversation_history, pdf_file)
            
            return {
                "original_query": query,
                "cleaned_query": cleaned_query,
                "enhanced_query": cleaned_query,
                "metadata": decision.get("extracted_details", {}),
                "query_type": decision.get("query_type"),
                "next_action": decision.get("next_action"),
                "completeness": decision.get("completeness", 0.5),
                "missing_info": decision.get("missing_info", []),
                "clarification_question": decision.get("clarification_question"),
                "reasoning": decision.get("reasoning"),
                "preprocessing_success": decision.get("success", True)
            }
            
        except Exception as e:
            logger.error(f"Query preprocessing error: {str(e)}")
            return {
                "original_query": query,
                "cleaned_query": query,
                "enhanced_query": query,
                "metadata": {},
                "query_type": "general_question",
                "next_action": "generate_answer",
                "completeness": 0.5,
                "preprocessing_success": False,
                "error": str(e)
            }
    
    def _master_analysis(self, user_input: str, conversation_history: List[Dict] = None, pdf_file_path: str = None) -> Dict:
        """Master AI analysis - one comprehensive prompt"""
        
        history_str = ""
        if conversation_history:
            history_str = "\n".join([f"User: {h.get('user', '')}\nAI: {h.get('ai', '')}" for h in conversation_history[-3:]])
        
        pdf_context = "User has uploaded a PDF file." if pdf_file_path else "No PDF uploaded."
        
        prompt = f"""You are Zava, an intelligent educational AI agent for students worldwide.

YOUR CAPABILITIES:
- Understand ANY exam system globally (IB, AP, SAT, GCSE, WAEC, GCE, BEPC, Gaokao, NEET, JEE, Abitur, Baccalauréat, etc.)
- Search vector database for exam questions
- Search the web when database fails
- Execute code for mathematical problems
- Ask clarifying questions when information is incomplete
- Remember conversation history

EXAM QUESTION STRUCTURE (Universal):
- Required: exam_name, year, subject
- Optional: level, paper_number, question_number, sub_parts
- Examples: "IB Physics HL 2022 Paper 2 Q3b", "WAEC 2023 Chemistry Paper 1 Q5", "AP Calculus AB 2024 FRQ 2"

YOUR WORKFLOW:
1. ANALYZE the user's query
2. EXTRACT all available details (exam, year, subject, level, paper, question)
3. CHECK conversation history for missing details
4. ASSESS completeness (0.0-1.0) - do you have enough information?
5. DECIDE next action based on query type and completeness

DECISION LOGIC:
- If EXAM QUESTION with completeness >= 0.6 → "search_database"
- If EXAM QUESTION with completeness < 0.6 → "ask_clarification"
- If MATHEMATICAL PROBLEM (equations, calculations) → "execute_code"
- If GENERAL EDUCATIONAL QUESTION → "generate_answer"
- If VAGUE/UNCLEAR → "ask_clarification"

CONVERSATION HISTORY:
{history_str if history_str else "No previous conversation"}

PDF CONTEXT:
{pdf_context}

USER QUERY: "{user_input}"

ANALYZE AND RETURN JSON:
{{
  "query_type": "exam_question/math_problem/general_question/vague",
  "extracted_details": {{
    "exam_name": "IB/AP/WAEC/GCE/SAT/etc or null",
    "year": 2023 or null,
    "subject": "Physics/Math/Chemistry/etc or null",
    "level": "HL/SL/O-Level/A-Level/etc or null",
    "paper": 2 or null,
    "question": "3b" or null
  }},
  "completeness": 0.85,
  "missing_info": ["level", "paper"],
  "next_action": "search_database/ask_clarification/execute_code/generate_answer",
  "clarification_question": "Which level: HL or SL? Which paper number?" (only if asking),
  "reasoning": "Brief explanation of your decision"
}}

EXAMPLES:
"IB Physics HL 2022 Paper 2 Q3b" → exam_question, completeness: 1.0, search_database
"WAEC 2023 Chemistry Q5" → exam_question, completeness: 0.7, search_database (paper missing but searchable)
"help with calculus" → vague, completeness: 0.2, ask_clarification
"solve x² + 5x + 6 = 0" → math_problem, execute_code
"what is photosynthesis?" → general_question, generate_answer

Return ONLY valid JSON:"""

        try:
            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 600
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=20
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                decision = self._extract_json(ai_response)
                decision["success"] = True
                return decision
            else:
                logger.error(f"AI analysis failed: {response.status_code}")
                return {
                    "success": False,
                    "query_type": "general_question",
                    "extracted_details": {},
                    "completeness": 0.5,
                    "next_action": "generate_answer",
                    "reasoning": f"AI call failed: {response.status_code}"
                }
                
        except Exception as e:
            logger.error(f"Master analysis error: {str(e)}")
            return {
                "success": False,
                "query_type": "general_question",
                "extracted_details": {},
                "completeness": 0.5,
                "next_action": "generate_answer",
                "reasoning": str(e)
            }
    
    def _extract_json(self, ai_response: str) -> Dict:
        """Extract JSON from AI response"""
        try:
            # Try to find JSON in response
            if "```json" in ai_response:
                json_str = ai_response.split("```json")[1].split("```")[0].strip()
            elif "```" in ai_response:
                json_str = ai_response.split("```")[1].split("```")[0].strip()
            else:
                json_str = ai_response.strip()
            
            return json.loads(json_str)
        except Exception as e:
            logger.error(f"JSON extraction error: {str(e)}")
            # Return fallback structure
            return {
                "query_type": "general_question",
                "extracted_details": {},
                "completeness": 0.5,
                "missing_info": [],
                "next_action": "generate_answer",
                "reasoning": "Failed to parse AI response"
            }
