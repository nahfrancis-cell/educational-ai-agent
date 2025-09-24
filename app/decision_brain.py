import json
import requests
from typing import Dict, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

class DecisionState(TypedDict):
    user_input: str
    query_type: Optional[str]
    routing: Optional[str]
    metadata: Dict
    actions: Dict
    pdf_file_path: Optional[str]
    final_answer: Optional[str]
    processing_errors: List[str]

class QueryParser:
    def __init__(self):
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
        self.setup_graph()
        
        # Initialize tools (lazy loading to avoid circular imports)
        self._pdf_tool = None
        self._answer_generator = None
    
    @property
    def pdf_tool(self):
        if self._pdf_tool is None:
            from .simple_pdf_processor import SimplePDFProcessor
            self._pdf_tool = SimplePDFProcessor()
        return self._pdf_tool
    
    @property
    def answer_generator(self):
        if self._answer_generator is None:
            from .final_answer_generator import FinalAnswerGenerator
            self._answer_generator = FinalAnswerGenerator()
        return self._answer_generator
    
    def setup_graph(self):
        workflow = StateGraph(DecisionState)
        
        # Add decision and execution nodes
        workflow.add_node("analyze", self._analyze_input)
        workflow.add_node("route", self._create_routing)
        workflow.add_node("process_pdf", self._process_pdf_node)
        workflow.add_node("search_questions", self._search_questions_node)
        workflow.add_node("generate_answer", self._generate_answer_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Set entry point
        workflow.set_entry_point("analyze")
        
        # Add routing logic
        workflow.add_edge("analyze", "route")
        
        # Conditional routing based on decision
        workflow.add_conditional_edges(
            "route",
            self._route_to_execution,
            {
                "process_pdf": "process_pdf",
                "search_questions": "search_questions", 
                "direct_answer": "generate_answer",
                "error": "handle_error"
            }
        )
        
        # All processing paths lead to answer generation
        workflow.add_edge("process_pdf", "generate_answer")
        workflow.add_edge("search_questions", "generate_answer")
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("handle_error", END)
        
        self.graph = workflow.compile()
    
    def process_user_input(self, query: str, pdf_file_path: str = None, is_image: bool = False, is_scanned: bool = False) -> Dict:
        """Master Agent entry point - handles complete workflow"""
        initial_state = DecisionState(
            user_input=query,
            query_type=None,
            routing=None,
            metadata={},
            actions={},
            pdf_file_path=pdf_file_path,
            final_answer=None,
            processing_errors=[]
        )
        
        # Add context for different input types
        if pdf_file_path:
            initial_state["metadata"]["input_type"] = "pdf"
        elif is_image:
            initial_state["metadata"]["input_type"] = "image"
        elif is_scanned:
            initial_state["metadata"]["input_type"] = "scanned"
        else:
            initial_state["metadata"]["input_type"] = "text"
        
        # Run complete workflow
        result = self.graph.invoke(initial_state)
        
        return {
            "success": not bool(result["processing_errors"]),
            "query_type": result["query_type"],
            "routing_decision": result["routing"],
            "metadata": result["metadata"],
            "final_answer": result["final_answer"],
            "errors": result["processing_errors"]
        }
    
    def parse_and_route(self, query: str, is_pdf: bool = False, is_image: bool = False, is_scanned: bool = False) -> Dict:
        """Legacy interface - kept for backward compatibility"""
        return self.process_user_input(query, None, is_image, is_scanned)
    
    def _route_to_execution(self, state: DecisionState) -> str:
        """Route to appropriate execution node"""
        routing = state["routing"]
        
        if routing == "reject":
            return "error"
        elif routing in ["process_pdf"] or state["pdf_file_path"]:
            return "process_pdf"
        elif routing in ["database_first_then_web", "database_check_then_llm_generate"]:
            return "search_questions"
        else:
            return "direct_answer"
    
    def _process_pdf_node(self, state: DecisionState) -> DecisionState:
        """Process PDF and extract questions"""
        try:
            if not state["pdf_file_path"]:
                return {
                    **state,
                    "processing_errors": state["processing_errors"] + ["No PDF file provided"]
                }
            
            # Process PDF using existing tool
            pdf_result = self.pdf_tool.process_and_store_pdf(state["pdf_file_path"])
            
            if pdf_result.get("success"):
                # Update metadata with PDF info
                state["metadata"].update(pdf_result.get("exam_info", {}))
                
                return {
                    **state,
                    "metadata": {**state["metadata"], "pdf_processed": True, "questions_stored": pdf_result.get("processing_stats", {}).get("questions_stored", 0)}
                }
            else:
                return {
                    **state,
                    "processing_errors": state["processing_errors"] + [pdf_result.get("error", "PDF processing failed")]
                }
                
        except Exception as e:
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"PDF processing error: {str(e)}"]
            }
    
    def _search_questions_node(self, state: DecisionState) -> DecisionState:
        """Search for relevant questions in database"""
        try:
            # Search for similar questions
            search_results = self.pdf_tool.search_questions(
                query=state["user_input"],
                filters={
                    "subject": state["metadata"].get("subject"),
                    "exam_type": state["metadata"].get("exam_type")
                },
                limit=3
            )
            
            if search_results:
                # Add search context to metadata
                state["metadata"]["search_results"] = search_results
                state["metadata"]["context_found"] = True
            else:
                state["metadata"]["context_found"] = False
            
            return state
            
        except Exception as e:
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Search error: {str(e)}"]
            }
    
    def _generate_answer_node(self, state: DecisionState) -> DecisionState:
        """Generate final answer using appropriate context"""
        try:
            # Prepare context for answer generation
            context = state["user_input"]
            
            # Add search results if available
            if state["metadata"].get("search_results"):
                context += "\n\nRelevant context from database:\n"
                for result in state["metadata"]["search_results"][:2]:  # Top 2 results
                    context += f"- {result['content'][:200]}...\n"
            
            # Generate answer using existing tool
            final_answer = self.answer_generator.generate_answer(context, state["metadata"])
            
            return {
                **state,
                "final_answer": final_answer
            }
            
        except Exception as e:
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Answer generation error: {str(e)}"],
                "final_answer": "I apologize, but I encountered an error while generating your answer. Please try again."
            }
    
    def _handle_error_node(self, state: DecisionState) -> DecisionState:
        """Handle errors and provide helpful response"""
        if state["routing"] == "reject":
            error_message = "Sorry, Zava is for educational queries only. Try asking about exams (GCE, BEPC, Probatoire, Baccalauréat, WAEC), subjects, or academic topics!"
        else:
            error_message = "I encountered an issue processing your request. Please try rephrasing your question or check if your file is a valid educational document."
        
        return {
            **state,
            "final_answer": error_message
        }
    
    def _analyze_input(self, state: DecisionState) -> DecisionState:
        """Analyze input using AI reasoning - same logic as before"""
        input_type = state["metadata"].get("input_type", "text")
        
        # Handle empty visual submissions
        if input_type in ["image", "scanned"] and (not state["user_input"] or state["user_input"].strip() == ""):
            return {
                **state,
                "query_type": "non_processed",
                "metadata": {**state["metadata"], "subtype": "clarification"}
            }
        
        # Get AI decision
        ai_decision = self._get_ai_reasoning(state["user_input"], input_type)
        
        return {
            **state,
            "query_type": ai_decision.get("query_type"),
            "metadata": {**state["metadata"], **ai_decision.get("metadata", {})}
        }
    
    def _create_routing(self, state: DecisionState) -> DecisionState:
        """Create routing decision based on query type"""
        query_type = state["query_type"]
        metadata = state["metadata"]
        
        # Determine routing path
        routing = self._determine_routing_path(query_type, metadata)
        actions = self._get_enhanced_actions(routing, query_type)
        
        return {
            **state,
            "routing": routing,
            "actions": actions
        }
    
    def _get_ai_reasoning(self, query: str, input_type: str) -> Dict:
        """AI reasoning with 6-direction classification - same as before"""
        prompt = f"""You are Zava's educational query classifier for Cameroon and global education. Analyze this query and return ONLY valid JSON.

Query: "{query}"
Input Type: {input_type}

Classify into these 6 DIRECTIONS:

1. EXAM_RELATED: Specific exam questions with exam name, subject, year, question number
2. GENERAL_ACADEMIC: Homework, clarification, problem-solving (no exam context)
3. TEACHING_RESOURCE: Teaching requests, study plans, quiz generation
4. VISUAL_INPUT: Image-based queries, diagrams, scanned documents
5. PDF_BASED: PDF documents containing exam papers or educational content
6. NON_PROCESSED: Non-educational, unclear, or unsupported queries

Return ONLY this JSON:
{{
    "query_type": "exam_related/general_academic/teaching_resource/visual_input/pdf_based/non_processed",
    "metadata": {{
        "exam": "exam_name or null",
        "subject": "subject_name or null",
        "intent": "solve/explain/generate or null"
    }}
}}"""
        
        payload = {
            "model": GEMINI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 400
        }
        
        try:
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                return self._extract_json_response(ai_response)
            else:
                return self._fallback_classification(query, input_type)
                
        except Exception as e:
            return self._fallback_classification(query, input_type)
    
    def _determine_routing_path(self, query_type: str, metadata: Dict) -> str:
        """Routing logic for 6 directions"""
        routing_map = {
            "exam_related": "database_first_then_web",
            "general_academic": "direct_llm",
            "teaching_resource": "generate_quiz",
            "visual_input": "process_image",
            "pdf_based": "process_pdf",
            "non_processed": "reject"
        }
        
        return routing_map.get(query_type, "direct_llm")
    
    def _get_enhanced_actions(self, routing: str, query_type: str) -> Dict:
        """Action mapping for routing types"""
        actions_map = {
            "database_first_then_web": {
                "check_database": True,
                "search_web_if_not_found": True,
                "query_llm": True
            },
            "direct_llm": {
                "query_llm": True
            },
            "process_pdf": {
                "extract_questions": True,
                "chunk_with_context": True
            },
            "reject": {
                "reject_query": True
            }
        }
        
        return actions_map.get(routing, {"error": "Unknown routing"})
    
    def _extract_json_response(self, ai_response: str) -> Dict:
        """Extract JSON from AI response"""
        try:
            if "```json" in ai_response:
                json_str = ai_response.split("```json")[1].split("```")[0].strip()
            else:
                json_str = ai_response.strip()
            
            return json.loads(json_str)
        except:
            return {"query_type": "general_academic", "metadata": {}}
    
    def _fallback_classification(self, query: str, input_type: str) -> Dict:
        """Fallback classification"""
        return {
            "query_type": "general_academic",
            "metadata": {"intent": "explain"}
        }
