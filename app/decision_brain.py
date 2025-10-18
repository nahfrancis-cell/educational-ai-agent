import json
import requests
import logging
from typing import Dict, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL
from .prompts.prompt_builder import build_prompt

logger = logging.getLogger(__name__)

class DecisionState(TypedDict):
    user_input: str
    query_type: Optional[str]
    exam_details: Dict
    completeness_score: float
    clarification_history: List[str]
    routing: Optional[str]
    metadata: Dict
    actions: Dict
    pdf_file_path: Optional[str]
    final_answer: Optional[str]
    processing_errors: List[str]
    db_results: Optional[List[Dict]]
    state_path: List[str]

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
        self._pinecone_manager = None
        self._embedding_service = None
        self._query_preprocessor = None
        self._code_executor = None
        self._firecrawl_scraper = None
        self._data_ingestion = None
    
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
    
    @property
    def pinecone_manager(self):
        if self._pinecone_manager is None:
            from .pinecone_manager import PineconeManager
            self._pinecone_manager = PineconeManager()
        return self._pinecone_manager
    
    @property
    def embedding_service(self):
        if self._embedding_service is None:
            from .embedding_service import EmbeddingService
            self._embedding_service = EmbeddingService()
        return self._embedding_service
    
    @property
    def query_preprocessor(self):
        if self._query_preprocessor is None:
            from .query_preprocessor import QueryPreprocessor
            self._query_preprocessor = QueryPreprocessor()
        return self._query_preprocessor
    
    @property
    def code_executor(self):
        if self._code_executor is None:
            from .code_executor import CodeExecutor
            self._code_executor = CodeExecutor()
        return self._code_executor
    
    @property
    def firecrawl_scraper(self):
        if self._firecrawl_scraper is None:
            from .firecrawl_scraper import FirecrawlScraper
            self._firecrawl_scraper = FirecrawlScraper()
        return self._firecrawl_scraper
    
    @property
    def data_ingestion(self):
        if self._data_ingestion is None:
            from .data_ingestion import DataIngestion
            self._data_ingestion = DataIngestion()
        return self._data_ingestion
    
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
    
    @property
    def pinecone_manager(self):
        if self._pinecone_manager is None:
            from .pinecone_manager import PineconeManager
            self._pinecone_manager = PineconeManager()
        return self._pinecone_manager
    
    @property
    def embedding_service(self):
        if self._embedding_service is None:
            from .embedding_service import EmbeddingService
            self._embedding_service = EmbeddingService()
        return self._embedding_service
    
    def setup_graph(self):
        workflow = StateGraph(DecisionState)
        
        # Enhanced nodes with preprocessing and web scraping
        workflow.add_node("preprocess_query", self._preprocess_query_node)
        workflow.add_node("analyze", self._analyze_input)
        workflow.add_node("intent_classification", self._classify_intent_node)
        workflow.add_node("exam_detail_extraction", self._extract_exam_details_node)
        workflow.add_node("detail_validation", self._validate_details_node)
        workflow.add_node("clarification_request", self._request_clarification_node)
        workflow.add_node("db_search", self._db_search_node)
        workflow.add_node("web_scraping", self._web_scraping_node)
        workflow.add_node("process_pdf", self._process_pdf_node)
        workflow.add_node("search_questions", self._search_questions_node)
        workflow.add_node("code_execution", self._code_execution_node)
        workflow.add_node("generate_answer", self._generate_answer_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # ARCHITECTURE REQUIREMENT: Set entry point with preprocessing (VERIFIED)
        workflow.set_entry_point("preprocess_query")
        
        # Enhanced routing logic with preprocessing
        workflow.add_edge("preprocess_query", "analyze")
        workflow.add_edge("analyze", "intent_classification")
        
        # Intent classification routing
        workflow.add_conditional_edges(
            "intent_classification",
            self._route_after_intent,
            {
                "extract_exam_details": "exam_detail_extraction",
                "direct_processing": "generate_answer",
                "math_problem": "code_execution",
                "process_pdf": "process_pdf",
                "error": "handle_error"
            }
        )
        
        # Exam detail extraction routing
        workflow.add_conditional_edges(
            "exam_detail_extraction",
            self._route_after_extraction,
            {
                "validate_details": "detail_validation",
                "search_database": "db_search"
            }
        )
        
        # Detail validation routing
        workflow.add_conditional_edges(
            "detail_validation",
            self._route_after_validation,
            {
                "request_clarification": "clarification_request",
                "search_database": "db_search"
            }
        )
        
        # Database search routing with web scraping fallback
        workflow.add_conditional_edges(
            "db_search",
            self._route_after_db_search,
            {
                "generate_answer": "generate_answer",
                "web_scraping": "web_scraping",
                "search_questions": "search_questions"
            }
        )
        
        # Final edges
        workflow.add_edge("clarification_request", END)
        workflow.add_edge("process_pdf", "generate_answer")
        workflow.add_edge("web_scraping", "generate_answer")
        workflow.add_edge("search_questions", "generate_answer")
        workflow.add_edge("code_execution", "generate_answer")
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("handle_error", END)
        
        self.graph = workflow.compile()
    
    def process_user_input(self, query: str, pdf_file_path: str = None, is_image: bool = False, is_scanned: bool = False) -> Dict:
        """Master Agent entry point - uses master prompt for all decisions"""
        try:
            # Step 1: Master AI analysis (one comprehensive prompt)
            preprocessing_result = self.query_preprocessor.preprocess_query(
                query, 
                {"pdf_file_path": pdf_file_path}
            )
            
            if not preprocessing_result.get("preprocessing_success"):
                return {
                    "success": False,
                    "final_answer": "I encountered an error analyzing your query. Please try again.",
                    "error": preprocessing_result.get("error")
                }
            
            # Step 2: Execute based on AI's decision
            next_action = preprocessing_result.get("next_action")
            
            if next_action == "ask_clarification":
                return {
                    "success": True,
                    "final_answer": preprocessing_result.get("clarification_question", "Could you provide more details?"),
                    "query_type": preprocessing_result.get("query_type"),
                    "needs_clarification": True,
                    "metadata": preprocessing_result.get("metadata", {})
                }
            
            elif next_action == "search_database":
                return self._search_and_answer(preprocessing_result, query)
            
            elif next_action == "execute_code":
                return self._execute_math(preprocessing_result, query)
            
            elif next_action == "generate_answer":
                return self._generate_direct_answer(preprocessing_result, query)
            
            else:
                return {
                    "success": False,
                    "final_answer": "I'm not sure how to handle this query. Could you rephrase it?"
                }
                
        except Exception as e:
            logger.error(f"Process user input error: {str(e)}")
            return {
                "success": False,
                "final_answer": "I encountered an error processing your request.",
                "error": str(e)
            }
    
    def _search_and_answer(self, preprocessing_result: Dict, query: str) -> Dict:
        """Search database and generate answer"""
        try:
            metadata = preprocessing_result.get("metadata", {})
            
            # Try database search (simplified)
            db_results = []
            # TODO: Implement actual database search
            
            if db_results:
                answer = self.answer_generator.generate_answer(query, metadata)
                return {
                    "success": True,
                    "final_answer": answer,
                    "query_type": preprocessing_result.get("query_type"),
                    "metadata": metadata,
                    "sources": ["database"]
                }
            else:
                # Fallback to web search
                web_result = self.firecrawl_scraper.search_educational_content(
                    query, 
                    metadata.get("subject")
                )
                
                if web_result.get("success"):
                    answer = self.answer_generator.generate_answer(
                        query, 
                        {**metadata, "web_content": web_result.get("content")}
                    )
                    return {
                        "success": True,
                        "final_answer": answer,
                        "query_type": preprocessing_result.get("query_type"),
                        "metadata": metadata,
                        "sources": web_result.get("sources", [])
                    }
                else:
                    # Direct AI answer as last resort
                    return self._generate_direct_answer(preprocessing_result, query)
                    
        except Exception as e:
            logger.error(f"Search and answer error: {str(e)}")
            return self._generate_direct_answer(preprocessing_result, query)
    
    def _execute_math(self, preprocessing_result: Dict, query: str) -> Dict:
        """Execute mathematical computation"""
        try:
            metadata = preprocessing_result.get("metadata", {})
            result = self.code_executor.execute_mathematical_problem(
                query, 
                metadata.get("subject", "mathematics")
            )
            
            answer = result.get("solution", "I couldn't solve this problem.")
            
            return {
                "success": True,
                "final_answer": answer,
                "query_type": "math_problem",
                "metadata": metadata,
                "computation_result": result
            }
            
        except Exception as e:
            logger.error(f"Math execution error: {str(e)}")
            return {
                "success": False,
                "final_answer": "I encountered an error solving this problem.",
                "error": str(e)
            }
    
    def _generate_direct_answer(self, preprocessing_result: Dict, query: str) -> Dict:
        """Generate direct answer using AI"""
        try:
            metadata = preprocessing_result.get("metadata", {})
            answer = self.answer_generator.generate_answer(query, metadata)
            
            return {
                "success": True,
                "final_answer": answer,
                "query_type": preprocessing_result.get("query_type", "general_question"),
                "metadata": metadata
            }
            
        except Exception as e:
            logger.error(f"Direct answer error: {str(e)}")
            return {
                "success": False,
                "final_answer": "I couldn't generate an answer. Please try rephrasing your question.",
                "error": str(e)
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
            return "db_search"  # Route to database search first
        else:
            return "direct_answer"
    
    def _route_after_db_search(self, state: DecisionState) -> str:
        """AI-powered routing after database search"""
        try:
            db_results = state.get("db_results", [])
            query = state.get("user_input", "")
            query_type = state.get("query_type", "")
            
            prompt = f"""You are an educational AI agent. The database search has completed. Decide the next step.

Query: "{query}"
Query Type: {query_type}
Database Results Found: {len(db_results)} results
Database Results Quality: {"Good" if db_results else "None"}

DECISION LOGIC:
1. If database found good results → "generate_answer" (use database content)
2. If no database results AND this is a specific exam question → "web_scraping" (search web for exam content)
3. If no database results AND this is a general question → "search_questions" (use legacy search or direct AI)

Context: Database search was performed because this was classified as needing external content. Now decide based on results.

Return ONLY one of: generate_answer, web_scraping, search_questions"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 50
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                routing = response.json()["choices"][0]["message"]["content"].strip()
                valid_routes = ["generate_answer", "web_scraping", "search_questions"]
                
                if routing in valid_routes:
                    return routing
            
            # Fallback logic
            if db_results and len(db_results) > 0:
                return "generate_answer"
            elif query_type == "exam_related":
                return "web_scraping"
            else:
                return "search_questions"
                
        except Exception as e:
            logger.error(f"AI database routing error: {str(e)}")
            # Safe fallback
            return "generate_answer" if db_results else "search_questions"
    
    def _db_search_node(self, state: DecisionState) -> DecisionState:
        """Search for relevant content in Pinecone vector database"""
        try:
            # Check if database is available
            if not self.pinecone_manager.is_available():
                logger.warning("Pinecone database not available")
                return {
                    **state,
                    "db_results": [],
                    "metadata": {**state["metadata"], "db_available": False}
                }
            
            # Generate embedding for the query
            query_embedding = self.embedding_service.generate_embedding(state["user_input"])
            
            if not query_embedding:
                logger.warning("Failed to generate embedding for query")
                return {
                    **state,
                    "db_results": [],
                    "metadata": {**state["metadata"], "embedding_failed": True}
                }
            
            # Build filters from metadata
            filters = {}
            metadata = state["metadata"]
            if metadata.get("subject"):
                filters["subject"] = metadata["subject"]
            if metadata.get("exam_type"):
                filters["exam_type"] = metadata["exam_type"]
            if metadata.get("year"):
                filters["year"] = metadata["year"]
            
            # Search the database (CONNECTED TO PINECONE)
            db_results = self.pinecone_manager.query_vectors(
                query_embedding=query_embedding,
                filters=filters,
                top_k=3
            )
            
            logger.info(f"Pinecone search returned {len(db_results)} results")
            
            # Update state with results
            return {
                **state,
                "db_results": db_results,
                "metadata": {
                    **state["metadata"], 
                    "db_search_performed": True,
                    "db_results_count": len(db_results),
                    "filters_used": filters
                }
            }
            
        except Exception as e:
            logger.error(f"Database search error: {str(e)}")
            return {
                **state,
                "db_results": [],
                "processing_errors": state["processing_errors"] + [f"Database search failed: {str(e)}"]
            }
    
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
    
    def _process_pdf_node(self, state: DecisionState) -> DecisionState:
        """Enhanced PDF processing with AI-powered content analysis and embedding"""
        try:
            if not state["pdf_file_path"]:
                return {
                    **state,
                    "processing_errors": state["processing_errors"] + ["No PDF file provided"]
                }
            
            # Process PDF using existing tool
            pdf_result = self.pdf_tool.process_and_store_pdf(state["pdf_file_path"])
            
            if pdf_result.get("success"):
                # AI-powered analysis of PDF content
                pdf_analysis = self._analyze_pdf_content(pdf_result, state["user_input"])
                
                # ARCHITECTURE REQUIREMENT: Chunk and embed PDF content
                if pdf_result.get("extracted_text"):
                    # Create metadata for storage
                    storage_metadata = {
                        **state["metadata"],
                        **pdf_result.get("exam_info", {}),
                        "source": "pdf_upload",
                        "filename": state.get("pdf_filename", "unknown.pdf")
                    }
                    
                    # Embed document (chunks, embeds, and prepares for storage)
                    vectors = self.embedding_service.embed_document(
                        pdf_result["extracted_text"],
                        storage_metadata
                    )
                    
                    # Store in Pinecone
                    if vectors:
                        self.pinecone_manager.upsert_vectors(vectors)
                        logger.info(f"Stored {len(vectors)} vectors in Pinecone from PDF")
                
                # Update metadata with PDF info and AI analysis
                enhanced_metadata = {
                    **state["metadata"],
                    **pdf_result.get("exam_info", {}),
                    "pdf_analysis": pdf_analysis,
                    "pdf_processed": True,
                    "questions_stored": pdf_result.get("processing_stats", {}).get("questions_stored", 0),
                    "content_indexed": True
                }
                
                return {
                    **state,
                    "metadata": enhanced_metadata,
                    "state_path": state["state_path"] + ["process_pdf"]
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
    
    def _analyze_pdf_content(self, pdf_result: Dict, user_query: str) -> Dict:
        """AI-powered analysis of PDF content relevance"""
        try:
            content_summary = pdf_result.get("processing_stats", {})
            
            prompt = f"""Analyze this PDF processing result in relation to the user's query.

User Query: "{user_query}"
PDF Processing Stats: {content_summary}
PDF Exam Info: {pdf_result.get("exam_info", {})}

Determine:
1. How relevant is this PDF to the user's query?
2. What specific content should be prioritized?
3. What follow-up actions are recommended?

Return JSON with: {{"relevance_score": 0.0-1.0, "priority_content": ["item1", "item2"], "recommendations": ["action1", "action2"], "content_type": "exam_questions/study_material/other"}}

Return ONLY valid JSON:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 300
            }
            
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
                return {"relevance_score": 0.5, "priority_content": [], "recommendations": []}
                
        except Exception as e:
            logger.error(f"PDF content analysis error: {str(e)}")
            return {"relevance_score": 0.5, "priority_content": [], "recommendations": []}
    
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
            # Ensure subject is set from metadata
            metadata = state["metadata"].copy()
            if not metadata.get("subject") and metadata.get("intent") == "solve":
                metadata["subject"] = "mathematics"
            
            # Prepare context for answer generation
            context = state["user_input"]
            
            # Add database results if available (priority over legacy search)
            if state.get("db_results") and len(state["db_results"]) > 0:
                context += "\n\nRelevant context from database:\n"
                for result in state["db_results"][:2]:  # Top 2 results
                    context += f"- {result['content'][:200]}...\n"
                metadata["sources"] = [f"Database match (score: {result['score']:.2f})" for result in state["db_results"][:2]]
            
            # Fallback to legacy search results if no database results
            elif state["metadata"].get("search_results"):
                context += "\n\nRelevant context from search:\n"
                for result in state["metadata"]["search_results"][:2]:  # Top 2 results
                    context += f"- {result['content'][:200]}...\n"
                metadata["sources"] = ["Legacy search results"]
            
            # Generate answer using existing tool
            final_answer = self.answer_generator.generate_answer(context, metadata)
            
            # Ensure success is true if we got a valid answer
            success = not final_answer.startswith("Error:")
            
            return {
                **state,
                "final_answer": final_answer,
                "metadata": {**state["metadata"], **metadata},
                "processing_errors": [] if success else state["processing_errors"] + ["Answer generation failed"]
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
        """AI reasoning with 6-direction classification"""
        prompt = f"""Classify the query into one of six types: exam_related, general_academic, teaching_resource, visual_input, pdf_based, non_processed. Identify the subject (e.g., mathematics, physics) and intent (e.g., solve, explain). Return JSON with query_type, subject, intent, metadata.

Examples:
'What is 2+2?' → {{"query_type": "general_academic", "subject": "mathematics", "intent": "solve", "metadata": {{"input_type": "text"}}}}
'Solve x² + 2x - 3 = 0' → {{"query_type": "general_academic", "subject": "mathematics", "intent": "solve", "metadata": {{"input_type": "text"}}}}
'WAEC 2023 Math Q1' → {{"query_type": "exam_related", "subject": "mathematics", "intent": "solve", "metadata": {{"exam": "WAEC", "year": 2023}}}}

Query: "{query}"
Input Type: {input_type}

Return ONLY valid JSON:"""
        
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
        """Fallback classification with math detection"""
        query_lower = query.lower()
        
        # Math detection
        math_indicators = ["+", "-", "*", "/", "solve", "calculate", "equation", "x²", "derivative", "integral", "algebra"]
        if any(indicator in query_lower for indicator in math_indicators):
            return {
                "query_type": "general_academic",
                "metadata": {
                    "subject": "mathematics",
                    "intent": "solve",
                    "input_type": input_type
                }
            }
        
        # Default fallback
        return {
            "query_type": "general_academic",
            "metadata": {
                "subject": None,
                "intent": "explain",
                "input_type": input_type
            }
        }
    
    # Enhanced AI Agent Node Implementations for Step 3
    def _preprocess_query_node(self, state: DecisionState) -> DecisionState:
        """AI-powered query preprocessing node"""
        try:
            # Preprocess the query using AI
            preprocessing_result = self.query_preprocessor.preprocess_query(
                state["user_input"], 
                state.get("metadata", {})
            )
            
            # Update state with preprocessed information
            enhanced_metadata = {**state["metadata"], **preprocessing_result["metadata"]}
            enhanced_metadata["preprocessing"] = {
                "enhanced_query": preprocessing_result["enhanced_query"],
                "complexity": preprocessing_result["complexity"],
                "suggestions": preprocessing_result["suggestions"],
                "context_enrichment": preprocessing_result["context_enrichment"]
            }
            
            return {
                **state,
                "user_input": preprocessing_result["enhanced_query"],  # Use enhanced query
                "metadata": enhanced_metadata,
                "state_path": state["state_path"] + ["preprocess_query"]
            }
            
        except Exception as e:
            logger.error(f"Query preprocessing error: {str(e)}")
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Preprocessing failed: {str(e)}"],
                "state_path": state["state_path"] + ["preprocess_query"]
            }
    
    def _classify_intent_node(self, state: DecisionState) -> DecisionState:
        """Enhanced AI-powered intent classification with preprocessing context"""
        try:
            # Get preprocessing context
            preprocessing_context = state["metadata"].get("preprocessing", {})
            complexity = preprocessing_context.get("complexity", "moderate")
            context_enrichment = preprocessing_context.get("context_enrichment", {})
            
            # Enhanced AI reasoning with more context
            prompt = f"""Classify this educational query with enhanced context understanding.

Original Query: "{state["user_input"]}"
Complexity Level: {complexity}
Context Enrichment: {context_enrichment}
Preprocessing Metadata: {state["metadata"]}

Classify into one of: exam_related, general_academic, teaching_resource, visual_input, pdf_based, non_processed

Consider:
- Educational context and complexity
- Exam-specific terminology
- Subject matter depth
- Required reasoning approach

Return JSON with: {{"query_type": "type", "subject": "subject", "intent": "intent", "confidence": 0.0-1.0, "reasoning": "explanation"}}

Return ONLY valid JSON:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 300
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                classification = self._extract_json_response(ai_response)
                
                return {
                    **state,
                    "query_type": classification.get("query_type", "general_academic"),
                    "metadata": {
                        **state["metadata"], 
                        "subject": classification.get("subject"),
                        "intent": classification.get("intent"),
                        "confidence": classification.get("confidence", 0.7),
                        "reasoning": classification.get("reasoning", "")
                    },
                    "state_path": state["state_path"] + ["intent_classification"]
                }
            else:
                # Fallback to basic classification
                return self._fallback_intent_classification(state)
                
        except Exception as e:
            logger.error(f"Enhanced intent classification error: {str(e)}")
            return self._fallback_intent_classification(state)
    
    def _fallback_intent_classification(self, state: DecisionState) -> DecisionState:
        """Fallback intent classification"""
        query_lower = state["user_input"].lower()
        
        # Basic classification logic
        if any(exam in query_lower for exam in ["waec", "gce", "bepc", "exam", "question"]):
            query_type = "exam_related"
        elif any(math in query_lower for math in ["solve", "calculate", "equation", "math"]):
            query_type = "general_academic"
        else:
            query_type = "general_academic"
        
        return {
            **state,
            "query_type": query_type,
            "metadata": {**state["metadata"], "fallback_classification": True},
            "state_path": state["state_path"] + ["intent_classification"]
        }
    
    def _extract_exam_details_node(self, state: DecisionState) -> DecisionState:
        """Enhanced AI-powered exam detail extraction with comprehensive metadata"""
        try:
            prompt = f"""Extract comprehensive exam details from this educational query. 

Query: "{state["user_input"]}"
Context: {state["metadata"]}

EXTRACT ALL POSSIBLE DETAILS:

EXAM TYPES & LEVELS:
- GCE: O-Level, A-Level (AS/A2)
- WAEC: Senior Secondary
- BEPC: Junior Secondary  
- Probatoire: First Year University Prep
- Baccalauréat: Final Year Secondary

REQUIRED DETAILS TO EXTRACT:
1. exam_type: GCE, WAEC, BEPC, Probatoire, Baccalauréat
2. level: O-Level, A-Level, AS, A2, etc.
3. paper: Paper 1, Paper 2, Paper 3, Practical
4. subject: Biology, Chemistry, Physics, Mathematics, etc.
5. year: 2020, 2021, 2022, 2023, 2024, 2025
6. question_number: 1, 2, 3, 4, 5, etc.
7. question_part: (a), (b), (c), (i), (ii), (iii)
8. session: May/June, October/November

COMPLETENESS SCORING:
- GCE: exam_type(20%) + level(20%) + paper(15%) + subject(15%) + year(15%) + question(15%) = 100%
- WAEC: exam_type(25%) + paper(20%) + subject(20%) + year(20%) + question(15%) = 100%
- Others: exam_type(30%) + subject(25%) + year(25%) + question(20%) = 100%

Return JSON with extracted details and completeness_score (0.0-1.0):
{{"exam_type": "type", "level": "level", "paper": "paper", "subject": "subject", "year": year, "question_number": number, "question_part": "part", "session": "session", "completeness_score": 0.0-1.0, "missing_fields": ["field1", "field2"]}}

Return ONLY valid JSON:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 400
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                exam_details = self._extract_json_response(ai_response)
                
                return {
                    **state,
                    "exam_details": exam_details,
                    "completeness_score": exam_details.get("completeness_score", 0.5),
                    "metadata": {**state["metadata"], **exam_details},
                    "state_path": state["state_path"] + ["exam_detail_extraction"]
                }
            else:
                # Fallback to basic extraction
                return self._fallback_exam_extraction(state)
                
        except Exception as e:
            logger.error(f"Enhanced exam detail extraction error: {str(e)}")
            return self._fallback_exam_extraction(state)
    
    def _validate_details_node(self, state: DecisionState) -> DecisionState:
        """Context-aware detail validation with PDF and history checking"""
        try:
            exam_details = state.get("exam_details", {})
            missing_fields = exam_details.get("missing_fields", [])
            query = state["user_input"]
            has_pdf = bool(state.get("pdf_file_path"))
            
            prompt = f"""Validate exam details and determine if we can proceed or need clarification.

Query: "{query}"
Extracted Details: {exam_details}
Missing Fields: {missing_fields}
Has PDF File: {has_pdf}
Conversation History: {state.get("clarification_history", [])}

VALIDATION LOGIC:

CONTEXT SOURCES TO CHECK:
1. PDF Metadata: If PDF uploaded, it might contain level/paper info
2. Conversation History: User might have mentioned level before
3. Query Context: Implicit details in the question phrasing

VALIDATION RULES:
- If critical fields missing BUT PDF available → suggest extracting from PDF
- If critical fields missing AND no context → request specific clarification
- If sufficient details for search → proceed to database

CRITICAL FIELDS BY EXAM:
- GCE: level + paper + question (minimum for effective search)
- WAEC: paper + question (minimum for effective search)
- Others: question + year (minimum for effective search)

Return JSON: {{"validation_result": "sufficient/insufficient", "can_extract_from_pdf": true/false, "recommendation": "proceed/clarify/extract_pdf", "priority_missing": "most_critical_field"}}

Return ONLY valid JSON:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 300
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                validation = self._extract_json_response(ai_response)
                
                return {
                    **state,
                    "metadata": {**state["metadata"], "validation": validation},
                    "state_path": state["state_path"] + ["detail_validation"]
                }
            else:
                # Fallback validation
                validation = {
                    "validation_result": "sufficient" if state.get("completeness_score", 0) > 0.6 else "insufficient",
                    "recommendation": "proceed" if state.get("completeness_score", 0) > 0.6 else "clarify"
                }
                return {
                    **state,
                    "metadata": {**state["metadata"], "validation": validation},
                    "state_path": state["state_path"] + ["detail_validation"]
                }
                
        except Exception as e:
            logger.error(f"Context-aware validation error: {str(e)}")
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Validation failed: {str(e)}"]
            }
    
    def _request_clarification_node(self, state: DecisionState) -> DecisionState:
        """Intelligent clarification with context awareness and specific questions"""
        try:
            exam_details = state.get("exam_details", {})
            missing_fields = exam_details.get("missing_fields", [])
            query = state["user_input"]
            
            prompt = f"""Generate intelligent clarification questions for this incomplete exam query.

Original Query: "{query}"
Extracted Details: {exam_details}
Missing Fields: {missing_fields}
Conversation History: {state.get("clarification_history", [])}

INTELLIGENT CLARIFICATION RULES:

For GCE Questions:
- If missing level: "Is this for GCE O-Level or A-Level?"
- If missing paper: "Which paper: Paper 1 (Multiple Choice), Paper 2 (Theory), or Paper 3 (Practical)?"
- If missing session: "Which session: May/June or October/November?"

For WAEC Questions:
- If missing paper: "Which paper: Paper 1, Paper 2, or Paper 3?"
- If missing subject details: "Which specific subject area within [subject]?"

For All Exams:
- If missing question part: "Which part of the question: (a), (b), (c), or the entire question?"
- If missing year: "Which year's exam paper?"

CONTEXT AWARENESS:
- Check if user mentioned level in conversation history
- If PDF was uploaded, suggest extracting details from PDF
- Be specific, not generic

Generate a helpful, specific clarification request that asks for the MOST CRITICAL missing information first:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 200
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                clarification_msg = response.json()["choices"][0]["message"]["content"].strip()
            else:
                # Intelligent fallback based on missing fields
                clarification_msg = self._generate_specific_clarification(exam_details, missing_fields)
            
            return {
                **state,
                "final_answer": clarification_msg,
                "clarification_history": state["clarification_history"] + [clarification_msg],
                "state_path": state["state_path"] + ["clarification_request"]
            }
            
        except Exception as e:
            logger.error(f"Intelligent clarification error: {str(e)}")
            return {
                **state,
                "final_answer": self._generate_specific_clarification(state.get("exam_details", {}), []),
                "processing_errors": state["processing_errors"] + [f"Clarification generation failed: {str(e)}"]
            }
    
    def _generate_specific_clarification(self, exam_details: Dict, missing_fields: List) -> str:
        """Generate specific clarification based on missing fields"""
        exam_type = exam_details.get("exam_type", "").upper()
        
        if "level" in missing_fields and exam_type == "GCE":
            return "I need to know the level: Is this for GCE O-Level or A-Level?"
        elif "paper" in missing_fields:
            return f"Which paper is this for: Paper 1, Paper 2, or Paper 3?"
        elif "year" in missing_fields:
            return "Which year's exam paper are you referring to?"
        elif "question_part" in missing_fields:
            return "Which part of the question: (a), (b), (c), or the entire question?"
        else:
            return f"I need more specific details about this {exam_type} question. Could you provide the level, paper number, and question part?"
    
    def _code_execution_node(self, state: DecisionState) -> DecisionState:
        """Enhanced mathematical computation using code executor"""
        try:
            query = state["user_input"]
            subject = state["metadata"].get("subject", "mathematics")
            
            # Use the code executor for mathematical problems
            computation_result = self.code_executor.execute_mathematical_problem(query, subject)
            
            return {
                **state,
                "metadata": {
                    **state["metadata"], 
                    "computation_result": computation_result,
                    "has_visualization": bool(computation_result.get("visualization"))
                },
                "state_path": state["state_path"] + ["code_execution"]
            }
                
        except Exception as e:
            logger.error(f"Code execution error: {str(e)}")
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Math processing failed: {str(e)}"]
            }
    
    def _web_scraping_node(self, state: DecisionState) -> DecisionState:
        """AI-powered web scraping for educational content when database fails"""
        try:
            query = state["user_input"]
            subject = state["metadata"].get("subject")
            
            logger.info(f"Starting web scraping for query: {query}")
            
            # Step 1: Search and scrape educational content
            scraping_result = self.firecrawl_scraper.search_educational_content(query, subject)
            
            if not scraping_result.get("success"):
                logger.warning(f"Web scraping failed: {scraping_result.get('error')}")
                return {
                    **state,
                    "metadata": {
                        **state["metadata"], 
                        "web_scraping_attempted": True,
                        "web_scraping_failed": True,
                        "web_scraping_error": scraping_result.get("error")
                    },
                    "state_path": state["state_path"] + ["web_scraping"]
                }
            
            # Step 2: Process and ingest the scraped content (CHUNK AND EMBED)
            ingestion_result = self.data_ingestion.process_web_content(scraping_result, query, subject)
            
            if ingestion_result.get("success"):
                # Step 3: Embed and store in Pinecone (ARCHITECTURE REQUIREMENT)
                processed_content = ingestion_result.get("processed_content")
                if processed_content:
                    # Create metadata for storage
                    storage_metadata = {
                        **state["metadata"],
                        "source": "web_scraping",
                        "query": query,
                        "subject": subject,
                        "timestamp": str(state.get("timestamp", ""))
                    }
                    
                    # Embed document
                    vectors = self.embedding_service.embed_document(
                        processed_content,
                        storage_metadata
                    )
                    
                    # Store in Pinecone
                    if vectors:
                        self.pinecone_manager.upsert_vectors(vectors)
                        logger.info(f"Stored {len(vectors)} vectors in Pinecone from web content")
                
                # Successfully scraped and processed content
                enhanced_metadata = {
                    **state["metadata"],
                    "web_scraping_performed": True,
                    "web_sources": scraping_result.get("sources", []),
                    "web_content_quality": ingestion_result.get("relevance_score", 0.5),
                    "web_chunk_count": ingestion_result.get("chunk_count", 0),
                    "content_indexed": True
                }
                
                return {
                    **state,
                    "web_content": ingestion_result.get("processed_content"),
                    "metadata": enhanced_metadata,
                    "state_path": state["state_path"] + ["web_scraping"]
                }
            else:
                # Content processing failed
                return {
                    **state,
                    "metadata": {
                        **state["metadata"], 
                        "web_scraping_attempted": True,
                        "content_processing_failed": True
                    },
                    "processing_errors": state["processing_errors"] + ["Web content processing failed"],
                    "state_path": state["state_path"] + ["web_scraping"]
                }
                
        except Exception as e:
            logger.error(f"Web scraping node error: {str(e)}")
            return {
                **state,
                "processing_errors": state["processing_errors"] + [f"Web scraping failed: {str(e)}"],
                "metadata": {**state["metadata"], "web_scraping_attempted": True, "web_scraping_error": str(e)}
            }
    
    # Enhanced AI-Powered Routing Methods for Step 3
    def _route_after_intent(self, state: DecisionState) -> str:
        """AI-powered routing with contextual understanding"""
        try:
            query = state.get("user_input", "")
            query_type = state.get("query_type")
            metadata = state.get("metadata", {})
            
            prompt = f"""You are an educational AI agent's decision brain. Analyze this query and decide the optimal next step.

Query: "{query}"
Query Type: {query_type}
Metadata: {metadata}
Has PDF: {bool(state.get("pdf_file_path"))}

COMPREHENSIVE EXAM QUESTION DETECTION RULES:

EXAM TYPES & REQUIRED DETAILS:
- GCE: Needs Level (O-Level/A-Level) + Paper (1/2/3) + Question + Year
- WAEC: Needs Paper + Question + Year + Subject
- BEPC: Needs Question + Year + Subject
- Probatoire: Needs Question + Year + Subject
- Baccalauréat: Needs Question + Year + Subject

DECISION LOGIC:
1. If query mentions EXAM NAME + YEAR + QUESTION (even if missing level/paper) → "extract_exam_details"
   Examples: "GCE 2023 Biology Question 1", "WAEC 2022 Math Question 5", "BEPC 2024 Chemistry Q3"

2. If query is MATHEMATICAL COMPUTATION → "math_problem"
   Examples: "Solve x² + 5x = 0", "Calculate 2+2", "Find derivative of x³"

3. If PDF file present → "process_pdf"

4. If query is GENERAL EDUCATIONAL (no exam reference) → "direct_processing"
   Examples: "What is photosynthesis?", "Explain gravity", "How does DNA work?"

5. If unclear/problematic → "error"

CRITICAL: Any mention of exam name + year + question = exam question (even if incomplete details)

Current Query Analysis:
- Contains exam name? {any(exam in query.lower() for exam in ['gce', 'waec', 'bepc', 'probatoire', 'baccalauréat'])}
- Contains year? {'Yes' if any(year in query for year in ['2020', '2021', '2022', '2023', '2024', '2025']) else 'No'}
- Contains question reference? {'Yes' if any(q in query.lower() for q in ['question', 'q1', 'q2', 'q3', 'paper']) else 'No'}

Return ONLY one of: extract_exam_details, math_problem, process_pdf, direct_processing, error"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 100
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                routing = response.json()["choices"][0]["message"]["content"].strip()
                valid_routes = ["extract_exam_details", "math_problem", "process_pdf", "direct_processing", "error"]
                
                if routing in valid_routes:
                    logger.info(f"AI routing decision: {routing} for query: {query[:50]}...")
                    return routing
            
            # Fallback to simple AI classification
            return self._fallback_ai_routing(state)
                
        except Exception as e:
            logger.error(f"AI routing error: {str(e)}")
            return self._fallback_ai_routing(state)
    
    def _fallback_ai_routing(self, state: DecisionState) -> str:
        """Fallback AI routing when main routing fails"""
        query_type = state.get("query_type")
        query = state.get("user_input", "").lower()
        
        # Simple AI-based fallback
        if state.get("pdf_file_path"):
            return "process_pdf"
        elif query_type == "exam_related":
            return "extract_exam_details"
        elif "solve" in query or "calculate" in query or "=" in query:
            return "math_problem"
        else:
            return "direct_processing"
    
    def _route_after_extraction(self, state: DecisionState) -> str:
        """AI-powered routing with comprehensive exam detail analysis"""
        try:
            completeness_score = state.get("completeness_score", 0.0)
            exam_details = state.get("exam_details", {})
            missing_fields = exam_details.get("missing_fields", [])
            query = state.get("user_input", "")
            
            prompt = f"""Analyze exam detail extraction results and decide next step.

Original Query: "{query}"
Extracted Details: {exam_details}
Completeness Score: {completeness_score} (0.0 = no details, 1.0 = complete)
Missing Fields: {missing_fields}

DECISION LOGIC:
1. If completeness >= 0.7 (70%+ complete) → "search_database" (sufficient details to search)
2. If completeness 0.4-0.7 (partial details) → "validate_details" (check what's missing)
3. If completeness < 0.4 (very incomplete) → "request_clarification" (ask for critical details)

CRITICAL FIELDS BY EXAM TYPE:
- GCE: Must have level + paper + question for effective search
- WAEC: Must have paper + question for effective search
- Others: Must have question + year for effective search

Consider: Can we search effectively with current details?

Return ONLY one of: search_database, request_clarification, validate_details"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 50
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                routing = response.json()["choices"][0]["message"]["content"].strip()
                valid_routes = ["search_database", "request_clarification", "validate_details"]
                
                if routing in valid_routes:
                    return routing
            
            # Enhanced fallback based on exam type and completeness
            exam_type = exam_details.get("exam_type", "").upper()
            
            if completeness_score >= 0.7:
                return "search_database"
            elif completeness_score < 0.4 or (exam_type == "GCE" and "level" in missing_fields):
                return "request_clarification"
            else:
                return "validate_details"
                
        except Exception as e:
            logger.error(f"Enhanced extraction routing error: {str(e)}")
            return "search_database" if completeness_score >= 0.6 else "request_clarification"
    
    def _route_after_validation(self, state: DecisionState) -> str:
        """AI-powered routing after detail validation"""
        try:
            completeness_score = state.get("completeness_score", 0.0)
            validation = state.get("metadata", {}).get("validation", {})
            query = state.get("user_input", "")
            
            prompt = f"""You are an educational AI agent. Details have been validated. Decide the next step.

Query: "{query}"
Completeness Score: {completeness_score}
Validation Results: {validation}

DECISION LOGIC:
1. If validation shows "sufficient" details → "search_database" (proceed with search)
2. If validation shows "insufficient" details → "request_clarification" (ask for more info)
3. If unclear → use completeness score (>0.5 = search, ≤0.5 = clarify)

The goal is to only search when we have enough information to find relevant exam content.

Return ONLY one of: search_database, request_clarification"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 50
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                routing = response.json()["choices"][0]["message"]["content"].strip()
                valid_routes = ["search_database", "request_clarification"]
                
                if routing in valid_routes:
                    return routing
            
            # Fallback logic
            if validation.get("validation_result") == "sufficient" or completeness_score > 0.5:
                return "search_database"
            else:
                return "request_clarification"
                
        except Exception as e:
            logger.error(f"AI validation routing error: {str(e)}")
            return "search_database" if completeness_score > 0.5 else "request_clarification"
    
    def _fallback_exam_extraction(self, state: DecisionState) -> DecisionState:
        """Fallback exam detail extraction"""
        query = state["user_input"].lower()
        details = {}
        
        # Basic extraction
        exam_types = ["gce", "waec", "bepc", "probatoire", "baccalauréat"]
        for exam in exam_types:
            if exam in query:
                details["exam_type"] = exam.upper()
                break
        
        import re
        year_match = re.search(r'\b(20\d{2})\b', query)
        if year_match:
            details["year"] = int(year_match.group(1))
        
        if state["metadata"].get("subject"):
            details["subject"] = state["metadata"]["subject"]
        
        # Calculate completeness
        required_fields = ["exam_type", "subject", "year"]
        present_fields = sum(1 for field in required_fields if details.get(field))
        completeness_score = present_fields / len(required_fields)
        
        return {
            **state,
            "exam_details": details,
            "completeness_score": completeness_score,
            "metadata": {**state["metadata"], **details},
            "state_path": state["state_path"] + ["exam_detail_extraction"]
        }
