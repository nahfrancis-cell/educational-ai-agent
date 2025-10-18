import re
import requests
import logging
from typing import Dict, List, Optional, Tuple
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

logger = logging.getLogger(__name__)

class DataIngestion:
    """Process and ingest web-scraped educational content for AI consumption"""
    
    def __init__(self):
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
    
    def process_web_content(self, scraped_data: Dict, query: str, subject: str = None) -> Dict:
        """Main processing pipeline for web-scraped educational content"""
        try:
            if not scraped_data.get("success") or not scraped_data.get("content"):
                return {"success": False, "error": "No content to process"}
            
            content = scraped_data["content"]
            sources = scraped_data.get("sources", [])
            
            # Step 1: Clean and structure content
            cleaned_content = self._clean_content(content)
            
            # Step 2: Extract educational metadata
            metadata = self._extract_educational_metadata(cleaned_content, query, subject)
            
            # Step 3: Chunk content for better AI processing
            chunks = self._chunk_content(cleaned_content, metadata)
            
            # Step 4: Rank chunks by relevance
            ranked_chunks = self._rank_chunks_by_relevance(chunks, query)
            
            # Step 5: Generate final processed content
            final_content = self._generate_final_content(ranked_chunks, query, metadata)
            
            return {
                "success": True,
                "processed_content": final_content,
                "metadata": metadata,
                "sources": sources,
                "chunk_count": len(chunks),
                "relevance_score": metadata.get("relevance_score", 0.7)
            }
            
        except Exception as e:
            logger.error(f"Data ingestion error: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def _clean_content(self, content: str) -> str:
        """Clean and normalize scraped content"""
        if not content:
            return ""
        
        # Remove excessive whitespace
        cleaned = re.sub(r'\n\s*\n', '\n\n', content)
        cleaned = re.sub(r' +', ' ', cleaned)
        
        # Remove common web artifacts
        artifacts = [
            r'Cookie Policy.*?(?=\n|$)',
            r'Privacy Policy.*?(?=\n|$)',
            r'Terms of Service.*?(?=\n|$)',
            r'Subscribe.*?(?=\n|$)',
            r'Advertisement.*?(?=\n|$)',
            r'\[Edit\]',
            r'\[Citation needed\]'
        ]
        
        for artifact in artifacts:
            cleaned = re.sub(artifact, '', cleaned, flags=re.IGNORECASE)
        
        # Normalize markdown headers
        cleaned = re.sub(r'^#{4,}', '###', cleaned, flags=re.MULTILINE)
        
        return cleaned.strip()
    
    def _extract_educational_metadata(self, content: str, query: str, subject: str = None) -> Dict:
        """Extract educational metadata using AI analysis"""
        try:
            prompt = f"""Analyze this educational content and extract metadata for better AI processing.

Query: "{query}"
Subject: {subject or "unknown"}
Content Preview: {content[:500]}...

Extract and return JSON with:
- subject: The main subject area
- difficulty_level: basic/intermediate/advanced
- content_type: explanation/tutorial/reference/example
- key_concepts: List of main concepts covered
- relevance_score: How relevant to the query (0.0-1.0)
- educational_value: How valuable for learning (0.0-1.0)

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
                metadata = self._extract_json_response(ai_response)
                return metadata if metadata else self._fallback_metadata(subject)
            else:
                return self._fallback_metadata(subject)
                
        except Exception as e:
            logger.error(f"Metadata extraction error: {str(e)}")
            return self._fallback_metadata(subject)
    
    def _chunk_content(self, content: str, metadata: Dict) -> List[Dict]:
        """Chunk content into manageable pieces for AI processing"""
        if not content:
            return []
        
        # Split by sections (headers)
        sections = re.split(r'\n(?=#{1,3}\s)', content)
        
        chunks = []
        for i, section in enumerate(sections):
            if len(section.strip()) < 50:  # Skip very short sections
                continue
            
            # Further split long sections
            if len(section) > 1000:
                paragraphs = section.split('\n\n')
                current_chunk = ""
                
                for paragraph in paragraphs:
                    if len(current_chunk + paragraph) > 800:
                        if current_chunk:
                            chunks.append({
                                "content": current_chunk.strip(),
                                "chunk_id": len(chunks),
                                "section_id": i,
                                "length": len(current_chunk)
                            })
                        current_chunk = paragraph
                    else:
                        current_chunk += "\n\n" + paragraph if current_chunk else paragraph
                
                if current_chunk:
                    chunks.append({
                        "content": current_chunk.strip(),
                        "chunk_id": len(chunks),
                        "section_id": i,
                        "length": len(current_chunk)
                    })
            else:
                chunks.append({
                    "content": section.strip(),
                    "chunk_id": len(chunks),
                    "section_id": i,
                    "length": len(section)
                })
        
        return chunks
    
    def _rank_chunks_by_relevance(self, chunks: List[Dict], query: str) -> List[Dict]:
        """Rank content chunks by relevance to the query"""
        if not chunks:
            return []
        
        # Simple keyword-based relevance scoring
        query_words = set(query.lower().split())
        
        for chunk in chunks:
            content_words = set(chunk["content"].lower().split())
            
            # Calculate relevance score
            common_words = query_words.intersection(content_words)
            relevance = len(common_words) / len(query_words) if query_words else 0
            
            # Boost score for headers and important sections
            if chunk["content"].startswith('#'):
                relevance *= 1.2
            
            chunk["relevance_score"] = relevance
        
        # Sort by relevance score
        return sorted(chunks, key=lambda x: x["relevance_score"], reverse=True)
    
    def _generate_final_content(self, ranked_chunks: List[Dict], query: str, metadata: Dict) -> str:
        """Generate final processed content from ranked chunks"""
        if not ranked_chunks:
            return "No relevant educational content found."
        
        # Take top 3 most relevant chunks
        top_chunks = ranked_chunks[:3]
        
        # Combine content
        final_content = f"Educational content for: {query}\n\n"
        
        for i, chunk in enumerate(top_chunks, 1):
            final_content += f"**Section {i}:**\n{chunk['content']}\n\n"
        
        # Add metadata summary
        if metadata.get("key_concepts"):
            final_content += f"**Key Concepts:** {', '.join(metadata['key_concepts'])}\n"
        
        if metadata.get("difficulty_level"):
            final_content += f"**Difficulty Level:** {metadata['difficulty_level']}\n"
        
        return final_content
    
    def _fallback_metadata(self, subject: str = None) -> Dict:
        """Fallback metadata when AI extraction fails"""
        return {
            "subject": subject or "general",
            "difficulty_level": "intermediate",
            "content_type": "explanation",
            "key_concepts": [],
            "relevance_score": 0.5,
            "educational_value": 0.6
        }
    
    def _extract_json_response(self, ai_response: str) -> Dict:
        """Extract JSON from AI response"""
        try:
            import json
            if "```json" in ai_response:
                json_str = ai_response.split("```json")[1].split("```")[0].strip()
            else:
                json_str = ai_response.strip()
            
            return json.loads(json_str)
        except:
            return {}
    
    def validate_content_quality(self, content: str, min_length: int = 100) -> bool:
        """Validate if content meets quality standards"""
        if not content or len(content) < min_length:
            return False
        
        # Check for educational indicators
        educational_indicators = [
            'explain', 'definition', 'example', 'concept', 'theory',
            'principle', 'method', 'process', 'formula', 'equation'
        ]
        
        content_lower = content.lower()
        indicator_count = sum(1 for indicator in educational_indicators if indicator in content_lower)
        
        return indicator_count >= 2  # At least 2 educational indicators
