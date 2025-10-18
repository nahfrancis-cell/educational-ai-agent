import requests
import logging
from typing import List, Optional
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
        self.embedding_model = "text-embedding-3-small"  # OpenRouter embedding model
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text"""
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return None
        
        try:
            # Use OpenRouter's embedding endpoint
            payload = {
                "model": self.embedding_model,
                "input": text.strip()
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/embeddings",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                embedding = result["data"][0]["embedding"]
                logger.info(f"Generated embedding for text (length: {len(text)})")
                return embedding
            else:
                logger.error(f"Embedding API error: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            return None
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts"""
        embeddings = []
        
        for text in texts:
            embedding = self.generate_embedding(text)
            embeddings.append(embedding)
        
        logger.info(f"Generated {len([e for e in embeddings if e is not None])} embeddings out of {len(texts)} texts")
        return embeddings
    
    def chunk_text(self, text: str, max_chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """Chunk text into smaller pieces for embedding"""
        if not text or len(text) <= max_chunk_size:
            return [text] if text else []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + max_chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_ends = ['. ', '! ', '? ', '\n\n']
                best_break = -1
                
                for i in range(end - 100, end):
                    if i > start:
                        for ending in sentence_ends:
                            if text[i:i+len(ending)] == ending:
                                best_break = i + len(ending)
                                break
                        if best_break != -1:
                            break
                
                if best_break != -1:
                    end = best_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap if end < len(text) else end
        
        logger.info(f"Chunked text into {len(chunks)} pieces")
        return chunks
    
    def embed_document(self, content: str, metadata: dict) -> List[dict]:
        """Chunk and embed a document"""
        # Chunk the content
        chunks = self.chunk_text(content)
        
        # Generate embeddings for chunks
        embeddings = self.generate_embeddings_batch(chunks)
        
        # Create vector objects
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            if embedding is not None:
                vector_id = f"{metadata.get('document_id', 'doc')}_{i}"
                vectors.append({
                    "id": vector_id,
                    "embedding": embedding,
                    "metadata": {
                        **metadata,
                        "content": chunk,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    }
                })
        
        logger.info(f"Created {len(vectors)} vectors from document")
        return vectors
