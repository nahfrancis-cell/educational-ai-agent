import os
import logging
from typing import List, Dict, Optional, Any
from pinecone import Pinecone, ServerlessSpec
import json

logger = logging.getLogger(__name__)

class PineconeManager:
    def __init__(self):
        self.api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "educational-questions")
        self.pc = None
        self.index = None
        
        if self.api_key:
            self._initialize_pinecone()
    
    def _initialize_pinecone(self):
        """Initialize Pinecone client and index"""
        try:
            self.pc = Pinecone(api_key=self.api_key)
            
            # Create index if it doesn't exist
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=768,  # Gemini embedding dimension
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                logger.info(f"Created Pinecone index: {self.index_name}")
            
            self.index = self.pc.Index(self.index_name)
            logger.info(f"Connected to Pinecone index: {self.index_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {str(e)}")
            self.pc = None
            self.index = None
    
    def is_available(self) -> bool:
        """Check if Pinecone is available"""
        return self.index is not None
    
    def upsert_vectors(self, vectors: List[Dict[str, Any]]) -> bool:
        """Insert or update vectors in the database"""
        if not self.is_available():
            logger.warning("Pinecone not available for upsert")
            return False
        
        try:
            # Format vectors for Pinecone
            formatted_vectors = []
            for vector in vectors:
                formatted_vectors.append({
                    "id": vector["id"],
                    "values": vector["embedding"],
                    "metadata": vector["metadata"]
                })
            
            self.index.upsert(vectors=formatted_vectors)
            logger.info(f"Upserted {len(formatted_vectors)} vectors to Pinecone")
            return True
            
        except Exception as e:
            logger.error(f"Failed to upsert vectors: {str(e)}")
            return False
    
    def query_vectors(self, query_embedding: List[float], filters: Optional[Dict] = None, top_k: int = 5) -> List[Dict]:
        """Query similar vectors from the database"""
        if not self.is_available():
            logger.warning("Pinecone not available for query")
            return []
        
        try:
            # Build filter for Pinecone
            pinecone_filter = {}
            if filters:
                for key, value in filters.items():
                    if value is not None:
                        pinecone_filter[key] = {"$eq": value}
            
            # Query Pinecone
            response = self.index.query(
                vector=query_embedding,
                filter=pinecone_filter if pinecone_filter else None,
                top_k=top_k,
                include_metadata=True
            )
            
            # Format results
            results = []
            for match in response.matches:
                results.append({
                    "id": match.id,
                    "score": match.score,
                    "content": match.metadata.get("content", ""),
                    "metadata": match.metadata
                })
            
            logger.info(f"Found {len(results)} similar vectors")
            return results
            
        except Exception as e:
            logger.error(f"Failed to query vectors: {str(e)}")
            return []
    
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors by IDs"""
        if not self.is_available():
            logger.warning("Pinecone not available for delete")
            return False
        
        try:
            self.index.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} vectors from Pinecone")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete vectors: {str(e)}")
            return False
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        if not self.is_available():
            return {"error": "Pinecone not available"}
        
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": dict(stats.namespaces) if stats.namespaces else {}
            }
            
        except Exception as e:
            logger.error(f"Failed to get stats: {str(e)}")
            return {"error": str(e)}
