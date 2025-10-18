#!/usr/bin/env python3
"""
Script to manually create Pinecone index
"""
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

def setup_pinecone():
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "educational-questions")
    
    if not api_key:
        print("❌ PINECONE_API_KEY not found in .env file")
        return False
    
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=api_key)
        print(f"✅ Connected to Pinecone")
        
        # Check if index exists
        existing_indexes = pc.list_indexes().names()
        print(f"📋 Existing indexes: {existing_indexes}")
        
        if index_name in existing_indexes:
            print(f"✅ Index '{index_name}' already exists")
            return True
        
        # Create index
        print(f"🔨 Creating index '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=768,  # OpenRouter embedding dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        
        print(f"✅ Index '{index_name}' created successfully!")
        
        # Test connection
        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        print(f"📊 Index stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

if __name__ == "__main__":
    print("🚀 Setting up Pinecone index...")
    success = setup_pinecone()
    
    if success:
        print("\n✅ Pinecone setup complete!")
        print("You can now start your server: uvicorn app.main:app --reload")
    else:
        print("\n❌ Pinecone setup failed!")
        print("Please check your API key and try again.")
