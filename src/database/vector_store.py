"""
Vector Store Management
FAISS for RAG-powered semantic search (simpler than ChromaDB)
"""

import faiss
import numpy as np
from typing import List, Dict, Optional
import pandas as pd
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os
from src.utils.config import settings as app_settings


class VectorStoreManager:
    """Manages vector store for RAG operations"""
    
    def __init__(self, persist_directory: str = "./data/vector_store", api_key: str = None):
        """Initialize FAISS vector store"""
        import time
        
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize embeddings based on configuration
        print("[VECTOR_STORE] Initializing embeddings...")
        embed_start = time.time()
        
        if app_settings.use_gemini and app_settings.gemini_api_key:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=app_settings.gemini_api_key
            )
            print(f"[VECTOR_STORE] Gemini embeddings init: {(time.time() - embed_start)*1000:.0f}ms")
        else:
            self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
            print(f"[VECTOR_STORE] OpenAI embeddings init: {(time.time() - embed_start)*1000:.0f}ms")
        
        # Initialize vector store
        print("[VECTOR_STORE] Loading FAISS index...")
        faiss_start = time.time()
        self.vectorstore = None
        self._initialize_vectorstore()
        print(f"[VECTOR_STORE] FAISS load: {(time.time() - faiss_start)*1000:.0f}ms")
    
    def _initialize_vectorstore(self):
        """Initialize or load existing vector store"""
        index_path = os.path.join(self.persist_directory, "index.faiss")
        
        if os.path.exists(index_path):
            try:
                self.vectorstore = FAISS.load_local(
                    self.persist_directory,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print("✓ Loaded existing vector store")
            except Exception as e:
                print(f"Creating new vector store: {e}")
                self.vectorstore = None
    
    def ingest_csv_data(self, csv_path: str):
        """
        Ingest CSV data into vector store
        
        Args:
            csv_path: Path to CSV file
        """
        # Read CSV
        df = pd.read_csv(csv_path)
        
        # Create documents
        documents = []
        
        for idx, row in df.iterrows():
            # Create text content for embedding
            content = f"""
            Order ID: {row['order_id']}
            Product: {row['product']}
            Category: {row['category']}
            Return Reason: {row['return_reason']}
            Cost: NT${row['cost']}
            Store: {row['store_name']}
            Date: {row['date']}
            Approved: {row['approved_flag']}
            """
            
            # Create document
            doc = Document(
                page_content=content.strip(),
                metadata={
                    'order_id': str(row['order_id']),
                    'product': str(row['product']),
                    'category': str(row['category']),
                    'store_name': str(row['store_name']),
                    'cost': float(row['cost']),
                    'date': str(row['date']),
                    'return_reason': str(row['return_reason']),
                    'approved_flag': str(row['approved_flag'])
                }
            )
            
            documents.append(doc)
        
        # Create or update vector store
        if documents:
            if self.vectorstore is None:
                self.vectorstore = FAISS.from_documents(documents, self.embeddings)
            else:
                self.vectorstore.add_documents(documents)
            
            # Save to disk
            self.vectorstore.save_local(self.persist_directory)
            print(f"✓ Ingested {len(documents)} documents into vector store")
    
    def add_return_document(self, return_data: Dict):
        """
        Add a single return document to vector store
        
        Args:
            return_data: Dictionary with return information
        """
        content = f"""
        Order ID: {return_data.get('order_id', 'N/A')}
        Product: {return_data.get('product', 'N/A')}
        Category: {return_data.get('category', 'N/A')}
        Return Reason: {return_data.get('return_reason', 'N/A')}
        Cost: NT${return_data.get('cost', 0)}
        Store: {return_data.get('store_name', 'N/A')}
        Date: {return_data.get('date', 'N/A')}
        """
        
        doc = Document(
            page_content=content.strip(),
            metadata=return_data
        )
        
        if self.vectorstore:
            self.vectorstore.add_documents([doc])
            self.vectorstore.save_local(self.persist_directory)
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Semantic search in vector store
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents with metadata
        """
        if not self.vectorstore:
            return []
        
        try:
            results = self.vectorstore.similarity_search(query, k=k)
            
            return [
                {
                    'content': doc.page_content,
                    'metadata': doc.metadata
                }
                for doc in results
            ]
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def search_by_metadata(self, filters: Dict, k: int = 10) -> List[Dict]:
        """
        Search by metadata filters
        
        Args:
            filters: Dictionary of metadata filters
            k: Number of results
            
        Returns:
            Filtered results
        """
        # FAISS doesn't support direct metadata filtering, so we search and filter
        try:
            all_results = self.vectorstore.similarity_search("", k=k*2)
            filtered = []
            
            for doc in all_results:
                match = True
                for key, value in filters.items():
                    if doc.metadata.get(key) != value:
                        match = False
                        break
                if match:
                    filtered.append({
                        'content': doc.page_content,
                        'metadata': doc.metadata
                    })
                    if len(filtered) >= k:
                        break
            
            return filtered
        except Exception as e:
            print(f"Metadata search error: {e}")
            return []

