"""
Database Initialization Script
Creates database schema and ingests sample CSV data
"""

import sys
import os
from pathlib import Path

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.database.models import DatabaseManager, Return
from src.database.vector_store import VectorStoreManager
from src.utils.config import settings
import pandas as pd
from datetime import datetime


def init_database():
    """Initialize SQLite database and ingest CSV data"""
    print("[INFO] Initializing database...")
    
    # Create database manager
    db_manager = DatabaseManager(settings.database_path)
    print(f"[SUCCESS] Database created at: {settings.database_path}")
    
    # Check if data already exists
    existing_count = db_manager.get_returns_count()
    if existing_count > 0:
        print(f"[WARNING] Database already contains {existing_count} records")
        response = input("Do you want to re-ingest data? (yes/no): ")
        if response.lower() != 'yes':
            print("Skipping data ingestion.")
            return
    
    # Read CSV file
    csv_path = settings.data_csv_path
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV file not found at: {csv_path}")
        return
    
    print(f"[INFO] Reading CSV from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"[SUCCESS] Found {len(df)} records")
    
    # Insert data
    success_count = 0
    error_count = 0
    
    for idx, row in df.iterrows():
        try:
            return_data = {
                'order_id': str(row['order_id']),
                'product': str(row['product']),
                'category': str(row['category']),
                'return_reason': str(row['return_reason']),
                'cost': float(row['cost']),
                'approved_flag': str(row['approved_flag']),
                'store_name': str(row['store_name']),
                'date': str(row['date']),
            }
            
            # Check for duplicates
            if not db_manager.check_duplicate_order(return_data['order_id']):
                db_manager.insert_return(return_data)
                success_count += 1
            else:
                print(f"[WARNING] Skipping duplicate order: {return_data['order_id']}")
                
        except Exception as e:
            error_count += 1
            print(f"[ERROR] Error inserting row {idx}: {e}")
    
    print(f"\n[SUCCESS] Successfully inserted {success_count} records")
    if error_count > 0:
        print(f"[WARNING] {error_count} errors occurred")
    
    print(f"\n[INFO] Total records in database: {db_manager.get_returns_count()}")


def init_vector_store():
    """Initialize vector store and ingest CSV data"""
    print("\n[INFO] Initializing vector store...")
    
    # Check if using Gemini or OpenAI
    if settings.use_gemini and settings.gemini_api_key:
        print("[INFO] Using Gemini embeddings")
        api_key = settings.gemini_api_key
    elif settings.openai_api_key:
        print("[INFO] Using OpenAI embeddings")
        api_key = settings.openai_api_key
    else:
        print("[WARNING] No API key found (OPENAI_API_KEY or GEMINI_API_KEY)")
        print("   Vector store initialization skipped")
        return
    
    try:
        # Create vector store manager
        vector_store = VectorStoreManager(
            persist_directory=settings.vector_store_path,
            api_key=api_key
        )
        print(f"[SUCCESS] Vector store created at: {settings.vector_store_path}")
        
        # Ingest CSV data
        csv_path = settings.data_csv_path
        if os.path.exists(csv_path):
            vector_store.ingest_csv_data(csv_path)
            print("[SUCCESS] CSV data ingested into vector store")
        else:
            print(f"[ERROR] CSV file not found at: {csv_path}")
            
    except Exception as e:
        print(f"[ERROR] Vector store initialization error: {e}")
        print("   Check your API key configuration in .env file")


def main():
    """Main initialization function"""
    print("=" * 60)
    print("Returns & Warranty Intelligence Platform")
    print("Database Initialization")
    print("=" * 60)
    print()
    
    # Ensure directories exist
    settings.ensure_directories()
    
    # Initialize database
    init_database()
    
    # Initialize vector store
    init_vector_store()
    
    print("\n" + "=" * 60)
    print("[SUCCESS] Initialization complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Ensure your .env file has GEMINI_API_KEY or OPENAI_API_KEY set")
    print("2. Run: streamlit run app.py")
    print()


if __name__ == "__main__":
    main()

