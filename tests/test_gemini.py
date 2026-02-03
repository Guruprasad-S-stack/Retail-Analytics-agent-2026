"""
Gemini API Test Script
Tests connection and functionality of Google Gemini API
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
import os

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment
load_dotenv()

def test_gemini_basic():
    """Test basic Gemini API connection"""
    print("=" * 60)
    print("Test 1: Basic Gemini API Connection")
    print("=" * 60)
    
    try:
        import google.generativeai as genai
        
        api_key = os.getenv("GEMINI_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        
        if not api_key:
            print("[FAIL] GEMINI_API_KEY not found in .env")
            return False
        
        print(f"API Key: {api_key[:20]}...")
        print(f"Model: {model_name}")
        
        # Configure API
        genai.configure(api_key=api_key)
        
        # Create model
        model = genai.GenerativeModel(model_name)
        
        # Test simple generation
        print("\nTesting generation...")
        response = model.generate_content("Say 'Hello from Gemini!' if you're working.")
        
        print(f"[PASS] Response: {response.text}")
        print("[PASS] Basic API connection successful!\n")
        return True
        
    except Exception as e:
        print(f"[FAIL] Error: {e}\n")
        return False


def test_gemini_langchain():
    """Test Gemini with LangChain integration"""
    print("=" * 60)
    print("Test 2: Gemini with LangChain")
    print("=" * 60)
    
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        api_key = os.getenv("GEMINI_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        
        print(f"Initializing ChatGoogleGenerativeAI...")
        print(f"Model: {model_name}")
        
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key
        )
        
        # Test invocation
        print("\nTesting LangChain invocation...")
        from langchain.schema import HumanMessage
        
        response = llm.invoke([HumanMessage(content="What is 2+2? Answer with just the number.")])
        
        print(f"[PASS] Response: {response.content}")
        print("[PASS] LangChain integration successful!\n")
        return True
        
    except Exception as e:
        print(f"[FAIL] Error: {e}\n")
        return False


def test_gemini_embeddings():
    """Test Gemini embeddings"""
    print("=" * 60)
    print("Test 3: Gemini Embeddings")
    print("=" * 60)
    
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        
        api_key = os.getenv("GEMINI_API_KEY")
        
        print(f"Initializing GoogleGenerativeAIEmbeddings...")
        
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        
        # Test embedding
        print("\nTesting text embedding...")
        text = "This is a test sentence for embedding."
        
        embedding = embeddings.embed_query(text)
        
        print(f"[PASS] Embedding dimension: {len(embedding)}")
        print(f"[PASS] First 5 values: {embedding[:5]}")
        print("[PASS] Embeddings working!\n")
        return True
        
    except Exception as e:
        print(f"[FAIL] Error: {e}\n")
        return False


def test_gemini_conversation():
    """Test conversational capabilities"""
    print("=" * 60)
    print("Test 4: Conversational Test (Return Scenario)")
    print("=" * 60)
    
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain.schema import HumanMessage, SystemMessage
        
        api_key = os.getenv("GEMINI_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key
        )
        
        # Test return extraction scenario
        print("\nTesting return information extraction...")
        
        system_prompt = """You are a customer service agent. Extract return information from the user's message.
Output only JSON format:
{
    "product": "product name",
    "store": "store location",
    "price": "price amount",
    "reason": "return reason"
}"""
        
        user_message = "I want to return an iPhone 14 bought at Sunnyvale Town for $899. The screen is cracked."
        
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])
        
        print(f"[PASS] Extraction Result:")
        print(response.content)
        print("[PASS] Conversation test successful!\n")
        return True
        
    except Exception as e:
        print(f"[FAIL] Error: {e}\n")
        return False


def test_gemini_with_config():
    """Test Gemini using app configuration"""
    print("=" * 60)
    print("Test 5: Gemini with App Configuration")
    print("=" * 60)
    
    try:
        from src.utils.config import settings
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        print(f"USE_GEMINI: {settings.use_gemini}")
        print(f"GEMINI_MODEL: {settings.gemini_model}")
        print(f"GEMINI_API_KEY: {settings.gemini_api_key[:20]}...")
        
        if not settings.use_gemini:
            print("[WARN] USE_GEMINI is False in config")
            return False
        
        if not settings.gemini_api_key:
            print("[FAIL] GEMINI_API_KEY not configured")
            return False
        
        print("\nCreating LLM instance...")
        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            temperature=settings.gemini_temperature,
            google_api_key=settings.gemini_api_key
        )
        
        from langchain.schema import HumanMessage
        response = llm.invoke([HumanMessage(content="Say 'Config test passed!'")])
        
        print(f"[PASS] Response: {response.content}")
        print("[PASS] App configuration successful!\n")
        return True
        
    except Exception as e:
        print(f"[FAIL] Error: {e}\n")
        return False


def main():
    """Run all Gemini tests"""
    print("\n" + "=" * 60)
    print("GEMINI API TEST SUITE")
    print("=" * 60)
    print()
    
    # Check if google-generativeai is installed
    try:
        import google.generativeai
        import langchain_google_genai
    except ImportError as e:
        print("[FAIL] Missing required packages!")
        print("\nPlease install:")
        print("  pip install google-generativeai langchain-google-genai")
        print()
        return
    
    results = {}
    
    # Run tests
    tests = [
        ("Basic API Connection", test_gemini_basic),
        ("LangChain Integration", test_gemini_langchain),
        ("Embeddings", test_gemini_embeddings),
        ("Conversation", test_gemini_conversation),
        ("App Configuration", test_gemini_with_config),
    ]
    
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"[FAIL] Test '{name}' crashed: {e}\n")
            results[name] = False
    
    # Summary
    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status} - {name}")
    
    print()
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n[SUCCESS] All Gemini tests passed! Your API is ready to use.")
        print("\n[INFO] The app will now use Gemini instead of OpenAI")
        print("[INFO] To switch back to OpenAI, set USE_GEMINI=false in .env")
    else:
        print("\n[WARN] Some tests failed. Check errors above.")
        print("\nCommon fixes:")
        print("  1. Verify GEMINI_API_KEY in .env is correct")
        print("  2. Check model name (gemini-2.0-flash-exp or gemini-pro)")
        print("  3. Install: pip install google-generativeai langchain-google-genai")
    
    print()


if __name__ == "__main__":
    main()
