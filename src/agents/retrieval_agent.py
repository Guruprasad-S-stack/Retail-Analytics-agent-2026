"""
Retrieval Agent
Handles return insertions with conversational interface and RAG-powered search
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
import re
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from src.database.models import DatabaseManager
from src.database.vector_store import VectorStoreManager
from src.utils.security import SecurityGuard, check_input_safety
from src.utils.config import settings


class RetrievalAgent:
    """
    Agent responsible for:
    1. Conversational return data collection
    2. RAG-powered semantic search
    3. Database insertion with validation
    4. Confirmation without hallucination
    """
    
    def __init__(self, db_manager: DatabaseManager, vector_store: VectorStoreManager):
        """Initialize retrieval agent with database and vector store"""
        self.db_manager = db_manager
        self.vector_store = vector_store
        
        # Initialize LLM based on configuration
        if settings.use_gemini and settings.gemini_api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                temperature=settings.gemini_temperature,
                google_api_key=settings.gemini_api_key
            )
        else:
            self.llm = ChatOpenAI(
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                api_key=settings.openai_api_key
            )
        
        # Conversation state
        self.collected_data = {}
        self.conversation_history = []
        
        # CACHED SCHEMA: Load once on initialization, refresh periodically
        self._schema_cache = None
        self._schema_load_count = 0
        self._schema_refresh_interval = 50  # Refresh after N insertions
        self._load_schema_cache()
        
        # System prompt for return collection
        self.system_prompt = """You are a helpful customer service agent assisting with product returns.

Your role is to:
1. Greet the customer warmly and acknowledge their return request
2. Collect ALL required information through natural conversation:
   - Original purchase order ID (from their receipt/email)
   - Product name
   - Store location/name
   - Purchase price (original price before any discount)
   - Discount percentage (if applicable)
   - Reason for return
3. Ask follow-up questions if information is missing or unclear
4. Be empathetic about their issue
5. NEVER confirm insertion until you receive explicit confirmation from the system

IMPORTANT RULES:
- You must collect ALL required fields before proceeding
- ALWAYS ask for the original purchase order ID to prevent duplicate returns
- If the user mentions a discount, calculate the original price
- NEVER make up order IDs or confirmation numbers
- NEVER say "I have inserted" or "refund processed" without system confirmation
- Always verify you have complete information before attempting insertion
- Be conversational and natural

Required fields to collect:
- purchase_order_id: Original order ID from their purchase
- product: The product name
- store_name: Store location
- cost: Original purchase price (before discount)
- return_reason: Why they are returning it

Once you have ALL information, explicitly state: "READY_TO_INSERT" followed by the collected data."""

    def reset_state(self):
        """Reset conversation state for new return"""
        self.collected_data = {}
        self.conversation_history = []
    
    def _clean_numeric_field(self, value: str) -> str:
        """
        Clean numeric fields by keeping ONLY digits, decimal point, and negative sign
        
        Args:
            value: String that might contain numbers with currency symbols
            
        Returns:
            Clean numeric string
        
        Examples:
            "3333.33 NTD" → "3333.33"
            "$1,500.00 USD" → "1500.00"
            "€1.234,56" → "1234.56"
            "¥15000" → "15000"
        """
        import re
        if not value:
            return ""
        
        value = str(value).strip()
        
        # Remove thousand separators (commas)
        value = value.replace(',', '')
        
        # Keep ONLY: digits (0-9), decimal point (.), and minus sign (-)
        # This removes ALL currency symbols, letters, spaces, etc.
        value = re.sub(r'[^\d.-]', '', value)
        
        # Handle multiple decimal points (keep only first one)
        parts = value.split('.')
        if len(parts) > 2:
            value = parts[0] + '.' + ''.join(parts[1:])
        
        return value.strip()
    
    def _load_schema_cache(self):
        """Load schema cache from database (called on init and periodically)"""
        print("[RETRIEVAL_AGENT] Loading schema cache from database...")
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            from sqlalchemy import func
            
            # Single database session for all queries (efficient!)
            stores = session.query(Return.store_name).distinct().limit(20).all()
            products = session.query(Return.product).distinct().limit(30).all()
            categories = session.query(Return.category).distinct().limit(15).all()
            
            # Get top return reasons by frequency
            reasons = session.query(
                Return.return_reason,
                func.count(Return.return_reason).label('count')
            ).group_by(Return.return_reason).order_by(func.count(Return.return_reason).desc()).limit(20).all()
            
            self._schema_cache = {
                'stores': sorted([s[0] for s in stores if s[0]]),
                'products': sorted([p[0] for p in products if p[0]]),
                'categories': sorted([c[0] for c in categories if c[0]]),
                'reasons': [r[0] for r in reasons if r[0]]  # Already sorted by frequency
            }
            
            print(f"[RETRIEVAL_AGENT] Schema loaded: {len(self._schema_cache['stores'])} stores, "
                  f"{len(self._schema_cache['products'])} products, "
                  f"{len(self._schema_cache['reasons'])} reasons")
            
        except Exception as e:
            print(f"[WARNING] Could not load schema cache: {e}")
            self._schema_cache = {'stores': [], 'products': [], 'categories': [], 'reasons': []}
        finally:
            session.close()
    
    def _get_existing_values(self) -> Dict:
        """Get cached schema (fast! no database query)"""
        # Refresh cache periodically (every N insertions)
        if self._schema_load_count >= self._schema_refresh_interval:
            print(f"[RETRIEVAL_AGENT] Refreshing schema cache after {self._schema_load_count} uses")
            self._load_schema_cache()
            self._schema_load_count = 0
        
        return self._schema_cache
    
    def _extract_return_info(self, user_message: str, conversation_history: List) -> Dict:
        """
        Extract return information from conversation using LLM
        
        Returns:
            Dictionary with extracted fields (may be incomplete)
        """
        # Get existing values for normalization (uses cached schema)
        existing = self._get_existing_values()
        self._schema_load_count += 1  # Track usage for periodic refresh
        
        stores_context = "\n".join([f"  - {s}" for s in existing['stores']]) if existing['stores'] else "  (no stores yet)"
        products_context = "\n".join([f"  - {p}" for p in existing['products'][:15]]) if existing['products'] else "  (no products yet)"  # Limit to 15 for prompt size
        reasons_context = "\n".join([f"  - {r}" for r in existing['reasons'][:15]]) if existing['reasons'] else "  (no reasons yet)"  # Top 15 by frequency
        
        extraction_prompt = f"""Extract return information from this conversation.

**EXISTING DATA IN SYSTEM (for normalization):**

Known Store Names:
{stores_context}

Common Products:
{products_context}

Standard Return Reasons (most common):
{reasons_context}

**CRITICAL NORMALIZATION RULES:**

1. **Store Names:** If user mentions a store SIMILAR to an existing one, USE THE EXACT EXISTING NAME
   - "Sunyvile town" → "Sunnyvale Town"
   - "harbor point" → "Harbor Point"

2. **Product Names:** Match to existing products if similar
   - "iphone" → "iPhone"
   - "camera" → "Camera"

3. **Return Reasons (VERY IMPORTANT):** Normalize defect descriptions to standard categories
   - User says "screen is broken" → Match to "Broken Screen" (if exists)
   - User says "screen cracked" → Match to "Broken Screen"
   - User says "battery drains fast" → Match to "Battery Issue"
   - User says "damaged in box" → Match to "Damaged on Arrival"
   - User says "missing parts" → Match to "Missing Accessories"
   - Only create NEW reason if it's truly unique (not just different wording)
   
   **Goal:** Keep return reasons consistent for better analytics!

4. **General Rule:** Only use NEW values if clearly different from ALL existing entries

Conversation:
{self._format_conversation(conversation_history)}

Latest message: {user_message}

Extract these fields:
- purchase_order_id: Original purchase order ID (from receipt/email)
- product: Product name
- store_name: Store location
- cost: Original price BEFORE discount (NUMBER ONLY, no currency symbols like $, NT$, NTD, USD, etc.)
- discount_percentage: Discount percent (NUMBER ONLY, e.g., "10" not "10%")
- return_reason: Why returning

PRICE & DISCOUNT:
- If user says "I paid X after Y% discount" → X is the discounted price
  Calculate original: X / (1 - Y/100)
  Example: "paid 3000 NTD after 10% discount" → cost = "3333.33", discount_percentage = "10"
  
- If user says "original price X with Y% discount" → X is already the original
  Example: "original 5000, 10% off" → cost = "5000", discount_percentage = "10"

CRITICAL: cost must be ONLY a number (like "3333.33"), NO currency symbols, NO text!

Output ONLY valid JSON:
{{
    "purchase_order_id": "...",
    "product": "...",
    "store_name": "...",
    "cost": "3333.33",
    "discount_percentage": "10",
    "return_reason": "..."
}}"""

        try:
            response = self.llm.invoke([HumanMessage(content=extraction_prompt)])
            
            # Parse JSON from response
            import json
            content = response.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith("```"):
                content = re.sub(r'```json\n?|```\n?', '', content).strip()
            
            extracted = json.loads(content)
            
            # Clean up extracted data
            cleaned = {}
            for key, value in extracted.items():
                if value and str(value).strip() and str(value).lower() not in ['...', 'n/a', 'none', '']:
                    # Clean numeric fields (cost and discount_percentage)
                    if key in ['cost', 'discount_percentage']:
                        cleaned[key] = self._clean_numeric_field(value)
                    else:
                        cleaned[key] = str(value).strip()
            
            return cleaned
            
        except Exception as e:
            print(f"[ERROR] Extraction failed: {e}")
            return {}
    
    def _format_conversation(self, history: List) -> str:
        """Format conversation history for LLM context"""
        formatted = []
        for msg in history:
            role = "User" if msg['role'] == 'user' else "Agent"
            formatted.append(f"{role}: {msg['content']}")
        return "\n".join(formatted)
    
    def _is_information_complete(self, data: Dict) -> Tuple[bool, List[str]]:
        """
        Check if all required information is collected
        
        Returns:
            (is_complete, missing_fields)
        """
        required_fields = ["purchase_order_id", "product", "store_name", "cost", "return_reason"]
        missing = []
        
        for field in required_fields:
            if field not in data or not str(data[field]).strip():
                missing.append(field)
        
        return len(missing) == 0, missing
    
    def _generate_order_id(self) -> str:
        """Generate unique order ID"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        count = self.db_manager.get_returns_count() + 1
        return f"R-{timestamp}-{count:04d}"
    
    def _categorize_product(self, product_name: str) -> str:
        """Categorize product based on name"""
        product_lower = product_name.lower()
        
        electronics_keywords = ['laptop', 'phone', 'tablet', 'camera', 'headphone', 
                               'smartwatch', 'speaker', 'tv', 'apple tv', 'iphone', 
                               'ipad', 'macbook']
        accessories_keywords = ['case', 'charger', 'cable', 'mouse', 'keyboard', 
                               'adapter', 'stand', 'cover']
        
        for keyword in electronics_keywords:
            if keyword in product_lower:
                return "Electronics"
        
        for keyword in accessories_keywords:
            if keyword in product_lower:
                return "Accessories"
        
        return "Electronics"  # Default
    
    def process_message(self, user_message: str, conversation_history: List) -> Tuple[str, bool, Optional[Dict]]:
        """
        Process user message and manage return insertion flow
        
        Args:
            user_message: User's message
            conversation_history: List of conversation messages
            
        Returns:
            (response_message, insertion_complete, inserted_data)
        """
        import time
        
        # Security check
        is_safe, sanitized_input, error_msg = check_input_safety(user_message)
        if not is_safe:
            return f"⚠️ {error_msg} Please rephrase your message.", False, None
        
        # Extract information from conversation
        extract_start = time.time()
        extracted_info = self._extract_return_info(sanitized_input, conversation_history)
        extract_time = (time.time() - extract_start) * 1000
        print(f"[PERF] Information extraction: {extract_time:.0f}ms")
        
        # Merge with previously collected data
        self.collected_data.update(extracted_info)
        
        # Check if information is complete
        is_complete, missing_fields = self._is_information_complete(self.collected_data)
        
        if not is_complete:
            # Ask for missing information
            return self._ask_for_missing_info(missing_fields, sanitized_input), False, None
        else:
            # All information collected - proceed with insertion
            return self._insert_return_and_confirm()
    
    def _ask_for_missing_info(self, missing_fields: List[str], user_message: str) -> str:
        """Generate response asking for missing information"""
        field_prompts = {
            "purchase_order_id": "the original purchase order ID (from your receipt or confirmation email)",
            "product": "the product name",
            "store_name": "the store location where you purchased it",
            "cost": "the purchase price",
            "return_reason": "the reason for the return"
        }
        
        prompt = f"""You are a customer service agent helping with a return. 

Collected information so far:
{self._format_collected_data()}

User's message: {user_message}

Missing information: {', '.join([field_prompts[f] for f in missing_fields])}

Generate a friendly, conversational response that:
1. Acknowledges what they've shared
2. Asks for the missing information naturally
3. Keep it brief and conversational

Response:"""

        try:
            response = self.llm.invoke([
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=prompt)
            ])
            return response.content.strip()
        except Exception as e:
            # Fallback response
            missing_str = ", ".join([field_prompts[f] for f in missing_fields[:2]])
            return f"Thank you! To complete your return, I also need {missing_str}. Could you provide that information?"
    
    def _format_collected_data(self) -> str:
        """Format collected data for display"""
        if not self.collected_data:
            return "None yet"
        
        formatted = []
        for key, value in self.collected_data.items():
            formatted.append(f"- {key}: {value}")
        return "\n".join(formatted)
    
    def _insert_return_and_confirm(self) -> Tuple[str, bool, Optional[Dict]]:
        """
        Insert return into database and generate confirmation
        CRITICAL: Only confirms AFTER successful database insertion
        """
        try:
            # CHECK FOR DUPLICATES FIRST
            purchase_order_id = self.collected_data.get('purchase_order_id')
            
            if purchase_order_id:
                # Check if this purchase order already has a return
                existing_return = self.db_manager.check_duplicate_purchase_order(purchase_order_id)
                
                if existing_return:
                    self.reset_state()
                    return f"""⚠️ **Duplicate Return Detected**
                    
This purchase order already has a return request:
- **Return ID:** {existing_return.order_id}
- **Product:** {existing_return.product}
- **Status:** {existing_return.approved_flag}
- **Submitted:** {existing_return.created_at.strftime('%Y-%m-%d %H:%M')}

If you believe this is an error or you need to update your return request, please contact customer support with your return ID: **{existing_return.order_id}**

Would you like to start a new return for a different item?""", False, None
            
            # Prepare data for insertion
            try:
                cost = float(self.collected_data['cost'])
            except ValueError as e:
                self.reset_state()
                return f"""⚠️ **Invalid Price Format**
                
I couldn't convert the price "{self.collected_data.get('cost', 'N/A')}" to a number. 

Please provide the price as a number only (e.g., "3333.33" not "3333.33 NTD").

Let's start over. What would you like to return?""", False, None
            
            # Generate unique return order ID (different from purchase order ID)
            order_id = self._generate_order_id()
            
            # Categorize product
            category = self._categorize_product(self.collected_data['product'])
            
            # Prepare return data
            return_data = {
                'order_id': order_id,
                'purchase_order_id': purchase_order_id,
                'product': self.collected_data['product'],
                'category': category,
                'return_reason': self.collected_data['return_reason'],
                'cost': cost,
                'approved_flag': 'Pending',
                'store_name': self.collected_data['store_name'],
                'date': datetime.now().strftime('%Y-%m-%d')
            }
            
            # Validate data using security guard
            is_valid, error_msg = SecurityGuard.validate_return_data(return_data)
            if not is_valid:
                self.reset_state()
                return f"⚠️ Data validation failed: {error_msg}\nPlease start over.", False, None
            
            # CRITICAL: Insert into database FIRST
            inserted_return = self.db_manager.insert_return(return_data)
            
            # ONLY after successful insertion, add to vector store
            self.vector_store.add_return_document(return_data)
            
            # ONLY after successful DB insertion, generate confirmation
            confirmation = self._generate_confirmation(inserted_return.to_dict())
            
            # Reset state for next return
            self.reset_state()
            
            return confirmation, True, inserted_return.to_dict()
            
        except Exception as e:
            self.reset_state()
            return f"❌ I apologize, but there was an error processing your return: {str(e)}\nPlease try again.", False, None
    
    def _generate_confirmation(self, inserted_data: Dict) -> str:
        """
        Generate confirmation message AFTER successful insertion
        
        CRITICAL: This is only called after database confirms insertion
        """
        product = inserted_data['product']
        store = inserted_data['store_name']
        cost = inserted_data['cost']
        reason = inserted_data['return_reason']
        order_id = inserted_data['order_id']
        purchase_order_id = inserted_data.get('purchase_order_id', 'N/A')
        
        # Calculate discount info if present
        discount_info = ""
        if 'discount_percentage' in self.collected_data:
            discount_pct = self.collected_data.get('discount_percentage', '')
            if discount_pct:
                discount_info = f" ({discount_pct}% discount applied)"
        
        confirmation = f"""✓ **Return successfully processed!**

**Return Details:**
- **Return ID:** {order_id} (new)
- **Purchase Order ID:** {purchase_order_id} (original)
- **Product:** {product}
- **Store:** {store}
- **Cost:** NT${cost:.2f}{discount_info}
- **Reason:** {reason}
- **Status:** Pending approval
- **Date:** {inserted_data['date']}

Your return has been recorded in our system. Our team will review it shortly.

Is there anything else I can help you with?"""

        return confirmation
    
    def search_similar_returns(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar returns using RAG
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of similar returns
        """
        return self.vector_store.search(query, k=k)
