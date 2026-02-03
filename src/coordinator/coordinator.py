"""
Coordinator / Orchestrator
Simple multi-agent coordinator for routing and state management
"""

from typing import List, Dict, Optional
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.agents.retrieval_agent import RetrievalAgent
from src.database.models import DatabaseManager
from src.database.vector_store import VectorStoreManager
from src.utils.config import settings
from src.utils.security import check_input_safety


class Coordinator:
    """
    MCP-Style Coordinator
    
    Responsibilities:
    1. Intent classification
    2. Agent routing
    3. Conversation state management
    4. Response aggregation
    """
    
    def __init__(self, db_manager: DatabaseManager, vector_store: VectorStoreManager):
        """Initialize coordinator with agents"""
        self.db_manager = db_manager
        self.vector_store = vector_store
        
        # Initialize LLM for intent classification
        if settings.use_gemini and settings.gemini_api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,  # Use configured model
                temperature=0,
                google_api_key=settings.gemini_api_key
            )
        else:
            self.llm = ChatOpenAI(
                model=settings.llm_model,
                temperature=0,
                api_key=settings.openai_api_key
            )
        
        # Initialize agents
        self.retrieval_agent = RetrievalAgent(db_manager, vector_store)
        
        # Import and initialize report agent
        from src.agents.report_agent import ReportAgent
        self.report_agent = ReportAgent(db_manager)
        
        # Import and initialize forecasting agent
        from src.agents.forecasting_agent import ForecastingAgent
        self.forecasting_agent = ForecastingAgent(db_manager)
        
        # Conversation history for context
        self.conversation_history = []
        
        # Track active agent for multi-turn conversations
        self.active_agent = None  # 'retrieval', 'report', 'forecast', or None
        
        # Intent classification prompt
        self.intent_prompt = """You are an intent classifier for a returns management system.

Given a conversation history and the latest user message, classify the intent into ONE of these categories:

1. RETURN - User wants to return/refund a product OR is responding to questions about a return
   Examples: "I want to return something", "Need to process a refund", "iPhone 13 Pro", "3000 NTD", "It's defective"

2. SEARCH - User wants to find/search for similar issues or semantically related returns
   Examples: "Show me similar battery issues", "Find returns like this", "What other customers had screen problems", 
             "Are there similar complaints about iPhone", "Search for defect patterns"
   Keywords: "similar", "like this", "related", "other", "find", "search", "same issue"

3. REPORT - User wants structured analytics, counts, trends, or Excel reports
   Examples: "How many returns last week?", "Generate a report", "Show me trends", "Total cost by product"
   Keywords: "how many", "total", "count", "report", "trend", "analysis", "cost", "statistics"
   
4. FORECAST - User wants predictions or forecasts
   Examples: "Predict next month returns", "Forecast return volume"

5. GREETING - User is greeting or asking general questions
   Examples: "Hi", "Hello", "How are you?", "What can you do?"

6. UNCLEAR - Cannot determine intent OR query is unrelated to returns management
   Examples: "What's the weather?", "Tell me a joke", "Random gibberish", vague/ambiguous queries
   **IMPORTANT: If the query is completely unrelated to returns/products/analytics, classify as UNCLEAR**

CLASSIFICATION RULES:
- If the conversation history shows we're collecting return information → RETURN
- If query is about returns system but vague/ambiguous → Try to classify, but if really unclear → UNCLEAR
- If query is completely unrelated (weather, jokes, random topics) → UNCLEAR
- SEARCH is for semantic/similarity queries (uses RAG)
- REPORT is for structured analytics/aggregations (uses SQL)

Respond with ONLY the category name (RETURN, SEARCH, REPORT, FORECAST, GREETING, or UNCLEAR)."""

    def classify_intent(self, user_message: str) -> str:
        """
        Classify user intent with conversation context
        
        Returns:
            Intent category (RETURN, REPORT, FORECAST, GREETING, UNCLEAR)
        """
        try:
            # Build conversation context
            context_messages = []
            if self.conversation_history:
                # Include last 6 messages (3 exchanges) for context
                recent_history = self.conversation_history[-6:]
                context = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
                context_messages.append(HumanMessage(content=f"Conversation so far:\n{context}\n\nLatest message: {user_message}"))
            else:
                context_messages.append(HumanMessage(content=f"User message: {user_message}"))
            
            response = self.llm.invoke([
                SystemMessage(content=self.intent_prompt)
            ] + context_messages)
            
            intent = response.content.strip().upper()
            
            # Validate intent
            valid_intents = ["RETURN", "SEARCH", "REPORT", "FORECAST", "GREETING", "UNCLEAR"]
            if intent not in valid_intents:
                return "UNCLEAR"
            
            return intent
            
        except Exception as e:
            print(f"[ERROR] Intent classification error: {e}")
            return "UNCLEAR"
    
    def route_to_agent(self, user_message: str, intent: str) -> str:
        """
        Route to appropriate agent based on intent
        
        Returns:
            Agent type
        """
        if intent == "RETURN":
            return "retrieval"
        elif intent == "SEARCH":
            return "search"
        elif intent == "REPORT":
            return "report"
        elif intent == "FORECAST":
            return "forecast"
        else:
            return "general"
    
    def process_message(self, user_message: str) -> Dict:
        """
        Process user message through coordinator with conversation memory
        
        Args:
            user_message: User's input message
            
        Returns:
            Response dictionary with agent response and metadata
        """
        import time
        start_time = time.time()
        
        # Security check
        is_safe, sanitized_input, error_msg = check_input_safety(user_message)
        if not is_safe:
            return {
                'response': f"⚠️ {error_msg}",
                'agent': 'security',
                'success': False
            }
        
        # Add to conversation history
        self.conversation_history.append({
            'role': 'user',
            'content': sanitized_input
        })
        
        # Classify intent with conversation context
        intent_start = time.time()
        intent = self.classify_intent(sanitized_input)
        intent_time = (time.time() - intent_start) * 1000
        print(f"[PERF] Intent classification: {intent_time:.0f}ms")
        
        # Route to appropriate agent
        agent_type = self.route_to_agent(sanitized_input, intent)
        
        # Set active agent if starting a multi-turn conversation
        if agent_type in ["retrieval", "search", "report", "forecast"]:
            self.active_agent = agent_type
        
        # Handle different agent types
        result = None
        if agent_type == "retrieval":
            result = self._handle_retrieval(sanitized_input, intent)
        elif agent_type == "search":
            result = self._handle_search(sanitized_input)
        elif agent_type == "report":
            result = self._handle_report(sanitized_input)
        elif agent_type == "forecast":
            result = self._handle_forecast(sanitized_input)
        else:
            result = self._handle_general(sanitized_input, intent)
        
        total_time = (time.time() - start_time) * 1000
        print(f"[PERF] Total processing time: {total_time:.0f}ms\n")
        
        return result
    
    def _handle_retrieval(self, user_message: str, intent: str) -> Dict:
        """Handle return/refund requests via Retrieval Agent"""
        # Process through retrieval agent
        response, is_complete, return_data = self.retrieval_agent.process_message(
            user_message,
            self.conversation_history
        )
        
        # Add response to history
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        # Reset active agent if return process is complete
        if is_complete:
            self.active_agent = None
        
        return {
            'response': response,
            'agent': 'retrieval',
            'success': True,
            'is_complete': is_complete,
            'return_data': return_data,
            'intent': intent
        }
    
    def _handle_search(self, user_message: str) -> Dict:
        """Handle semantic search requests via Retrieval Agent's RAG"""
        # Use RAG to find semantically similar returns
        similar_returns = self.retrieval_agent.search_similar_returns(user_message, k=10)  # Get more results for better analysis
        
        if not similar_returns:
            response = "I couldn't find any similar returns matching your query. Try rephrasing or ask about specific products/issues."
            return {
                'response': response,
                'agent': 'search',
                'success': False,
                'intent': 'SEARCH'
            }
        
        # Extract and aggregate insights from RAG results
        reasons = {}
        stores = {}
        total_cost = 0
        
        for result in similar_returns:
            metadata = result.get('metadata', {})
            
            # Aggregate reasons
            reason = metadata.get('return_reason', 'Unknown')
            reasons[reason] = reasons.get(reason, 0) + 1
            
            # Aggregate stores
            store = metadata.get('store_name', 'Unknown')
            stores[store] = stores.get(store, 0) + 1
            
            # Sum costs
            total_cost += metadata.get('cost', 0)
        
        # Sort by frequency
        top_reasons = sorted(reasons.items(), key=lambda x: x[1], reverse=True)[:5]
        top_stores = sorted(stores.items(), key=lambda x: x[1], reverse=True)[:3]
        
        # Build context for LLM synthesis
        synthesis_context = f"""You are analyzing product return data for a retail business.

User's question: "{user_message}"

Analysis of relevant returns data:
- Found {len(similar_returns)} relevant returns
- Total Cost Impact: NT${total_cost:.2f}
- Main Issues: {', '.join([f'{r[0]} ({r[1]} cases)' for r in top_reasons])}
- Affected Stores: {', '.join([f'{s[0]} ({s[1]} returns)' for s in top_stores])}

Your task: Write a natural, business-focused response (3-4 sentences).

Guidelines:
- Write as if you're a business analyst speaking to management
- Focus on patterns, trends, and actionable insights
- Don't mention "RAG", "semantic search", "vector store", or any technical terms
- Don't say "I found X similar returns" - just present the insights naturally
- If question is broad/exploratory, give a broader qualitative answer
- If stores show patterns, mention them naturally (e.g., "Riverdale Outlet experiences more shipping damage")
- End with a brief suggestion or business implication

Example: "Headphone returns primarily stem from shipping damage and quality issues. Riverdale Outlet has seen multiple damaged-on-arrival cases, while other locations report more performance concerns. Consider reviewing packaging standards and supplier quality controls."
"""
        
        # Get LLM synthesis
        try:
            synthesis_response = self.llm.invoke([HumanMessage(content=synthesis_context)])
            response = synthesis_response.content.strip()
            # Natural, no technical jargon!
        except Exception as e:
            print(f"[ERROR] LLM synthesis failed: {e}")
            # Fallback to basic formatting (still natural language)
            response = f"Based on recent returns data:\n\n"
            response += f"**Common issues:** {', '.join([r[0] for r in top_reasons[:3]])}\n\n"
            if top_stores:
                response += f"**Most affected locations:** {', '.join([s[0] for s in top_stores])}\n\n"
            response += f"These patterns suggest potential areas for quality control and supplier review."
        
        return {
            'response': response,
            'agent': 'search',
            'success': True,
            'intent': 'SEARCH',
            'results_count': len(similar_returns)
        }
    
    def _handle_report(self, user_message: str) -> Dict:
        """Handle report/analytics requests via Report Agent"""
        # Process query through report agent (it intelligently handles everything)
        insights, data, needs_excel = self.report_agent.process_query(
            user_message,
            self.conversation_history
        )
        
        # Add response to history
        self.conversation_history.append({
            'role': 'assistant',
            'content': insights
        })
        
        result = {
            'response': insights,
            'agent': 'report',
            'success': True,
            'intent': 'REPORT',
            'has_data': data is not None and not data.empty
        }
        
        # If agent determined user wants Excel and we have data, generate it
        if needs_excel and data is not None and not data.empty:
            excel_file = self.report_agent.generate_excel_report(
                data, 
                {'time_period': 30}
            )
            result['excel_file'] = excel_file
            result['excel_ready'] = excel_file is not None
        
        return result
    
    def _handle_forecast(self, user_message: str) -> Dict:
        """Handle forecasting/prediction requests via Forecasting Agent"""
        # Use LLM to extract parameters
        params = self._extract_forecast_params(user_message)
        
        # Call forecast agent with extracted params
        explanation, forecast_df, plot_image = self.forecasting_agent.forecast(
            agg_type=params['agg_type'],
            days=params['days'],
            product=params.get('product'),
            category=params.get('category'),
            store=params.get('store')
        )
        
        # Check if successful
        if forecast_df is None:
            response = explanation  # Error message
            result = {
                'response': response,
                'agent': 'forecast',
                'success': False,
                'intent': 'FORECAST'
            }
        else:
            # Success - create table
            table = self._create_forecast_table(forecast_df)
            
            response = f"""{explanation}

**Forecast Table:**
{table}"""
            
            result = {
                'response': response,
                'agent': 'forecast',
                'success': True,
                'intent': 'FORECAST',
                'forecast_image': plot_image,
                'has_image': True
            }
        
        # Add to conversation history
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        return result
    
    def _extract_forecast_params(self, user_message: str) -> Dict:
        """Extract forecast parameters using LLM"""
        extract_prompt = f"""Extract forecasting parameters from this query:

Query: {user_message}

Extract:
1. aggregation_type: Choose ONE:
   - "total_volume" (overall/daily returns)
   - "by_product" (specific product like Laptop, Camera)
   - "by_category" (Electronics, Accessories)
   - "by_store" (specific store)
   - "total_cost" (financial forecast)

2. days: Forecast horizon
   - "week" = 7
   - "month" = 30
   - Extract number if mentioned

3. filters (if applicable):
   - product: Product name (e.g., "Laptop")
   - category: Category name (e.g., "Electronics")
   - store: Store name

Output ONLY valid JSON:
{{
    "agg_type": "total_volume",
    "days": 7,
    "product": null,
    "category": null,
    "store": null
}}"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=extract_prompt)])
            import json, re
            content = response.content.strip()
            
            if content.startswith("```"):
                content = re.sub(r'```json\n?|```\n?', '', content).strip()
            
            params = json.loads(content)
            
            # Defaults
            params.setdefault('agg_type', 'total_volume')
            params.setdefault('days', 7)
            params.setdefault('product', None)
            params.setdefault('category', None)
            params.setdefault('store', None)
            
            return params
            
        except Exception as e:
            print(f"[ERROR] Forecast param extraction failed: {e}")
            # Return defaults
            return {
                'agg_type': 'total_volume',
                'days': 7,
                'product': None,
                'category': None,
                'store': None
            }
    
    def _create_forecast_table(self, forecast_df: pd.DataFrame) -> str:
        """Create markdown table from forecast with daily breakdown"""
        if len(forecast_df) <= 7:
            sample = forecast_df
        else:
            sample = forecast_df.head(7)
        
        # Add day name for clarity
        sample = sample.copy()
        sample['day_name'] = sample['date'].dt.day_name()
        
        table = "| Date | Day | Expected Returns (probabilistic) |\n"
        table += "|------|-----|----------------------------------|\n"
        for _, row in sample.iterrows():
            date_str = row['date'].strftime('%Y-%m-%d')
            day_name = row['day_name']
            count = row['predicted_count']
            table += f"| {date_str} | {day_name} | {count:.2f} |\n"
        
        if len(forecast_df) > 7:
            table += f"| ... | ... | ... |\n| (Total {len(forecast_df)} days) | | |\n"
        
        return table
    
    def _handle_general(self, user_message: str, intent: str) -> Dict:
        """Handle general queries and greetings"""
        if intent == "GREETING":
            response = """👋 Welcome to the **Returns & Warranty Intelligence Platform**!

I'm your AI assistant for managing product returns. I can help you:

🔄 **Process Returns** - I'll guide you through returning a product
📊 **Analytics** - Get insights on return trends (coming soon)
📈 **Forecasting** - Predict future return volumes (coming soon)

To get started, just tell me what you'd like to do. For example:
- "I want to return a product"
- "I need to process a refund"
- "Show me return analytics"

How can I assist you today?"""
        else:
            response = """I'm not sure I understood that correctly. 

I can help you with:
- **Processing returns** - Just say you want to return something
- **Analytics** (coming soon)
- **Forecasting** (coming soon)

What would you like to do?"""
        
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        return {
            'response': response,
            'agent': 'general',
            'success': True,
            'intent': intent
        }
    
    def reset_conversation(self):
        """Reset conversation state"""
        self.conversation_history = []
        self.retrieval_agent.reset_state()
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history"""
        return self.conversation_history
