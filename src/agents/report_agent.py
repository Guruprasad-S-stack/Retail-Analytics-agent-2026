"""
Report Agent
Handles analytics queries and Excel report generation
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
from io import BytesIO
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from src.database.models import DatabaseManager
from src.utils.config import settings


class ReportAgent:
    """
    Agent responsible for:
    1. Answering analytical queries
    2. Generating insights from return data
    3. Creating Excel reports for download
    """
    
    def __init__(self, db_manager: DatabaseManager):
        """Initialize report agent with database manager"""
        self.db_manager = db_manager
        
        # Initialize LLM
        if settings.use_gemini and settings.gemini_api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                temperature=0.3,  # Slightly higher for more natural insights
                google_api_key=settings.gemini_api_key
            )
        else:
            self.llm = ChatOpenAI(
                model=settings.llm_model,
                temperature=0.3,
                api_key=settings.openai_api_key
            )
        
        # System prompt for analytics
        self.system_prompt = """You are a data analyst providing insights on product returns.

Your role is to:
1. Understand the user's analytical query
2. Provide clear, actionable insights based on the data
3. Identify trends and patterns
4. Suggest potential root causes when appropriate
5. Be professional and data-driven

Guidelines:
- Use specific numbers and percentages
- **ALWAYS provide CONTEXT when filtering by product/category/store**: If analyzing a specific product or store, mention 
  what percentage this represents of total returns (e.g., "8 out of 103 returns" not "all 8 returns")
- For "a lot"/"many"/"frequently" questions: Compare to other products/stores or total returns to answer meaningfully
- Highlight important trends
- Suggest actionable recommendations when relevant
- **Be BRIEF**: 3-5 sentences maximum, not long paragraphs
- Get straight to the point - no verbose explanations
- If data shows concerning patterns, mention potential business impact in ONE sentence

IMPORTANT: 
- When user requests an Excel report, acknowledge it positively
- DO NOT say you "cannot generate Excel" - the system has tools to create downloadable reports
- Say something like "I've prepared your analysis. The Excel report will be available for download below."
- Focus on providing the insights, not explaining technical limitations

CRITICAL FORMATTING:
- ALWAYS use proper spacing between words
- NEVER concatenate words without spaces
- Use clean, readable English with proper punctuation
- Avoid formatting artifacts or broken text
- Each sentence should be clearly readable"""
    
    def _validate_params(self, params: Dict) -> Tuple[bool, str, Dict]:
        """
        Validate and sanitize query parameters
        
        Returns:
            (is_valid, error_message, sanitized_params)
        """
        from datetime import datetime
        
        sanitized = params.copy()
        
        # Validate dates
        start_date = sanitized.get('start_date')
        end_date = sanitized.get('end_date')
        
        if not start_date or not end_date:
            return False, "Missing date range", sanitized
        
        try:
            start = datetime.strptime(start_date, '%Y-%m-%d')
            end = datetime.strptime(end_date, '%Y-%m-%d')
            
            if start > end:
                return False, "Start date must be before end date", sanitized
        except (ValueError, TypeError):
            return False, "Invalid date format (use YYYY-MM-DD)", sanitized
        
        # Validate product (sanitize empty strings)
        product = sanitized.get('product')
        if product is not None and (not product.strip() or product.strip().lower() in ['null', 'none', '']):
            sanitized['product'] = None
        
        # Validate category
        category = sanitized.get('category')
        if category is not None and (not category.strip() or category.strip().lower() in ['null', 'none', '']):
            sanitized['category'] = None
        
        # Validate store
        store = sanitized.get('store')
        if store is not None and (not store.strip() or store.strip().lower() in ['null', 'none', '']):
            sanitized['store'] = None
        
        return True, "", sanitized
    
    def process_query(self, user_message: str, conversation_history: List) -> Tuple[str, Optional[pd.DataFrame], bool]:
        """
        Process analytical query and return insights
        
        Args:
            user_message: User's query
            conversation_history: Conversation context
            
        Returns:
            (response_text, dataframe_for_report, needs_excel)
        """
        # ALWAYS use conversation history - let LLM intelligently understand context
        query_params = self._extract_from_conversation_history(user_message, conversation_history)
        print(f"[REPORT_AGENT] Extracted params: {query_params}")
        
        # Validate parameters
        is_valid, error_msg, query_params = self._validate_params(query_params)
        if not is_valid:
            return f"I couldn't process your query: {error_msg}. Please try rephrasing.", None, False
        
        print(f"[REPORT_AGENT] Validated params: {query_params}")
        
        # Check if user wants downloadable Excel report
        needs_excel = query_params.get('needs_excel_report', False)
        print(f"[REPORT_AGENT] Needs Excel: {needs_excel}")
        
        # Get relevant data from database
        data = self._get_analytics_data(query_params)
        print(f"[REPORT_AGENT] Found {len(data)} rows")
        
        if data.empty:
            return "I couldn't find any data matching your criteria. Could you try a different time period or product?", None, False
        
        # Generate insights
        insights = self._generate_insights(query_params, data, user_message, needs_excel, conversation_history)
        
        return insights, data, needs_excel
    
    def _extract_from_conversation_history(self, user_message: str, conversation_history: List) -> Dict:
        """
        Extract query parameters from conversation history when user asks for Excel/report
        
        Args:
            user_message: Current message (e.g., "generate excel report")
            conversation_history: Full conversation context
            
        Returns:
            Dictionary with extracted parameters
        """
        # Build conversation context (last 10 messages)
        recent_messages = conversation_history[-10:] if len(conversation_history) > 10 else conversation_history
        
        # Format conversation for LLM
        conversation_text = "\n".join([
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in recent_messages
        ])
        
        extract_prompt = f"""Look at this conversation and extract parameters for a data query:

Conversation:
{conversation_text}

Current request: {user_message}

Your task:
1. Check if the CURRENT request contains NEW parameters (product, time period)
   - If YES: Extract from current request
   - If NO: Find the most recent analytics query in conversation history and extract from it

2. Determine if user wants a DOWNLOADABLE REPORT (Excel/file) or just INSIGHTS (text response)
   - Set needs_excel_report: TRUE only if user EXPLICITLY requests a file/download:
     * "excel", "download", "export", "file"
     * "generate report", "create report", "make a report for download"
     * "can I download", "send me the data", "I need a file"
   - Set needs_excel_report: FALSE for analytical questions:
     * "show me", "tell me", "what are", "how many", "analyze"
     * "I'd like to know", "give me insights"
   - When in doubt, default to FALSE (just insights, no file)

Current date: 2026-02-02

Extract these parameters:
- start_date: Starting date (YYYY-MM-DD). Interpret from conversation.
- end_date: Ending date (YYYY-MM-DD). Interpret from conversation.
- product: Specific product name (e.g., "Laptop", "Camera", "iPhone") 
- category: Product category if mentioned (e.g., "Electronics", "Accessories")
- store: Store name/location if mentioned (e.g., "Riverdale Outlet", "Sunnyvale Town")
- analysis_type: What they want (e.g., "count_and_trends", "cost_analysis")
- needs_excel_report: true if user wants downloadable file, false if just wants insights

IMPORTANT: 
- If current request is vague like "generate excel" or "make a report", use parameters from the most recent analytics query
- Look back through the conversation even if there were unrelated messages in between
- User might not say "excel" explicitly - phrases like "download that", "make a report", "can I get the data" also mean they want Excel
- Use same date interpretation rules as before (calendar year, Q1, FY, etc.)
- If no time period found in conversation, default to last 30 days from today

Output ONLY valid JSON:
{{
    "start_date": "2025-01-01",
    "end_date": "2025-12-31",
    "product": "Laptop",
    "category": null,
    "store": "Riverdale Outlet",
    "analysis_type": "count_and_trends",
    "needs_excel_report": true
}}"""

        try:
            response = self.llm.invoke([HumanMessage(content=extract_prompt)])
            import json
            content = response.content.strip()
            
            print(f"[REPORT_AGENT] History extraction response: {content}")
            
            if content.startswith("```"):
                import re
                content = re.sub(r'```json\n?|```\n?', '', content).strip()
            
            params = json.loads(content)
            
            # Set defaults for missing/invalid dates
            from datetime import datetime, timedelta
            start_date = params.get('start_date')
            end_date = params.get('end_date')
            
            # Handle missing, null, or invalid dates
            if (not start_date or start_date in ['null', 'None', ''] or 
                not end_date or end_date in ['null', 'None', '']):
                # Default to last 30 days
                end_date_obj = datetime.now()
                start_date_obj = end_date_obj - timedelta(days=30)
                params['start_date'] = start_date_obj.strftime('%Y-%m-%d')
                params['end_date'] = end_date_obj.strftime('%Y-%m-%d')
                print(f"[REPORT_AGENT] No dates in history, defaulting to last 30 days")
            
            params.setdefault('product', None)
            params.setdefault('category', None)
            params.setdefault('store', None)
            params.setdefault('analysis_type', 'general')
            
            # Sanitize null strings
            if params.get('product') in ['null', 'None', '']:
                params['product'] = None
            if params.get('category') in ['null', 'None', '']:
                params['category'] = None
            if params.get('store') in ['null', 'None', '']:
                params['store'] = None
            
            return params
            
        except Exception as e:
            print(f"[ERROR] History extraction failed: {e}")
            # Fallback to parsing current message
            return self._parse_query(user_message)
    
    def _parse_query(self, user_message: str) -> Dict:
        """
        Parse user query to extract analytical parameters
        
        Returns:
            Dictionary with filters (start_date, end_date, product, category, etc.)
        """
        parse_prompt = f"""Extract analytical parameters from this query:

Query: {user_message}

Current date: 2026-02-02

Extract:
- start_date: Starting date (YYYY-MM-DD). LLM interprets the query and calculates the appropriate start date.
- end_date: Ending date (YYYY-MM-DD). LLM interprets the query and calculates the appropriate end date.
- product: Specific product name if mentioned
- category: Product category if mentioned
- store: Store name/location if mentioned (e.g., "Riverdale Outlet", "Sunnyvale Town", "Harbor Point")
- analysis_type: What they want (count/trends/reasons/cost)

**DATE INTERPRETATION GUIDE:**

Relative (from today 2026-02-02 backwards):
- "past 2 weeks" → "2026-01-19" to "2026-02-02"
- "last month" → "2026-01-03" to "2026-02-02" (30 days)

Calendar year (Jan 1 - Dec 31 of that year):
- "calendar year 2025" → "2025-01-01" to "2025-12-31"
- "year 2024" → "2024-01-01" to "2024-12-31"

Specific ranges:
- "between January and March 2025" → "2025-01-01" to "2025-03-31"
- "Q1 2025" → "2025-01-01" to "2025-03-31"
- "first half 2025" → "2025-01-01" to "2025-06-30"

Financial year (April-March):
- "FY 2025-26" → "2025-04-01" to "2026-03-31"

**CRITICAL: If NO time period mentioned at all:**
- "are returns high at X store?" → Calculate last 30 days from today
- "show me laptop returns" → Calculate last 30 days from today
- ANY vague query → Default to last 30 days

Output ONLY valid JSON (ALWAYS include start_date and end_date):
{{
    "start_date": "2026-01-03",
    "end_date": "2026-02-02",
    "product": "Laptop",
    "category": null,
    "store": "Riverdale Outlet",
    "analysis_type": "count_and_trends"
}}"""

        try:
            response = self.llm.invoke([HumanMessage(content=parse_prompt)])
            import json
            content = response.content.strip()
            
            print(f"[REPORT_AGENT] LLM parsing response: {content}")
            
            if content.startswith("```"):
                import re
                content = re.sub(r'```json\n?|```\n?', '', content).strip()
            
            params = json.loads(content)
            
            # Set defaults for missing/invalid dates
            from datetime import datetime, timedelta
            start_date = params.get('start_date')
            end_date = params.get('end_date')
            
            # Handle missing, null, or invalid dates
            if (not start_date or start_date in ['null', 'None', ''] or 
                not end_date or end_date in ['null', 'None', '']):
                # Default to last 30 days
                end_date_obj = datetime.now()
                start_date_obj = end_date_obj - timedelta(days=30)
                params['start_date'] = start_date_obj.strftime('%Y-%m-%d')
                params['end_date'] = end_date_obj.strftime('%Y-%m-%d')
                print(f"[REPORT_AGENT] No dates specified, defaulting to last 30 days")
            
            params.setdefault('product', None)
            params.setdefault('category', None)
            params.setdefault('store', None)
            params.setdefault('analysis_type', 'general')
            
            return params
            
        except Exception as e:
            print(f"[ERROR] Query parsing failed: {e}")
            print(f"[ERROR] LLM response was: {content if 'content' in locals() else 'N/A'}")
            # Return default parameters with dates
            from datetime import datetime, timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            return {
                'start_date': start_date.strftime('%Y-%m-%d'),
                'end_date': end_date.strftime('%Y-%m-%d'),
                'product': None,
                'category': None,
                'store': None,
                'analysis_type': 'general'
            }
    
    def _get_analytics_data(self, params: Dict) -> pd.DataFrame:
        """
        Query database for analytics data based on parameters
        
        Args:
            params: Query parameters (start_date, end_date, product, category)
            
        Returns:
            DataFrame with filtered data
        """
        session = self.db_manager.get_session()
        
        try:
            from src.database.models import Return
            
            # Use dates provided by LLM (already interpreted!)
            start_date_str = params.get('start_date')
            end_date_str = params.get('end_date')
            
            print(f"[REPORT_AGENT] Date range: {start_date_str} to {end_date_str}")
            print(f"[REPORT_AGENT] Product filter: {params.get('product')}")
            print(f"[REPORT_AGENT] Category filter: {params.get('category')}")
            print(f"[REPORT_AGENT] Store filter: {params.get('store')}")
            
            # Build query with date range
            query = session.query(Return).filter(
                Return.date >= start_date_str,
                Return.date <= end_date_str
            )
            
            # Apply product filter
            if params.get('product'):
                query = query.filter(Return.product.like(f"%{params['product']}%"))
            
            # Apply category filter
            if params.get('category'):
                query = query.filter(Return.category == params['category'])
            
            # Apply store filter
            if params.get('store'):
                query = query.filter(Return.store.like(f"%{params['store']}%"))
            
            # Get results
            results = query.all()
            print(f"[REPORT_AGENT] Query returned {len(results)} results")
            
            # Convert to DataFrame
            if results:
                data = pd.DataFrame([r.to_dict() for r in results])
                return data
            else:
                return pd.DataFrame()
                
        except Exception as e:
            print(f"[ERROR] Database query failed: {e}")
            return pd.DataFrame()
        finally:
            session.close()
    
    def _generate_insights(self, params: Dict, data: pd.DataFrame, user_query: str, needs_excel: bool = False, conversation_history: List = None) -> str:
        """
        Generate natural language insights from data using LLM
        
        Args:
            params: Query parameters
            data: Filtered data
            user_query: Original user query
            needs_excel: Whether user wants Excel report
            conversation_history: Conversation context
            
        Returns:
            Insight text with analysis
        """
        if conversation_history is None:
            conversation_history = []
        # Calculate key metrics
        total_returns = len(data)
        total_cost = data['cost'].sum()
        
        # Get CONTEXT: If filtering by product, get total returns and percentage
        context_info = ""
        if params.get('product') or params.get('store'):
            try:
                # Get total returns count (no product/store filter, same time range)
                session = self.db_manager.get_session()
                from src.database.models import Return
                
                # Use same date range from params
                start_date_str = params['start_date']
                end_date_str = params['end_date']
                
                total_all_returns = session.query(Return).filter(
                    Return.date >= start_date_str,
                    Return.date <= end_date_str
                ).count()
                
                session.close()
                
                if total_all_returns > 0:
                    percentage = (total_returns / total_all_returns) * 100
                    filter_type = "product/store" if (params.get('product') and params.get('store')) else ("product" if params.get('product') else "store")
                    context_info = f"Context: {total_returns} out of {total_all_returns} total returns ({percentage:.1f}%)"
            except Exception as e:
                print(f"[WARNING] Could not get context: {e}")
        
        # Product breakdown
        product_counts = data['product'].value_counts().head(5).to_dict()
        
        # Reason analysis
        reason_counts = data['return_reason'].value_counts().head(3).to_dict()
        
        # Store analysis
        store_counts = data['store_name'].value_counts().head(3).to_dict()
        
        # Trend analysis (if enough data)
        trend_info = ""
        if len(data) > 5:
            data['date'] = pd.to_datetime(data['date'])
            data_sorted = data.sort_values('date')
            first_half = data_sorted.iloc[:len(data_sorted)//2]
            second_half = data_sorted.iloc[len(data_sorted)//2:]
            
            first_half_count = len(first_half)
            second_half_count = len(second_half)
            
            if second_half_count > first_half_count:
                trend_info = f"Frequency is INCREASING (first half: {first_half_count}, second half: {second_half_count})"
            elif second_half_count < first_half_count:
                trend_info = f"Frequency is DECREASING (first half: {first_half_count}, second half: {second_half_count})"
            else:
                trend_info = "Frequency is STABLE"
        
        # Determine if this is a follow-up Excel request (conversation already has insights)
        is_follow_up_excel = needs_excel and any(
            'returns' in msg.get('content', '').lower() and len(msg.get('content', '')) > 200
            for msg in conversation_history[-3:] if msg.get('role') == 'assistant'
        )
        
        # Build data summary for LLM
        excel_instruction = ""
        if needs_excel and is_follow_up_excel:
            # Short acknowledgment for follow-up Excel requests
            excel_instruction = """
CRITICAL: This is a FOLLOW-UP request for Excel after insights were already provided.
- Provide a SHORT acknowledgment ONLY (1-2 sentences)
- Say: "I've generated your Excel report with the [product/category] data from [time period]. You can download it below."
- DO NOT repeat the full analysis
- DO NOT provide insights again
- Keep it brief
"""
        elif needs_excel and not is_follow_up_excel:
            # Initial query with Excel request
            excel_instruction = """
User requested Excel report with this query.
- Provide the full analysis/insights as normal
- At the END, mention: "An Excel report with detailed data is available for download below."
- Don't make a big deal about Excel - focus on insights
"""
        else:
            # Just analytics, no Excel requested
            excel_instruction = """
User wants insights only (no Excel mentioned).
- Provide the full analysis/insights
- At the VERY END, add: "Would you like me to generate an Excel report with this data?"
- This gives them the option to download if needed
"""
        
        data_summary = f"""Data Summary for: {user_query}

Time Period: {params['start_date']} to {params['end_date']}
Total Returns: {total_returns}
{context_info}
Total Cost: NT${total_cost:,.2f}

Top Products:
{chr(10).join([f'- {prod}: {count} returns' for prod, count in product_counts.items()])}

Top Return Reasons:
{chr(10).join([f'- {reason}: {count} occurrences' for reason, count in reason_counts.items()])}

Top Stores:
{chr(10).join([f'- {store}: {count} returns' for store, count in store_counts.items()])}

Trend: {trend_info}
{excel_instruction}
Generate a BRIEF, professional response that:
1. Directly answers the user's query with specific numbers
2. Highlight the key trend in ONE sentence
3. Mention top return reason in ONE sentence
4. Keep it SHORT: 3-5 sentences maximum, NOT paragraphs
5. Be crisp and to the point - no verbose explanations
6. Focus on actionable insights only"""

        try:
            response = self.llm.invoke([
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=data_summary)
            ])
            
            return response.content.strip()
            
        except Exception as e:
            print(f"[ERROR] Insight generation failed: {e}")
            # Fallback response
            return f"""Based on the data from {params['start_date']} to {params['end_date']}:

**Summary:**
- Total Returns: {total_returns}
- Total Cost: NT${total_cost:,.2f}

**Top Products:** {', '.join([f"{prod} ({count})" for prod, count in list(product_counts.items())[:3]])}

**Top Return Reasons:** {', '.join([f"{reason} ({count})" for reason, count in list(reason_counts.items())[:2]])}

{trend_info}"""
    
    def generate_excel_report(self, data: pd.DataFrame, query_params: Dict) -> BytesIO:
        """
        Generate Excel report from data
        
        Args:
            data: DataFrame with return data
            query_params: Original query parameters
            
        Returns:
            BytesIO object containing Excel file
        """
        output = BytesIO()
        
        try:
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                # Sheet 1: Raw data
                data_export = data[[
                    'order_id', 'product', 'category', 'return_reason', 
                    'cost', 'approved_flag', 'store_name', 'date'
                ]].copy()
                data_export.to_excel(writer, sheet_name='Returns Data', index=False)
                
                # Sheet 2: Summary statistics
                summary_data = {
                    'Metric': [
                        'Total Returns',
                        'Total Cost',
                        'Average Cost',
                        'Date Range',
                        'Most Common Product',
                        'Most Common Reason',
                        'Most Common Store'
                    ],
                    'Value': [
                        len(data),
                        f"NT${data['cost'].sum():,.2f}",
                        f"NT${data['cost'].mean():,.2f}",
                        f"{data['date'].min()} to {data['date'].max()}",
                        data['product'].mode()[0] if not data['product'].mode().empty else 'N/A',
                        data['return_reason'].mode()[0] if not data['return_reason'].mode().empty else 'N/A',
                        data['store_name'].mode()[0] if not data['store_name'].mode().empty else 'N/A'
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                # Sheet 3: Product breakdown
                product_summary = data.groupby('product').agg({
                    'order_id': 'count',
                    'cost': ['sum', 'mean']
                }).round(2)
                product_summary.columns = ['Count', 'Total Cost', 'Avg Cost']
                product_summary = product_summary.sort_values('Count', ascending=False)
                product_summary.to_excel(writer, sheet_name='By Product')
                
                # Sheet 4: Reason breakdown
                reason_summary = data.groupby('return_reason').agg({
                    'order_id': 'count',
                    'cost': 'sum'
                }).round(2)
                reason_summary.columns = ['Count', 'Total Cost']
                reason_summary = reason_summary.sort_values('Count', ascending=False)
                reason_summary.to_excel(writer, sheet_name='By Reason')
            
            output.seek(0)
            return output
            
        except Exception as e:
            print(f"[ERROR] Excel generation failed: {e}")
            return None
