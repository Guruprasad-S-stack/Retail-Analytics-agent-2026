"""
Test all 3 scenarios for Report Agent
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from src.database.models import DatabaseManager
from src.agents.report_agent import ReportAgent
from src.utils.config import settings

# Initialize
db_manager = DatabaseManager(settings.database_path)
report_agent = ReportAgent(db_manager)

print("=" * 80)
print("SCENARIO A: User asks for analytics (NO mention of report/Excel)")
print("=" * 80)

conversation_a = []
query_a = "Show me Laptop returns in the past year"
print(f"\nUser: {query_a}\n")

response_a, data_a, needs_excel_a = report_agent.process_query(query_a, conversation_a)
conversation_a.append({'role': 'user', 'content': query_a})
conversation_a.append({'role': 'assistant', 'content': response_a})

print(f"Agent: {response_a}\n")
print(f"Needs Excel: {needs_excel_a}")
print(f"Download button shown: {needs_excel_a}")
print("\n✅ EXPECTED: needs_excel=False, asks 'Would you like an Excel report?'")

# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO B: User asks for analytics AND report in same query")
print("=" * 80)

conversation_b = []
query_b = "Show me Laptop returns in the past year and generate an Excel report"
print(f"\nUser: {query_b}\n")

response_b, data_b, needs_excel_b = report_agent.process_query(query_b, conversation_b)
conversation_b.append({'role': 'user', 'content': query_b})
conversation_b.append({'role': 'assistant', 'content': response_b})

print(f"Agent: {response_b[:300]}...\n")
print(f"Needs Excel: {needs_excel_b}")
print(f"Download button shown: {needs_excel_b}")
print("\n✅ EXPECTED: needs_excel=True, provides insights + download button")

# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO C: Follow-up 'yes' after Scenario A")
print("=" * 80)

# Continue from conversation_a
query_c = "yes, please generate the Excel report"
print(f"\nUser: {query_c}\n")

response_c, data_c, needs_excel_c = report_agent.process_query(query_c, conversation_a)

print(f"Agent: {response_c}\n")
print(f"Needs Excel: {needs_excel_c}")
print(f"Download button shown: {needs_excel_c}")
print(f"Response length: {len(response_c)} chars")
print("\n✅ EXPECTED: needs_excel=True, SHORT acknowledgment (~50-150 chars), NO repeated analysis")

# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Scenario A: needs_excel={needs_excel_a} (should be False)")
print(f"Scenario B: needs_excel={needs_excel_b} (should be True)")
print(f"Scenario C: needs_excel={needs_excel_c} (should be True), length={len(response_c)} (should be short)")
print("=" * 80)
