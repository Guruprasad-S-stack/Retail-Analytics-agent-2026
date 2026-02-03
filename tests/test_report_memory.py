"""
Test script for Report Agent conversation memory
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from src.database.models import DatabaseManager
from src.agents.report_agent import ReportAgent
from src.utils.config import settings

# Initialize
print("=" * 70)
print("TEST: Report Agent Conversation Memory")
print("=" * 70)

db_manager = DatabaseManager(settings.database_path)
report_agent = ReportAgent(db_manager)

# Simulate conversation history
conversation_history = []

# Query 1: Analytics query
print("\n[STEP 1] User asks for analytics")
print("User: 'Show me Laptop returns in the past year'\n")

query1 = "Show me Laptop returns in the past year"
response1, data1, needs_excel1 = report_agent.process_query(query1, conversation_history)

# Add to history
conversation_history.append({'role': 'user', 'content': query1})
conversation_history.append({'role': 'assistant', 'content': response1})

print(f"Response: {response1[:200]}...")
print(f"Data rows: {len(data1) if data1 is not None else 0}")
print(f"Needs Excel: {needs_excel1}")

# Query 2: Excel request
print("\n" + "=" * 70)
print("[STEP 2] User asks for Excel report")
print("User: 'thanks for the insights. Please generate an excel report for me to download'\n")

query2 = "thanks for the insights. Please generate an excel report for me to download that displays the information you mentioned."
response2, data2, needs_excel2 = report_agent.process_query(query2, conversation_history)

print(f"Response: {response2[:200]}...")
print(f"Data rows: {len(data2) if data2 is not None else 0}")
print(f"Needs Excel: {needs_excel2}")

print("\n" + "=" * 70)
if data2 is not None and not data2.empty and needs_excel2:
    print("✅ SUCCESS: Data and Excel flag correct")
    print(f"   Data has {len(data2)} rows")
    print(f"   Agent correctly identified Excel request: {needs_excel2}")
    
    # Actually generate the Excel file
    print("\n[STEP 3] Generating Excel file...")
    excel_file = report_agent.generate_excel_report(data2, {'time_period': 365})
    
    if excel_file:
        # Save to disk
        with open('test_report.xlsx', 'wb') as f:
            f.write(excel_file.getvalue())
        print("✅ Excel file generated successfully!")
        print("   Saved as: test_report.xlsx")
        
        # Check file size
        import os
        file_size = os.path.getsize('test_report.xlsx')
        print(f"   File size: {file_size:,} bytes")
    else:
        print("❌ Excel generation failed")
else:
    print("❌ FAILED")
    if data2 is None or data2.empty:
        print("   No data found")
    if not needs_excel2:
        print("   Agent didn't identify Excel request")
print("=" * 70)
