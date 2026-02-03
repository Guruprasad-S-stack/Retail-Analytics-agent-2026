"""
Quick script to check database contents
"""
import sys
import os
from sqlalchemy import create_engine, text
from datetime import datetime

# Windows UTF-8 fix
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.utils.config import settings

def check_database():
    """Check and display database contents"""
    
    db_path = settings.database_path
    
    if not os.path.exists(db_path):
        print(f"❌ Database not found at: {db_path}")
        return
    
    print(f"✓ Database found at: {db_path}\n")
    
    # Connect to database
    engine = create_engine(f'sqlite:///{db_path}')
    
    with engine.connect() as conn:
        # Count total returns
        result = conn.execute(text("SELECT COUNT(*) FROM returns"))
        total_count = result.scalar()
        print(f"📊 Total returns in database: {total_count}\n")
        
        if total_count > 0:
            # Get last 5 returns
            print("📋 Last 5 returns:")
            print("-" * 120)
            
            query = text("""
                SELECT order_id, product, category, store_name, cost, 
                       return_reason, approved_flag, date, created_at
                FROM returns 
                ORDER BY created_at DESC 
                LIMIT 5
            """)
            
            results = conn.execute(query)
            
            for row in results:
                print(f"\n🆔 Order ID: {row.order_id}")
                print(f"   Product: {row.product}")
                print(f"   Category: {row.category}")
                print(f"   Store: {row.store_name}")
                print(f"   Cost: ${row.cost:.2f}")
                print(f"   Reason: {row.return_reason}")
                print(f"   Status: {row.approved_flag}")
                print(f"   Date: {row.date}")
                print(f"   Created: {row.created_at}")
            
            print("\n" + "-" * 120)
            
            # Show today's returns
            today = datetime.now().strftime('%Y-%m-%d')
            result = conn.execute(
                text("SELECT COUNT(*) FROM returns WHERE date = :today"),
                {"today": today}
            )
            today_count = result.scalar()
            print(f"\n📅 Returns processed today ({today}): {today_count}")
            
            # Show by status
            print(f"\n📊 Returns by status:")
            result = conn.execute(text("""
                SELECT approved_flag, COUNT(*) as count 
                FROM returns 
                GROUP BY approved_flag
            """))
            for row in result:
                print(f"   {row.approved_flag}: {row.count}")
            
            # Show by category
            print(f"\n📊 Returns by category:")
            result = conn.execute(text("""
                SELECT category, COUNT(*) as count 
                FROM returns 
                GROUP BY category 
                ORDER BY count DESC
            """))
            for row in result:
                print(f"   {row.category}: {row.count}")

if __name__ == "__main__":
    print("=" * 120)
    print("DATABASE CHECK - Returns & Warranty Intelligence Platform")
    print("=" * 120 + "\n")
    
    try:
        check_database()
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    print("\n" + "=" * 120)
