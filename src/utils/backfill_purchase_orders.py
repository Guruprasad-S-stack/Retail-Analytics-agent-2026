"""
Optional script to backfill purchase_order_id for existing sample data
This creates synthetic purchase order IDs for the 100 sample returns
"""
import sys
import sqlite3
from src.utils.config import settings

def backfill_purchase_order_ids():
    """Generate purchase_order_id for existing returns that don't have one"""
    
    db_path = settings.database_path
    print(f"Backfilling purchase order IDs in: {db_path}\n")
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get returns without purchase_order_id
        cursor.execute("""
            SELECT id, order_id, date 
            FROM returns 
            WHERE purchase_order_id IS NULL
        """)
        
        returns_to_update = cursor.fetchall()
        
        if not returns_to_update:
            print("✓ All returns already have purchase_order_id!")
            return
        
        print(f"Found {len(returns_to_update)} returns without purchase_order_id")
        print("Generating synthetic purchase order IDs...\n")
        
        # Generate and update purchase_order_ids
        for return_id, order_id, date in returns_to_update:
            # Generate synthetic purchase order ID based on date and order_id
            # Format: PO-YYYYMMDD-XXXX
            date_part = date.replace('-', '')
            purchase_order_id = f"PO-{date_part}-{return_id:04d}"
            
            cursor.execute("""
                UPDATE returns 
                SET purchase_order_id = ? 
                WHERE id = ?
            """, (purchase_order_id, return_id))
            
            print(f"  {order_id} → {purchase_order_id}")
        
        conn.commit()
        print(f"\n✓ Successfully updated {len(returns_to_update)} returns")
        
        conn.close()
        
    except Exception as e:
        print(f"\n❌ Backfill failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    # Windows UTF-8 fix
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')
    
    print("=" * 70)
    print("BACKFILL PURCHASE ORDER IDs - Optional")
    print("=" * 70 + "\n")
    
    print("This will generate synthetic purchase_order_id for sample data.")
    print("This is OPTIONAL - the system works fine with NULL values.\n")
    
    response = input("Continue? (y/n): ")
    
    if response.lower() == 'y':
        success = backfill_purchase_order_ids()
        
        if success:
            print("\n" + "=" * 70)
            print("Backfill complete! Old returns now have purchase_order_id.")
            print("=" * 70)
        else:
            print("\n" + "=" * 70)
            print("Backfill failed. Check error above.")
            print("=" * 70)
    else:
        print("\nSkipped. Old returns will keep NULL purchase_order_id (this is fine).")
