"""
Database Migration Script
Adds purchase_order_id column to existing database
"""
import sys
import sqlite3
from src.utils.config import settings

def migrate_database():
    """Add purchase_order_id column to returns table"""
    
    db_path = settings.database_path
    print(f"Migrating database: {db_path}")
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if column already exists
        cursor.execute("PRAGMA table_info(returns)")
        columns = [col[1] for col in cursor.fetchall()]
        
        if 'purchase_order_id' in columns:
            print("✓ Column 'purchase_order_id' already exists. No migration needed.")
        else:
            # Add the new column
            cursor.execute("""
                ALTER TABLE returns 
                ADD COLUMN purchase_order_id TEXT
            """)
            
            # Create index for faster lookups
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_purchase_order_id 
                ON returns(purchase_order_id)
            """)
            
            conn.commit()
            print("✓ Successfully added 'purchase_order_id' column")
            print("✓ Created index on 'purchase_order_id'")
        
        conn.close()
        print("\n✓ Migration complete!")
        
    except Exception as e:
        print(f"\n❌ Migration failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    # Windows UTF-8 fix
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')
    
    print("=" * 70)
    print("DATABASE MIGRATION - Add purchase_order_id column")
    print("=" * 70 + "\n")
    
    success = migrate_database()
    
    if success:
        print("\n" + "=" * 70)
        print("You can now restart the application!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("Migration failed. Please check the error above.")
        print("=" * 70)
