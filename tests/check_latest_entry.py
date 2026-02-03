"""Check latest return entry"""
import sys
sys.path.insert(0, '.')

from src.database.models import DatabaseManager

db = DatabaseManager('./data/returns.db')
session = db.get_session()

from src.database.models import Return

latest = session.query(Return).order_by(Return.id.desc()).first()

print('='*70)
print('LATEST RETURN ENTRY:')
print('='*70)
print(f'ID: {latest.id}')
print(f'Order ID: {latest.order_id}')
print(f'Product: {latest.product}')
print(f'Store: |{latest.store_name}|')
print(f'Cost: NT${latest.cost}')
print(f'Reason: {latest.return_reason}')
print(f'Date: {latest.date}')
print(f'Created: {latest.created_at}')
print('='*70)

# Check for similar store names
print('\nALL UNIQUE STORE NAMES IN DATABASE:')
print('='*70)
stores = session.query(Return.store_name).distinct().all()
for store in sorted(stores):
    count = session.query(Return).filter(Return.store_name == store[0]).count()
    print(f'  "{store[0]}" : {count} returns')

session.close()
