"""Check cost insertion issue"""
from src.database.models import DatabaseManager

db = DatabaseManager('./data/returns.db')
session = db.get_session()

from src.database.models import Return
from sqlalchemy import desc

# Get last 5 returns
recent = session.query(Return).order_by(desc(Return.id)).limit(5).all()

print("="*80)
print("LAST 5 RETURNS:")
print("="*80)
for r in recent:
    print(f"ID: {r.id:3} | Product: {r.product:15} | Cost: {r.cost} | Reason: {r.return_reason[:30]:30} | Date: {r.date}")

print("\n" + "="*80)
print("ALL CAMERA RETURNS (most recent 5):")
print("="*80)
camera_returns = session.query(Return).filter(Return.product == 'Camera').order_by(desc(Return.id)).limit(5).all()
for r in camera_returns:
    print(f"ID: {r.id:3} | Order: {r.order_id} | Cost: |{r.cost}| (type: {type(r.cost).__name__}) | Reason: {r.return_reason}")
    print(f"     Created: {r.created_at}")

# Check if cost is NULL vs 0 vs empty string
print("\n" + "="*80)
print("COST VALUE ANALYSIS FOR ID 104:")
print("="*80)
record_104 = session.query(Return).filter(Return.id == 104).first()
if record_104:
    print(f"Cost value: {repr(record_104.cost)}")
    print(f"Cost type: {type(record_104.cost)}")
    print(f"Is None: {record_104.cost is None}")
    print(f"Boolean value: {bool(record_104.cost) if record_104.cost is not None else 'N/A'}")
    print(f"String repr: '{str(record_104.cost)}'")
else:
    print("Record 104 not found!")

session.close()
