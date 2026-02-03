"""
Database Models and Schema
SQLAlchemy ORM models for returns database
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

Base = declarative_base()


class Return(Base):
    """Returns table model"""
    __tablename__ = 'returns'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    order_id = Column(String(50), unique=True, nullable=False, index=True)  # Generated return ID
    purchase_order_id = Column(String(50), nullable=True, index=True)  # Original purchase order ID
    product = Column(String(200), nullable=False)
    category = Column(String(100), nullable=True)
    return_reason = Column(Text, nullable=False)
    cost = Column(Float, nullable=False)
    approved_flag = Column(String(10), default='Pending')
    store_name = Column(String(200), nullable=False)
    date = Column(String(20), nullable=False)  # YYYY-MM-DD format
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        """Convert model to dictionary"""
        return {
            'id': self.id,
            'order_id': self.order_id,
            'purchase_order_id': self.purchase_order_id,
            'product': self.product,
            'category': self.category,
            'return_reason': self.return_reason,
            'cost': self.cost,
            'approved_flag': self.approved_flag,
            'store_name': self.store_name,
            'date': self.date,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f"<Return(order_id='{self.order_id}', product='{self.product}', cost={self.cost})>"


class DatabaseManager:
    """Database connection and operations manager"""
    
    def __init__(self, db_path: str = "./data/returns.db"):
        """Initialize database connection"""
        self.db_path = db_path
        
        # Create database directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Create engine
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False)
        
        # Create tables
        Base.metadata.create_all(self.engine)
        
        # Create session factory
        self.SessionLocal = sessionmaker(bind=self.engine)
    
    def get_session(self):
        """Get a new database session"""
        return self.SessionLocal()
    
    def insert_return(self, return_data: dict) -> Return:
        """
        Insert a new return record
        
        Args:
            return_data: Dictionary with return information
            
        Returns:
            Inserted Return object
            
        Raises:
            ValueError: If data validation fails
            Exception: If database operation fails
        """
        session = self.get_session()
        try:
            # Create new return object
            new_return = Return(**return_data)
            
            # Add to session
            session.add(new_return)
            
            # Commit transaction
            session.commit()
            
            # Refresh to get generated ID
            session.refresh(new_return)
            
            return new_return
            
        except Exception as e:
            session.rollback()
            raise Exception(f"Database insertion failed: {str(e)}")
        finally:
            session.close()
    
    def get_return_by_order_id(self, order_id: str) -> Return:
        """Get a return by order_id"""
        session = self.get_session()
        try:
            return session.query(Return).filter(Return.order_id == order_id).first()
        finally:
            session.close()
    
    def get_all_returns(self):
        """Get all returns"""
        session = self.get_session()
        try:
            return session.query(Return).all()
        finally:
            session.close()
    
    def check_duplicate_order(self, order_id: str) -> bool:
        """Check if order_id already exists"""
        session = self.get_session()
        try:
            exists = session.query(Return).filter(Return.order_id == order_id).first() is not None
            return exists
        finally:
            session.close()
    
    def get_returns_count(self) -> int:
        """Get total count of returns"""
        session = self.get_session()
        try:
            return session.query(Return).count()
        finally:
            session.close()
    
    def check_duplicate_purchase_order(self, purchase_order_id: str) -> Return:
        """
        Check if a purchase order already has a return
        
        Args:
            purchase_order_id: Original purchase order ID
            
        Returns:
            Return object if duplicate found, None otherwise
        """
        session = self.get_session()
        try:
            return session.query(Return).filter(
                Return.purchase_order_id == purchase_order_id
            ).first()
        finally:
            session.close()
    
    def check_duplicate_by_details(self, product: str, store_name: str, cost: float, days: int = 30):
        """
        Check for potential duplicates based on product details
        
        Args:
            product: Product name
            store_name: Store location
            cost: Purchase cost
            days: Check within last N days (default 30)
            
        Returns:
            List of potential duplicate returns
        """
        from datetime import datetime, timedelta
        session = self.get_session()
        try:
            cutoff_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
            
            return session.query(Return).filter(
                Return.product == product,
                Return.store_name == store_name,
                Return.cost == cost,
                Return.date >= cutoff_date
            ).all()
        finally:
            session.close()
