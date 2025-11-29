from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv
import json

load_dotenv()

DB_URL = os.getenv("DB_URL")

if not DB_URL:
    print(" WARNING: DB_URL not set in .env")
    engine = None
    SessionLocal = None
else:
    try:
        engine = create_engine(DB_URL)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print(" PostgreSQL connection established")
    except Exception as e:
        print(f" PostgreSQL connection failed: {e}")
        engine = None
        SessionLocal = None


def get_db():
    """Get database session"""
    if SessionLocal:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()
    else:
        yield None


def execute_query(query: str, params: dict = None):
    """Execute a SQL query"""
    if not engine:
        print("Database not configured")
        return None
    
    try:
        with engine.connect() as conn:
            result = conn.execute(text(query), params or {})
            conn.commit()
            return result
    except Exception as e:
        print(f" Query failed: {e}")
        return None


def insert_rfp(rfp_id: str, filename: str, full_text: str, summary: dict):
    """Insert RFP into agent.rfps table"""
    query = """
    INSERT INTO agent.rfps (id, filename, full_text, summary, created_at)
    VALUES (:id, :filename, :full_text, :summary::jsonb, NOW())
    """
    
    params = {
        "id": rfp_id,
        "filename": filename,
        "full_text": full_text,
        "summary": json.dumps(summary)
    }
    
    return execute_query(query, params)


def insert_proposal(proposal_id: str, rfp_id: str, filename: str, full_text: str, 
                   org_name: str, recommendation: str, score: int, budget: str, 
                   timeline: str, analysis: dict,verification:dict = None):
    """Insert proposal into agent.proposals table"""
    query = """
    INSERT INTO agent.proposals 
    (id, rfp_id, filename, full_text, organization_name, recommendation, 
     score, budget, timeline, analysis, created_at)
    VALUES 
    (:id, :rfp_id, :filename, :full_text, :org_name, :recommendation,
     :score, :budget, :timeline, :analysis::jsonb, NOW())
    """
    
    params = {
        "id": proposal_id,
        "rfp_id": rfp_id,
        "filename": filename,
        "full_text": full_text,
        "org_name": org_name,
        "recommendation": recommendation,
        "score": score,
        "budget": budget,
        "timeline": timeline,
        "analysis": json.dumps(analysis),
        "verification": json.dumps(verification) if verification else None

    }
    
    return execute_query(query, params)