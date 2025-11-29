from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv
import json
from typing import Optional

load_dotenv()

DB_URL = os.getenv("DB_URL")

if not DB_URL:
    print("WARNING: DB_URL not set in .env")
    engine = None
    SessionLocal = None
else:
    try:
        engine = create_engine(DB_URL)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("Vector DB connection established (complere-vector-db-staging)")
    except Exception as e:
        print(f"Vector DB connection failed: {e}")
        engine = None
        SessionLocal = None

IRS_DB_URL = os.getenv("IRS_DB_URL")
print(f"IRS DB URL configured: {bool(IRS_DB_URL)}")


if not IRS_DB_URL:
    print("WARNING: IRS_DB_URL not set in .env - verification will be limited")
    irs_engine = None
else:
    try:
        irs_engine = create_engine(IRS_DB_URL)
        
        with irs_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("IRS DB connection established (complere-develop)")
    except Exception as e:
        print(f"IRS DB connection failed: {e}")
        irs_engine = None

def get_db():
    """Get database session for vector DB"""
    if SessionLocal:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()
    else:
        yield None


def get_irs_db():
    """Get database connection for IRS DB"""
    if irs_engine:
        conn = irs_engine.connect()
        try:
            yield conn
        finally:
            conn.close()
    else:
        yield None

def execute_query(query: str, params: dict = None, db_type: str = "vector"):

    target_engine = engine if db_type == "vector" else irs_engine
    
    if not target_engine:
        print(f"{db_type.upper()} database not configured")
        return None
    
    try:
        with target_engine.connect() as conn:
            result = conn.execute(text(query), params or {})
            conn.commit()
            return result
    except Exception as e:
        print(f"Query failed on {db_type} DB: {e}")
        return None

def insert_rfp(rfp_id: str, filename: str, full_text: str, summary: dict, organization_id: Optional[str] = None, user_id: str = None):
    """Insert RFP into agent.rfps table with support"""
    print(f"  [DEBUG] insert_rfp called with: {rfp_id}, {filename}, org_id={organization_id}, user_id={user_id}")
    
    query = """
    INSERT INTO agent.rfps (id, filename, full_text, summary, organization_id, user_id, created_at)
    VALUES (:id, :filename, :full_text, CAST(:summary AS jsonb), :organization_id, :user_id, NOW())
    ON CONFLICT (id) DO UPDATE SET
        filename = EXCLUDED.filename,
        full_text = EXCLUDED.full_text,
        summary = CAST(EXCLUDED.summary AS jsonb),
        organization_id = EXCLUDED.organization_id,
        user_id = EXCLUDED.user_id,
        created_at = NOW()
    """
    
    params = {
        "id": rfp_id,
        "filename": filename,
        "full_text": full_text,
        "summary": json.dumps(summary),  # Convert to JSON string
        "organization_id": organization_id,
        "user_id": user_id
    }
    
    print(f"  [DEBUG] Executing query with params: {list(params.keys())}")
    
    result = execute_query(query, params, db_type="vector")
    
    if result:
        print(f"  [DEBUG] RFP insert successful")
    else:
        print(f"  [DEBUG] RFP insert failed - no result")
    
    return result


def get_rfp(rfp_id: str, organization_id: Optional[str] = None, user_id: str = None):
    """
    Retrieve RFP by ID
    
    Args:
        rfp_id: UUID of RFP
        organization_id: Organization ID (None for personal workspaces)
        user_id: User ID (required)
    
    Returns:
        RFP record as dict or None
    """
    query = """
    SELECT id, filename, full_text, summary, organization_id, user_id, created_at
    FROM agent.rfps
    WHERE id = :rfp_id
      AND (
          (:organization_id IS NULL AND organization_id IS NULL) OR
          (organization_id = :organization_id)
      )
      AND user_id = :user_id
    """
    
    result = execute_query(query, {
        "rfp_id": rfp_id,
        "organization_id": organization_id,
        "user_id": user_id
    }, db_type="vector")
    
    if result:
        row = result.fetchone()
        if row:
            return {
                "id": row[0],
                "filename": row[1],
                "full_text": row[2],
                "summary": row[3],
                "organization_id": row[4],
                "user_id": row[5],
                "created_at": row[6]
            }
    
    return None


def insert_proposal(
    proposal_id: str,
    rfp_id: str,
    filename: str,
    full_text: str,
    org_name: str,
    recommendation: str,
    score: int,
    budget: str,
    timeline: str,
    analysis: dict,
    verification: dict = None,
    organization_id: Optional[str] = None,
    user_id: str = None
):
    """
    Insert proposal into agent.proposals table with support
    """
    query = """
    INSERT INTO agent.proposals 
    (id, rfp_id, filename, full_text, organization_name, recommendation, 
     score, budget, timeline, analysis, verification, organization_id, user_id, created_at)
    VALUES 
    (:id, :rfp_id, :filename, :full_text, :org_name, :recommendation,
     :score, :budget, :timeline, CAST(:analysis AS jsonb), CAST(:verification AS jsonb), :organization_id, :user_id, NOW())
    ON CONFLICT (id) DO UPDATE SET
        filename = EXCLUDED.filename,
        full_text = EXCLUDED.full_text,
        organization_name = EXCLUDED.organization_name,
        recommendation = EXCLUDED.recommendation,
        score = EXCLUDED.score,
        budget = EXCLUDED.budget,
        timeline = EXCLUDED.timeline,
        analysis = CAST(EXCLUDED.analysis AS jsonb),
        verification = CAST(EXCLUDED.verification AS jsonb),
        organization_id = EXCLUDED.organization_id,
        user_id = EXCLUDED.user_id,
        created_at = NOW()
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
        "verification": json.dumps(verification) if verification else None,
        "organization_id": organization_id,
        "user_id": user_id
    }
    
    result = execute_query(query, params, db_type="vector")
    
    if result:
        risk_level = verification.get('risk_level', 'UNKNOWN') if verification else 'UNKNOWN'
        print(f"Proposal stored: {filename} (Risk: {risk_level})")
    
    return result

def get_proposals_by_rfp(rfp_id: str, organization_id: Optional[str] = None, user_id: str = None):
    """
    Retrieve all proposals for a given RFP with filtering
    
    Args:
        rfp_id: UUID of RFP
        organization_id: Organization ID (None for personal workspaces)
        user_id: User ID (required)
    
    Returns:
        List of proposal dicts
    """
    query = """
    SELECT 
        id, rfp_id, filename, organization_name, recommendation,
        score, budget, timeline, analysis, verification, 
        organization_id, user_id, created_at
    FROM agent.proposals
    WHERE rfp_id = :rfp_id
      AND (
          (:organization_id IS NULL AND organization_id IS NULL) OR
          (organization_id = :organization_id)
      )
      AND user_id = :user_id
    ORDER BY score DESC
    """
    
    result = execute_query(query, {
        "rfp_id": rfp_id,
        "organization_id": organization_id,
        "user_id": user_id
    }, db_type="vector")
    
    proposals = []
    if result:
        for row in result:
            proposals.append({
                "id": row[0],
                "rfp_id": row[1],
                "filename": row[2],
                "organization_name": row[3],
                "recommendation": row[4],
                "score": row[5],
                "budget": row[6],
                "timeline": row[7],
                "analysis": row[8],
                "verification": row[9],
                "organization_id": row[10],
                "user_id": row[11],
                "created_at": row[12]
            })
    
    return proposals


def get_proposal(proposal_id: str, organization_id: Optional[str] = None, user_id: str = None):
    
    query = """
    SELECT 
        id, rfp_id, filename, full_text, organization_name, recommendation,
        score, budget, timeline, analysis, verification, 
        organization_id, user_id, created_at
    FROM agent.proposals
    WHERE id = :proposal_id
      AND (
          (:organization_id IS NULL AND organization_id IS NULL) OR
          (organization_id = :organization_id)
      )
      AND user_id = :user_id
    """
    
    result = execute_query(query, {
        "proposal_id": proposal_id,
        "organization_id": organization_id,
        "user_id": user_id
    }, db_type="vector")
    
    if result:
        row = result.fetchone()
        if row:
            return {
                "id": row[0],
                "rfp_id": row[1],
                "filename": row[2],
                "full_text": row[3],
                "organization_name": row[4],
                "recommendation": row[5],
                "score": row[6],
                "budget": row[7],
                "timeline": row[8],
                "analysis": row[9],
                "verification": row[10],
                "organization_id": row[11],
                "user_id": row[12],
                "created_at": row[13]
            }
    
    return None

def query_irs_organization(org_name: str):
    """
    Query IRS database for organization
    
    This is a convenience function - the main logic is in verification.py
    
    Args:
        org_name: Organization name to search
    
    Returns:
        (ein, legal_name) or (None, None)
    """
    if not irs_engine:
        return None, None
    
    try:
        with irs_engine.connect() as conn:
            query = text("""
                SELECT ein, organization_name
                FROM irs_organization_data
                WHERE LOWER(TRIM(organization_name)) = LOWER(TRIM(:org_name))
                LIMIT 1
            """)
            
            result = conn.execute(query, {"org_name": org_name}).fetchone()
            
            if result:
                return result[0], result[1]
            
            return None, None
            
    except Exception as e:
        print(f"IRS query error: {e}")
        return None, None


def check_database_health():
    """
    Check health of both databases
    
    Returns:
        {
            "vector_db": bool,
            "irs_db": bool,
            "vector_db_tables": list,
            "irs_db_tables": list
        }
    """
    health = {
        "vector_db": False,
        "irs_db": False,
        "vector_db_tables": [],
        "irs_db_tables": []
    }
    
    # Check Vector DB
    if engine:
        try:
            with engine.connect() as conn:
                # Check connection
                conn.execute(text("SELECT 1"))
                health["vector_db"] = True
                
                # List tables in agent schema
                result = conn.execute(text("""
                    SELECT table_name 
                    FROM information_schema.tables 
                    WHERE table_schema = 'agent'
                """))
                health["vector_db_tables"] = [row[0] for row in result]
        except Exception as e:
            print(f"Vector DB health check failed: {e}")
    
    # Check IRS DB
    if irs_engine:
        try:
            with irs_engine.connect() as conn:
                # Check connection
                conn.execute(text("SELECT 1"))
                health["irs_db"] = True
                
                # Check for irs_organization_data table
                result = conn.execute(text("""
                    SELECT EXISTS (
                        SELECT FROM information_schema.tables 
                        WHERE table_name = 'irs_organization_data'
                    )
                """))
                if result.fetchone()[0]:
                    health["irs_db_tables"] = ["irs_organization_data"]
        except Exception as e:
            print(f"IRS DB health check failed: {e}")
    
    return health

if __name__ == "__main__":
    """
    Test database connections
    
    Usage: python -m app.database
    """
    print("Testing database connections...\n")
    
    health = check_database_health()
    
    print("DATABASE HEALTH CHECK:")
    print(f"  Vector DB: {'Connected' if health['vector_db'] else 'Failed'}")
    if health['vector_db_tables']:
        print(f"    Tables: {', '.join(health['vector_db_tables'])}")
    
    print(f"  IRS DB: {'Connected' if health['irs_db'] else 'Failed'}")
    if health['irs_db_tables']:
        print(f"    Tables: {', '.join(health['irs_db_tables'])}")
    
    # Test IRS query
    if health['irs_db']:
        print("\nTesting IRS query...")
        ein, name = query_irs_organization("American Red Cross")
        if ein:
            print(f"  Found: {name} (EIN: {ein})")
        else:
            print("  No match found")