from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union

class AlignmentDetails(BaseModel):
    what_text: str = Field(default="Analysis not available")
    what_aligned: bool = Field(default=False)
    how_text: str = Field(default="Analysis not available") 
    how_aligned: bool = Field(default=False)
    who_text: str = Field(default="Analysis not available")
    who_aligned: bool = Field(default=False)
    why_text: str = Field(default="Analysis not available")

class Evidence(BaseModel):
    what: List[str] = Field(default_factory=list)
    how: List[str] = Field(default_factory=list)
    who: List[str] = Field(default_factory=list)

class VerificationData(BaseModel):
    org_name: str = Field(default="Unknown")
    verified: bool = Field(default=False)
    risk_level: str = Field(default="UNKNOWN")
    ein: Optional[str] = None
    revenue: Optional[float] = 0
    assets: Optional[float] = 0

class ProposalAnalysis(BaseModel):
    filename: str
    organization_name: str = Field(default="Unknown Organization")
    recommendation: str = Field(default="Consider")
    budget: str = Field(default="Not specified")
    timeline: str = Field(default="Not specified") 
    overall_alignment_score: int = Field(default=50, ge=0, le=100)
    alignment: AlignmentDetails = Field(default_factory=AlignmentDetails)
    evidence: Evidence = Field(default_factory=Evidence)
    verification: Optional[VerificationData] = None

class RFPSummary(BaseModel):
    title: str = Field(default="Untitled Analysis")
    executive_summary: str = Field(default="No summary available")
    key_requirements: List[str] = Field(default_factory=list)
    target_population: str = Field(default="Not specified")
    budget_range: str = Field(default="Not specified")
    timeline_expectations: str = Field(default="Not specified")
    evaluation_criteria: List[str] = Field(default_factory=list)

class AnalysisResponse(BaseModel):
    rfp_id: str
    rfp_title: str = Field(default="Analysis Results")
    rfp_summary: RFPSummary = Field(default_factory=RFPSummary)
    proposals: List[ProposalAnalysis] = Field(default_factory=list)
    analysis_type: str = Field(default="instruction_based")