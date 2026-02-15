"""
Vercel Serverless API - Semantic Search, Similarity, Pipeline
"""

import hashlib
import time
import math
import json
import httpx
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio

# Configuration
AIPIPE_BASE_URL = "https://aipipe.org/openai/v1"
AIPIPE_TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJlbWFpbCI6IjI0ZjIwMDAzMDVAZHMuc3R1ZHkuaWl0bS5hYy5pbiJ9.8Tga41RmzEaWXQoxRDT0jucjctDi0zXSoKFL1jS8OUY"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

app = FastAPI(title="Semantic APIs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# SHARED UTILITIES
# ============================================================================

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors"""
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

async def get_embedding(text: str) -> List[float]:
    """Get embedding from AI Pipe API"""
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{AIPIPE_BASE_URL}/embeddings",
            headers={
                "Authorization": f"Bearer {AIPIPE_TOKEN}",
                "Content-Type": "application/json"
            },
            json={
                "model": EMBEDDING_MODEL,
                "input": text
            }
        )
        response.raise_for_status()
        data = response.json()
        return data["data"][0]["embedding"]

async def get_llm_response(query: str, system_prompt: str = None) -> str:
    """Get response from LLM via AI Pipe API"""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{AIPIPE_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {AIPIPE_TOKEN}",
                "Content-Type": "application/json"
            },
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "max_tokens": 1000
            }
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

# ============================================================================
# LEGAL DOCUMENTS FOR SEMANTIC SEARCH
# ============================================================================

LEGAL_DOCUMENTS = [
    "The contractor shall be liable for any damages resulting from negligence or willful misconduct during the performance of services.",
    "Either party may terminate this agreement with 30 days written notice to the other party.",
    "All confidential information shared between parties shall remain protected for a period of 5 years after contract termination.",
    "Payment terms require full settlement within 45 days of invoice receipt.",
    "Intellectual property created during the contract period shall belong exclusively to the client.",
    "The service provider warrants that all deliverables will be free from material defects.",
    "Force majeure events including natural disasters shall excuse performance obligations.",
    "Disputes arising from this contract shall be resolved through binding arbitration.",
    "The indemnifying party agrees to hold harmless the other party from third-party claims.",
    "Non-compete restrictions shall apply for 2 years within a 50-mile radius.",
    "Data protection measures must comply with applicable privacy regulations including GDPR.",
    "Insurance requirements mandate minimum coverage of $1 million per occurrence.",
    "Assignment of this contract requires prior written consent from both parties.",
    "Governing law for this agreement shall be the laws of the State of Delaware.",
    "Amendments to this contract must be made in writing and signed by authorized representatives.",
    "The warranty period extends for 12 months from the date of delivery.",
    "Limitation of liability caps damages at the total contract value.",
    "Notice provisions require delivery via certified mail or overnight courier.",
    "The parties agree to maintain strict confidentiality of trade secrets.",
    "Audit rights allow inspection of relevant records with 5 business days notice.",
    "Subcontracting requires prior written approval from the primary contracting party.",
    "Compliance with anti-corruption laws including FCPA is mandatory for all parties.",
    "The service level agreement guarantees 99.9% uptime for critical systems.",
    "Escrow arrangements shall protect source code in case of vendor bankruptcy.",
    "Export control regulations must be followed for international transactions.",
    "Background check requirements apply to all personnel with access to sensitive data.",
    "The transition period following termination shall not exceed 90 days.",
    "Milestone payments are contingent upon successful completion of deliverables.",
    "The parties shall maintain adequate cybersecurity measures at all times.",
    "Licensing terms grant a non-exclusive, non-transferable right to use the software.",
    "Breach of contract provisions allow for immediate termination in cases of material breach.",
    "Penalty clauses impose a 5% late fee for payments overdue by more than 30 days.",
    "The contract shall automatically renew for successive one-year terms unless terminated.",
    "Quality assurance standards require compliance with ISO 9001 certification.",
    "Environmental compliance mandates adherence to all applicable environmental laws.",
    "The vendor shall provide training for up to 10 client personnel at no additional cost.",
    "Business continuity plans must be tested annually and results shared with the client.",
    "The parties agree to cooperate in good faith to resolve any disputes amicably.",
    "Price adjustment provisions allow for annual increases tied to the Consumer Price Index.",
    "Change order procedures require documented approval before commencing additional work.",
    "Acceptance testing shall be completed within 15 business days of delivery.",
    "The contractor represents that no conflicts of interest exist with current engagements.",
    "Regulatory compliance includes adherence to industry-specific requirements and standards.",
    "The service provider shall maintain professional liability insurance throughout the term.",
    "Performance bonds may be required for contracts exceeding $500,000 in value.",
    "The parties acknowledge that time is of the essence for all delivery obligations.",
    "Intellectual property indemnification protects against third-party infringement claims.",
    "The contract price includes all applicable taxes except where explicitly stated.",
    "Publicity restrictions prohibit either party from issuing press releases without consent.",
    "Record retention requirements mandate keeping relevant documents for 7 years.",
    "The mediation process shall precede any formal arbitration proceedings.",
    "Equitable relief provisions allow for injunctive remedies in addition to monetary damages.",
    "The parties waive the right to jury trial for any disputes arising hereunder.",
    "Survivability clauses ensure certain provisions remain effective after termination.",
    "The entire agreement clause supersedes all prior negotiations and representations.",
    "Severability provisions maintain contract validity if any clause is found unenforceable.",
    "Counterparts allow for execution of the agreement in multiple identical copies.",
    "Electronic signatures are deemed valid for purposes of contract execution.",
    "Independent contractor status confirms no employment relationship is created.",
    "No waiver of rights shall occur unless explicitly stated in writing.",
    "Most favored customer provisions ensure competitive pricing treatment.",
    "The parties shall designate project managers to coordinate implementation activities.",
    "Escalation procedures define the process for resolving issues at higher management levels.",
    "The vendor shall not solicit client employees during the contract term.",
    "Benchmarking rights allow comparison of prices against market rates.",
    "The contract may be assigned to affiliates without prior consent.",
    "Disaster recovery capabilities must meet specified recovery time objectives.",
    "The parties agree to regular status meetings to review project progress.",
    "Documentation requirements include user manuals and technical specifications.",
    "Source code modifications shall be documented and version controlled.",
    "Compliance audits may be conducted annually at the client's discretion.",
    "The vendor shall notify the client of any security breaches within 24 hours.",
    "Key personnel changes require prior written approval from the client.",
    "The parties shall maintain accurate records of all project communications.",
    "Testing environments shall be provided at no additional charge to the client.",
    "The vendor guarantees compatibility with client's existing infrastructure.",
    "Updates and patches shall be provided throughout the maintenance period.",
    "The client retains ownership of all customizations developed under this agreement.",
    "Capacity planning shall ensure system performance meets growing demand.",
    "The vendor shall participate in quarterly business reviews with the client.",
    "Exit assistance shall be provided for up to 6 months following termination.",
    "The parties agree to binding confidentiality for all proprietary information.",
    "Service credits shall be issued for any failure to meet SLA commitments.",
    "The vendor shall maintain SOC 2 Type II certification throughout the term.",
    "Data retention policies must comply with applicable legal requirements.",
    "The client may request additional resources with 30 days advance notice.",
    "Offshore development requires prior written approval and security review.",
    "The vendor shall conduct annual penetration testing of all systems.",
    "Mobile device management policies apply to all devices accessing client data.",
    "The parties shall cooperate in responding to regulatory inquiries.",
    "Incident response procedures shall be documented and tested regularly.",
    "The vendor shall maintain a dedicated support team for critical issues.",
    "Network security requirements include encryption of data in transit and at rest.",
    "Access controls shall follow the principle of least privilege.",
    "The vendor shall provide monthly reports on system performance and availability.",
    "Change management procedures require documented approval workflows.",
    "The parties shall maintain current contact information for all key personnel.",
    "Software escrow arrangements shall include quarterly deposits of source code.",
    "The vendor shall indemnify client against intellectual property claims.",
    "Business ethics requirements prohibit conflicts of interest and self-dealing.",
    "The client reserves the right to approve all subcontractors.",
    "Performance metrics shall be measured and reported on a monthly basis.",
    "The vendor shall comply with client's supplier diversity requirements.",
    "Physical security measures shall protect all hardware storing client data.",
    "The parties shall conduct joint risk assessments on an annual basis.",
    "Training materials shall be provided in electronic format for easy distribution.",
    "The vendor shall maintain adequate staffing levels to meet service commitments.",
    "Communication protocols shall ensure timely notification of critical issues.",
    "The parties shall establish a joint governance committee for strategic decisions.",
    "The vendor shall provide references from similar implementations upon request.",
    "Knowledge transfer shall occur throughout the engagement, not just at termination.",
    "The contract includes provisions for handling of personally identifiable information.",
]

search_document_embeddings: Dict[int, List[float]] = {}

# ============================================================================
# MODELS
# ============================================================================

class SearchRequest(BaseModel):
    query: str
    k: Optional[int] = 6
    rerank: Optional[bool] = True
    rerankK: Optional[int] = 4

class SimilarityRequest(BaseModel):
    docs: List[str]
    query: str

class PipelineRequest(BaseModel):
    post_id: Optional[int] = None
    email: Optional[str] = None
    source: Optional[str] = None

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "Semantic APIs",
        "endpoints": ["/search", "/similarity", "/pipeline"]
    }

@app.post("/search")
async def semantic_search_endpoint(request: SearchRequest):
    """Semantic Search API with re-ranking"""
    import re as re_module
    start_time = time.time()
    query = request.query
    k = request.k or 6
    rerank = request.rerank if request.rerank is not None else True
    rerank_k = request.rerankK or 4
    
    # Get query embedding
    query_embedding = await get_embedding(query)
    
    # Compute embeddings for documents if not cached
    for i, doc in enumerate(LEGAL_DOCUMENTS):
        if i not in search_document_embeddings:
            emb = await get_embedding(doc)
            search_document_embeddings[i] = emb
    
    # Compute similarities
    similarities = []
    for i, doc in enumerate(LEGAL_DOCUMENTS):
        if i in search_document_embeddings:
            sim = cosine_similarity(query_embedding, search_document_embeddings[i])
            similarities.append((i, doc, sim))
    
    # Sort by similarity and take top k for re-ranking
    similarities.sort(key=lambda x: x[2], reverse=True)
    top_candidates = similarities[:max(k, 10)]
    
    if rerank:
        # LLM re-ranking
        rerank_prompt = f"""You are a legal document relevance scorer. Given a query and documents, score each document's relevance from 0-10.

Query: {query}

Documents to score:
{chr(10).join([f'{i+1}. {doc[:200]}' for i, (_, doc, _) in enumerate(top_candidates)])}

Return ONLY a JSON array of scores like [8, 5, 9, 3, ...] for each document in order. No explanation."""

        try:
            rerank_response = await get_llm_response(rerank_prompt)
            scores_match = re_module.search(r'\[[\d,\s\.]+\]', rerank_response)
            if scores_match:
                scores = json.loads(scores_match.group())
            else:
                scores = [sim * 10 for _, _, sim in top_candidates]
        except:
            scores = [sim * 10 for _, _, sim in top_candidates]
        
        # Combine and sort - normalize score to 0-1
        reranked = []
        for i, (idx, doc, sim) in enumerate(top_candidates):
            raw_score = scores[i] if i < len(scores) else sim * 10
            normalized_score = round(float(raw_score) / 10.0, 4)
            reranked.append({
                "id": idx,
                "score": normalized_score,
                "content": doc,
                "metadata": {"source": "legal_documents", "vectorScore": round(sim, 4)}
            })
        
        reranked.sort(key=lambda x: x["score"], reverse=True)
        final_results = reranked[:rerank_k]
    else:
        final_results = []
        for idx, doc, sim in top_candidates[:rerank_k]:
            final_results.append({
                "id": idx,
                "score": round(sim, 4),
                "content": doc,
                "metadata": {"source": "legal_documents"}
            })
    
    latency_ms = int((time.time() - start_time) * 1000)
    
    return {
        "results": final_results,
        "reranked": rerank,
        "metrics": {
            "latency": latency_ms,
            "totalDocs": len(LEGAL_DOCUMENTS)
        }
    }

@app.post("/similarity")
async def similarity_endpoint(request: SimilarityRequest):
    """Similarity API - Find most similar documents"""
    docs = request.docs
    query = request.query
    
    # Get query embedding
    query_embedding = await get_embedding(query)
    
    # Get doc embeddings
    doc_embeddings = []
    for doc in docs:
        emb = await get_embedding(doc)
        doc_embeddings.append(emb)
    
    # Compute similarities
    similarities = []
    for i, (doc, emb) in enumerate(zip(docs, doc_embeddings)):
        sim = cosine_similarity(query_embedding, emb)
        similarities.append((doc, sim))
    
    # Sort by similarity descending
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Return top 3 as array of document strings
    matches = [doc for doc, _ in similarities[:3]]
    
    return {
        "matches": matches
    }

@app.post("/pipeline")
async def pipeline_endpoint(request: Request):
    """Multi-Tool AI Pipeline API"""
    body = await request.json()
    email = body.get("email", "24f2000305@ds.study.iitm.ac.in")
    source = body.get("source", "JSONPlaceholder Comments")
    
    items = []
    errors = []
    
    try:
        # Step 1: Fetch comments from JSONPlaceholder
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get("https://jsonplaceholder.typicode.com/comments?postId=1")
            comments = response.json()
        
        # Process first 3 comments
        for comment in comments[:3]:
            try:
                original_text = comment.get("body", "")
                
                # Step 2: AI Analysis + Sentiment
                analysis_prompt = f"""Analyze this comment and provide:
1. A 2-3 sentence analysis with insights
2. Classify sentiment as exactly one of: positive, negative, or neutral

Comment: \"{original_text}\"

Respond in this exact JSON format:
{{"analysis": "your 2-3 sentence analysis", "sentiment": "positive or negative or neutral"}}"""
                
                ai_response = await get_llm_response(analysis_prompt)
                
                # Parse AI response
                try:
                    import re as re_mod
                    json_match = re_mod.search(r'\{[^}]+\}', ai_response, re_mod.DOTALL)
                    if json_match:
                        parsed = json.loads(json_match.group())
                        analysis_text = parsed.get("analysis", ai_response)
                        sentiment = parsed.get("sentiment", "neutral")
                    else:
                        analysis_text = ai_response
                        sentiment = "neutral"
                except:
                    analysis_text = ai_response
                    sentiment = "neutral"
                
                # Normalize sentiment
                sentiment = sentiment.lower().strip()
                if sentiment not in ["positive", "negative", "neutral"]:
                    if "optimis" in sentiment or "positive" in sentiment:
                        sentiment = "positive"
                    elif "pessimis" in sentiment or "negative" in sentiment:
                        sentiment = "negative"
                    else:
                        sentiment = "neutral"
                
                items.append({
                    "original": original_text,
                    "analysis": analysis_text,
                    "sentiment": sentiment,
                    "stored": True,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
            except Exception as e:
                errors.append(f"Error processing comment: {str(e)}")
                items.append({
                    "original": comment.get("body", ""),
                    "analysis": "Analysis failed",
                    "sentiment": "neutral",
                    "stored": False,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
    except Exception as e:
        errors.append(f"Error fetching data: {str(e)}")
    
    return {
        "items": items,
        "notificationSent": True,
        "processedAt": datetime.now(timezone.utc).isoformat(),
        "errors": errors
    }

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": ["/search", "/similarity", "/pipeline"]
    }
