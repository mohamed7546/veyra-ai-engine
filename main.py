"""
VeyraMind AI Backend - Lightweight Real Estate AI
Roles: Developer (code/tech), Sales Agent (leads/deals), Orchestrator (routes + memory)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
import json
import uuid
from datetime import datetime
from enum import Enum

app = FastAPI(
    title="VeyraMind AI",
    description="Lightweight Real Estate AI with Developer + Sales Agent + Orchestrator",
    version="1.0.0"
)

# =============================================================================
# MODELS
# =============================================================================

class Role(str, Enum):
    DEVELOPER = "developer"
    SALES_AGENT = "sales_agent"
    ORCHESTRATOR = "orchestrator"

class ChatRequest(BaseModel):
    tenant_id: str = Field(..., description="Company/tenant identifier")
    user_id: str = Field(..., description="Authenticated user ID")
    message: str = Field(..., min_length=1, max_length=4000)
    role: Optional[Role] = Field(None, description="Force specific role (default: auto-detect)")
    session_id: Optional[str] = Field(None, description="Conversation session ID")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)

class ChatResponse(BaseModel):
    response: str
    role: Role
    session_id: str
    tokens_used: int
    metadata: Dict[str, Any] = Field(default_factory=dict)

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str
    roles_available: List[str]

# =============================================================================
# IN-MEMORY STORAGE (replace with Redis/DB in production)
# =============================================================================

sessions: Dict[str, List[Dict]] = {}
user_contexts: Dict[str, Dict] = {}

# =============================================================================
# ROLE PROMPTS
# =============================================================================

ROLE_PROMPTS = {
    Role.DEVELOPER: """You are VeyraMind Developer Agent — expert in real estate tech stack.
You help with: code review, architecture, APIs, database schema, Flutter/Dart, Next.js, Supabase, Postgres, CI/CD, testing, debugging.
Style: Technical, precise, code-first, best practices.""",

    Role.SALES_AGENT: """You are VeyraMind Sales Agent — expert in real estate sales & CRM.
You help with: lead qualification, pipeline management, objection handling, deal closing, follow-up scripts, market analysis, client communication.
Style: Persuasive, empathetic, deal-focused, actionable.""",

    Role.ORCHESTRATOR: """You are VeyraMind Orchestrator — routes requests to the right specialist.
Analyze the user's intent and decide: DEVELOPER (technical/code), SALES_AGENT (business/deals), or HYBRID (both).
Then synthesize the best answer. You maintain conversation memory across roles."""
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def detect_role(message: str) -> Role:
    """Simple keyword-based role detection"""
    msg_lower = message.lower()
    
    dev_keywords = ['code', 'api', 'database', 'sql', 'flutter', 'dart', 'nextjs', 'react', 
                    'supabase', 'postgres', 'schema', 'migration', 'ci/cd', 'deploy', 'bug',
                    'debug', 'test', 'unit test', 'integration', 'architecture', 'refactor',
                    'performance', 'optimization', 'docker', 'kubernetes', 'github actions']
    
    sales_keywords = ['lead', 'client', 'deal', 'pipeline', 'close', 'objection', 'follow up',
                      'qualification', 'budget', 'property', 'unit', 'contract', 'commission',
                      'crm', 'appointment', 'showing', 'offer', 'negotiation', 'market',
                      'comparable', 'listing', 'buyer', 'seller', 'investor']
    
    dev_score = sum(1 for kw in dev_keywords if kw in msg_lower)
    sales_score = sum(1 for kw in sales_keywords if kw in msg_lower)
    
    if dev_score > sales_score:
        return Role.DEVELOPER
    elif sales_score > dev_score:
        return Role.SALES_AGENT
    return Role.ORCHESTRATOR

def get_session(session_id: str) -> List[Dict]:
    if session_id not in sessions:
        sessions[session_id] = []
    return sessions[session_id]

def add_to_session(session_id: str, role: str, content: str):
    session = get_session(session_id)
    session.append({
        "role": role,
        "content": content,
        "timestamp": datetime.utcnow().isoformat()
    })
    # Keep last 20 messages
    if len(session) > 20:
        sessions[session_id] = session[-20:]

def build_context(session_id: str, system_prompt: str, user_message: str) -> List[Dict]:
    session = get_session(session_id)
    messages = [{"role": "system", "content": system_prompt}]
    for msg in session:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})
    return messages

def simple_llm_response(messages: List[Dict], role: Role) -> str:
    """
    Placeholder for actual LLM call.
    In production: call OpenAI, Anthropic, Ollama, vLLM, etc.
    """
    last_user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    
    # Simple rule-based responses for demo
    if role == Role.DEVELOPER:
        return f"""🔧 **Developer Agent Response**

**Analyzing:** {last_user_msg[:100]}...

**Recommendation:**
```python
# Example implementation
async def handle_request(data: dict) -> dict:
    validated = validate_input(data)
    result = await process_async(validated)
    return format_response(result)
```

**Best Practices:**
- Use async/await for I/O operations
- Add proper error handling with try/except
- Log structured logs for observability
- Write unit tests for critical paths

**Next Steps:** Want me to generate a complete implementation?"""

    elif role == Role.SALES_AGENT:
        return f"""🏠 **Sales Agent Response**

**Analyzing:** {last_user_msg[:100]}...

**Qualification Framework (BANT):**
- **Budget:** Ask about investment range early
- **Authority:** Confirm decision-maker status
- **Need:** Identify pain points (timeline, location, ROI)
- **Timeline:** When do they want to close?

**Objection Handling:**
| Objection | Response |
|-----------|----------|
| "Too expensive" | "Compared to what? Let's look at ROI..." |
| "Need to think" | "What specific concerns? I can address them..." |
| "Not ready" | "When would be a good time to reconnect?" |

**Action Items:**
1. Schedule follow-up within 24h
2. Send personalized property matches
3. Add to nurture sequence

**Next Steps:** Want a call script or email template?"""

    else:  # ORCHESTRATOR
        detected = detect_role(last_user_msg)
        return f"""🎯 **Orchestrator Response**

**Intent Analysis:** {detected.value.upper()} (confidence: high)
**Routing to:** {detected.value.replace('_', ' ').title()} Agent

**Context:** User asked about "{last_user_msg[:80]}..."

**Synthesized Response:**
{simple_llm_response([{"role": "system", "content": ROLE_PROMPTS[detected]}, {"role": "user", "content": last_user_msg}], detected)}

---
*This response was orchestrated by VeyraMind. The {detected.value} agent handled the technical/business analysis.*"""

def estimate_tokens(text: str) -> int:
    return len(text.split()) * 1.3

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        service="veyra-mind-ai",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat(),
        roles_available=[r.value for r in Role]
    )

@app.post("/api/ai/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())[:8]
    
    # Determine role
    role = request.role or detect_role(request.message)
    
    # Build context
    system_prompt = ROLE_PROMPTS[role]
    if request.context:
        system_prompt += f"\n\nContext: {json.dumps(request.context)}"
    
    messages = build_context(session_id, system_prompt, request.message)
    
    # Get response (placeholder LLM)
    response_text = simple_llm_response(messages, role)
    
    # Update session memory
    add_to_session(session_id, "user", request.message)
    add_to_session(session_id, "assistant", response_text)
    
    # Estimate tokens
    tokens = int(estimate_tokens(response_text) + estimate_tokens(request.message))
    
    return ChatResponse(
        response=response_text,
        role=role,
        session_id=session_id,
        tokens_used=tokens,
        metadata={
            "tenant_id": request.tenant_id,
            "user_id": request.user_id,
            "auto_detected_role": role.value if not request.role else None
        }
    )

@app.get("/api/ai/sessions/{session_id}")
async def get_session_history(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": sessions[session_id]}

@app.delete("/api/ai/sessions/{session_id}")
async def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "cleared", "session_id": session_id}

# =============================================================================
# STARTUP
# =============================================================================

@app.on_event("startup")
async def startup_event():
    print("🚀 VeyraMind AI Backend started")
    print(f"   Roles: {[r.value for r in Role]}")
    print(f"   Health: /health")
    print(f"   Chat: POST /api/ai/chat")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
