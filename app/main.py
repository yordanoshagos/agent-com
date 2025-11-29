from fastapi import FastAPI
from app.routes import analyze, chat
from fastapi.middleware.cors import CORSMiddleware
from app.services.research import close_pool
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: nothing to do, pool is created on first use
    yield
    # Shutdown: close the connection pool
    await close_pool()


app = FastAPI(title="RAG Proposal Analyzer Agent", lifespan=lifespan)

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"], 
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

app.include_router(analyze.router, prefix="/analyze", tags=["Analysis"])
app.include_router(chat.router, prefix="/chat", tags=["Chat"])

@app.get("/")
def root():
    return {"message": "FastAPI RAG Agent is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}