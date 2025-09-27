from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes.finder_router import app as finder_router
from database.database import create_indexes
from metering.service import start_periodic_reset, ensure_metering_indexes
from dotenv import load_dotenv
import os

# Load environment variables from config.env
load_dotenv("config.env")

# Create FastAPI application
app = FastAPI(
    title="Finder AI API",
    description="AI-powered data analysis and query engine",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the finder router
app.include_router(finder_router, prefix="/api/v1")

# Root endpoint
@app.get("/")
async def root():
    return {"message": "Finder AI API is running", "version": "1.0.0"}

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database indexes and start background tasks on startup."""
    try:
        # Create database indexes
        await create_indexes()
        # Initialize metering indexes
        await ensure_metering_indexes()
        # Start periodic reset task
        await start_periodic_reset()
        print("✅ Database indexes created and background tasks started")
    except Exception as e:
        print(f"⚠️ Warning: Some startup tasks failed: {e}")
        # Don't fail the entire startup for non-critical issues
