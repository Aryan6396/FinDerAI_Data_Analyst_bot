import sys
import os
from dotenv import load_dotenv

# Add virtual environment site-packages to Python path
venv_site_packages = os.path.join(os.path.dirname(__file__), 'venv', 'Lib', 'site-packages')
if os.path.exists(venv_site_packages) and venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

# Load environment variables
load_dotenv()

from motor.motor_asyncio import AsyncIOMotorClient  # type: ignore
from pymongo import MongoClient  # type: ignore

# MongoDB connection settings (align with main project vars)
MONGODB_URL = os.getenv("MONGODB_URI", os.getenv("MONGODB_URL", "mongodb://localhost:27017"))
DATABASE_NAME = os.getenv("MONGODB_DB", "chatbot-ai")

# Async client for FastAPI
async_client = AsyncIOMotorClient(MONGODB_URL)
database = async_client[DATABASE_NAME]

# Sync client for utility functions
sync_client = MongoClient(MONGODB_URL)
sync_database = sync_client[DATABASE_NAME]

# Collection for uploaded files (Finder AI specific)
files_collection = database.finderai_users_files

# Collection for Finder AI users
users_collection = database.finderai_users

# Create indexes for better performance
async def create_indexes():
    """Create database indexes for better query performance"""
    # Indexes for files collection
    # Remove the unique constraint on filename since different users can have files with the same name
    await files_collection.create_index("filename")
    await files_collection.create_index("file_hash", unique=True)
    await files_collection.create_index("status")
    await files_collection.create_index("upload_time")
    # Add composite index for user_id and filename to ensure uniqueness per user
    await files_collection.create_index([("user_id", 1), ("filename", 1)], unique=True)
    # Add index for user_id to improve query performance
    await files_collection.create_index("user_id")
    
    # Indexes for users collection
    await users_collection.create_index("email", unique=True)
    await users_collection.create_index("mobile", unique=True)
    await users_collection.create_index("uuid", unique=True)
    await users_collection.create_index("is_deleted")
