from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request, Depends
from fastapi.responses import ORJSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import os
import shutil
import logging
from bson import ObjectId
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, EmailStr
import bcrypt
import jwt
from datetime import datetime, timedelta
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import tempfile
from fastapi import APIRouter
from mongo_models import LoginFlagEnum  # Import the enum

# Load environment variables
load_dotenv()

# Import auth functions
from database.database import files_collection, users_collection, create_indexes
from metering import get_metering_status, get_metering_history, can_consume_tokens, add_token_usage, reset_today, save_query_history, get_query_history, get_query_stats
from database.models import UploadedFile
# FinderAIUser model not needed - using direct MongoDB operations
# Import functions from the correct modules
from config.utils import parse_file, file_hash, inspect_file
from query_engine import query_file_llm

app = APIRouter(tags=["Finder AI"])
# Note: APIRouter doesn't support add_middleware - only FastAPI apps do

# Basic logger (prints to the same terminal as uvicorn)
logger = logging.getLogger("uvicorn.error")

# JWT Configuration
JWT_SECRET = os.getenv('JWT_SECRET', 'supersecretjwtkey')
JWT_ALGORITHM = 'HS256'
JWT_EXP_DELTA_SECONDS = 60 * 60 * 24  # 24 hours

# Add logging to see if the security dependency is being called
logger.info("Initializing HTTPBearer security with auto_error=True")
security = HTTPBearer(auto_error=True)  # Changed to auto_error=True to properly handle missing credentials

# Add a custom security function to add more debugging
async def debug_get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Debug version of get_current_user to add more logging"""
    # Reduced logging - only log when there are issues
    if not credentials:
        logger.warning("No credentials provided")
    
    # Call the original function
    return await get_current_user(credentials)

class ErrorPayload(BaseModel):
    code: str
    message: str
    details: dict | None = None


class ApiResponse(BaseModel):
    success: bool
    data: dict | list | str | None = None
    error: ErrorPayload | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class SignupRequest(BaseModel):
    email: EmailStr
    password: str
    full_name: str


class LoginResponse(BaseModel):
    token: str
    user_id: str
    email: str


def create_jwt_token(user_email: str) -> str:
    """Create JWT token for user"""
    payload = {
        'email': user_email,
        'exp': datetime.utcnow() + timedelta(seconds=JWT_EXP_DELTA_SECONDS)
    }
    logger.info(f"Creating JWT token with payload: {payload}")
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    logger.info(f"JWT token created successfully. Token (first 10 chars): {token[:10]}...")
    return token


def decode_jwt_token(token: str):
    """Decode JWT token and return payload"""
    logger.info(f"Decoding JWT token: {token[:10]}...")
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        logger.info(f"Token decoded successfully. Payload: {payload}")
        return payload
    except jwt.ExpiredSignatureError:
        logger.warning("Token has expired")
        raise HTTPException(status_code=401, detail='Token expired')
    except jwt.InvalidTokenError as e:
        logger.warning(f"Invalid token error: {str(e)}")
        raise HTTPException(status_code=401, detail='Invalid token')


async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Get current authenticated user from JWT token"""
    # Reduced logging - only log errors and warnings
    
    # With auto_error=True, this check might be redundant, but let's keep it for clarity
    if credentials is None:
        logger.warning("Credentials object is None")
        raise HTTPException(status_code=401, detail='Authorization token required')
        
    if not hasattr(credentials, 'credentials') or not credentials.credentials:
        logger.warning("No credentials attribute or credentials are empty")
        raise HTTPException(status_code=401, detail='Authorization token required')
    
    token = credentials.credentials
    
    try:
        payload = decode_jwt_token(token)
    except HTTPException as e:
        logger.warning(f"HTTPException during token decoding: {e.detail}")
        # Pass through our own HTTPExceptions (like expired/invalid token)
        raise e
    except Exception as e:
        logger.error(f"Unexpected error during token decoding: {str(e)}")
        raise HTTPException(status_code=401, detail='Invalid token')
    
    # Extract user information from token
    email = payload.get("email") or payload.get("sub")
    if not email:
        logger.warning("No email found in token payload")
        raise HTTPException(status_code=401, detail='Invalid token: no email found')
    
    logger.info(f"Looking up user with email: {email}")
    
    # Find user in Finder AI users collection
    user = await users_collection.find_one({"email": email, "is_deleted": False})
    if not user:
        logger.warning(f"User not found in database for email: {email}")
        raise HTTPException(status_code=401, detail='User not found')
    
    logger.info(f"User authenticated successfully: {user['email']}")
    logger.info(f"Returning user object with keys: {list(user.keys())}")
    logger.info("get_current_user function called - END")
    return user


# Auth routes
@app.post("/auth/signup", response_model=ApiResponse)
async def signup(request: SignupRequest):
    """Signup endpoint for Finder AI"""
    try:
        # Check if user already exists in Finder AI users collection
        existing_user = await users_collection.find_one({"email": request.email})
        if existing_user:
            raise HTTPException(status_code=400, detail='User with this email already exists')
        
        # Hash password
        hashed_password = bcrypt.hashpw(request.password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
        
        # Generate a unique mobile number using timestamp
        import time
        unique_mobile = f"999{int(time.time()) % 100000000:08d}"  # Creates a unique 11-digit number starting with 999
        
        # Create new user document
        new_user_doc = {
            "email": request.email,
            "mobile": unique_mobile,  # Provide a unique mobile number
            "password": hashed_password,
            "full_name": request.full_name,
            "userRoles": "finder_user",  # Default role for Finder AI users
            "login_flag": LoginFlagEnum.customer.value,  # Using imported enum value
            "status": True,
            "is_deleted": False
        }
        
        # Insert user into Finder AI users collection
        result = await users_collection.insert_one(new_user_doc)
        new_user_id = str(result.inserted_id)
        
        # Create JWT token
        token = create_jwt_token(request.email)
        
        return ApiResponse(
            success=True,
            data={
                "token": token,
                "user_id": new_user_id,
                "email": request.email,
                "message": "User created successfully"
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/auth/login", response_model=ApiResponse)
async def login(request: LoginRequest):
    """Login endpoint for Finder AI"""
    logger.info(f"Login attempt for email: {request.email}")
    
    try:
        # Find user by email in Finder AI users collection
        user = await users_collection.find_one({"email": request.email, "is_deleted": False})
        if not user:
            logger.warning(f"User not found during login attempt: {request.email}")
            raise HTTPException(status_code=401, detail='Invalid credentials')
        
        # Check password
        if not bcrypt.checkpw(request.password.encode('utf-8'), user["password"].encode('utf-8')):
            logger.warning(f"Invalid password for user: {request.email}")
            raise HTTPException(status_code=401, detail='Invalid credentials')
        
        # Create JWT token
        token = create_jwt_token(request.email)
        logger.info(f"JWT token created for user: {request.email}")
        logger.info(f"Token value: {token[:20]}...")  # Log part of the token for debugging
        
        response_data = {
            "token": token,
            "user_id": str(user["_id"]),
            "email": user["email"]
        }
        logger.info(f"Login response data: {response_data}")
        
        return ApiResponse(
            success=True,
            data=response_data
        )
    except Exception as e:
        logger.error(f"Error during login: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Test authentication endpoint
@app.get("/test-auth")
async def test_auth(current_user: dict = Depends(get_current_user)):
    logger.info("test_auth endpoint called")
    logger.info(f"Current user: {current_user}")
    return ApiResponse(success=True, data={"message": "Authentication successful", "user": current_user["email"]})


@app.get("/me")
async def get_current_user_info(current_user: dict = Depends(get_current_user)):
    return ApiResponse(success=True, data={
        "user_id": str(current_user["_id"]),
        "email": current_user["email"],
        "full_name": current_user["full_name"]
    })

# Metering endpoints
@app.get("/metering/status")
async def metering_status(current_user: dict = Depends(get_current_user)):
    status = await get_metering_status()
    return ApiResponse(success=True, data=status)

@app.get("/metering/history")
async def metering_history(days: int = Query(30, ge=1, le=90), current_user: dict = Depends(get_current_user)):
    hist = await get_metering_history(days=days)
    return ApiResponse(success=True, data={"items": hist, "total": len(hist)})

@app.post("/metering/reset")
async def metering_reset(limit: int | None = Query(None, description="Optional new daily limit"), current_user: dict = Depends(get_current_user)):
    doc = await reset_today(limit=limit)
    return ApiResponse(success=True, data=doc)

@app.get("/query/history")
async def query_history(
    days: int = Query(30, ge=1, le=365),
    filename: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    skip: int = Query(0, ge=0),
    current_user: dict = Depends(get_current_user)
):
    """Get query history with optional filtering."""
    history = await get_query_history(days=days, filename=filename, limit=limit, skip=skip)
    return ApiResponse(success=True, data={"items": history, "total": len(history)})

@app.get("/query/stats")
async def query_stats(
    days: int = Query(30, ge=1, le=365),
    filename: str | None = Query(None),
    current_user: dict = Depends(get_current_user)
):
    """Get aggregated query statistics."""
    stats = await get_query_stats(days=days, filename=filename)
    return ApiResponse(success=True, data=stats)

# S3 configuration
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Initialize S3 client only if credentials are available
s3_client = None
if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and S3_BUCKET_NAME:
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            region_name=AWS_REGION
        )
        logger.info("S3 client initialized successfully")
    except Exception as e:
        logger.warning(f"Failed to initialize S3 client: {e}")
        s3_client = None
else:
    # Only log this once at startup, not on every request
    import sys
    if not hasattr(sys, '_s3_warning_logged'):
        logger.warning("S3 credentials not configured - file uploads will use local storage")
        sys._s3_warning_logged = True

# Upload file
@app.post("/upload")
async def upload_file(file: UploadFile = File(...), current_user: dict = Depends(get_current_user)):
    logger.info("Upload endpoint called")
    
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="File is missing or has no name")
    
    user_id = str(current_user["_id"])
    s3_key = f"user_{user_id}/{file.filename}"
    logger.info(f"S3 key for upload: {s3_key}")

    # Create temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_path = temp_file.name
            shutil.copyfileobj(file.file, temp_file)
        logger.info(f"Temporary file created at {temp_path}")
    except Exception as e:
        logger.exception("Failed to create temporary file")
        raise HTTPException(status_code=500, detail=f"Temp file creation failed: {str(e)}")

    try:
        # Calculate file hash
        f_hash = file_hash(temp_path)
        logger.info(f"File hash: {f_hash}")

        # Check for duplicate content
        existing_file = await files_collection.find_one({"file_hash": f_hash})
        if existing_file:
            os.unlink(temp_path)
            raise HTTPException(status_code=400, detail="Duplicate file content")

        # Check for duplicate filename for this user
        name_conflict = await files_collection.find_one({"filename": file.filename, "user_id": user_id})
        if name_conflict:
            os.unlink(temp_path)
            raise HTTPException(status_code=400, detail="Filename already exists for this user")

        # Deactivate previous active files
        await files_collection.update_many(
            {"user_id": user_id, "status": "active"},
            {"$set": {"status": "inactive"}}
        )
        logger.info("Previous active files deactivated")

        # Inspect file
        try:
            columns, column_types = inspect_file(temp_path)
            logger.info(f"File inspection done. Columns: {columns}")
        except Exception as e:
            logger.exception("inspect_file failed")
            os.unlink(temp_path)
            raise HTTPException(status_code=400, detail=f"File inspection failed: {str(e)}")

        # Upload to S3 or local storage
        if s3_client and S3_BUCKET_NAME:
            try:
                s3_client.upload_file(temp_path, S3_BUCKET_NAME, s3_key)
                logger.info("File uploaded to S3 successfully")
            except ClientError as e:
                logger.exception("S3 upload failed")
                os.unlink(temp_path)
                raise HTTPException(status_code=500, detail=f"S3 upload failed: {str(e)}")
        else:
            # Use local storage
            local_storage_path = os.getenv("LOCAL_STORAGE_PATH", "storage")
            os.makedirs(local_storage_path, exist_ok=True)
            local_file_path = os.path.join(local_storage_path, file.filename)
            shutil.copy2(temp_path, local_file_path)
            s3_key = file.filename  # Use filename as key for local storage
            logger.info(f"File saved to local storage: {local_file_path}")

        # Save metadata to DB
        new_file = UploadedFile(
            user_id=user_id,
            filename=file.filename,
            file_hash=f_hash,
            status="active",
            columns=columns,
            column_types=column_types,
            s3_key=s3_key
        )
        file_dict = new_file.dict(by_alias=True)
        try:
            result = await files_collection.insert_one(file_dict)
            logger.info(f"File metadata saved. ID: {result.inserted_id}")
        except Exception as e:
            logger.exception("MongoDB insert failed")
            # Rollback S3 upload if DB insert fails
            try:
                s3_client.delete_object(Bucket=S3_BUCKET_NAME, Key=s3_key)
                logger.info("S3 file deleted due to DB failure")
            except Exception as se:
                logger.error(f"Failed to delete S3 file after DB error: {str(se)}")
            raise HTTPException(status_code=500, detail=f"DB insert failed: {str(e)}")

        # Clean up temp file
        if os.path.exists(temp_path):
            os.unlink(temp_path)

        return ApiResponse(success=True, data={
            "message": f"File '{file.filename}' uploaded successfully",
            "columns": columns
        })

    except HTTPException as he:
        # Already handled errors
        raise he
    except Exception as e:
        logger.exception("Unhandled error during upload")
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


# Delete file everywhere (S3 + database)
@app.delete("/delete/{file_id}")
async def delete_file(file_id: str, current_user: dict = Depends(get_current_user)):
    try:
        object_id = ObjectId(file_id)
    except:
        raise HTTPException(status_code=400, detail="Invalid file ID format")
    
    file_obj = await files_collection.find_one({"_id": object_id, "user_id": str(current_user["_id"])})
    if not file_obj:
        raise HTTPException(status_code=404, detail="File not found")

    # Remove from S3 or local storage
    s3_key = file_obj.get("s3_key") or file_obj["filename"]
    if s3_client and S3_BUCKET_NAME:
        try:
            s3_client.delete_object(Bucket=S3_BUCKET_NAME, Key=s3_key)
            logger.info(f"File deleted from S3 with key: {s3_key}")
        except ClientError as e:
            # Log the error but don't fail the operation
            logger.error(f"Failed to delete file from S3: {str(e)}")
    else:
        # Delete from local storage
        local_storage_path = os.getenv("LOCAL_STORAGE_PATH", "storage")
        local_file_path = os.path.join(local_storage_path, file_obj["filename"])
        if os.path.exists(local_file_path):
            os.unlink(local_file_path)
            logger.info(f"File deleted from local storage: {local_file_path}")
        else:
            logger.warning(f"Local file not found: {local_file_path}")

    # Hard delete from database
    filename = file_obj["filename"]
    await files_collection.delete_one({"_id": object_id})

    return ApiResponse(success=True, data={"message": f"File '{filename}' deleted from S3 and database"})


# Delete file by filename (helper for clients that only know the name)
@app.delete("/delete-by-name")
async def delete_file_by_name(filename: str = Query(..., description="Exact filename, e.g., orders_10000.xlsx"), current_user: dict = Depends(get_current_user)):
    # For backward compatibility, we need to find the file by filename for this user
    file_obj = await files_collection.find_one({"filename": filename, "user_id": str(current_user["_id"])})
    if not file_obj:
        raise HTTPException(status_code=404, detail="File not found")

    # Remove from S3 or local storage
    s3_key = file_obj.get("s3_key") or file_obj["filename"]
    if s3_client and S3_BUCKET_NAME:
        try:
            s3_client.delete_object(Bucket=S3_BUCKET_NAME, Key=s3_key)
            logger.info(f"File deleted from S3 with key: {s3_key}")
        except ClientError as e:
            # Log the error but don't fail the operation
            logger.error(f"Failed to delete file from S3: {str(e)}")
    else:
        # Delete from local storage
        local_storage_path = os.getenv("LOCAL_STORAGE_PATH", "storage")
        local_file_path = os.path.join(local_storage_path, file_obj["filename"])
        if os.path.exists(local_file_path):
            os.unlink(local_file_path)
            logger.info(f"File deleted from local storage: {local_file_path}")
        else:
            logger.warning(f"Local file not found: {local_file_path}")

    # Hard delete from database
    await files_collection.delete_one({"_id": file_obj["_id"]})

    return ApiResponse(success=True, data={"message": f"File '{filename}' deleted from S3 and database"})

# List all files (metadata)
@app.get("/files")
async def list_files(current_user: dict = Depends(get_current_user)):
    files = await files_collection.find({"user_id": str(current_user["_id"])}).to_list(length=None)
    return ApiResponse(success=True, data={
        "items": [
            {
                "id": str(f["_id"]),
                "filename": f["filename"],
                "status": f["status"],
                "columns": f["columns"],
                "upload_time": f["upload_time"]
            } for f in files
        ],
        "total": len(files)
    })

# Removed hardcoded insights endpoint - now using pure LLM intelligence in /ask

# Ask natural language query
@app.get("/ask")
async def ask_query(q: str = Query(...), current_user: dict = Depends(debug_get_current_user)):
    """
    Query the active file using natural language + Mistral AI.
    """
    logger.info("ask_query endpoint called")
    logger.info(f"Current user: {current_user}")
    
    # Log only the user query
    logger.info(f"[USER QUERY] {q}")
    
    # Load the active file for this user
    active_file = await files_collection.find_one({
        "user_id": str(current_user["_id"]),
        "status": "active"
    })
    if not active_file:
        raise HTTPException(status_code=404, detail="No active file found. Please upload one first.")

    # For S3 implementation, we don't need to check if file exists locally
    # The query_engine will handle downloading from S3 when needed
    file_path = active_file["filename"]  # Just use the filename

    # Dataset will be loaded on demand by the query engine

    try:
        # Optional pre-check based on last usage estimate if available
        # We conservatively estimate a single request may consume up to 2000 tokens (prompt+completion)
        # You can tune this or skip pre-check and rely on post usage accounting only.
        # ok, remaining, _ = await can_consume_tokens(expected_tokens=1)
        # if not ok and remaining <= 0:
        #     raise HTTPException(status_code=429, detail="Daily token quota exceeded. Try again after reset.")

        # Ensure per-request usage counters start fresh
        try:
            from query_engine import reset_usage
            reset_usage()
        except Exception:
            pass

        # Pass the user_id to the query_file_llm function
        answer = await query_file_llm(q, str(current_user["_id"]))
        
        # Log only the final answer
        logger.info(f"[RESPONSE] {answer}")

        # Pull usage counters accumulated during this request and persist
        consumed = 0  # Initialize consumed tokens
        try:
            from query_engine import get_and_reset_usage
            usage = get_and_reset_usage()
            consumed = int(usage.get("total_tokens", 0) or 0)
            if consumed > 0:
                await add_token_usage(consumed)
        except Exception:
            # Even if accounting fails, we still return the answer
            pass

        # Save query history
        try:
            started_at = datetime.utcnow()
            duration_ms = int((datetime.utcnow() - started_at).total_seconds() * 1000)
            await save_query_history(
                user_query=q,
                answer=str(answer or "")[:1000],  # Limit answer length
                tokens_used=consumed,
                filename=active_file.get("filename", ""),
                file_id=str(active_file.get("_id", "")),
                duration_ms=duration_ms,
                model="GPT-3.5-turbo",
                provider="OpenAI"
            )
        except Exception:
            # History saving failure shouldn't break the response
            pass

        return ApiResponse(success=True, data={"answer": answer})
    except FileNotFoundError as e:
        # Handle file not found errors specifically
        logger.error(f"File not found error: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))
    except HTTPException as e:
        # Propagate HTTP errors (e.g., 429 quota exceeded) to the global handler
        raise e
    except Exception as e:
        logger.exception("Error handling /ask request")
        raise HTTPException(status_code=500, detail=str(e))

# Metrics removed
