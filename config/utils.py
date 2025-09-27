import os
import tempfile
import pandas as pd
import boto3
import hashlib
from botocore.exceptions import ClientError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# S3 configuration
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")

# Initialize S3 client
s3_client = boto3.client(
    's3',
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_REGION
)


def inspect_file(file_path, sample_rows: int = 200):
    """
    Quickly inspect a file to get columns and approximate dtypes without
    loading the full dataset into memory.
    """
    df = None  # Initialize df to None
    
    # First check if it's a local file that exists
    if os.path.exists(file_path):
        # For local files, determine file type by content or by checking if it's a temporary file
        # Temporary files might not have the correct extension, so we try to read as CSV first
        file_extension = os.path.splitext(file_path)[1].lower()
        
        # If it's a temporary file (no recognizable extension), we'll try to infer the type
        is_temp_file = not file_extension or 'tmp' in file_path.lower() or 'temp' in file_path.lower()
        
        try:
            if file_path.endswith(".csv") or (is_temp_file and file_path.endswith(".csv")):
                df = pd.read_csv(file_path, nrows=sample_rows, low_memory=False)
            elif file_path.endswith((".xlsx", ".xls")):
                # For Excel files, specify the engine based on file extension
                if file_path.endswith(".xlsx"):
                    df = pd.read_excel(file_path, nrows=sample_rows, engine="openpyxl")
                elif file_path.endswith(".xls"):
                    df = pd.read_excel(file_path, nrows=sample_rows, engine="xlrd")
            elif is_temp_file:
                # For temporary files, try CSV first, then Excel
                try:
                    df = pd.read_csv(file_path, nrows=sample_rows, low_memory=False)
                except:
                    # If CSV fails, try Excel with openpyxl
                    df = pd.read_excel(file_path, nrows=sample_rows, engine="openpyxl")
            else:
                # Unsupported file type
                raise Exception(f"Unsupported file type. Only CSV and Excel files are supported.")
        except Exception as e:
            raise Exception(f"Failed to read file: {str(e)}")
    
    # If file_path contains a slash and is not a local file, it's likely an S3 key
    elif "/" in file_path and not os.path.exists(file_path):
        # Check if it's a supported file type (CSV or Excel)
        if not (file_path.endswith(".csv") or file_path.endswith(".xlsx") or file_path.endswith(".xls")):
            raise Exception(f"Unsupported file type. Only CSV and Excel files are supported.")
        
        # Use the full S3 key directly
        s3_key = file_path
        # Extract the file extension from the S3 key
        file_extension = os.path.splitext(s3_key)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Download file from S3 using the full S3 key
            s3_client.download_file(S3_BUCKET_NAME, s3_key, temp_path)
            
            if temp_path.endswith(".csv"):
                df = pd.read_csv(temp_path, nrows=sample_rows, low_memory=False)
            elif temp_path.endswith(".xlsx"):
                df = pd.read_excel(temp_path, nrows=sample_rows, engine="openpyxl")
            elif temp_path.endswith(".xls"):
                df = pd.read_excel(temp_path, nrows=sample_rows, engine="xlrd")
            
            # Clean up temporary file
            os.unlink(temp_path)
        except ClientError as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise Exception(f"Failed to download file from S3: {str(e)}")
        except Exception as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise Exception(f"Failed to read file: {str(e)}")
    
    # If file_path is actually a filename (not a path), try to download it from S3
    # This is used when querying existing files
    # Use the filename as the S3 key (for backward compatibility)
    elif not os.path.exists(file_path):
        # Check if it's a supported file type (CSV or Excel)
        if not (file_path.endswith(".csv") or file_path.endswith(".xlsx") or file_path.endswith(".xls")):
            raise Exception(f"Unsupported file type. Only CSV and Excel files are supported.")
        
        s3_key = file_path  # This is just a filename
        # Extract the file extension from the S3 key
        file_extension = os.path.splitext(s3_key)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Download file from S3
            s3_client.download_file(S3_BUCKET_NAME, s3_key, temp_path)
            
            if temp_path.endswith(".csv"):
                df = pd.read_csv(temp_path, nrows=sample_rows, low_memory=False)
            elif temp_path.endswith(".xlsx"):
                df = pd.read_excel(temp_path, nrows=sample_rows, engine="openpyxl")
            elif temp_path.endswith(".xls"):
                df = pd.read_excel(temp_path, nrows=sample_rows, engine="xlrd")
            
            # Clean up temporary file
            os.unlink(temp_path)
        except ClientError as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise Exception(f"Failed to download file from S3: {str(e)}")
        except Exception as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise Exception(f"Failed to read file: {str(e)}")
    else:
        # File doesn't exist locally and doesn't appear to be an S3 key
        raise Exception(f"File not found: {file_path}")
    
    # Check if df was successfully loaded
    if df is None:
        raise Exception("Failed to load file data")
    
    columns = df.columns.tolist()
    column_types = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return columns, column_types


def file_hash(file_path):
    """Calculate SHA256 hash of a file"""
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


def parse_file(file_path):
    """
    Parse a file and return a pandas DataFrame.
    Supports CSV and Excel files.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if file_extension == '.csv':
        return pd.read_csv(file_path, low_memory=False)
    elif file_extension in ['.xlsx', '.xls']:
        if file_extension == '.xlsx':
            return pd.read_excel(file_path, engine="openpyxl")
        else:
            return pd.read_excel(file_path, engine="xlrd")
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")
