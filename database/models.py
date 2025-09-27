from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime
from bson import ObjectId

class PyObjectId(ObjectId):
    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v):
        if not ObjectId.is_valid(v):
            raise ValueError("Invalid ObjectId")
        return ObjectId(v)

    @classmethod
    def __get_pydantic_json_schema__(cls, field_schema: Dict[str, Any]) -> None:
        field_schema.update(type="string")

class UploadedFile(BaseModel):
    id: Optional[PyObjectId] = Field(default_factory=PyObjectId, alias="_id")
    user_id: str
    filename: str
    file_hash: str
    status: str = "inactive"  # active / inactive / deleted
    columns: List[str]
    column_types: Dict[str, str]
    s3_key: Optional[str] = None  # User-specific S3 key for data isolation
    upload_time: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        validate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}
        json_schema_extra = {
            "example": {
                "filename": "sample.xlsx",
                "file_hash": "abc123...",
                "status": "active",
                "columns": ["name", "age", "email"],
                "column_types": {"name": "string", "age": "integer", "email": "string"},
                "s3_key": "user_123/sample.xlsx",
                "upload_time": "2024-01-01T00:00:00"
            }
        }
