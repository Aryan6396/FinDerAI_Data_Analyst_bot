import mongoengine as me
from datetime import datetime
import uuid
from bson import ObjectId
from mongo_models import LoginFlagEnum

# Finder AI User Collection
class FinderAIUser(me.Document):
    meta = {
        'collection': 'finderai_users',
        'indexes': ['email', 'mobile', 'uuid', 'is_deleted']
    }
    uuid = me.StringField(max_length=36, unique=True, default=lambda: str(uuid.uuid4()))
    email = me.EmailField(unique=True, required=True)
    mobile = me.StringField(max_length=15, unique=True)
    password = me.StringField(max_length=255, required=True)
    full_name = me.StringField(max_length=100, required=True)
    userRoles = me.StringField(max_length=100, required=True)
    login_flag = me.EnumField(LoginFlagEnum, required=True)
    status = me.BooleanField(default=True)
    last_login = me.DateTimeField()
    created_at = me.DateTimeField(default=datetime.utcnow)
    updated_at = me.DateTimeField(default=datetime.utcnow)
    is_deleted = me.BooleanField(default=False)
    deleted_at = me.DateTimeField()
    otp = me.StringField(max_length=10)
    otp_verified = me.IntField(default=0)
    email_verified = me.BooleanField(default=False)
