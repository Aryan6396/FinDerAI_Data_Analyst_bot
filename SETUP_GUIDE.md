# Finder AI Setup Guide

## Issues Fixed ✅

I've identified and fixed several critical issues in your codebase:

### 1. **Missing Configuration File**
- ✅ Created `config/config.py` with required configuration variables
- ✅ Fixed import errors in `query_engine.py`

### 2. **Import Path Issues**
- ✅ Fixed incorrect imports in `routes/finder_router.py`:
  - Changed `from finder_ai.query_engine import` to `from query_engine import`
- ✅ Removed duplicate function definitions in `query_engine.py`

### 3. **Application Startup**
- ✅ Added proper startup event handling in `main.py`
- ✅ Added database index initialization
- ✅ Added metering system initialization

### 4. **Created Helper Files**
- ✅ `config.env.example` - Environment variables template
- ✅ `run_server.py` - Easy server startup script

## Remaining Setup Steps 🔧

### 1. **Environment Variables**
Create a `.env` file in your project root with these variables:

```env
# MongoDB Configuration
MONGODB_URI=mongodb://localhost:27017
MONGODB_URL=mongodb://localhost:27017
MONGODB_DB=chatbot-ai

# JWT Configuration
JWT_SECRET=supersecretjwtkey

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_URL=https://api.openai.com/v1/chat/completions
OPENAI_TEMPERATURE=0
OPENAI_MAX_TOKENS=10000

# AWS S3 Configuration (Optional - for file storage)
S3_BUCKET_NAME=your_s3_bucket_name
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_REGION=us-east-1

# Metering Configuration
METERING_COLLECTION=metering
METERING_DAILY_LIMIT=1000000
METERING_RESET_INTERVAL_MINUTES=5

# Local Storage
LOCAL_STORAGE_PATH=storage
```

### 2. **Database Setup**
Make sure MongoDB is running on your system:
- Install MongoDB locally, or
- Use MongoDB Atlas (cloud), or
- Use Docker: `docker run -d -p 27017:27017 mongo`

### 3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 4. **Run the Server**
```bash
# Option 1: Using the helper script
python run_server.py

# Option 2: Direct uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Testing the API 🧪

Once running, test these endpoints:

1. **Health Check**: `GET http://localhost:8000/health`
2. **Root**: `GET http://localhost:8000/`
3. **API Docs**: `GET http://localhost:8000/docs`

## Common Issues & Solutions 🔧

### "Not Found" Error
- ✅ **Fixed**: Import path issues
- ✅ **Fixed**: Missing configuration files
- ✅ **Fixed**: Router registration

### Database Connection Issues
- Check if MongoDB is running
- Verify `MONGODB_URI` in your `.env` file
- Check network connectivity

### Authentication Issues
- Ensure `JWT_SECRET` is set in `.env`
- Check if user exists in database

### OpenAI API Issues
- Verify `OPENAI_API_KEY` is valid
- Check API quota and billing

## Project Structure 📁

```
Aiagent_python/
├── main.py                 # FastAPI application entry point
├── run_server.py          # Helper script to run server
├── config/
│   ├── config.py          # Configuration settings
│   └── utils.py           # Utility functions
├── database/
│   ├── database.py        # Database connection
│   └── models.py          # Data models
├── routes/
│   └── finder_router.py   # API routes
├── metering/
│   └── service.py         # Usage metering
├── query_engine.py        # AI query processing
├── requirements.txt       # Dependencies
├── config.env.example     # Environment template
└── SETUP_GUIDE.md        # This guide
```

## Next Steps 🚀

1. **Set up environment variables** (`.env` file)
2. **Start MongoDB** (local or cloud)
3. **Install dependencies**: `pip install -r requirements.txt`
4. **Run the server**: `python run_server.py`
5. **Test the API**: Visit `http://localhost:8000/docs`

The "Not Found" errors should now be resolved! 🎉
