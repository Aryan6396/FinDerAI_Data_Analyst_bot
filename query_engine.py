import pandas as pd
import requests
import json
import ast
import time
from typing import Optional, Union

from database.database import files_collection
from config.utils import parse_file
import os
import re
import logging
import config.config as cfg
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import tempfile
from pathlib import Path
import shutil

# Load environment variables
load_dotenv("config.env")

# --------------------------------
# Mistral AI configuration
# --------------------------------
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MODEL_NAME = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
MISTRAL_URL = os.getenv("MISTRAL_URL", "https://api.mistral.ai/v1/chat/completions")
MISTRAL_TEMPERATURE = float(os.getenv("MISTRAL_TEMPERATURE", "0"))
MISTRAL_MAX_TOKENS = int(os.getenv("MISTRAL_MAX_TOKENS", "10000"))

# Simple in-memory DataFrame cache to avoid re-reading files on each query
_DF_CACHE = {}
LAST_LLM_ERROR = None
# Accumulated usage from provider responses (reset per /ask)
_LAST_USAGE = {
    "api_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "models": set(),
}

def _reset_last_usage():
    _LAST_USAGE["api_calls"] = 0
    _LAST_USAGE["prompt_tokens"] = 0
    _LAST_USAGE["completion_tokens"] = 0
    _LAST_USAGE["total_tokens"] = 0
    _LAST_USAGE["models"] = set()

def reset_usage() -> None:
    """Public: reset provider usage counters for the current request."""
    _reset_last_usage()

def get_and_reset_usage() -> dict:
    out = {
        "api_calls": int(_LAST_USAGE.get("api_calls", 0) or 0),
        "prompt_tokens": int(_LAST_USAGE.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(_LAST_USAGE.get("completion_tokens", 0) or 0),
        "total_tokens": int(_LAST_USAGE.get("total_tokens", 0) or 0),
        "models": list(_LAST_USAGE.get("models", set()) or []),
    }
    _reset_last_usage()
    return out

def _accumulate_usage_from_response(resp_json: dict, model_name: str | None = None):
    try:
        usage = (resp_json or {}).get("usage") or {}
        _LAST_USAGE["api_calls"] = int(_LAST_USAGE.get("api_calls", 0)) + 1
        _LAST_USAGE["prompt_tokens"] = int(_LAST_USAGE.get("prompt_tokens", 0)) + int(usage.get("prompt_tokens", 0) or 0)
        _LAST_USAGE["completion_tokens"] = int(_LAST_USAGE.get("completion_tokens", 0)) + int(usage.get("completion_tokens", 0) or 0)
        _LAST_USAGE["total_tokens"] = int(_LAST_USAGE.get("total_tokens", 0)) + int(usage.get("total_tokens", 0) or 0)
        m = (resp_json or {}).get("model") or model_name or MODEL_NAME
        if m:
            _LAST_USAGE["models"].add(str(m))
    except Exception:
        pass

# Local storage config
LOCAL_STORAGE_PATH = os.getenv("LOCAL_STORAGE_PATH", "storage")

# Create storage directory if it doesn't exist
os.makedirs(LOCAL_STORAGE_PATH, exist_ok=True)

def _get_dataframe(file_path: str) -> pd.DataFrame:
    """Return a cached DataFrame if the file hasn't changed; otherwise load and cache it."""
    try:
        # Use local file path
        if file_path in _DF_CACHE:
            return _DF_CACHE[file_path]
        
        full_path = Path(LOCAL_STORAGE_PATH) / file_path
        df = parse_file(str(full_path))
        _DF_CACHE[file_path] = df
        return df
    except Exception as e:
        raise FileNotFoundError(f"Error reading file: {str(e)}")

# -------------------------------
# Minimal toolset for agent mode
# -------------------------------
def _tool_detect_schema(df: pd.DataFrame) -> dict:
    """Generic schema detection without hardcoded assumptions."""
    sample = df.head(500)
    numeric_cols = []
    text_cols = []
    date_cols = []
    for c in df.columns:
        try:
            if sample[c].dtype in ["int64", "float64", "int32", "float32"]:
                numeric_cols.append(c)
            elif sample[c].dtype == object:
                text_cols.append(c)
            else:
                # Generic date detection
                lc = str(c).lower()
                if ("date" in lc) or ("time" in lc):
                    date_cols.append(c)
        except Exception:
            continue
    return {"numeric": numeric_cols, "text": text_cols, "date": date_cols}

def _tool_filter_contains(df: pd.DataFrame, clause: str) -> Union[pd.DataFrame, pd.Series]:
    mask = None
    text = str(clause or "").strip()
    if not text:
        return df
    for col in df.columns:
        try:
            col_str = df[col].astype(str)
            m = col_str.str.contains(text, case=False, na=False, regex=False)
            mask = m if mask is None else (mask | m)
        except Exception:
            continue
    if mask is None:
        return df
    out = df[mask]
    return out

def _tool_aggregate_count_by(df: pd.DataFrame, column: str) -> dict:
    try:
        vc = df[column].astype(str).str.strip().value_counts(dropna=False)
        return {"__meta__": {"type": "count_by", "label": str(column)}, "data": vc.to_dict()}
    except Exception:
        return {"__meta__": {"type": "count_by", "label": str(column)}, "data": {}}

def _tool_rank(df: pd.DataFrame, by: str, n: int = 5, order: str = "desc") -> Union[pd.DataFrame, pd.Series]:
    try:
        if order.lower() in ["asc", "ascending", "lowest", "smallest"]:
            return df.sort_values(by=by, ascending=True).head(max(1, int(n)))
        return df.sort_values(by=by, ascending=False).head(max(1, int(n)))
    except Exception:
        return df.head(max(1, int(n)))

def _tool_preview(df: pd.DataFrame, n: int = 20) -> Union[pd.DataFrame, pd.Series]:
    return df.head(max(1, int(n)))

TOOLS_REGISTRY = {
    "detect_schema": _tool_detect_schema,
    "filter_contains": _tool_filter_contains,
    "aggregate_count_by": _tool_aggregate_count_by,
    "rank": _tool_rank,
    "preview": _tool_preview,
}

# -------------------------------
# LLM planning for agent mode
# -------------------------------
def generate_plan_mistral(user_query: str, columns_info: dict, sample_data: list, retries: int = 2) -> list:
    if not MISTRAL_API_KEY:
        return []
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json"
    }
    prompt = f"""
You are a data assistant. Plan a short sequence of high-level tool calls (JSON) to answer the user's question using a pandas DataFrame 'df'.
Use only these tools with arguments:
- detect_schema()
- filter_contains(clause: str)
- aggregate_count_by(column: str)
- rank(by: str, n: int, order: str)
- preview(n: int)

Rules:
- Prefer at most 3 steps.
- If numeric ranking is implied, choose a likely numeric column by name.
- If the question asks "how many" or count, use aggregate_count_by or len(df) logic.
- End with preview(n) when returning rows or with an aggregate when counting.

Return ONLY JSON array like:
[
  {"tool": "filter_contains", "args": {"clause": "cars"}},
  {"tool": "rank", "args": {"by": "price", "n": 5, "order": "asc"}},
  {"tool": "preview", "args": {"n": 5}}
]

User query: {user_query}
Columns: {columns_info}
Sample: {sample_data[:5]}
"""
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": MISTRAL_TEMPERATURE,
        "max_tokens": MISTRAL_MAX_TOKENS
    }
    for attempt in range(retries + 1):
        try:
            resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=20)
            if resp.status_code == 429:
                time.sleep(min(2 ** attempt, 30))
                continue
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            # extract JSON array
            try:
                if "```" in text:
                    parts = text.split("```")
                    # pick the first JSON-looking block
                    for p in parts:
                        if p.strip().startswith("["):
                            text = p.strip()
                            break
                plan = json.loads(text)
                if isinstance(plan, list):
                    return plan
            except Exception:
                pass
        except Exception:
            if attempt == retries:
                return []
            time.sleep(1)
    return []

def agent_execute_plan(df: pd.DataFrame, plan: list) -> Union[pd.DataFrame, dict, object]:
    current = df
    for step in plan[: int(getattr(cfg, "AGENT_MAX_STEPS", 4) or 4)]:
        try:
            tool = (step or {}).get("tool")
            args = (step or {}).get("args") or {}
            func = TOOLS_REGISTRY.get(str(tool))
            if not func:
                continue
            res = func(current, **args) if tool not in ["detect_schema"] else func(current)
            if isinstance(res, pd.DataFrame):
                current = res
            else:
                # Non-DataFrame result (e.g., dict aggregate) — return immediately
                return res
        except Exception:
            continue
    return current

# -------------------------------
# Get active uploaded file
# -------------------------------
async def get_active_file(user_id: Optional[str] = None) -> tuple[pd.DataFrame, dict]:
    # If user_id is provided, filter by it
    query = {"status": "active"}
    if user_id:
        query["user_id"] = user_id
        
    active_file = await files_collection.find_one(query)
    if not active_file:
        raise FileNotFoundError("No active file found")
    
    # Use local storage path
    file_path = active_file["filename"]
    
    try:
        df = _get_dataframe(file_path)
        return df, active_file
    except FileNotFoundError:
        # Remove from MongoDB if file not found in storage
        await files_collection.delete_one({"_id": active_file["_id"]})
        raise FileNotFoundError(f"File {file_path} not found in storage")
    except Exception as e:
        raise Exception(f"Error loading file: {str(e)}")

# -------------------------------
# Clean LLM-generated code
# -------------------------------
def clean_code(raw_text: str) -> str:
    """Extract and sanitize python code returned by the LLM."""
    text = str(raw_text)

    # Prefer fenced code blocks if present
    if "```" in text:
        blocks = text.split("```")
        # Try to pick the block that looks like python
        chosen = None
        for b in blocks:
            if b.strip().startswith("python"):
                chosen = b.strip()[len("python"):]
                break
        if chosen is None:
            # Fallback to the first non-empty block
            for b in blocks:
                b2 = b.strip()
                if b2 and not b2.startswith("python"):
                    chosen = b2
                    break
        if chosen is not None:
            text = chosen

    # Remove common prefixes
    prefixes = [
        "Here is the code:",
        "Here is the Python code:",
        "Use this code:",
        "Answer:",
    ]
    for p in prefixes:
        if text.strip().lower().startswith(p.lower()):
            text = text.strip()[len(p):].strip()

    # Normalize unicode quotes and spaces
    text = (
        text.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u00A0", " ")
    )

    # Strip lingering backticks and language tags
    text = text.replace("```", "").replace("python", "").strip()

    # Remove prints per rules
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("print(")]
    text = "\n".join(lines).strip()

    # Fix common string literal issues and line breaks in method calls
    lines = text.split('\n')
    fixed_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Fix unterminated string literals more aggressively
        if line.count('"') % 2 != 0:
            line = line + '"'
        if line.count("'") % 2 != 0 and '"' not in line:
            line = line + "'"
        
        # Fix common issues with f-strings and quotes
        if 'f"' in line and line.count('"') % 2 != 0:
            line = line + '"'
        if "f'" in line and line.count("'") % 2 != 0:
            line = line + "'"
        
        # Fix line breaks in method calls, expressions, and f-strings (common with Mistral AI)
        if i < len(lines) - 1:
            next_line = lines[i + 1]
            # If current line ends with incomplete expression and next line continues it
            if (next_line.strip() and 
                not next_line.strip().startswith(('#', 'if', 'else', 'for', 'while', 'def', 'class', 'return', 'break', 'continue')) and
                not line.strip().startswith(('#', 'if', 'else', 'for', 'while', 'def', 'class')) and
                (line.strip().endswith(('.', '/', '*', '+', '-', '(', '[', '{', ',')) or
                 line.strip().endswith(('100', '50', '25', '10', '5', '1')) or  # Common discount values
                 ('/100' in line and not line.strip().endswith(')')) or
                 ('f"' in line and line.count('"') % 2 != 0) or  # Incomplete f-string
                 ('f\'' in line and line.count("'") % 2 != 0))):  # Incomplete f-string
                # Merge the lines
                line = line.rstrip() + next_line.strip()
                i += 1  # Skip the next line since we merged it
        
        fixed_lines.append(line)
        i += 1
    text = '\n'.join(fixed_lines)

    # If it's a single expression without assignment, turn into result = expr
    if ("\n" not in text) and ("=" not in text) and text:
        text = f"result = {text}"

    return text

# -------------------------------
# Generate Python code via Mistral AI
# -------------------------------
def generate_code_mistral(prompt, retries=3):
    global LAST_LLM_ERROR
    if not MISTRAL_API_KEY:
        LAST_LLM_ERROR = "Mistral AI API key is not configured. Set MISTRAL_API_KEY in environment."
        return None
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": MISTRAL_TEMPERATURE,
        "max_tokens": MISTRAL_MAX_TOKENS
    }

    for attempt in range(retries + 1):
        try:
            resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
            
            # Handle rate limiting specifically
            if resp.status_code == 429:
                wait_time = min(2 ** attempt, 60)  # Exponential backoff, max 60 seconds
                time.sleep(wait_time)
                continue
                
            resp.raise_for_status()
            rj = resp.json()
            # If provider didn't return usage, estimate prompt tokens
            if not rj.get("usage"):
                try:
                    _LAST_USAGE["prompt_tokens"] = int(_LAST_USAGE.get("prompt_tokens", 0)) 
                    _LAST_USAGE["api_calls"] = int(_LAST_USAGE.get("api_calls", 0)) + 1
                    _LAST_USAGE["models"].add(MODEL_NAME)
                    _LAST_USAGE["total_tokens"] = int(_LAST_USAGE.get("total_tokens", 0))  # completion added later if any
                except Exception:
                    pass
            _accumulate_usage_from_response(rj, MODEL_NAME)
            raw_code = rj["choices"][0]["message"]["content"].strip()
            code = clean_code(raw_code)
            ast.parse(code)  # check syntax
            LAST_LLM_ERROR = None
            
            # Log only the generated pandas code
            logging.getLogger("uvicorn.error").info(f"[PANDAS QUERY] {code}")
            
            return code
        except SyntaxError:
            if attempt < retries:
                time.sleep(1)
                continue
            LAST_LLM_ERROR = "The AI returned invalid Python syntax."
            return None
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                wait_time = min(2 ** attempt, 60)
                time.sleep(wait_time)
                continue
            else:
                LAST_LLM_ERROR = f"HTTP Error calling OpenAI: {str(e)}"
                return None
        except Exception as e:
            LAST_LLM_ERROR = f"Error calling OpenAI: {str(e)}"
            return None
    return None

# Removed hardcoded insights function - now using pure LLM intelligence

# -------------------------------
# Pure LLM-driven smart presentation
# -------------------------------
def generate_smart_presentation_mistral(user_query: str, summarized_text: str, result_obj, retries=2) -> str:
    """Pure LLM intelligence - let LLM decide everything based on query and data context."""
    if not MISTRAL_API_KEY:
        return ""
    
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json"
    }
    
    # Get result type for context
    result_type = type(result_obj).__name__
    if hasattr(result_obj, 'shape'):
        result_type += f" (shape: {result_obj.shape})"
    
    prompt = f"""
You are an expert data analyst. Analyze the user's query and the data results, then present them in a concise, friendly format.

User Query: "{user_query}"
Data Type: {result_type}
Data Results: {summarized_text[:2000]}

Your task is to:
1. Understand what the user is asking for
2. Provide a concise, friendly answer
3. For simple questions like counts, provide just the number with minimal explanation
4. For complex questions, provide a brief, clear summary

Guidelines:
- Be concise and friendly
- For simple count queries, respond with just the count in a friendly format
- For complex analysis, provide a brief, clear summary (2-3 lines max)
- Do not use verbose formatting or structured sections
- Do not include "Data Analysis:" or "Key Finding:" prefixes
- Do not include detailed insights or suggestions unless specifically asked
- Focus on directly answering the user's question
- Keep responses under 100 words for simple queries

Examples of good responses:
- "There are 500,000 records in the dataset."
- "The average price is $25.75."
- "Top 5 products by sales: Product A, Product B, Product C, Product D, Product E"

Present the response concisely and friendly, matching the complexity of the query.
"""
    
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": MISTRAL_TEMPERATURE,
        "max_tokens": MISTRAL_MAX_TOKENS
    }
    
    for attempt in range(retries + 1):
        try:
            resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
            if resp.status_code == 429:
                time.sleep(min(2 ** attempt, 30))
                continue
            resp.raise_for_status()
            rj = resp.json()
            if not rj.get("usage"):
                try:
                    _LAST_USAGE["prompt_tokens"] = int(_LAST_USAGE.get("prompt_tokens", 0))
                    _LAST_USAGE["api_calls"] = int(_LAST_USAGE.get("api_calls", 0)) + 1
                    _LAST_USAGE["models"].add(MODEL_NAME)
                except Exception:
                    pass
            _accumulate_usage_from_response(rj, MODEL_NAME)
            response = rj["choices"][0]["message"]["content"].strip()
            
            return response
        except Exception:
            if attempt == retries:
                return ""
            time.sleep(1)
    return ""

# Removed hardcoded presentation function - now using pure LLM intelligence

# -------------------------------
# Summarize large DataFrame outputs
# -------------------------------
def summarize_result(result):
    # Simple CSV output - let LLM handle formatting
    def build_csv_table(headers, rows):
        import csv
        import io
        
        if not headers or not rows:
            return "No data available"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        total_rows = len(rows)
        displayed_rows = rows[:MAX_ROWS]
        remaining_rows = total_rows - MAX_ROWS
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(displayed_rows)
        
        # Add remaining count if there are more rows
        if remaining_rows > 0:
            output.write(f"\n... ({remaining_rows} more rows)")
        
        return output.getvalue()
    
    # Simple markdown - let LLM handle formatting
    def build_markdown_table(headers, rows):
        if not headers or not rows:
            return "No data available"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        total_rows = len(rows)
        displayed_rows = rows[:MAX_ROWS]
        remaining_rows = total_rows - MAX_ROWS
        
        header_line = "| " + " | ".join(str(h) for h in headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        row_lines = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in displayed_rows]
        
        # Add remaining count if there are more rows
        if remaining_rows > 0:
            row_lines.append(f"\n... ({remaining_rows} more rows)")
        
        return "\n".join([header_line, sep_line] + row_lines)

    # Normalize values for CSV output (timestamps, numpy types, None, nested)
    def _normalize_value(v):
        try:
            import pandas as _pd
            if isinstance(v, _pd.Timestamp):
                return v.isoformat()
        except Exception:
            pass
        try:
            import numpy as _np
            if isinstance(v, _np.generic):
                return v.item()
        except Exception:
            pass
        try:
            import datetime as _dt
            if isinstance(v, (_dt.datetime, _dt.date)):
                return v.isoformat()
        except Exception:
            pass
        if v is None:
            return ""
        if isinstance(v, (list, tuple, dict)):
            try:
                return json.dumps(v, default=str, ensure_ascii=False)
            except Exception:
                return str(v)
        return v

    # Generic label detection for values (no domain keywords)
    def detect_label_for_values(values, default_label: str = "Value") -> str:
        try:
            import numpy as _np
            if isinstance(values, _np.ndarray):
                values = values.tolist()
        except Exception:
            pass
        vals = [v for v in values if v is not None]
        if len(vals) == 0:
            return default_label
        # Convert to strings for regex tests
        svals = [str(v).strip() for v in vals[:50]]
        total = len(svals)
        def frac(test_fn):
            try:
                return sum(1 for v in svals if test_fn(v)) / float(total)
            except Exception:
                return 0.0
        email_re = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
        url_re = re.compile(r"^(https?://|www\.)", re.I)
        uuid_re = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$")
        # Normalize phone by removing common separators then checking digit length
        def is_phone(v: str) -> bool:
            digits = re.sub(r"\D", "", v)
            return 7 <= len(digits) <= 15
        def is_numeric_like(v: str) -> bool:
            return re.fullmatch(r"[-+]?\d+(\.\d+)?", v) is not None

        if frac(lambda v: bool(email_re.match(v))) >= 0.6:
            return "Email"
        if frac(lambda v: bool(url_re.match(v))) >= 0.6:
            return "URL"
        if frac(is_phone) >= 0.6:
            return "Phone"
        if frac(lambda v: bool(uuid_re.match(v))) >= 0.6:
            return "ID"
        if frac(is_numeric_like) >= 0.6:
            return "Number"
        return default_label

    if result is None:
        return "No result generated"

    # Scalars - let LLM handle formatting
    if isinstance(result, (int, float)):
        return str(result)

    # Lists/arrays → CSV format with automatic schema
    try:
        import numpy as _np
        is_ndarray = isinstance(result, _np.ndarray)
    except Exception:
        is_ndarray = False
    if isinstance(result, (list, tuple, set)) or is_ndarray:
        items = list(result)
        if len(items) == 0:
            return "No matching results"
        # If list of dicts → union of keys as columns
        if all(isinstance(x, dict) for x in items):
            headers = []
            for d in items:
                for k in d.keys():
                    k_str = str(k)
                    if k_str not in headers:
                        headers.append(k_str)
            rows = []
            for d in items:
                row = []
                for h in headers:
                    row.append(_normalize_value(d.get(h, "")))
                rows.append(row)
            return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)
        # If list of uniform tuples/lists → Col1..ColN
        if all(isinstance(x, (list, tuple)) for x in items) and len(items) > 0:
            first_len = len(items[0])
            if all((isinstance(x, (list, tuple)) and len(x) == first_len) for x in items):
                headers = [f"Col{i+1}" for i in range(first_len)]
                rows = []
                for x in items:
                    rows.append([_normalize_value(v) for v in x])
                return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)
        # Otherwise scalar list → numbered CSV
        shown = items
        label = detect_label_for_values(shown, default_label=cfg.CSV_HEADER_VALUE)
        headers = [cfg.CSV_HEADER_INDEX, label]
        rows = [[i + 1, _normalize_value(v)] for i, v in enumerate(shown)]
        return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)

    # Dict-like (e.g., counts) - let LLM handle formatting
    if isinstance(result, dict):
        # If result has metadata from tools, unwrap first
        meta = None
        data_dict = result
        if "__meta__" in result and "data" in result:
            meta = result.get("__meta__")
            data_dict = result.get("data") or {}

        # Handle empty results
        if not isinstance(data_dict, dict) or len(data_dict) == 0:
            return "No matching results"

        # Simple key-value representation for LLM to format
        items = [(str(k), data_dict[k]) for k in data_dict.keys() if str(k).lower() != "total"]
        
        # Sort by value desc when numeric, otherwise by key
        numeric = all(isinstance(v, (int, float)) for _, v in items) and len(items) > 0
        if numeric:
            items.sort(key=lambda kv: float(kv[1]), reverse=True)
        else:
            items.sort(key=lambda kv: kv[0])

        # Simple format for LLM to interpret and format
        return build_csv_table([cfg.CSV_HEADER_ITEM, cfg.CSV_HEADER_COUNT] if cfg.CSV_INCLUDE_HEADER else [], 
                              [[k, v] for k, v in items])

    # Series (e.g., value_counts) - let LLM handle formatting
    if isinstance(result, pd.Series):
        n_rows = len(result)
        if n_rows == 0:
            return "No matching results"
        
        # Simple format for LLM to interpret and format
        rows = []
        for idx, val in result.items():
            rows.append([str(idx), val])
        
        return build_csv_table([cfg.CSV_HEADER_CATEGORY, cfg.CSV_HEADER_COUNT] if cfg.CSV_INCLUDE_HEADER else [], rows)

    # DataFrame — let LLM handle formatting
    if isinstance(result, pd.DataFrame):
        n_rows = len(result)
        if n_rows == 0:
            return "No matching rows"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        if n_rows > MAX_ROWS:
            result = result.head(MAX_ROWS)
            remaining_rows = n_rows - MAX_ROWS
            # Add a row indicating how many more rows are available
            info_row = ["..."] * len(result.columns)
            info_row[0] = f"... ({remaining_rows} more rows)"
            result.loc[len(result)] = info_row
        
        # Simple format for LLM to interpret and format
        headers = list(result.columns)
        rows = [list(map(lambda x: x if x is not None else "", row)) for row in result.astype(object).values.tolist()]
        return build_markdown_table(headers, rows)

    # Fallback string or other types
    return str(result)

# -------------------------------
# Simple dataset-agnostic fallback (no hardcoded schema/keywords)
# -------------------------------
def _fallback_any_column_search(df: pd.DataFrame, user_query: str):
    try:
        text = str(user_query or "").strip()
        if not text:
            return "Please ask a specific question about the data."

        # Check if query is just a single word
        if len(text.split()) == 1:
            # Use LLM to generate a helpful response for single-word queries
            llm_prompt = f"""
You are a helpful AI assistant. The user has submitted a single-word query that is too vague to process. 
Provide a friendly, helpful response that explains why the query is insufficient and suggests ways to improve it.

The user's query was: "{text}"
The dataset has these columns: {list(df.columns)}
Please provide a response that helps the user understand what went wrong and how to ask better questions.
"""
            try:
                import requests
                headers = {
                    "Authorization": f"Bearer {MISTRAL_API_KEY}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": llm_prompt}],
                    "temperature": MISTRAL_TEMPERATURE,
                    "max_tokens": MISTRAL_MAX_TOKENS
                }
                resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
                resp.raise_for_status()
                rj = resp.json()
                _accumulate_usage_from_response(rj, MODEL_NAME)
                response = rj["choices"][0]["message"]["content"].strip()
                return response
            except Exception:
                # Fallback to simple message
                return "Your query is too vague. Please ask a more specific question about the data."

        # Split into clauses on common separators to support multi-part queries
        clauses = [c.strip() for c in re.split(r"[\n\r]+|[,;]|\s{2,}|\.|/", text) if c.strip()]
        if not clauses:
            clauses = [text]

        overall_mask = None
        for clause in clauses:
            clause_mask = None
            for col in df.columns:
                try:
                    col_str = df[col].astype(str)
                    cm = col_str.str.contains(clause, case=False, na=False, regex=False)
                    clause_mask = cm if clause_mask is None else (clause_mask | cm)
                except Exception:
                    continue
            # Combine clauses with AND semantics by default
            overall_mask = clause_mask if overall_mask is None else (overall_mask & clause_mask)

        if overall_mask is None:
            return "No matching data found"
        filtered = df[overall_mask]
        if filtered.empty:
            return "No matching data found"
        preview = filtered.head(20)
        return summarize_result(preview)
    except Exception:
        return "I couldn't process your request. Please try asking a different question or provide more details."

# -------------------------------
# Build friendly, readable answer text (deterministic)
# -------------------------------
def compose_user_friendly_answer(user_query_raw: str, intent: dict, result_obj, summarized_text: str) -> str:
    """Pure LLM-driven presentation - let LLM handle everything intelligently."""
    try:
        # Always use LLM for presentation - no hardcoded logic
        if getattr(cfg, "ENABLE_LLM_PRESENTATION", True):
            # Let LLM decide how to present based on query and data
            llm_response = generate_smart_presentation_mistral(user_query_raw, summarized_text, result_obj)
            if llm_response:
                return llm_response
    except Exception:
        pass

    # Pure fallback - just return the content without any hardcoded explanations
    return summarized_text

# -------------------------------
# Preprocess user query
# -------------------------------
def preprocess_query(user_query: str, df: pd.DataFrame):
    # Minimal, language-agnostic normalization
    cleaned = re.sub(r"\s+", " ", str(user_query)).strip()
    cleaned = re.sub(r"\s*,?\s*and\s*", ", ", cleaned, flags=re.I)
    return cleaned

# -------------------------------
# Fuzzy semantic hints from data
# -------------------------------
def build_fuzzy_semantic_hints(user_query: str, df: pd.DataFrame, top_values_by_col: dict) -> dict:
    """Use fuzzy matching to suggest likely columns/values referenced by the user.

    Returns { matched_columns: {token: column}, matched_values: {token: [(column, value, score), ...]} }
    If rapidfuzz is not available, returns empty hints.
    """
    try:
        from rapidfuzz import process as rf_process, fuzz as rf_fuzz
    except Exception:
        return {"matched_columns": {}, "matched_values": {}}

    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", str(user_query).lower())
    tokens = [t for t in tokens if len(t) >= 3]

    cols = list(df.columns)
    cols_lc = {c.lower(): c for c in cols}
    matched_columns = {}
    for tok in tokens:
        extract_result = rf_process.extractOne(tok, list(cols_lc.keys()), scorer=rf_fuzz.token_set_ratio)
        if extract_result is not None:
            choice, score, _ = extract_result
            if choice and score >= 85:
                matched_columns[tok] = cols_lc[choice]

    matched_values = {}
    for tok in tokens:
        candidates = []
        for col, vals in (top_values_by_col or {}).items():
            if not isinstance(vals, list) or not vals:
                continue
            best = rf_process.extract(tok, vals, scorer=rf_fuzz.partial_ratio, limit=2)
            if best is not None:
                for val, score, _ in best:
                    if score >= 85:
                        candidates.append((col, val, int(score)))
        if candidates:
            # keep top few across columns by score
            candidates.sort(key=lambda x: x[2], reverse=True)
            matched_values[tok] = candidates[:3]

    return {"matched_columns": matched_columns, "matched_values": matched_values}

# -------------------------------
# Intent extraction and schema hints (generic, no product hardcoding)
# -------------------------------
def extract_intent(user_query: str) -> dict:
    text = str(user_query)
    lowered = text.lower()
    # top N
    m = re.search(r"\b(\d{1,3})\b", lowered)
    top_n = int(m.group(1)) if m else 5
    # latest flag
    need_latest = bool(re.search(r"\b(latest|newest|recent)\b", lowered))
    # top/bottom flags
    need_top = bool(re.search(r"\b(top|highest|first)\b", lowered))
    need_bottom = bool(re.search(r"\b(bottom|lowest|last)\b", lowered))
    # try to capture a likely target phrase (fallback to all meaningful tokens)
    # prefer two-word sequences like "bluetooth speaker"
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", lowered)
    candidates = []
    for i in range(len(words) - 1):
        candidates.append(f"{words[i]} {words[i+1]}")
    target_phrase = None
    if candidates:
        # choose the most frequent bigram occurrence in the text (simple)
        target_phrase = max(set(candidates), key=candidates.count)
    return {
        "top_n": top_n,
        "need_latest": need_latest,
        "need_top": need_top,
        "need_bottom": need_bottom,
        "target_phrase": target_phrase,
        "raw": text,
    }

def build_schema_hints(df: pd.DataFrame) -> dict:
    """Provide minimal, data-driven hints (no hardcoded synonyms).
    Returns only top_values for text-like columns to let the LLM infer semantics.
    """
    cols = list(df.columns)
    # top values from sample for each text-like column
    top_values = {}
    sample = df.head(500)
    for c in cols:
        try:
            if sample[c].dtype == object:
                vals = (
                    sample[c].astype(str).str.strip().str.lower()
                    .value_counts(dropna=True)
                    .head(10)
                    .index.tolist()
                )
                top_values[c] = vals
        except Exception:
            continue
    return {
        "top_values": top_values,
    }

# -------------------------------
# Query active file
# -------------------------------
async def query_file_llm(user_query: str, user_id: Optional[str] = None):
    try:
        df, _ = await get_active_file(user_id)
    except Exception as e:
        return str(e)

    # Build generic intent and schema hints
    intent = extract_intent(user_query)
    hints = build_schema_hints(df)
    user_query_raw = user_query
    if getattr(cfg, "DEBUG_LOG_LLM", False):
        logging.getLogger("uvicorn.error").info(f"[LLM] Raw query: {user_query}")

    user_query = preprocess_query(user_query, df)
    if getattr(cfg, "DEBUG_LOG_LLM", False):
        logging.getLogger("uvicorn.error").info(f"[LLM] Preprocessed query: {user_query}")
    sample_data = df.head(10).to_dict(orient="records")
    columns_info = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Fuzzy semantic hints (columns/values close to the user's words)
    fuzzy_hints = build_fuzzy_semantic_hints(user_query, df, hints.get("top_values", {}))

    # Agentic path: plan tool calls and execute, then present
    if getattr(cfg, "ENABLE_AGENT", False):
        try:
            plan = generate_plan_mistral(user_query, columns_info, sample_data)
            if plan:
                agent_result = agent_execute_plan(df.copy(), plan)
                summarized = summarize_result(agent_result)
                if getattr(cfg, "ENABLE_LLM_PRESENTATION", True):
                    try:
                        presented = compose_user_friendly_answer(user_query, intent, agent_result, summarized)
                        return presented
                    except Exception:
                        return summarized
                return summarized
        except Exception:
            pass

    prompt = f"""
You are an expert data analyst and AI assistant. Provide intelligent, insightful analysis while being naturally conversational.

Understand queries in multiple languages and styles:
- English, Hindi, Hinglish, and casual/short phrasing.
- Handle negations/exclusions (e.g., "not", "nahi", "without", "except").
- Infer meaning from context without relying on fixed keywords.
- Handle multi-sentence or multi-part queries by combining filters logically. Default to AND between separate clauses; treat words like "or/ya" as OR only when clearly intended.

CRITICAL INTERPRETATION RULES:
- For "top/bottom/highest/lowest" queries, FIRST identify the relevant column to sort by based on context, then apply the sorting direction
- "Bottom" means lowest values, "Top" means highest values
- If user asks for "bottom" without specifying a column, look for numerical columns like salary, ID, etc.
- Always interpret natural language queries contextually - don't make assumptions without evidence
- Pay special attention to numerical queries with specific counts (e.g., "bottom 10") and handle them appropriately

Dataset context:
- Columns and types: {columns_info}
- Schema hints (approximate): {hints}
- Fuzzy hints (approximate): {fuzzy_hints}
- Parsed intent (approximate): {intent}
- Small data sample (first 10 rows, values may be truncated): {sample_data}

User query (verbatim): "{user_query}"

Your job is to produce valid Python that uses the existing variable 'df' to compute the answer. Follow strictly:
1) Use only 'df' and 'pd'. Do not read files.
2) Assign final answer to 'result' (no prints).
3) Keep string matching case-insensitive and robust to small typos using .str.contains(..., case=False, na=False, regex=False) where appropriate.
4) For boolean filtering use '&' and '|' with parentheses, never 'and'/'or'.
5) Summarize large outputs: prefer concise results; if many rows match, limit internally. Only show percentages, totals, or additional calculations if the user specifically asks for them.
6) If nothing matches, set result to a clear, user-facing message like "No matching data found".
7) Prefer informative columns; if schema hints suggest likely columns, use them, but do not hardcode assumptions.
8) Interpret natural language, including Hindi/Hinglish (e.g., negations like "nahi"), to build correct filters.
9) For multi-part queries (e.g., comma/semicolon/line separated), apply each part as a condition; use AND by default, OR only if clearly asked (e.g., "X or Y").
10) RESPECT USER QUERIES EXACTLY: Only show the data requested. Do not automatically add percentages, totals, or additional columns unless the user specifically asks for them.

INTELLIGENT ANALYSIS MODE:
- For ratio/percentage queries: Calculate proper ratios (e.g., male_ratio = male/(male+female))
- For "top/highest" queries: Sort DESCENDING and limit appropriately
- For "bottom/lowest" queries: Sort ASCENDING and limit appropriately
- For "insights/summary" queries: Provide aggregated analysis
- For "compare" queries: Show side-by-side comparisons
- For "trends" queries: Show time-based or sequential patterns
- Always infer context intelligently (e.g., "gender ratio by state" implies state-wise breakdown)

Entity resolution and relevance checks (important):
- First, infer the target entity the user is asking about (e.g., employees, students, orders).
- Determine if this dataset likely represents that entity (row-level) by inspecting column names and sample values. If the target entity clearly maps to a specific column (e.g., a category field), count/group appropriately; if the entity is the row-grain itself, a row count is acceptable.
- Do not fabricate answers: if there is no strong signal that the dataset matches the requested entity, set result to a short, clear message that explains the mismatch and guides the user. Include what the file likely contains based on columns.
- For “how many …” queries, only return a count that corresponds to the dataset’s real entity or an explicit category filter derived from the query and columns.

When there is an entity mismatch, use the LLM to generate a helpful clarification message that explains what the dataset actually contains and suggests relevant questions. The message should be natural, conversational, and include examples of valid questions based on the actual data.

Additional patterns you MAY use when relevant (adapt to the actual columns):
- For counts across multiple categories in one column: result = df['SomeCol'].astype(str).str.strip().str.upper().value_counts().to_dict()
- For "latest" queries, if a date-like column exists: use pd.to_datetime(..., errors='coerce'), sort descending, and take the top {intent.get('top_n', 5)} relevant rows.
- For "bottom" queries, identify the relevant numerical column and sort ascending: df.sort_values('ColumnName', ascending=True).head(N)

Return only code that computes and assigns to 'result'.
"""
    if getattr(cfg, "DEBUG_LOG_PROMPT", False):
        logging.getLogger("uvicorn.error").info("[LLM] Prompt:\n" + prompt)

    code = generate_code_mistral(prompt)
    if not code:
        # Fallback: generic search across all columns
        return _fallback_any_column_search(df, user_query_raw)

    local_vars = {"df": df.copy(), "pd": pd}
    try:
        # Pre-compile to catch syntax errors with better messaging
        compiled = compile(code, "<generated>", "exec")
        exec(compiled, {}, local_vars)
        result = local_vars.get("result", None)
        summarized = summarize_result(result)
        if getattr(cfg, "ENABLE_FRIENDLY_ANSWER", True):
            try:
                return compose_user_friendly_answer(user_query_raw, intent, result, summarized)
            except Exception:
                return summarized
        return summarized
    except SyntaxError as e:
        # Provide sanitized feedback for debugging
        return _fallback_any_column_search(df, user_query_raw)
    except Exception as e:
        # Enhanced error handling with LLM-generated response
        if "invalid syntax" in str(e).lower():
            # Use LLM to generate a helpful response for syntax errors
            llm_prompt = f"""
You are a helpful AI assistant. The user has submitted a query that couldn't be processed due to syntax issues. 
Provide a friendly, helpful response that explains the problem and suggests ways to improve the query.

The user's original query was: "{user_query}"
The dataset has these columns: {list(df.columns)}
Please provide a response that helps the user understand what went wrong and how to ask better questions.
"""
            try:
                import requests
                headers = {
                    "Authorization": f"Bearer {MISTRAL_API_KEY}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": llm_prompt}],
                    "temperature": MISTRAL_TEMPERATURE,
                    "max_tokens": MISTRAL_MAX_TOKENS
                }
                resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
                resp.raise_for_status()
                rj = resp.json()
                _accumulate_usage_from_response(rj, MODEL_NAME)
                response = rj["choices"][0]["message"]["content"].strip()
                return response
            except Exception:
                # Fallback to simple message
                return "I couldn't understand your query. Please try asking in a different way or provide more details."
        else:
            # Use LLM to generate a helpful response for other errors
            llm_prompt = f"""
You are a helpful AI assistant. The user has submitted a query that couldn't be processed. 
Provide a friendly, helpful response that explains the problem and suggests ways to improve the query.

The user's original query was: "{user_query}"
The dataset has these columns: {list(df.columns)}
Please provide a response that helps the user understand what went wrong and how to ask better questions.
"""
            try:
                import requests
                headers = {
                    "Authorization": f"Bearer {MISTRAL_API_KEY}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": llm_prompt}],
                    "temperature": MISTRAL_TEMPERATURE,
                    "max_tokens": MISTRAL_MAX_TOKENS
                }
                resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
                resp.raise_for_status()
                rj = resp.json()
                _accumulate_usage_from_response(rj, MODEL_NAME)
                response = rj["choices"][0]["message"]["content"].strip()
                return response
            except Exception:
                # Fallback to simple message
                return "I couldn't process your request. Please try asking a different question or provide more details."
    return None
# Removed hardcoded insights function - now using pure LLM intelligence

# -------------------------------
# Pure LLM-driven smart presentation
# -------------------------------
    for attempt in range(retries + 1):
        try:
            resp = requests.post(MISTRAL_URL, headers=headers, data=json.dumps(payload), timeout=30)
            if resp.status_code == 429:
                time.sleep(min(2 ** attempt, 30))
                continue
            resp.raise_for_status()
            rj = resp.json()
            if not rj.get("usage"):
                try:
                    _LAST_USAGE["prompt_tokens"] = int(_LAST_USAGE.get("prompt_tokens", 0))
                    _LAST_USAGE["api_calls"] = int(_LAST_USAGE.get("api_calls", 0)) + 1
                    _LAST_USAGE["models"].add(MODEL_NAME)
                except Exception:
                    pass
            _accumulate_usage_from_response(rj, MODEL_NAME)
            response = rj["choices"][0]["message"]["content"].strip()
            
            return response
        except Exception:
            if attempt == retries:
                return ""
            time.sleep(1)
    return ""

# Removed hardcoded presentation function - now using pure LLM intelligence

# -------------------------------
# Summarize large DataFrame outputs
# -------------------------------
def summarize_result(result):
    # Simple CSV output - let LLM handle formatting
    def build_csv_table(headers, rows):
        import csv
        import io
        
        if not headers or not rows:
            return "No data available"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        total_rows = len(rows)
        displayed_rows = rows[:MAX_ROWS]
        remaining_rows = total_rows - MAX_ROWS
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(displayed_rows)
        
        # Add remaining count if there are more rows
        if remaining_rows > 0:
            output.write(f"\n... ({remaining_rows} more rows)")
        
        return output.getvalue()
    
    # Simple markdown - let LLM handle formatting
    def build_markdown_table(headers, rows):
        if not headers or not rows:
            return "No data available"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        total_rows = len(rows)
        displayed_rows = rows[:MAX_ROWS]
        remaining_rows = total_rows - MAX_ROWS
        
        header_line = "| " + " | ".join(str(h) for h in headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        row_lines = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in displayed_rows]
        
        # Add remaining count if there are more rows
        if remaining_rows > 0:
            row_lines.append(f"\n... ({remaining_rows} more rows)")
        
        return "\n".join([header_line, sep_line] + row_lines)

    # Normalize values for CSV output (timestamps, numpy types, None, nested)
    def _normalize_value(v):
        try:
            import pandas as _pd
            if isinstance(v, _pd.Timestamp):
                return v.isoformat()
        except Exception:
            pass
        try:
            import numpy as _np
            if isinstance(v, _np.generic):
                return v.item()
        except Exception:
            pass
        try:
            import datetime as _dt
            if isinstance(v, (_dt.datetime, _dt.date)):
                return v.isoformat()
        except Exception:
            pass
        if v is None:
            return ""
        if isinstance(v, (list, tuple, dict)):
            try:
                return json.dumps(v, default=str, ensure_ascii=False)
            except Exception:
                return str(v)
        return v

    # Generic label detection for values (no domain keywords)
    def detect_label_for_values(values, default_label: str = "Value") -> str:
        try:
            import numpy as _np
            if isinstance(values, _np.ndarray):
                values = values.tolist()
        except Exception:
            pass
        vals = [v for v in values if v is not None]
        if len(vals) == 0:
            return default_label
        # Convert to strings for regex tests
        svals = [str(v).strip() for v in vals[:50]]
        total = len(svals)
        def frac(test_fn):
            try:
                return sum(1 for v in svals if test_fn(v)) / float(total)
            except Exception:
                return 0.0
        email_re = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
        url_re = re.compile(r"^(https?://|www\.)", re.I)
        uuid_re = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$")
        # Normalize phone by removing common separators then checking digit length
        def is_phone(v: str) -> bool:
            digits = re.sub(r"\D", "", v)
            return 7 <= len(digits) <= 15
        def is_numeric_like(v: str) -> bool:
            return re.fullmatch(r"[-+]?\d+(\.\d+)?", v) is not None

        if frac(lambda v: bool(email_re.match(v))) >= 0.6:
            return "Email"
        if frac(lambda v: bool(url_re.match(v))) >= 0.6:
            return "URL"
        if frac(is_phone) >= 0.6:
            return "Phone"
        if frac(lambda v: bool(uuid_re.match(v))) >= 0.6:
            return "ID"
        if frac(is_numeric_like) >= 0.6:
            return "Number"
        return default_label

    if result is None:
        return "No result generated"

    # Scalars - let LLM handle formatting
    if isinstance(result, (int, float)):
        return str(result)

    # Lists/arrays → CSV format with automatic schema
    try:
        import numpy as _np
        is_ndarray = isinstance(result, _np.ndarray)
    except Exception:
        is_ndarray = False
    if isinstance(result, (list, tuple, set)) or is_ndarray:
        items = list(result)
        if len(items) == 0:
            return "No matching results"
        # If list of dicts → union of keys as columns
        if all(isinstance(x, dict) for x in items):
            headers = []
            for d in items:
                for k in d.keys():
                    k_str = str(k)
                    if k_str not in headers:
                        headers.append(k_str)
            rows = []
            for d in items:
                row = []
                for h in headers:
                    row.append(_normalize_value(d.get(h, "")))
                rows.append(row)
            return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)
        # If list of uniform tuples/lists → Col1..ColN
        if all(isinstance(x, (list, tuple)) for x in items) and len(items) > 0:
            first_len = len(items[0])
            if all((isinstance(x, (list, tuple)) and len(x) == first_len) for x in items):
                headers = [f"Col{i+1}" for i in range(first_len)]
                rows = []
                for x in items:
                    rows.append([_normalize_value(v) for v in x])
                return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)
        # Otherwise scalar list → numbered CSV
        shown = items
        label = detect_label_for_values(shown, default_label=cfg.CSV_HEADER_VALUE)
        headers = [cfg.CSV_HEADER_INDEX, label]
        rows = [[i + 1, _normalize_value(v)] for i, v in enumerate(shown)]
        return build_csv_table(headers if cfg.CSV_INCLUDE_HEADER else [], rows)

    # Dict-like (e.g., counts) - let LLM handle formatting
    if isinstance(result, dict):
        # If result has metadata from tools, unwrap first
        meta = None
        data_dict = result
        if "__meta__" in result and "data" in result:
            meta = result.get("__meta__")
            data_dict = result.get("data") or {}

        # Handle empty results
        if not isinstance(data_dict, dict) or len(data_dict) == 0:
            return "No matching results"

        # Simple key-value representation for LLM to format
        items = [(str(k), data_dict[k]) for k in data_dict.keys() if str(k).lower() != "total"]
        
        # Sort by value desc when numeric, otherwise by key
        numeric = all(isinstance(v, (int, float)) for _, v in items) and len(items) > 0
        if numeric:
            items.sort(key=lambda kv: float(kv[1]), reverse=True)
        else:
            items.sort(key=lambda kv: kv[0])

        # Simple format for LLM to interpret and format
        return build_csv_table([cfg.CSV_HEADER_ITEM, cfg.CSV_HEADER_COUNT] if cfg.CSV_INCLUDE_HEADER else [], 
                              [[k, v] for k, v in items])

    # Series (e.g., value_counts) - let LLM handle formatting
    if isinstance(result, pd.Series):
        n_rows = len(result)
        if n_rows == 0:
            return "No matching results"
        
        # Simple format for LLM to interpret and format
        rows = []
        for idx, val in result.items():
            rows.append([str(idx), val])
        
        return build_csv_table([cfg.CSV_HEADER_CATEGORY, cfg.CSV_HEADER_COUNT] if cfg.CSV_INCLUDE_HEADER else [], rows)

    # DataFrame — let LLM handle formatting
    if isinstance(result, pd.DataFrame):
        n_rows = len(result)
        if n_rows == 0:
            return "No matching rows"
        
        # Limit to 20 rows and show remaining count
        MAX_ROWS = 20
        if n_rows > MAX_ROWS:
            result = result.head(MAX_ROWS)
            remaining_rows = n_rows - MAX_ROWS
            # Add a row indicating how many more rows are available
            info_row = ["..."] * len(result.columns)
            info_row[0] = f"... ({remaining_rows} more rows)"
            result.loc[len(result)] = info_row
        
        # Simple format for LLM to interpret and format
        headers = list(result.columns)
        rows = [list(map(lambda x: x if x is not None else "", row)) for row in result.astype(object).values.tolist()]
        return build_markdown_table(headers, rows)

    # Fallback string or other types
    return str(result)

# -------------------------------
