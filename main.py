import os
import json
import uuid
import requests as req_lib
from datetime import datetime
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Load .env file automatically
load_dotenv()

# Setup Supabase via direct HTTP (bypasses supabase-py schema cache bug)
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip('/')
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
TABLE = "gate_records"

def sb_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation"
    }

def sb_select(filters: str = "") -> list:
    url = f"{SUPABASE_URL}/rest/v1/{TABLE}?select=*{filters}"
    r = req_lib.get(url, headers=sb_headers())
    r.raise_for_status()
    return r.json()

def sb_insert(data: dict) -> dict:
    url = f"{SUPABASE_URL}/rest/v1/{TABLE}"
    r = req_lib.post(url, headers=sb_headers(), json=data)
    r.raise_for_status()
    return r.json()[0] if r.json() else data

def sb_update(record_id: str, data: dict) -> dict:
    url = f"{SUPABASE_URL}/rest/v1/{TABLE}?id=eq.{record_id}"
    r = req_lib.patch(url, headers=sb_headers(), json=data)
    r.raise_for_status()
    return r.json()[0] if r.json() else data

if SUPABASE_URL and SUPABASE_KEY:
    print(f"Supabase configured: {SUPABASE_URL}")
else:
    print("WARNING: Supabase not configured — check .env file")

app = FastAPI(title="AutoGate ANPR Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# SSE Clients
sse_queues: List[asyncio.Queue] = []

class OcrRequest(BaseModel):
    image_base64: str

class EntryRequest(BaseModel):
    plate: str

class ExitRequest(BaseModel):
    plate: str

def get_stats():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"parked": 0, "entries": 0, "exits": 0, "revenue": 0}
    try:
        today_str = datetime.now().strftime("%Y-%m-%d")
        records = sb_select()
        parked = len([r for r in records if r.get('status') == 'parked'])
        entries = len([r for r in records if r.get('entryTime', '').startswith(today_str)])
        exits = len([r for r in records if r.get('status') == 'exited' and r.get('exitTime', '').startswith(today_str)])
        revenue = sum([r.get('fare', 0) or 0 for r in records if r.get('status') == 'exited' and r.get('exitTime', '').startswith(today_str)])
        parked_list = [r for r in records if r.get('status') == 'parked']
        return {"parked": parked, "entries": entries, "exits": exits, "revenue": revenue, "parkedList": parked_list}
    except Exception as e:
        print(f"Stats error: {e}")
        return {"parked": 0, "entries": 0, "exits": 0, "revenue": 0}

async def broadcast_event(event_type: str, payload: dict):
    stats = get_stats()
    data = json.dumps({"type": event_type, "payload": payload, "stats": stats, "timestamp": datetime.now().isoformat()})
    for q in sse_queues:
        await q.put(data)

@app.get("/api/status")
def get_status():
    stats = get_stats()
    return {"success": True, "stats": stats}

@app.get("/api/events")
async def sse_endpoint(request: Request):
    async def event_generator():
        q = asyncio.Queue()
        sse_queues.append(q)
        init_data = json.dumps({"type": "init", "stats": get_stats(), "timestamp": datetime.now().isoformat()})
        yield f"data: {init_data}\n\n"
        try:
            while True:
                if await request.is_disconnected():
                    break
                data = await q.get()
                yield f"data: {data}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            sse_queues.remove(q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")

from ocr_engine import extract_plate_from_base64

@app.post("/api/ocr")
async def api_ocr(req: OcrRequest):
    ocr_result = extract_plate_from_base64(req.image_base64)
    plate = ocr_result["plate"]
    boxes = ocr_result["boxes"]
    if not plate or len(plate) < 4:
        return JSONResponse(status_code=400, content={"success": False, "message": "No valid plate found."})
    return {"success": True, "plate": plate, "confidence": 99, "boxes": boxes}

@app.get("/api/debug")
def api_debug():
    try:
        records = sb_select("&limit=1")
        return {"status": "ok", "table": TABLE, "sample": records}
    except Exception as e:
        return {"error": str(e)}

# --- RFID / Smart Card Integration ---
VIP_DB_FILE = "vip_cards.json"

@app.get("/api/rfid/{uid}")
def api_rfid(uid: str):
    # Auto-initialize a dummy VIP card for testing if file doesn't exist
    if not os.path.exists(VIP_DB_FILE):
        with open(VIP_DB_FILE, 'w') as f:
            json.dump({"0012345678": {"name": "Test VIP (RFID)", "role": "Management"}}, f)
    
    try:
        with open(VIP_DB_FILE, 'r') as f:
            vips = json.load(f)
        
        vip = vips.get(uid)
        if vip:
            return {"success": True, "vip": {"id": uid, "name": vip["name"], "role": vip["role"], "type": "VIP"}}
        else:
            return JSONResponse(status_code=404, content={"success": False, "message": "Card not found"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "message": str(e)})

@app.post("/api/entry")
async def api_entry(req: EntryRequest):
    if not SUPABASE_URL or not SUPABASE_KEY:
        return JSONResponse(status_code=500, content={"success": False, "message": "Supabase not configured"})

    plate = req.plate.upper()
    if not plate or len(plate) < 4:
        return JSONResponse(status_code=400, content={"success": False, "message": "Invalid license plate number."})

    try:
        existing = sb_select(f"&plate=eq.{plate}&status=eq.parked")
        if existing:
            return JSONResponse(status_code=409, content={
                "success": False,
                "error": "ALREADY_PARKED",
                "message": f"Vehicle {plate} already parked."
            })

        record_id = str(uuid.uuid4())
        entry_time = datetime.now().isoformat()
        rec = {
            "id": record_id,
            "plate": plate,
            "entryTime": entry_time,
            "status": "parked"
        }
        inserted = sb_insert(rec)
        print(f"Inserted: {inserted}")
        await broadcast_event('vehicle_entry', {"record": rec})
        return {"success": True, "record": rec, "stats": get_stats(), "message": f"Vehicle {plate} logged."}
    except Exception as e:
        print(f"Entry error: {e}")
        return JSONResponse(status_code=500, content={"success": False, "message": f"Error: {str(e)}"})

def compute_fare(minutes: int) -> int:
    if minutes <= 15: return 0
    fare = 30
    extra_mins = minutes - 120
    if extra_mins > 0:
        fare += ((extra_mins + 59) // 60) * 15
    return min(fare, 150)

@app.post("/api/exit")
async def api_exit(req: ExitRequest):
    if not SUPABASE_URL or not SUPABASE_KEY:
        return JSONResponse(status_code=500, content={"success": False, "message": "Supabase not configured"})

    plate = req.plate.upper()
    if not plate or len(plate) < 4:
        return JSONResponse(status_code=400, content={"success": False, "message": "Invalid license plate number."})

    try:
        existing = sb_select(f"&plate=eq.{plate}&status=eq.parked")
        if not existing:
            return JSONResponse(status_code=404, content={
                "success": False,
                "error": "NOT_FOUND",
                "message": f"Vehicle {plate} is not currently parked."
            })

        rec = existing[0]
        entry_time = datetime.fromisoformat(rec.get('entryTime', ''))
        exit_time = datetime.now()
        duration_minutes = int((exit_time - entry_time).total_seconds() / 60)
        fare = compute_fare(duration_minutes)

        update_data = {
            'exitTime': exit_time.isoformat(),
            'durationMinutes': duration_minutes,
            'fare': fare,
            'status': 'exited'
        }
        rec.update(update_data)
        sb_update(rec['id'], update_data)
        await broadcast_event('vehicle_exit', {"record": rec})
        return {"success": True, "record": rec, "stats": get_stats(), "message": f"Vehicle {plate} exited."}
    except Exception as e:
        print(f"Exit error: {e}")
        return JSONResponse(status_code=500, content={"success": False, "message": f"Error: {str(e)}"})

@app.get("/entry")
def get_entry():
    return FileResponse("public/entry.html")

@app.get("/exit")
def get_exit():
    return FileResponse("public/exit.html")

# Mount static files
app.mount("/", StaticFiles(directory="public", html=True), name="public")

