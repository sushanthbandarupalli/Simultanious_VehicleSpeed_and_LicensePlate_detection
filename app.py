# app.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import shutil
import os
import time
import threading
import cv2
import numpy as np

app = FastAPI(title="Vehicle Detection API", version="1.0")

# WebRTC
# This requires: pip install aiortc av
# (av is already used indirectly by aiortc, but we list it explicitly)
try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
except Exception:
    RTCPeerConnection = None
    RTCSessionDescription = None

from src.webrtc_stream import SharedFrameBuffer, make_video_track

# Keep active peer connections
peer_connections = set()

# Shared frame buffer for WebRTC
shared_buffer = SharedFrameBuffer()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
UPLOAD_DIR = "input_videos"
OUTPUT_DIR = "output"
FRONTEND_DIR = "static"

for d in [UPLOAD_DIR, OUTPUT_DIR, FRONTEND_DIR]:
    os.makedirs(d, exist_ok=True)

# Mount static files
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Global variables for streaming
current_frame = None
frame_lock = threading.Lock()
is_processing = False
processing_stats = {
    "frame_count": 0,
    "vehicle_count": 0,
    "status": "Idle"
}

@app.get("/")
def home():
    return {"message": "Vehicle Detection API is running!"}

@app.get("/status")
def get_status():
    """Get current processing status"""
    return {
        "is_processing": is_processing,
        "stats": processing_stats
    }

# Video streaming generator

def generate_frames():
    """Generate frames for MJPEG stream.

    Notes:
      - Use multipart headers that include Content-Length for better compatibility.
      - Encode outside the lock to avoid blocking the processing thread.
      - Avoid tight looping when no frame is available.
    """
    global current_frame

    last_sent = None

    while True:
        # Copy the frame quickly while holding the lock
        with frame_lock:
            frame = None if current_frame is None else current_frame.copy()

        if frame is None:
            # Create a blank frame with waiting message
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            blank[:] = (50, 50, 50)  # Dark gray
            cv2.putText(
                blank,
                "Waiting for video...",
                (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (200, 200, 200),
                2,
            )
            frame = blank

        # Encode JPEG (outside lock)
        ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            time.sleep(0.01)
            continue

        frame_bytes = buffer.tobytes()

        # If nothing changed, throttle a bit to reduce network/CPU churn
        if last_sent == frame_bytes:
            time.sleep(0.02)
            continue
        last_sent = frame_bytes

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
            + frame_bytes
            + b"\r\n"
        )

        # Target ~30 FPS but allow the server to breathe
        time.sleep(0.03)

@app.get("/video_feed")
def video_feed():
    """MJPEG video streaming endpoint (legacy).

    WebRTC is recommended for real-time streaming.
    """
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/webrtc/offer")
async def webrtc_offer(payload: dict):
    """WebRTC SDP offer/answer endpoint.

    Frontend sends: {"sdp": "...", "type": "offer"}
    Returns: {"sdp": "...", "type": "answer"}
    """
    if RTCPeerConnection is None:
        raise HTTPException(
            status_code=500,
            detail="WebRTC is not available. Install dependencies: pip install aiortc av",
        )

    sdp = payload.get("sdp")
    typ = payload.get("type")
    if not sdp or typ != "offer":
        raise HTTPException(status_code=400, detail="Invalid offer payload")

    pc = RTCPeerConnection()
    peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            peer_connections.discard(pc)

    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=typ))

    # Add video track sourced from the shared buffer
    pc.addTrack(make_video_track(shared_buffer, frame_lock, fps=30))

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

@app.post("/process_video/")
async def process_video_api(file: UploadFile = File(...)):
    """Process uploaded video with real-time streaming"""
    global is_processing, processing_stats, current_frame
    
    if is_processing:
        raise HTTPException(status_code=400, detail="Already processing a video")
    
    try:
        # Save uploaded video
        timestamp = int(time.time())
        input_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{file.filename}")
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Generate output paths
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        output_video = os.path.join(OUTPUT_DIR, f"processed_{timestamp_str}.mp4")
        output_csv = os.path.join(OUTPUT_DIR, f"vehicle_log_{timestamp_str}.csv")
        
        # Use forward slashes for URLs
        output_video_url = output_video.replace("\\", "/")
        output_csv_url = output_csv.replace("\\", "/")
        
        # Reset stats
        processing_stats = {"frame_count": 0, "vehicle_count": 0, "status": "Processing"}
        is_processing = True
        
        # Process in background thread
        def process_wrapper():
            process_video_with_streaming(input_path, output_video, output_csv)
        
        thread = threading.Thread(target=process_wrapper, daemon=True)
        thread.start()
        
        return {
            "message": "Processing started",
            "output_video": output_video_url,
            "output_csv": output_csv_url,
            "timestamp": timestamp_str
        }
    
    except Exception as e:
        is_processing = False
        current_frame = None
        raise HTTPException(status_code=500, detail=str(e))

def process_video_with_streaming(input_video, output_video, output_csv):
    """Process video with live frame updates"""
    global current_frame, is_processing, processing_stats
    
    try:
        from src.main import process_video_with_callback
        
        print(f"Starting processing: {input_video}")
        
        # Define frame callback for live updates
        def frame_callback(frame, frame_num, vehicle_count):
            global current_frame, processing_stats

            # Keep lock hold time minimal
            with frame_lock:
                current_frame = frame.copy()
                shared_buffer.update(current_frame)

            # Update stats
            processing_stats["frame_count"] = frame_num
            processing_stats["vehicle_count"] = vehicle_count
            processing_stats["status"] = "Processing"
        
        # Process video with callback
        process_video_with_callback(input_video, output_video, output_csv, frame_callback)
        
        # Mark as completed
        processing_stats["status"] = "Completed"
        print(f"✅ Processing completed!")
        print(f"Video exists: {os.path.exists(output_video)}")
        print(f"CSV exists: {os.path.exists(output_csv)}")
        
    except Exception as e:
        print(f"❌ Processing error: {e}")
        import traceback
        traceback.print_exc()
        processing_stats["status"] = f"Error: {str(e)}"
    finally:
        is_processing = False
        # Keep last frame visible for 3 seconds
        time.sleep(3)
        with frame_lock:
            current_frame = None

@app.get("/download_video/")
async def download_video(path: str):
    """Download processed video"""
    path = path.replace("%5C", "\\").replace("%2F", "/")
    path = os.path.normpath(path)
    
    print(f"Download video: {path}, exists: {os.path.exists(path)}")
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    return FileResponse(path, media_type="video/mp4", filename=os.path.basename(path))

@app.get("/download_csv/")
async def download_csv(path: str):
    """Download CSV logs"""
    path = path.replace("%5C", "\\").replace("%2F", "/")
    path = os.path.normpath(path)
    
    print(f"Download CSV: {path}, exists: {os.path.exists(path)}")
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    return FileResponse(path, media_type="text/csv", filename=os.path.basename(path))

@app.get("/list_outputs")
def list_output_files():
    """List all output files"""
    if not os.path.exists(OUTPUT_DIR):
        return {"videos": [], "csvs": []}
    
    files = os.listdir(OUTPUT_DIR)
    return {
        "videos": [f for f in files if f.endswith('.mp4')],
        "csvs": [f for f in files if f.endswith('.csv')]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
