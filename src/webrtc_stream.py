import time
from fractions import Fraction
from typing import Optional
from queue import Queue, Empty, Full

import av
import numpy as np


class SharedFrameBuffer:
    """
    Shared frame buffer optimized for real-time CV streaming.

    Only the newest frame is kept. If the producer writes faster than
    the WebRTC stream consumes, stale frames are automatically dropped.
    """

    def __init__(self):
        self.queue: Queue = Queue(maxsize=1)
        self.updated_at: float = 0.0

    def update(self, frame: np.ndarray) -> None:
        """
        Insert newest frame. Drop old frame if queue is full.
        """
        try:
            self.queue.put_nowait(frame)
        except Full:
            try:
                self.queue.get_nowait()
            except Empty:
                pass
            self.queue.put_nowait(frame)

        self.updated_at = time.time()

    def get(self) -> Optional[np.ndarray]:
        """
        Retrieve latest frame if available.
        """
        try:
            return self.queue.get_nowait()
        except Empty:
            return None


class BufferVideoTrack:
    """
    aiortc VideoStreamTrack-like placeholder.

    The real track is dynamically created in make_video_track().
    """

    def __init__(self, buffer: SharedFrameBuffer, fps: int = 30):
        self.buffer = buffer
        self.fps = max(1, int(fps))
        self._time_base = Fraction(1, self.fps)
        self._next_ts = 0

    async def recv(self):
        raise NotImplementedError


def make_video_track(shared: SharedFrameBuffer, frame_lock, fps: int = 30):
    """
    Factory returning an aiortc.VideoStreamTrack that streams frames
    from SharedFrameBuffer with low latency.
    """
    from aiortc import VideoStreamTrack

    class SharedBufferTrack(VideoStreamTrack):
        kind = "video"

        def __init__(self):
            super().__init__()
            self._fps = max(1, int(fps))
            self._time_base = Fraction(1, self._fps)

        async def recv(self):
            # Proper WebRTC frame pacing
            pts, time_base = await self.next_timestamp()

            with frame_lock:
                frame = shared.get()

            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

            # Ensure contiguous memory
            bgr = np.ascontiguousarray(frame)

            # Convert BGR → RGB
            rgb = bgr[:, :, ::-1]

            video_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            video_frame.pts = pts
            video_frame.time_base = time_base

            return video_frame

    return SharedBufferTrack()