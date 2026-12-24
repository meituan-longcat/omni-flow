"""Thread-safe latest-input mailbox; freeze camera history at SGF boundaries."""

import math
from threading import Lock
from time import monotonic, sleep
import numpy as np


class CameraController:
    def __init__(self, *, fps, speed=1.0, input_timeout=0.75):
        self.fps, self.speed, self.input_timeout = fps, speed, input_timeout
        self.lock = Lock()
        self.sequence = -1
        self.applied_sequence = -1
        self.next_chunk = 0
        self.move = np.zeros(3, dtype=np.float64)
        self.position = np.zeros(3, dtype=np.float64)
        self.yaw = self.pitch = 0.0
        self.updated = monotonic()
        self.played_frames = None

    def update(self, command):
        sequence = command.get("sequence_no")
        move = command.get("move")
        yaw, pitch = command.get("yaw"), command.get("pitch")
        if type(sequence) is not int or sequence < 0:
            raise ValueError("camera sequence_no must be a nonnegative integer")
        if not isinstance(move, list) or len(move) != 3 or any(
            type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1 for x in move
        ):
            raise ValueError("camera move must contain three finite values in [-1, 1]")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (yaw, pitch)):
            raise ValueError("camera yaw/pitch must be finite radians")
        if abs(yaw) > math.pi or abs(pitch) > math.pi / 2:
            raise ValueError("camera yaw/pitch outside supported range")
        played = command.get("played_frames")
        if played is not None and (type(played) is not int or played < 0):
            raise ValueError("played_frames must be a nonnegative integer")
        with self.lock:
            accepted = sequence > self.sequence
            if accepted:
                self.sequence, self.move = sequence, np.asarray(move, dtype=np.float64)
                self.yaw, self.pitch, self.updated = yaw, pitch, monotonic()
                if played is not None:
                    self.played_frames = max(self.played_frames or 0, played)
            return {"accepted": accepted, "sequence_no": self.sequence,
                    "earliest_chunk": self.next_chunk}

    def wait_for_playback(self, index, check):
        # Browser playback feedback prevents a fast model generating an entire
        # future trajectory before the user sees the first frame. Two chunks
        # of lead cover temporal VAE lookahead. CLI without feedback is unpaced.
        while True:
            check()
            with self.lock:
                if self.played_frames is None or index * 17 <= self.played_frames + 34:
                    return
            sleep(.05)

    def window(self, index):
        with self.lock:
            if index != self.next_chunk:
                raise ValueError("camera windows must be committed in order")
            self.next_chunk += 1
            sequence, yaw, pitch = self.sequence, self.yaw, self.pitch
            move = self.move.copy() if monotonic() - self.updated < self.input_timeout else np.zeros(3)
            self.applied_sequence = sequence
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        # Camera convention is +X right, +Y down, +Z forward (OpenCV c2w).
        rotation = np.array([[cy, sy * sp, sy * cp], [0, cp, -sp], [-sy, cy * sp, cy * cp]])
        norm = np.linalg.norm(move)
        if norm > 1:
            move /= norm
        views = []
        for local in range(5):
            latent = index * 5 + local
            dt = 0 if latent == 0 else (1, 4, 4, 4, 4)[(latent - 1) % 5] / self.fps
            self.position += rotation @ move * self.speed * dt
            self.position = np.clip(self.position, -20.0, 20.0)
            view = np.eye(4, dtype=np.float32)
            view[:3, :3] = rotation.T
            view[:3, 3] = -rotation.T @ self.position
            views.append(view)
        return np.stack(views), sequence
