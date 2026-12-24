"""Latest-input camera controller producing relative OpenCV C2W actions."""

import math
from threading import Lock
from time import monotonic, sleep
import numpy as np


class CameraController:
    def __init__(self, *, fps, speed=1.0, input_timeout=3.0, pause_when_idle=False):
        self.fps, self.speed, self.input_timeout = fps, speed, input_timeout
        self.pause_when_idle = pause_when_idle
        self.lock = Lock()
        self.sequence = self.applied_sequence = -1
        self.next_chunk = 0
        self.move = np.zeros(3, dtype=np.float64)
        self.position = np.zeros(3, dtype=np.float64)
        self.previous_pose = np.eye(4, dtype=np.float64)
        self.yaw = self.pitch = 0.0
        self.applied_yaw = self.applied_pitch = 0.0
        self.updated = monotonic()
        self.played_frames = None

    def update(self, command):
        sequence, move = command.get("sequence_no"), command.get("move")
        yaw, pitch = command.get("yaw"), command.get("pitch")
        if type(sequence) is not int or sequence < 0:
            raise ValueError("camera sequence_no must be a nonnegative integer")
        if not isinstance(move, list) or len(move) != 3 or any(
                type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1 for x in move):
            raise ValueError("camera move must contain three finite values in [-1,1]")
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

    def wait_for_playback(self, chunk_index, check):
        while True:
            check()
            with self.lock:
                # One generated chunk is 16 display frames after the first.
                if self.played_frames is None or chunk_index * 16 <= self.played_frames + 32:
                    return
            sleep(.05)

    def wait_for_action(self, chunk_index, check):
        if not self.pause_when_idle:
            return
        while True:
            check()
            with self.lock:
                fresh = monotonic() - self.updated < self.input_timeout
                moving = fresh and np.any(self.move != 0)
                turning = fresh and (self.yaw != self.applied_yaw or
                                     self.pitch != self.applied_pitch)
                if moving or turning:
                    return
            sleep(.05)

    def window(self, chunk_index, count=4):
        with self.lock:
            if chunk_index != self.next_chunk:
                raise ValueError("camera windows must be committed in order")
            self.next_chunk += 1
            sequence, yaw, pitch = self.sequence, self.yaw, self.pitch
            moving = monotonic() - self.updated < self.input_timeout
            move = self.move.copy() if moving else np.zeros(3)
            self.applied_sequence = sequence
            self.applied_yaw, self.applied_pitch = yaw, pitch
        norm = np.linalg.norm(move)
        if norm > 1:
            move /= norm
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        rotation = np.array([[cy, sy * sp, sy * cp], [0, cp, -sp], [-sy, cy * sp, cy * cp]])
        delta = rotation @ move * self.speed * (4 / self.fps)
        poses = []
        for local in range(count):
            absolute = np.eye(4, dtype=np.float64)
            absolute[:3, :3] = rotation
            if not (chunk_index == 0 and local == 0):
                self.position += delta
                self.position = np.clip(self.position, -20, 20)
            absolute[:3, 3] = self.position
            pose = np.linalg.inv(self.previous_pose) @ absolute
            self.previous_pose = absolute
            poses.append(pose.astype(np.float32))
        translations = np.stack(poses)[:, :3, 3]
        largest = np.linalg.norm(translations, axis=-1).max()
        if largest > 0:
            for pose in poses:
                pose[:3, 3] /= largest
        return np.stack(poses), sequence
