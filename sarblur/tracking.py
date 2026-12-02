"""Link per-frame face detections into tracks (one track per person).

Two things keep a person on the same track when they pass behind someone:

* Motion prediction: each track remembers its velocity and, while no face is
  matched to it, its expected position keeps moving. When the face reappears
  on the far side it is matched to the right track, not to whoever is nearby.
* Appearance (optional): each detection can carry a face signature (SFace).
  A clearly different face can never take over a track. A face that reappears
  after a longer gap (out of shot, or hidden for several seconds) is re-linked
  to its earlier track if the signatures match.

Signatures live only in memory here; they are not stored on the Track.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sarblur.project import Box, Track


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _centre(b: Box) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def _motion_affinity(pred: Box, det: Box, gap: int) -> float:
    """How well a detection fits a track's predicted box (0 = not at all).

    IoU scores above 1; otherwise a centre-distance score inside a gate that
    widens the longer the track has gone unseen.
    """
    v = iou(pred, det)
    if v > 0:
        return 1.0 + v
    size = max(pred[2], pred[3], det[2], det[3])
    (px, py), (dx, dy) = _centre(pred), _centre(det)
    dist = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5
    ratio = max(pred[2], det[2]) / max(1.0, min(pred[2], det[2]))
    gate = size * (1.0 + 0.1 * min(gap, 20))
    if dist < gate and ratio < 2.0:
        return 1.0 - dist / gate
    return 0.0


@dataclass
class Detection:
    box: Box
    score: float = 1.0
    feat: np.ndarray | None = None  # unit-length face signature, or None


@dataclass
class _State:
    track: Track
    last_frame: int
    box: Box
    vel: tuple[float, float] = (0.0, 0.0)
    feat: np.ndarray | None = None
    hits: int = 1
    lost_at: int = -1  # frame it left the active list, for re-identification
    gaps: list = field(default_factory=list)

    def predict(self, frame: int) -> Box:
        dt = frame - self.last_frame
        x, y, w, h = self.box
        return (x + self.vel[0] * dt, y + self.vel[1] * dt, w, h)


def _sim(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


class Tracker:
    """Greedy frame-by-frame tracker with motion prediction and optional face matching.

    max_gap:   frames a track keeps coasting on its predicted position.
    reid_gap:  frames after that during which it can still be re-found by face.
    veto_sim:  signatures less similar than this can never be the same track.
    reid_sim:  signatures at least this similar re-link a lost track.
    """

    APPEARANCE_WEIGHT = 0.75

    def __init__(self, max_gap: int = 25, reid_gap: int = 200, min_affinity: float = 0.15,
                 veto_sim: float = 0.15, reid_sim: float = 0.45):
        self.max_gap = max_gap
        self.reid_gap = reid_gap
        self.min_affinity = min_affinity
        self.veto_sim = veto_sim
        self.reid_sim = reid_sim
        self._active: list[_State] = []
        self._lost: list[_State] = []
        self._done: list[Track] = []
        self._next_id = 1
        self.relinks = 0

    @staticmethod
    def _as_detection(d) -> Detection:
        if isinstance(d, Detection):
            return d
        return Detection(box=tuple(float(v) for v in d[:4]), score=float(d[4]) if len(d) > 4 else 1.0)

    def update(self, frame: int, detections) -> None:
        dets = [self._as_detection(d) for d in detections]

        # tracks unseen too long stop coasting; ones with a signature may still be re-found
        still = []
        for s in self._active:
            if frame - s.last_frame > self.max_gap:
                if s.feat is not None and self.reid_gap > 0:
                    s.lost_at = frame
                    self._lost.append(s)
                else:
                    self._done.append(s.track)
            else:
                still.append(s)
        self._active = still
        keep_lost = []
        for s in self._lost:
            (self._done.append(s.track) if frame - s.last_frame > self.max_gap + self.reid_gap
             else keep_lost.append(s))
        self._lost = keep_lost

        # match detections to active tracks
        pairs = []
        for ti, s in enumerate(self._active):
            gap = frame - s.last_frame
            pred = s.predict(frame)
            for di, d in enumerate(dets):
                m = _motion_affinity(pred, d.box, gap)
                if m < self.min_affinity:
                    continue
                sim = _sim(s.feat, d.feat)
                if sim is not None and sim < self.veto_sim:
                    continue  # a different face: never let it take this track
                pairs.append((m + (self.APPEARANCE_WEIGHT * sim if sim is not None else 0.0), ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._extend(self._active[ti], frame, dets[di])

        # unmatched detections: re-find a lost track by face, else start a new one
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            best, best_sim = None, self.reid_sim
            for s in self._lost:
                sim = _sim(s.feat, d.feat)
                if sim is not None and sim >= best_sim:
                    best, best_sim = s, sim
            if best is not None:
                self._lost.remove(best)
                best.track.breaks.add(frame)
                best.vel = (0.0, 0.0)
                self._extend(best, frame, d)
                self._active.append(best)
                self.relinks += 1
                continue
            t = Track(id=self._next_id, kind="auto", start=frame, end=frame)
            self._next_id += 1
            t.set_box(frame, d.box)
            self._active.append(_State(track=t, last_frame=frame, box=d.box, feat=d.feat))

    @staticmethod
    def _extend(s: _State, frame: int, d: Detection) -> None:
        dt = max(1, frame - s.last_frame)
        (ox, oy), (nx, ny) = _centre(s.box), _centre(d.box)
        vx, vy = (nx - ox) / dt, (ny - oy) / dt
        cap = max(d.box[2], d.box[3]) * 0.5  # ignore implausible jumps
        vx, vy = max(-cap, min(cap, vx)), max(-cap, min(cap, vy))
        if s.hits > 1:
            vx, vy = 0.6 * s.vel[0] + 0.4 * vx, 0.6 * s.vel[1] + 0.4 * vy
        s.vel = (vx, vy)
        if d.feat is not None:
            if s.feat is None:
                s.feat = d.feat
            else:
                f = 0.85 * s.feat + 0.15 * d.feat
                s.feat = f / max(1e-6, float(np.linalg.norm(f)))
        s.track.set_box(frame, d.box)
        s.box, s.last_frame = d.box, frame
        s.hits += 1

    def finish(self, preroll: int, frame_count: int) -> list[Track]:
        tracks = self._done + [s.track for s in self._lost] + [s.track for s in self._active]
        self._active, self._lost, self._done = [], [], []
        for t in tracks:
            t.start = max(0, t.start - preroll)
            t.end = min(frame_count - 1, t.end + preroll) if frame_count else t.end + preroll
            t.hold = preroll
        tracks.sort(key=lambda t: (t.start, t.id))
        for i, t in enumerate(tracks, 1):
            t.id = i
        return tracks
