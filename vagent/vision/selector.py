"""Keyframe selection and adaptive capture rate.

The selector is a small state machine:

  STABLE    the current view matches the last keyframe.
            If >= change_threshold of the grid differs, go to SETTLING.
  SETTLING  something is moving. Wait until consecutive frames stop changing
            (the user has finished lifting the object, the camera stopped
            panning), then keep the settled frame as the new keyframe - it is
            the informative one, the in-between frames are mostly blur.
            If the motion never settles (waving, walking), commit the sharpest
            frame of the burst after `max_burst_s` so the model is not blind.
            If the view settles back to the old keyframe, nothing is kept.

On top of that:
  * while the user is talking ("look at this..."), settling is shortened (one
    still frame, 0.6 s max burst) so the keyframe - and its caption - are ready
    by the end of the sentence. An earlier version forced a keyframe at speech
    onset instead; that frame was often taken mid-gesture, became the reference,
    and the settled view then looked "unchanged" against it - so the model was
    told about the half-raised object, or about nothing at all,
  * a slow heartbeat refresh for gradual drift.

`RateController` closes the loop with the client: it asks the browser for
`idle_fps` when nothing happens and `active_fps` while there is motion or the
user is talking, so most of the compute saving happens before a frame is even
encoded or sent.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import VisionConfig
from .frames import FrameInfo, cell_change


@dataclass(slots=True)
class Decision:
    reason: str            # initial | scene_change | motion | heartbeat
    info: FrameInfo
    jpeg: bytes
    t: float
    change: float          # fraction of grid cells differing from the previous keyframe


class KeyframeSelector:
    STABLE, SETTLING = "stable", "settling"

    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg
        self.motion_threshold = 0.04       # frame-to-frame change below this = settled
        self.settle_frames = 2
        self.max_burst_s = 2.0
        self.urgent_burst_s = 0.6
        self.min_gap_s = 0.4
        self.urgent = False                # user is talking: settle faster
        self.state = self.STABLE
        self.key: FrameInfo | None = None
        self.key_t = -1e9
        self.prev: FrameInfo | None = None
        self._burst_t = 0.0
        self.settling_since = 0.0
        self._settled = 0
        self._best: tuple[FrameInfo, bytes, float, float] | None = None
        self.last_change = 0.0
        self.last_motion = 0.0

    def update(self, info: FrameInfo, jpeg: bytes, t: float) -> Decision | None:
        if self.key is None:
            return self._take("initial", info, jpeg, t, 1.0)

        change = cell_change(info.thumb, self.key.thumb)[0]
        motion = cell_change(info.thumb, self.prev.thumb)[0] if self.prev is not None else 0.0
        self.prev = info
        self.last_change, self.last_motion = change, motion
        thr = self.cfg.change_threshold

        if self.state == self.STABLE:
            if change >= thr:
                self.state = self.SETTLING
                self._burst_t = self.settling_since = t
                self._settled = 0
                self._best = (info, jpeg, t, change)
            elif t - self.key_t >= self.cfg.heartbeat_s and change >= thr * 0.5:
                return self._take("heartbeat", info, jpeg, t, change)
            return None

        # SETTLING
        self._settled = self._settled + 1 if motion < self.motion_threshold else 0
        if self._best is None or info.sharpness >= self._best[0].sharpness:
            self._best = (info, jpeg, t, change)
        need = 1 if self.urgent else self.settle_frames
        if self._settled >= need:
            if change >= thr and t - self.key_t >= self.min_gap_s:
                return self._take("scene_change", info, jpeg, t, change)
            self.state = self.STABLE      # went back to how it was: transient, ignore
            self._best = None
            return None
        burst = self.urgent_burst_s if self.urgent else self.max_burst_s
        if t - self._burst_t >= burst and self._best is not None:
            b_info, b_jpeg, b_t, b_change = self._best
            self._burst_t = t
            self._best = None
            if b_change >= thr:
                d = self._take("motion", b_info, b_jpeg, b_t, b_change)
                self.state = self.SETTLING    # still moving: keep watching
                return d
        return None

    def _take(self, reason: str, info: FrameInfo, jpeg: bytes, t: float, change: float) -> Decision:
        self.key, self.key_t = info, t
        self.prev = info
        self.state = self.STABLE
        self._best = None
        self._settled = 0
        return Decision(reason, info, jpeg, t, change)


class RateController:
    def __init__(self, cfg: VisionConfig, hold_s: float = 3.0) -> None:
        self.cfg = cfg
        self.hold_s = hold_s
        self.fps = cfg.idle_fps
        self._active_until = 0.0

    def update(self, t: float, *, busy: bool) -> float | None:
        """`busy` = motion, an unsettled scene or the user talking. Returns a new fps or None."""
        if busy:
            self._active_until = t + self.hold_s
        target = self.cfg.active_fps if t < self._active_until else self.cfg.idle_fps
        if target != self.fps:
            self.fps = target
            return target
        return None
