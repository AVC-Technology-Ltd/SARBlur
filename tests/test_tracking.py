"""Tracking through occlusion: the requester must keep one track (and stay visible)."""
import numpy as np
import pytest

from sarblur.project import Project, Track
from sarblur.tracking import Detection, Tracker

FA = np.eye(128, dtype=np.float32)[0]  # requester's face signature
FB = np.eye(128, dtype=np.float32)[1]  # passer-by's face signature


def _crossing(use_feat: bool, hidden=range(25, 36)):
    """A walks right and passes behind B walking left; A is undetected while hidden."""
    tr = Tracker(max_gap=25, reid_gap=200)
    for f in range(61):
        dets = []
        if f not in hidden:
            dets.append(Detection((20 + f * 6, 100, 40, 40), 0.9, FA if use_feat else None))
        dets.append(Detection((380 - f * 6, 100, 40, 40), 0.9, FB if use_feat else None))
        tr.update(f, dets)
    return tr.finish(0, 61)


def _track_starting_at(tracks, x):
    return next(t for t in tracks if t.keyframes[min(t.keyframes)][0] == x)


@pytest.mark.parametrize("use_feat", [False, True])
def test_person_keeps_track_when_passing_behind_someone(use_feat):
    tracks = _crossing(use_feat)
    assert len(tracks) == 2
    a = _track_starting_at(tracks, 20)
    assert a.keyframes[max(a.keyframes)][0] == 20 + 60 * 6  # still A at the end, not B
    assert all(a.keyframes[f][0] == 20 + f * 6 for f in a.keyframes)  # never jumped onto B


def test_requester_stays_visible_after_crossing():
    tracks = _crossing(True)
    p = Project(video_path="x", width=800, height=400, fps=25, frame_count=61, tracks=tracks, padding=0.0)
    a = _track_starting_at(tracks, 20)
    a.redact = False
    # after re-emerging, the requester's face area is not in the redaction list
    for f in range(40, 61):
        ax = 20 + f * 6
        assert all(not (r[0] <= ax + 20 <= r[2]) for r in p.redaction_rects(f))


def test_different_face_cannot_take_over_a_track():
    tr = Tracker(max_gap=25)
    for f in range(10):
        tr.update(f, [Detection((100 + f * 2, 100, 40, 40), 0.9, FA)])
    # A vanishes and a different face appears exactly where A was heading
    for f in range(10, 20):
        tr.update(f, [Detection((100 + f * 2, 100, 40, 40), 0.9, FB)])
    tracks = tr.finish(0, 20)
    assert len(tracks) == 2


def test_relinks_same_face_after_long_absence_without_sliding_box():
    tr = Tracker(max_gap=10, reid_gap=200)
    for f in range(20):
        tr.update(f, [Detection((50, 50, 40, 40), 0.9, FA)])
    for f in range(20, 120):  # out of shot
        tr.update(f, [])
    for f in range(120, 140):  # back, somewhere else
        tr.update(f, [Detection((400, 60, 40, 40), 0.9, FA)])
    tracks = tr.finish(preroll=5, frame_count=140)
    assert len(tracks) == 1 and tr.relinks == 1
    t = tracks[0]
    assert 120 in t.breaks
    assert t.box_at(22) == t.keyframes[19]   # held briefly after leaving
    assert t.box_at(70) is None              # no box sliding across the gap
    assert t.box_at(117) == t.keyframes[120]  # held briefly before returning


def test_without_signatures_long_absence_starts_new_track():
    tr = Tracker(max_gap=10, reid_gap=200)
    for f in range(20):
        tr.update(f, [(50, 50, 40, 40, 0.9)])
    for f in range(120, 140):
        tr.update(f, [(400, 60, 40, 40, 0.9)])
    assert len(tr.finish(0, 140)) == 2


def test_breaks_survive_save_and_load(tmp_path):
    t = Track(id=1, kind="auto", start=0, end=100, hold=3)
    t.set_box(0, (0, 0, 10, 10))
    t.set_box(100, (50, 0, 10, 10))
    t.breaks.add(100)
    p = Project(video_path="x", width=200, height=200, fps=25, frame_count=101, tracks=[t])
    q = Project.load(p.save(tmp_path / "p.json"))
    assert q.tracks[0].breaks == {100} and q.tracks[0].hold == 3
    assert q.tracks[0].box_at(50) is None
