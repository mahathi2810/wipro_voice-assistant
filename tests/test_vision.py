import asyncio

import pytest

from bench.scenes import SyntheticCamera, still
from vagent.config import VisionConfig
from vagent.events import EventBus, KeyframeCaptioned
from vagent.llm import LLMClient
from vagent.vision.frames import analyze, cell_change, image_tokens, model_image
from vagent.vision.memory import Keyframe, VisualMemory
from vagent.vision.pipeline import Captioner, is_visual, tidy_caption
from vagent.vision.selector import KeyframeSelector, RateController

SCRIPT = ["red_ball", "empty", "card_42", "empty", "sign_pizza", "empty", "blue_mug", "empty"]


def run_selector(fps: float, urgent: bool = False, seconds: float = 45.0, script=SCRIPT):
    cam = SyntheticCamera("empty", seed=3)
    sel = KeyframeSelector(VisionConfig())
    sel.urgent = urgent
    sched = [(2 + 5 * i, s) for i, s in enumerate(script)]
    kept, t = [], 0.0
    while t < seconds:
        while sched and sched[0][0] <= t:
            cam.set_scene(sched.pop(0)[1], t)
        d = sel.update(analyze(cam.frame(t)), b"", t)
        if d is not None:
            kept.append((t, d.reason))
        t += 1 / fps
    return kept


@pytest.mark.parametrize("fps,urgent", [(1, False), (5, False), (5, True)])
def test_one_keyframe_per_scene_change(fps, urgent):
    kept = run_selector(fps, urgent)
    assert kept[0][1] == "initial"
    assert len(kept) == 1 + len(SCRIPT)                       # nothing for noise, drift or sway
    for i, (t, _) in enumerate(kept[1:]):
        change_t = 2 + 5 * i
        # after the object settled (two still frames at low fps), not long after
        assert change_t < t <= change_t + max(2.1, 3 / fps + 0.1)


def test_settles_faster_while_user_talks():
    normal = [t for t, _ in run_selector(5, False)[1:]]
    urgent = [t for t, _ in run_selector(5, True)[1:]]
    assert sum(urgent) < sum(normal)


def test_static_scene_keeps_nothing_but_the_first_frame():
    assert run_selector(5, script=[], seconds=19) == [(0.0, "initial")]


def test_objects_change_cells_but_noise_does_not():
    empty_a, empty_b = analyze(still("empty", 1)), analyze(still("empty", 2))
    assert cell_change(empty_a.thumb, empty_b.thumb)[0] == 0.0
    for scene in ("red_ball", "card_42", "green_triangle", "blue_mug"):
        assert cell_change(analyze(still(scene, 1)).thumb, empty_a.thumb)[0] >= 0.04, scene


def test_rate_controller_goes_active_and_back():
    rc = RateController(VisionConfig(idle_fps=1, active_fps=5), hold_s=3)
    assert rc.update(0.0, busy=True) == 5
    assert rc.update(1.0, busy=False) is None
    assert rc.update(3.5, busy=False) == 1


def test_model_image_is_downscaled_and_token_counts():
    jpeg, w, h = model_image(still("card_42"), 448)
    assert max(w, h) == 448 and jpeg[:2] == b"\xff\xd8"
    assert image_tokens(448, 336, "anthropic") == int(448 * 336 / 750)
    assert image_tokens(448, 336, "qwen") == 16 * 12


def test_visual_intent():
    assert is_visual("What am I holding?")
    assert is_visual("what colour is this")
    assert not is_visual("Tell me a joke about cats")


def test_tidy_caption():
    assert tidy_caption("The image shows a red ball on a desk. A man is smiling. He wears") == \
        "A red ball on a desk. A man is smiling."


# ----------------------------------------------------------------- memory
def kf(i, t, scene="empty", caption=None):
    k = Keyframe(id=i, t=t, reason="scene_change", jpeg=b"", width=448, height=336,
                 info=analyze(still(scene, i)), change=0.1)
    if caption is not None:
        k.set_caption(caption, 1.0)
    return k


def test_context_labels_and_budget():
    mem = VisualMemory(VisionConfig(caption_context=2), "qwen")
    mem.add(kf(1, 0.0, caption="a desk"))
    mem.add(kf(2, 5.0, "red_ball", caption="a man holding a red ball"))
    mem.add(kf(3, 9.0, "card_42", caption="a card that says 42"))
    ctx = mem.context(10.0, "caption")
    assert ctx.text.splitlines() == [
        "Camera log (newest last):",
        "- 5s ago: a man holding a red ball",
        "- current view: a card that says 42",
    ]
    assert ctx.images == [] and 0 < ctx.tokens < 60


def test_uncaptioned_or_changing_view_is_never_called_current():
    mem = VisualMemory(VisionConfig(), "qwen")
    mem.add(kf(1, 0.0, caption="a desk"))
    mem.add(kf(2, 5.0, "red_ball"))                              # caption still pending
    ctx = mem.context(6.0, "caption")
    assert "current view: (the scene just changed" in ctx.text and not ctx.latest_captioned
    mem.frames[-1].set_caption("a red ball", 1.0)
    ctx = mem.context(6.0, "caption", changing=True)             # ... and now something moves again
    assert "- 1s ago: a red ball" in ctx.text and "no description yet" in ctx.text


def test_image_mode_attaches_latest_images():
    mem = VisualMemory(VisionConfig(max_images=2), "anthropic")
    for i in range(3):
        mem.add(kf(i + 1, float(i)))
    ctx = mem.context(3.0, "image")
    assert len(ctx.images) == 2 and ctx.image_tokens == 2 * int(448 * 336 / 750)


# ----------------------------------------------------------------- captioner
class SlowCaptioner(LLMClient):
    name = "slow"

    def __init__(self, delay=0.2):
        super().__init__()
        self.delay = delay
        self.calls = 0

    async def stream(self, req):
        self.calls += 1
        await asyncio.sleep(self.delay)
        yield f"caption {self.calls}."


async def test_captioner_shares_work_for_the_same_view_and_reuses_old_captions():
    bus, cfg = EventBus(), VisionConfig()
    mem = VisualMemory(cfg, "qwen")
    llm = SlowCaptioner()
    cap = Captioner(llm, cfg, bus, mem)
    seen = []
    bus.subscribe(KeyframeCaptioned, seen.append)
    runner = asyncio.create_task(cap.run())
    a, b = kf(1, 0.0, "red_ball"), kf(2, 0.5, "red_ball")       # same view twice
    b.info = a.info
    for k in (a, b):
        mem.add(k)
        cap.submit(k)
        await asyncio.sleep(0.01)
    await asyncio.wait_for(b.captioned.wait(), 2)
    assert llm.calls == 1 and b.caption == a.caption and b.reused_from == 1
    c = kf(3, 2.0, "red_ball")                                   # the ball again, later: free
    c.info = a.info
    mem.add(c)
    cap.submit(c)
    assert c.caption == a.caption and llm.calls == 1
    runner.cancel()


async def test_settled_view_preempts_stale_caption():
    bus, cfg = EventBus(), VisionConfig()
    mem = VisualMemory(cfg, "qwen")
    llm = SlowCaptioner(delay=0.5)
    cap = Captioner(llm, cfg, bus, mem)
    runner = asyncio.create_task(cap.run())
    old, new = kf(1, 0.0, "red_ball"), kf(2, 0.1, "card_42")
    mem.add(old)
    cap.submit(old)
    await asyncio.sleep(0.05)
    mem.add(new)
    cap.submit(new)                                              # settled scene_change: newest wins now
    await asyncio.wait_for(new.captioned.wait(), 1.0)            # well under two captions' time
    assert old.caption is None and cap.preempted == 1
    runner.cancel()


async def test_hold_blocks_new_captions_until_released():
    bus, cfg = EventBus(), VisionConfig()
    mem = VisualMemory(cfg, "qwen")
    cap = Captioner(SlowCaptioner(delay=0.01), cfg, bus, mem)
    runner = asyncio.create_task(cap.run())
    cap.hold()
    k = kf(1, 0.0, "blue_mug")
    mem.add(k)
    cap.submit(k)
    await asyncio.sleep(0.1)
    assert k.caption is None
    cap.release()
    await asyncio.wait_for(k.captioned.wait(), 1)
    runner.cancel()
