import numpy as np

from vagent.audio.vad import FRAME, AudioTimeline, EnergyVAD, VadSegmenter
from vagent.config import VADConfig
from vagent.events import AudioFrame, EventBus, SpeechStarted, SpeechStopped

from .conftest import speechlike


class Scripted:
    """FrameScorer that replays a list of probabilities."""

    def __init__(self, probs):
        self.probs = list(probs)
        self.i = 0

    def __call__(self, frame):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p

    def reset(self):
        pass


def run(probs, agent_speaking=False):
    bus = EventBus()
    tl = AudioTimeline()
    seg = VadSegmenter(VADConfig(), Scripted(probs), bus, tl)
    seg.agent_speaking = agent_speaking
    bus.subscribe(AudioFrame, seg.on_audio)
    events = []
    bus.subscribe(SpeechStarted, events.append)
    bus.subscribe(SpeechStopped, events.append)
    pcm = np.zeros(FRAME * len(probs), dtype=np.int16)
    for i in range(0, len(pcm), 320):                 # 20 ms packets, like the client
        chunk = pcm[i:i + 320]
        tl.append(chunk, arrival=100.0 + (i + len(chunk)) / 16000)
        bus.publish(AudioFrame(pcm=chunk, start_sample=i, arrival=0.0))
    return events


def test_onset_and_stop_are_reported_at_the_right_samples():
    probs = [0.0] * 10 + [0.9] * 20 + [0.0] * 10
    ev = run(probs)
    assert [type(e) for e in ev] == [SpeechStarted, SpeechStopped]
    assert ev[0].onset_sample == 10 * FRAME                     # first speech frame, not when we noticed
    assert ev[1].end_sample == 30 * FRAME                       # last voiced sample
    assert abs(ev[1].speech_ms - 20 * 32) < 1e-6
    assert abs(ev[0].onset_t - (100.0 + 10 * FRAME / 16000)) < 1e-6   # mapped onto the server clock


def test_single_frame_blips_do_not_start_speech():
    assert run([0.0, 0.9, 0.0, 0.9, 0.0, 0.0]) == []


def test_hysteresis_keeps_segment_open_through_dips():
    # dips between neg_threshold (0.35) and threshold (0.5) are still speech
    ev = run([0.9] * 5 + [0.4] * 8 + [0.9] * 5 + [0.0] * 5)
    assert [type(e) for e in ev] == [SpeechStarted, SpeechStopped]


def test_bargein_uses_stricter_threshold_while_agent_speaks():
    probs = [0.55] * 10 + [0.0] * 5        # above 0.5 but below the 0.6 barge-in threshold
    assert len(run(probs)) == 2
    assert run(probs, agent_speaking=True) == []
    ev = run([0.8] * 10 + [0.0] * 5, agent_speaking=True)
    assert ev[0].during_agent is True


def test_energy_vad_separates_speech_from_noise():
    vad = EnergyVAD()
    rng = np.random.default_rng(1)
    noise = (rng.standard_normal(16000) * 30).astype(np.int16)        # ~ -60 dBFS room noise
    speech = speechlike(1.0, dbfs=-20)
    probs = []
    for x in (noise, speech, noise):
        f = x.astype(np.float32) / 32768
        probs.append([vad(f[i:i + FRAME]) for i in range(0, len(f) - FRAME, FRAME)])
    assert np.mean(np.array(probs[0][5:]) > 0.5) < 0.05
    assert np.mean(np.array(probs[1]) > 0.5) > 0.9
    assert np.mean(np.array(probs[2][5:]) > 0.5) < 0.1


def test_timeline_clock_ignores_late_packets():
    tl = AudioTimeline()
    # packets of 320 samples arrive on time, except a few that are delayed by up to 80 ms
    for k in range(100):
        delay = 0.08 if k % 7 == 3 else 0.0
        tl.append(np.zeros(320, dtype=np.int16), arrival=50.0 + (k + 1) * 0.02 + delay)
    assert abs(tl.t0 - 50.0) < 1e-9
    assert abs(tl.time_of(16000) - 51.0) < 1e-9


def test_timeline_slice_wraps_around():
    tl = AudioTimeline(seconds=0.1)                       # 1600-sample ring
    data = np.arange(4000, dtype=np.int16)
    for i in range(0, 4000, 320):
        tl.append(data[i:i + 320], arrival=i / 16000)
    np.testing.assert_array_equal(tl.slice(3000, 3500), data[3000:3500])
    assert len(tl.slice(0, 1000)) == 0                    # fell out of the ring
