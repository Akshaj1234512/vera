from collections import deque
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import emotion as EM
from duplex import AudioChunk, BargeIn, Duplex, FaceWorker, FPS, HOP, ZERO, replay
from device_duplex import PlaybackTransport, SpeechBridge, SpeechInput, run_device
from echo import PlaybackEcho
from rig import CHANNELS
from stream import StreamingFace


class FixtureFace:
    def reset(self, seed):
        self.frames_out = 0

    def push(self, audio, *, emotion_frames):
        self.frames_out += 3
        self.last_output_emotion = emotion_frames
        q = np.zeros((3, len(CHANNELS)))
        q[:, CHANNELS.index('jaw_open')] = 0.2
        return q


class ClockedDuplexTest(unittest.TestCase):
    def test_missing_a2e_is_reported_before_constructing_a2f(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            with patch.dict('os.environ', {'VERA_A2E_MODEL_DIR': str(parent / 'missing')}), \
                    patch('duplex.StreamingFace', side_effect=AssertionError('constructed Audio2Face prematurely')):
                with self.assertRaisesRegex(FileNotFoundError, 'Audio2Emotion v3.0: missing'):
                    replay(ZERO, ZERO, parent / 'run', affect_mode='raw')

    def test_device_rejects_invalid_right_padding_before_opening_a_model_or_device(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / 'run'
            with patch('device_duplex.StreamingFace', side_effect=AssertionError('opened a model prematurely')):
                with self.assertRaisesRegex(ValueError, 'hold must be within 0.6'):
                    run_device(ZERO, out, device=('missing', 'missing'), hold=.55, right_pad_ms=150)
                with self.assertRaisesRegex(ValueError, 'with A2E off'):
                    run_device(ZERO, out, device=('missing', 'missing'), right_pad_ms=150, affect_mode='calibrated')
            self.assertFalse(out.exists())

    def test_playback_transport_discloses_why_it_rejects_a_block(self):
        transport = PlaybackTransport(capacity=1)
        self.assertTrue(transport.publish(1, ZERO, 0))
        self.assertFalse(transport.publish(2, ZERO, 0))
        transport.take(1, cancel=True)
        self.assertFalse(transport.publish(2, ZERO, 0))
        self.assertFalse(transport.publish(1, ZERO, 1))
        self.assertEqual(transport.rejection_counts(), {'epoch': 1, 'late': 1, 'capacity': 1})
        self.assertTrue(transport.publish(2, ZERO, 1))

    def test_barge_in_ignores_short_overlap_and_blocks_until_valid_quiet(self):
        gate = BargeIn()
        voice = np.full(HOP, .06, dtype=np.float32)

        def observe(tick, samples, playing=True):
            return gate.observe(AudioChunk(tick / 20, tick / 20, samples), playing, tick / 20)

        for t in range(4):
            self.assertIsNone(observe(t, ZERO, False))
        for t in range(4, 7):
            self.assertIsNone(observe(t, voice))
        for t in range(7, 15):
            self.assertIsNone(observe(t, ZERO))
        for t in range(15, 19):
            self.assertIsNone(observe(t, voice))
        self.assertEqual(observe(19, voice), 'requested')
        self.assertIsNone(gate.allow(AudioChunk(.95, .95, voice)))
        for t in range(20, 24):
            self.assertIsNone(observe(t, ZERO, False))
        self.assertIsNone(gate.observe(AudioChunk(0, 0, ZERO), False, 1.20))
        for t in range(25, 29):
            self.assertIsNone(observe(t, ZERO, False))
        self.assertTrue(gate.suspended)
        self.assertEqual(observe(29, ZERO, False), 'released')
        self.assertIsNone(gate.allow(AudioChunk(1.40, 1.45, voice)))
        self.assertIsNotNone(gate.allow(AudioChunk(1.45, 1.45, voice)))
        for t in range(30, 34):
            self.assertIsNone(observe(t, voice))
        self.assertEqual(observe(34, voice), 'requested')

    def test_barge_in_allows_two_own_playback_gaps_without_cancelling_during_them(self):
        gate = BargeIn()
        voice = np.full(HOP, .06, dtype=np.float32)
        gate.observe(AudioChunk(0, 0, ZERO), playing=False, now=0)
        for tick, playing in enumerate((True, True, True, False, False, True, True), start=1):
            stamp = tick / 20
            decision = gate.observe(AudioChunk(stamp, stamp, voice), playing, stamp)
            self.assertEqual(decision, 'requested' if tick == 7 else None)

    def test_duplicate_capture_cannot_trigger_barge_in_or_authorize_restart(self):
        gate = BargeIn()
        voice = np.full(HOP, .06, dtype=np.float32)
        gate.observe(AudioChunk(0., 0., ZERO), playing=False, now=0.)
        for now, source in zip((.05, .10, .15, .20, .25), (.05, .05, .12, .12, .12)):
            self.assertIsNone(gate.observe(AudioChunk(source, now, voice), True, now))
        for tick in range(6, 11):
            now = tick / 20
            self.assertEqual(gate.observe(AudioChunk(now, now, voice), True, now), 'requested' if tick == 10 else None)
        for now, source in zip((.55, .60, .65, .70, .75), (.55, .55, .62, .62, .62)):
            self.assertIsNone(gate.observe(AudioChunk(source, now, ZERO), False, now))
        self.assertTrue(gate.suspended)

    def test_duplex_rejects_reordered_inputs_across_cancellation(self):
        engine = Duplex(FaceWorker(FixtureFace()), hold_s=.75)
        voice = np.full(HOP, .06, dtype=np.float32)
        first = AudioChunk(.03, .05, voice)
        duplicate = AudioChunk(.03, .10, voice)
        out_of_order = AudioChunk(.02, .15, voice)
        future = AudioChunk(.20, .25, voice)
        for tick, block in enumerate((None, first, duplicate, out_of_order, future, future)):
            engine.begin_tick(block, block, cancel=tick == 2)
            engine.frame(tick * 3, time.perf_counter())
        self.assertEqual(engine.drop_input, 6)
        self.assertEqual(engine.generated_input.last_source_s, .20)
        self.assertEqual(engine.partner_input.last_source_s, .20)
        np.testing.assert_array_equal(engine.audio[engine.hold + 3], ZERO)
        np.testing.assert_array_equal(engine.audio[engine.hold + 4], ZERO)
        np.testing.assert_array_equal(engine.audio[engine.hold + 5], voice)

    def test_repeated_playback_receipt_cannot_drive_articulation(self):
        engine = Duplex(FaceWorker(FixtureFace()), hold_s=.75)
        voice = np.full(HOP, .06, dtype=np.float32)
        for tick in range(engine.hold):
            now = tick / 20
            engine.begin_tick(AudioChunk(now, now, voice), None)
            engine.frame(tick * 3, time.perf_counter())
        receipt = AudioChunk(.75, .75, voice)
        engine.begin_tick(None, None, played=receipt)
        self.assertTrue(engine.articulate)
        engine.begin_tick(None, None, played=receipt)
        self.assertEqual(engine.drop_playback, 1)
        self.assertFalse(engine.articulate)

    def face_stream_fixture(self, infer, right_pad_samples=0, reuse_silent_start=False):
        stream = StreamingFace.__new__(StreamingFace)
        stream.right_pad_samples = right_pad_samples
        stream.reuse_silent_start = reuse_silent_start
        stream.silent_start_cache = None
        stream.silent_start_hits = 0
        stream.m = SimpleNamespace(pad_left=16000, stride=8000, buffer=16000, center=30, left=15,
                                   target_offset=4000, steps=1, layers=1, latent=1, emotions=range(10),
                                   params=SimpleNamespace(input_strength=1), session=SimpleNamespace(run=infer))
        stream.a2e = stream.solver = stream.lm = None
        stream.emotion = np.zeros(10, dtype=np.float32)
        stream.identity_vec = np.zeros((1, 1))
        stream._sample_noise = lambda: np.zeros(0)
        stream._frames = lambda raw: np.pad(raw, ((0, 0), (0, len(CHANNELS) - 1)))
        stream.compute_s = stream.neural_s = stream.retarget_s = stream.noise_s = deque()
        stream.reset()
        return stream

    def test_buffered_affect_uses_each_emitted_frame_clock_and_resets(self):
        def infer(_outputs, inputs):
            keys = inputs['emotion'][0, :, 0]
            return np.pad(keys, (15, 15))[None, :, None], inputs['input_latents']

        stream = self.face_stream_fixture(infer)
        result = []
        for tick in range(23):
            controls = np.zeros((3, 10), np.float32)
            controls[:, 0] = int(tick >= 12)
            q = stream.push(ZERO, emotion_frames=controls)
            if len(q):
                np.testing.assert_array_equal(q[:, 0], stream.last_output_emotion[:, 0])
                result.extend(q[:, 0])
        np.testing.assert_array_equal(result, np.arange(len(result)) >= 36)
        self.assertGreater(len(result), 36)
        self.assertLess(len(stream.emotion_track), 60)
        stream.reset()
        self.assertIsNone(stream.emotion_track)

    def test_right_padding_is_causal_and_independent_of_chunk_size(self):
        fed = []

        def infer(_outputs, inputs):
            fed.append(inputs['window'][0].copy())
            value = inputs['window'].sum()
            return np.full((1, 60, 1), value), inputs['input_latents']

        stream = self.face_stream_fixture(infer, right_pad_samples=1600)
        audio = np.linspace(-1, 1, 16000, dtype=np.float32)
        self.assertEqual(len(stream.push(audio[:6399])), 0)
        first = stream.push(audio[6399:6400])
        self.assertEqual(len(first), 15)
        np.testing.assert_array_equal(fed[-1][8000:14400], audio[:6400])
        self.assertFalse(fed[-1][14400:].any())
        self.assertEqual(len(stream.push(audio[6400:14399])), 0)
        second = stream.push(audio[14399:14400])
        self.assertEqual(len(second), 30)
        self.assertEqual(len(stream.push(audio[14400:])), 0)
        expected = np.vstack((first, second))
        windows = np.array(fed)
        stream.reset()
        fed.clear()
        late = audio.copy()
        late[14400:] = 9
        np.testing.assert_array_equal(stream.push(late), expected)
        np.testing.assert_array_equal(fed, windows)
        self.assertLess(len(stream.audio), stream.m.buffer)

    def test_silent_start_restores_noise_and_latents_and_skips_changed_inputs(self):
        def infer(_outputs, inputs):
            state = inputs['input_latents'] + inputs['noise'][0] + inputs['emotion'].sum()
            return np.full((1, 60, 1), state.item()), state

        cache = self.face_stream_fixture(infer, right_pad_samples=1600, reuse_silent_start=True)
        plain = self.face_stream_fixture(infer, right_pad_samples=1600)
        for stream in (cache, plain):
            stream._sample_noise = lambda f=stream: f.rng.standard_normal(1, dtype=np.float32)
        audio = np.linspace(-.5, .5, 16000, dtype=np.float32)
        for seed, first_emotion, hits in ((0, 0, 0), (0, 0, 1), (0, .2, 1), (1, 0, 1), (1, 0, 2)):
            for stream in (cache, plain):
                stream.reset(seed)
                stream.emotion[0] = first_emotion
            np.testing.assert_array_equal(cache.push(audio), plain.push(audio))
            np.testing.assert_array_equal(cache.latents, plain.latents)
            self.assertEqual(cache.rng.bit_generator.state, plain.rng.bit_generator.state)
            self.assertEqual(cache.silent_start_hits, hits)

    def test_finished_affect_from_retired_epoch_cannot_change_new_animation(self):
        model = SimpleNamespace(rate=16000, emotions=EM.A2E_EMOTIONS, buffer_len=HOP)
        worker = FaceWorker(FixtureFace(), a2e=model)
        result = Future()
        result.set_result(np.ones(len(model.emotions), np.float32))
        worker.pending = result, 0, 10
        worker._run((1, 37, 22, ZERO, None, False))
        self.assertIsNone(worker.pending)
        self.assertFalse(np.any(worker.face.last_output_emotion))
        self.assertEqual(worker.profile['affect_events'][-1][-1], 'stale')

    def test_calibrated_echo_uses_past_playback_and_preserves_overlap(self):
        rate = 16000
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / 'echo.json'
            config.write_text(json.dumps({'sample_rate': rate, 'echo_taps': [{'delay_samples': 53, 'gain': .25}]}))
            echo = PlaybackEcho(config, rate, HOP)
        signal = np.random.default_rng(0).uniform(-.4, .4, 3 * HOP).astype(np.float32)
        independent = np.linspace(-.15, .15, HOP, dtype=np.float32)
        mixture = independent + .25 * signal[HOP - 53:2 * HOP - 53]
        echo.record(0, signal[:HOP])
        np.testing.assert_array_equal(echo.remove(mixture, HOP / rate), mixture)
        echo.record(HOP / rate, signal[HOP:2 * HOP])
        np.testing.assert_allclose(echo.remove(mixture, HOP / rate), independent, atol=2e-8)
        np.testing.assert_array_equal(echo.remove(ZERO, HOP / rate), ZERO)
        echo.record(3 * HOP / rate, signal[2 * HOP:])
        np.testing.assert_array_equal(echo.remove(mixture, 3 * HOP / rate), mixture)
        self.assertEqual(echo.stats, {'corrected_blocks': 1, 'missing_reference_blocks': 2,
                                      'energy_rejected_blocks': 1})

    def test_worker_publishes_targets_before_prefetching_noise(self):
        started, release = Event(), Event()

        class SlowPrefetchFace(FixtureFace):
            def prefetch_noise(self):
                started.set()
                release.wait(2)

        worker = FaceWorker(SlowPrefetchFace(), paced=True, prefetch_noise=True)
        try:
            self.assertTrue(worker.submit((0, 18, 0, ZERO, None, False)))
            self.assertTrue(started.wait(1))
            epoch, first, frames, _ = worker.results.get_nowait()
            self.assertEqual((epoch, first, len(frames)), (0, 54, 3))
        finally:
            release.set()
            worker.close()

    def test_speech_bridge_bounds_handoff_and_retires_cancelled_epochs(self):
        bridge = SpeechBridge(capacity=1)
        bridge.origin = time.perf_counter() - 1
        robot = np.full(HOP, .1, dtype=np.float32)
        partner = AudioChunk(0., 0., ZERO)
        self.assertTrue(bridge.publish(0, robot, .1))
        self.assertFalse(bridge.publish(0, robot, .2))
        admitted = bridge.exchange(SpeechInput(0, 0, partner, False), bridge.now())
        robot.fill(.2)
        np.testing.assert_allclose(admitted.samples, .1)
        self.assertEqual(admitted.source_s, .1)
        self.assertLessEqual(admitted.arrival_s, bridge.now())
        bridge.exchange(SpeechInput(1, 0, partner, False), bridge.now())
        self.assertEqual(bridge.receive(.01).tick, 1)
        self.assertTrue(bridge.publish(0, robot, .25))
        bridge.request_cancel()
        self.assertFalse(bridge.publish(0, robot, .3))
        self.assertTrue(bridge.callback_cancel())
        self.assertFalse(bridge.callback_cancel())
        self.assertIsNone(bridge.exchange(SpeechInput(2, 1, partner, True), bridge.now()))
        self.assertTrue(bridge.receive(.01).cancelled)
        self.assertFalse(bridge.publish(0, robot, .4))
        self.assertTrue(bridge.publish(1, robot, .5))
        resumed = bridge.exchange(SpeechInput(3, 1, partner, False), bridge.now())
        np.testing.assert_allclose(resumed.samples, .2)
        self.assertFalse(bridge.publish(1, robot, .49))
        bridge.close()
        self.assertIsNone(bridge.receive(.01))
        self.assertEqual(bridge.stats['input_overflows'], 1)
        self.assertEqual(bridge.stats['output_overflows'], 1)
        self.assertEqual(bridge.stats['retired_outputs'], 1)

    def test_affect_animation_uses_release_channel_order(self):
        class AffectFixture:
            rate = 16000
            emotions = tuple(reversed(EM.A2E_EMOTIONS))
            input_name = 'audio'

            def run(self, _names, _inputs):
                values = np.zeros((1, len(self.emotions)), dtype=np.float32)
                values[0, self.emotions.index('happy')] = 4
                return [values]

        model = AffectFixture()
        model.session = model
        worker = FaceWorker(FixtureFace(), a2e=model,
                            calibration=EM.Calibration(np.zeros(len(model.emotions), dtype=np.float32), 1.0, 0.5))
        weights = worker._infer_affect(ZERO, .6)
        self.assertEqual(weights.argmax(), EM.A2E_EMOTIONS.index('happy'))
        self.assertEqual(np.count_nonzero(weights), 1)
        raw = FaceWorker(FixtureFace(), a2e=model)._infer_affect(ZERO, .6)
        self.assertGreater(np.count_nonzero(raw), 1)
        self.assertEqual(raw[EM.A2E_EMOTIONS.index('neutral')], 0)

    def test_cancel_drops_future_driving_audio_and_preserves_partner(self):
        worker = FaceWorker(FixtureFace())
        duplex = Duplex(worker, hold_s=0.75, profile='fixed-eyes')
        robot = np.ones(HOP, np.float32) * 0.1
        jaw = CHANNELS.index('jaw_open')
        frames, states = [], []
        now_wall = time.perf_counter()
        for i in range(40):
            sec = i / 20
            block = AudioChunk(sec, sec, robot if i < 6 or i >= 18 else ZERO)
            # Future timestamp injection should be rejected at tick 2.
            mic = AudioChunk(sec, sec + (0.2 if i == 2 else 0), robot if i >= 12 else ZERO)
            sound, phase = duplex.begin_tick(block, mic, cancel=i in (16, 17))
            states.append(phase)
            frames.extend((np.any(sound), duplex.frame(k, now_wall)[0][jaw]) for k in range(i * 3, (i + 1) * 3))
        commands = np.asarray(frames)
        self.assertTrue((commands[:15 * 3] == 0).all())
        self.assertIn('overlap', states)
        self.assertEqual(states[16:18], ['interrupted', 'interrupted'])
        self.assertEqual(states[18], 'listening')
        self.assertFalse(commands[16 * 3:33 * 3, 0].any())
        self.assertTrue(commands[33 * 3:, 0].any())
        self.assertLessEqual(np.abs(np.diff(commands[:, 1])).max() * FPS, 3.00000001)
        self.assertEqual(duplex.drop_input, 1)
        self.assertGreater(duplex.cancelled_blocks, 0)

    def test_cancel_clears_dialogue_intent_and_accepts_same_tick_replacement(self):
        worker = FaceWorker(FixtureFace())
        engine = Duplex(worker, hold_s=0.75)
        tone = np.full(HOP, 0.1, dtype=np.float32)
        clock = time.perf_counter()
        engine.begin_tick(None, AudioChunk(0., 0., ZERO))
        engine.frame(0, clock)
        for tick, (cancel, label, expected) in enumerate((
                (False, 'happy', 'happy'), (True, None, None),
                (True, 'sad', 'sad'), (False, None, 'sad')), start=1):
            now = tick / 20
            audio = AudioChunk(now, now, tone)
            engine.begin_tick(audio, audio, cancel, label)
            engine.frame(tick * 3, clock)
            self.assertEqual(worker.policy.dialogue, expected)
            self.assertEqual(bool(np.any(worker.profile['animation_controls'][-1]['weights'])), expected is not None)
            self.assertTrue(engine.partner_active)

    def test_callback_cancels_while_controller_is_frames_behind(self):
        output = PlaybackTransport(capacity=18)
        duplex = Duplex(FaceWorker(FixtureFace()), hold_s=0.75, transport=output)
        tone = np.full(HOP, 0.1, dtype=np.float32)
        now_wall = time.perf_counter()

        def control(tick, acknowledged, cancelled):
            now = tick / 20
            block = AudioChunk(now, now, tone)
            played = AudioChunk(now, now, acknowledged)
            sound, phase = duplex.begin_tick(block, None, cancelled, played=played)
            for k in range(tick * 3, tick * 3 + 3):
                duplex.frame(k, now_wall)
            return sound, phase

        for tick in range(15):
            control(tick, output.take(tick, False), False)
        pre = output.take(15, False)
        canceled = output.take(16, True)  # callback has raced ahead of control tick 15
        self.assertTrue(np.any(pre))
        self.assertFalse(np.any(canceled))
        sound, phase = control(15, pre, False)
        self.assertTrue(np.array_equal(tone, sound))
        self.assertEqual(phase, 'speaking')
        self.assertEqual(duplex.epoch, 0)
        self.assertEqual(duplex.transport_rejected, 1)
        self.assertEqual(control(16, canceled, True)[1], 'interrupted')
        self.assertEqual(duplex.epoch, 1)
        for tick in range(17,31):
            self.assertFalse(np.any(control(tick, output.take(tick, False), False)[0]))
        self.assertTrue(np.any(control(31, output.take(31, False), False)[0]))
        self.assertEqual(duplex.playback_mismatch, 0)
