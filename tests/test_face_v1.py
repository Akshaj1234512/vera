from dataclasses import replace
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
import torch

from dyaplex import config as C, layout
from dyaplex.codec import FaceCodecDecoder, FaceCodecEncoder, PartCodec
from dyaplex.generate import Session
from dyaplex.infer import face_partner_indices
from dyaplex.live_face import Presentation, render_presentation
from dyaplex.partner_face import SCHEMA, LivePartnerFace
from dyaplex.pcm_resample import causal_resample
from dyaplex.speech import Streams, conversation_states
from dyaplex.tower import MotionTower
from speech_ai.embodiment import CHANNELS
from speech_ai.face_clock import FaceSink


class FaceV1(unittest.TestCase):
    def test_partner_delay_uses_only_past_and_holds_validity_fixed(self):
        valid = np.asarray([True, False, True, True, True, False])
        aligned = face_partner_indices(valid, 0, 6, 'matched', 2)
        delayed = face_partner_indices(valid, 0, 6, 'delayed', 2)
        np.testing.assert_array_equal(aligned, [-1, -1, 2, -1, 4, -1])
        np.testing.assert_array_equal(delayed, [-1, -1, 0, -1, 2, -1])
        np.testing.assert_array_equal(aligned >= 0, delayed >= 0)
        with self.assertRaisesRegex(ValueError, 'positive delay'):
            face_partner_indices(valid, 0, 6, 'delayed')
        with self.assertRaisesRegex(ValueError, 'validity grid'):
            face_partner_indices(valid, -1, 6, 'delayed', 2)

    def test_streaming_face_encoder_preserves_token_grid_and_failed_chunk(self):
        torch.manual_seed(74)
        codec = PartCodec('face', replace(C.CodecConfig(), width=16, code_dim=8, nb_code=24)).eval()
        for stage in codec.quantizer.layers:
            stage.codebook.normal_()
        frames = torch.randn(1, 60, codec.input_dim)
        stream = FaceCodecEncoder(codec)
        x = stream.push(frames[:, :4])
        with self.assertRaisesRegex(ValueError, 'even'):
            stream.push(frames[:, 4:5])
        result = torch.cat((x, stream.push(frames[:, 4:14]), stream.push(frames[:, 14:])), 1)
        torch.testing.assert_close(result, codec.encode(frames), rtol=0, atol=0)
        stream.reset()
        torch.testing.assert_close(stream.push(frames[:, :4]), x, rtol=0, atol=0)

    def test_live_partner_socket_admits_once_and_masks_stale_and_invalid_pairs(self):
        codec = PartCodec('face', replace(C.CodecConfig(), width=8, code_dim=8, depth=1)).eval()
        norm = {'mean': np.zeros(codec.input_dim, np.float32), 'std': np.ones(codec.input_dim, np.float32)}
        origin = time.perf_counter() - 10
        with TemporaryDirectory() as work:
            path = Path(work) / 'face.sock'
            with LivePartnerFace(path, codec, norm) as obs, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as tx:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

                def send(i, sec, valid=(True, True), padding=0):
                    features = [0] * codec.input_dim
                    features[-1] = padding
                    tx.sendto(json.dumps({'schema': SCHEMA, 'sequence': i, 'capture_end_perf_s': origin + sec,
                                          'frames': [features] * 2, 'valid': list(valid)}).encode(), str(path))

                tx.sendto(b'bad JSON', str(path))
                send(0, .08, padding=1)
                send(0, .08)
                self.assertFalse(obs.poll(.04, origin))
                cue = obs.poll(.081, origin)
                self.assertAlmostEqual(cue['partner_source_s'], .08)
                self.assertTrue(layout.in_band(cue['partner_codes'][None], layout.FACE))
                send(0, .08)
                send(1, .16, (True, False))
                self.assertFalse(obs.poll(.161, origin))
                send(2, .24)
                self.assertFalse(obs.poll(.42, origin))
                send(3, .44)
                self.assertTrue(obs.poll(.45, origin))
                self.assertFalse(obs.poll(.46, origin))
                self.assertEqual(obs.stats['invalid_packets'], 2)
                for key in ('out_of_order', 'expired', 'invalid_face_pairs', 'encoder_resets'):
                    self.assertEqual(obs.stats[key], 1, key)
            self.assertFalse(path.exists())

    def test_streaming_face_codec_preserves_chunks_prefix_and_reset(self):
        torch.manual_seed(24)
        cfg = replace(C.CodecConfig(), width=16, code_dim=8, depth=2, nb_code=32)
        codec = PartCodec('face', cfg).eval()
        for stage in codec.quantizer.layers:
            stage.codebook.normal_()
        codes = torch.randint(cfg.nb_code, (2, 12, codec.num_quantizers))
        stream = FaceCodecDecoder(codec)
        base = codec.decode(codes)
        prefix = stream.push(codes[:, :3])
        altered = torch.cat((codes[:, :3], (codes[:, 3:] + 1) % cfg.nb_code), dim=1)
        torch.testing.assert_close(prefix, codec.decode(altered)[:, :6], atol=1e-6, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, 'Reset'):
            stream.push(codes[:1, 3:4])
        memory = sum(x.numel() for x in stream.history.values())
        actual = torch.cat((prefix, stream.push(codes[:, 3:4]), stream.push(codes[:, 4:])), dim=1)
        torch.testing.assert_close(actual, base, atol=1e-6, rtol=1e-6)
        self.assertEqual(memory, sum(x.numel() for x in stream.history.values()))
        stream.reset()
        torch.testing.assert_close(stream.push(codes[:1, :, :2]), codec.decode(codes[:1, :, :2]), atol=1e-6, rtol=1e-6)

    def test_pcm_resampling_preserves_an_aligned_prefix_and_keeps_delay(self):
        rng = np.random.default_rng(0)
        pcm = rng.standard_normal((1, 2560), dtype=np.float32)
        first = causal_resample(pcm[:, :1280], 16000, 24000)
        full = causal_resample(pcm, 16000, 24000)
        self.assertEqual(first.shape, (1, 1920))
        self.assertEqual(full.shape, (1, 3840))
        np.testing.assert_array_equal(first, full[:, :1920])
        self.assertIs(causal_resample(pcm, 24000, 24000), pcm)
        impulse = np.zeros_like(pcm)
        impulse[0, 1280] = 1
        result = causal_resample(impulse, 16000, 24000)[0]
        self.assertTrue((result[:1920] == 0).all())
        self.assertEqual(np.argmax(np.abs(result)), 1935)

    def test_causal_speech_offsets_keep_prompt_tail_and_reject_future(self):
        streams = Streams(np.zeros((17, 9), dtype=int), prompt_frames=3)
        hidden = torch.arange(9).view(1, 9, 1)
        torch.testing.assert_close(conversation_states(hidden, streams, -1), hidden[:, 2:8])
        torch.testing.assert_close(conversation_states(hidden, streams, 0), hidden[:, 3:9])
        with self.assertRaisesRegex(ValueError, 'unavailable frames'):
            conversation_states(torch.cat((hidden, hidden), dim=1), streams, 1)

    def test_flatten_band_masks_and_cached_causal_rollout(self):
        rng = np.random.default_rng(0)
        cfg = replace(C.FACE_FIXTURE['tower'], window_tokens=40)
        torch.manual_seed(0)
        model = MotionTower(cfg).eval()
        a, b = (rng.integers(3072, 4096, (9, 4)) for _ in range(2))
        seq = layout.interleave(a, b, layout.FACE)
        self.assertEqual(len(seq), 90)
        np.testing.assert_array_equal(layout.deinterleave(seq, layout.FACE)[1], b)
        labels, bands = layout.targets(seq, 'all', 'B', layout.FACE)
        self.assertEqual((labels >= 0).sum(), 36)
        self.assertTrue((bands[labels >= 0] == 3).all())
        speech = [torch.randn(1, len(a), cfg.speech_dim) for _ in range(cfg.layers)]
        static = Session(model, speech, C.SampleConfig(), seed=0, record_logits=True)
        incremental = Session(model, [], C.SampleConfig(), seed=0, record_logits=True)
        for f, row in enumerate(a):
            incremental.append_speech(torch.stack([h[0,f] for h in speech]))
            expected = static.step_frame(row)[1]
            actual = incremental.step_frame(row)[1]
            np.testing.assert_array_equal(actual, expected)
            self.assertLessEqual(incremental.caches[0]['k'].size(2), cfg.window_tokens)
            self.assertLessEqual(len(incremental.projected), 5)
        for got, expected in zip(incremental.log, static.log):
            torch.testing.assert_close(got['logits'], expected['logits'])

    def test_no_partner_masks_codes_at_multiple_layers(self):
        cfg = C.FACE_FIXTURE['tower']
        model = MotionTower(cfg).eval().ablate('no_partner')
        a, b = np.full((3,4), 3100), np.full((3,4), 3200)
        speech = [torch.zeros(1, 3, cfg.speech_dim) for _ in range(cfg.layers)]
        x = Session(model, speech, C.SampleConfig(), seed=0)
        y = Session(model, speech, C.SampleConfig(), seed=0)
        for f in range(len(a)):
            np.testing.assert_array_equal(x.step_frame(a[f])[1], y.step_frame(None, partner_missing=True)[1])
        self.assertTrue(layout.in_band(b, layout.FACE))

    def test_combined_control_masks_partner_across_agent_logits_and_rollout(self):
        cfg = C.FACE_PILOT['tower']
        model = MotionTower(cfg).eval().ablate('no_cross_attn_no_partner')
        self.assertFalse(model.requires_speech)
        self.assertTrue(all(not block.self_attn.partner_visible for block in model.blocks))
        spec = layout.FACE
        rng = np.random.default_rng(0)
        a, a_other, own = (rng.integers(3072, 4096, size=(7, spec.codes)) for _ in range(3))
        pos = torch.arange(len(own) * spec.step)
        own_positions = pos % spec.step >= spec.codes + 1
        samples = [torch.from_numpy(layout.interleave(partner, own, spec))[None] for partner in (a, a_other)]
        x, y = [model(tokens, pos, pos // spec.step, None, None) for tokens in samples]
        for matched, different in zip(x, y):
            torch.testing.assert_close(matched[:, own_positions], different[:, own_positions], atol=0, rtol=0)
        recorded = Session(model, [], C.SampleConfig(), seed=0)
        absent = Session(model, [], C.SampleConfig(), seed=0)
        for row in a:
            np.testing.assert_array_equal(recorded.step_frame(row)[1], absent.step_frame(None, partner_missing=True)[1])

    def test_speech_blind_matches_supplied_states_and_conditioned_model_requires_states(self):
        cfg = C.FACE_FIXTURE['tower']
        model = MotionTower(cfg).eval()
        a = np.full((3, 4), 3100)
        tokens = torch.from_numpy(layout.interleave(a, a, layout.FACE))[None]
        pos = torch.arange(tokens.shape[1])
        with self.assertRaisesRegex(ValueError, 'requires available speech states'):
            model(tokens, pos, pos // layout.FACE.step, None, None)
        model.ablate('no_cross_attn')
        states = [torch.randn(1, len(a), cfg.speech_dim) for _ in range(cfg.layers)]
        expected = model(tokens, pos, pos // layout.FACE.step, model.project_speech(states, torch.arange(len(a))),
                         torch.arange(len(a)))
        actual = model(tokens, pos, pos // layout.FACE.step, None, None)
        for x, y in zip(expected, actual):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        blind = Session(model, [], C.SampleConfig(), seed=0)
        provided = Session(model, states, C.SampleConfig(), seed=0)
        for frame in a:
            np.testing.assert_array_equal(blind.step_frame(frame)[1], provided.step_frame(frame)[1])

    def test_cancellation_cuts_playing_block_and_drops_queued_audio_and_face(self):
        sink = FaceSink()
        jaw = CHANNELS.index('jaw_open')
        q = np.zeros((2, len(CHANNELS)))
        q[:, jaw] = 0.2
        pcm = np.ones(80, dtype=np.float32)
        blocks = [Presentation(0, 0, .04, .04, pcm, q), Presentation(1, 0, .12, .07, 2 * pcm, q),
                  Presentation(2, 1, .24, .24, 3 * pcm, q)]
        audio, ticks, commands, _, admission, intervals, _ = render_presentation(blocks, {0: .097}, sink, 1000, 80, .36)
        self.assertEqual(intervals, {0: (.04, .097), 2: (.24, .32)})
        np.testing.assert_array_equal(audio[40:97], 1)
        np.testing.assert_array_equal(audio[97:240], 0)
        np.testing.assert_array_equal(audio[240:320], 3)
        self.assertEqual(admission, [-1, 0, -1, -1, -1, 2, 2, -1])
        self.assertGreater(commands[ticks.tolist().index(.05), jaw], 0)
        self.assertEqual(commands[ticks.tolist().index(.1), jaw], 0)

    def test_presentation_gates_quiet_robot_articulation_and_keeps_expression(self):
        jaw, corner, brow = [CHANNELS.index(x) for x in ('jaw_open', 'mouth_left_corner', 'left_brow_raise')]
        targets = np.zeros((2, len(CHANNELS)))
        targets[:, [jaw, corner, brow]] = [.1, .001, .001]
        pcm = np.repeat(np.array([.001, .05], dtype=np.float32), 40)
        blocks = [Presentation(0, 0, .05, .04, pcm, targets), Presentation(1, 1, .15, .15, pcm, targets)]
        audio, ticks, q, _, _, _, active = render_presentation(blocks, {0: .12}, FaceSink(), 1000, 80, .24)
        self.assertEqual(active, [False, False, True, False, True])
        self.assertAlmostEqual(q[1, jaw], 0)
        self.assertAlmostEqual(q[3, jaw], 0)
        self.assertGreater(q[2, jaw], 0)
        self.assertGreater(q[4, jaw], 0)
        np.testing.assert_array_equal(q[1:, [corner, brow]], np.tile([.001, .001], (len(ticks) - 1, 1)))
        np.testing.assert_array_equal(audio[50:120], pcm[:70])
        np.testing.assert_array_equal(audio[120:150], 0)
        np.testing.assert_array_equal(audio[150:230], pcm)
