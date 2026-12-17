"""Offline behavior and finite-domain tests; no model or quantum data is loaded."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from entropy_source import (BitPool, PoolExhausted, SystemRandomSource,
                            finite_probabilities, sample_indices)
from hf_adapter import ExternalSamplingProcessor


def bits_for_words(words, width):
    """Encode fixtures using Python's byte conversion, independently of the pool."""
    data = b"".join(int(word).to_bytes(width // 8, "big") for word in words)
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")


class BitPoolTests(unittest.TestCase):
    def test_words_are_read_most_significant_bit_first(self):
        fixtures = (
            (16, bytes.fromhex("80 01 12 34 00 01"), [0x8001, 0x1234, 1]),
            (32, bytes.fromhex("80 00 00 01 12 34 56 78 00 00 00 01"),
             [0x80000001, 0x12345678, 1]),
        )
        for width, data, expected in fixtures:
            with self.subTest(width=width):
                bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
                pool = BitPool(bits, width=width)
                np.testing.assert_array_equal(pool.take_uint(3), expected)
                self.assertEqual(pool.draws, expected)
                self.assertEqual(pool.state()["consumed_bits"], 3 * width)

    def test_midpoints_are_exact_and_exclude_both_endpoints(self):
        for width in (16, 32):
            with self.subTest(width=width):
                size = 1 << width
                words = [0, 1, size - 2, size - 1]
                pool = BitPool(bits_for_words(words, width), width=width)
                actual = pool.uniform(4)
                expected = np.array([
                    2.0 ** (-width - 1),
                    3 * 2.0 ** (-width - 1),
                    1 - 3 * 2.0 ** (-width - 1),
                    1 - 2.0 ** (-width - 1),
                ])
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.dtype, np.dtype(np.float64))
                self.assertTrue(np.all((actual > 0) & (actual < 1)))
                self.assertEqual(pool.draws, words)

    def test_exhaustion_is_atomic_and_never_wraps_or_falls_back(self):
        for width in (16, 32):
            with self.subTest(width=width):
                bits = np.r_[bits_for_words([0x1234, 0xABCD], width), [1, 0, 1]]
                pool = BitPool(bits, width=width)
                np.testing.assert_array_equal(pool.take_uint(), [0x1234])
                before = pool.state()
                draws_before = list(pool.draws)
                with patch("entropy_source.os.urandom",
                           side_effect=AssertionError("unexpected entropy fallback")) as os_rng:
                    for read in (pool.take_uint, pool.uniform):
                        with self.assertRaises(PoolExhausted):
                            read(2)
                        self.assertEqual(pool.state(), before)
                        self.assertEqual(pool.draws, draws_before)
                    np.testing.assert_array_equal(pool.take_uint(), [0xABCD])
                    exhausted = pool.state()
                    for read in (pool.take_uint, pool.uniform, pool.uniform):
                        with self.assertRaises(PoolExhausted):
                            read()
                        self.assertEqual(pool.state(), exhausted)
                        self.assertEqual(pool.draws, [0x1234, 0xABCD])
                    os_rng.assert_not_called()
                self.assertEqual(exhausted["remaining_bits"], 3)
                self.assertEqual(exhausted["remaining_draws"], 0)

    def test_ledger_matches_consumption_and_owns_immutable_input(self):
        for width in (16, 32):
            with self.subTest(width=width):
                words = [1, 0x4321, (1 << width) - 1]
                bits = np.r_[bits_for_words(words, width), [1, 0, 1]].astype(np.uint8)
                digest = hashlib.sha256(bits.tobytes()).hexdigest()
                pool = BitPool(bits, width=width, name="test pool")
                before = pool.state()
                expected = {
                    "name": "test pool", "width": width,
                    "capacity_bits": 3 * width + 3, "consumed_bits": 0,
                    "remaining_bits": 3 * width + 3, "remaining_draws": 3,
                    "tail_bits": 3, "draws": 0,
                    "binary_content_sha256": digest,
                }
                self.assertEqual({key: before[key] for key in expected}, expected)
                bits[:] = 0
                with self.assertRaises(ValueError):
                    pool.bits[0] = 1
                np.testing.assert_array_equal(pool.take_uint(2), words[:2])
                np.testing.assert_array_equal(pool.uniform(), [1 - 2.0 ** (-width - 1)])
                self.assertEqual(pool.draws, words)
                expected.update(consumed_bits=3 * width, remaining_bits=3,
                                remaining_draws=0, draws=3)
                after = pool.state()
                self.assertEqual({key: after[key] for key in expected}, expected)
                self.assertEqual(before["consumed_bits"], 0)
                self.assertEqual(before["draws"], 0)

    def test_nonbinary_or_nondimensional_bits_are_rejected(self):
        invalid = ([0, 2], [-1, 1], [0, 0.5, 1], [np.nan], [np.inf],
                   [[0, 1]], np.zeros((1, 1, 1)), 0, None, ["0", "1"])
        for bits in invalid:
            with self.subTest(bits=repr(bits)):
                with self.assertRaises(ValueError):
                    BitPool(bits, width=16)


class RandomSourceContractTests(unittest.TestCase):
    def test_unsupported_widths_are_rejected_at_the_api_boundary(self):
        # A numerically equal float is still not a usable bit width: shifts and
        # reshapes need an integer. Reject it here, before any entropy is read.
        invalid = (-1, 0, 1, 8, 15, 24, 64, True, "16", None, 16.5, 16.0, 32.0)
        constructors = (
            ("BitPool", lambda width: BitPool([], width=width)),
            ("SystemRandomSource", lambda width: SystemRandomSource(width=width)),
            ("finite_probabilities", lambda width: finite_probabilities([1], width)),
        )
        for name, constructor in constructors:
            for width in invalid:
                with self.subTest(api=name, width=repr(width)):
                    with self.assertRaises(ValueError):
                        constructor(width)

    def test_invalid_draw_counts_do_not_consume_entropy(self):
        sources = (
            BitPool(bits_for_words([0x1234], 16), width=16),
            SystemRandomSource(width=16),
        )
        with patch("entropy_source.os.urandom") as os_rng:
            for source in sources:
                for read in (source.take_uint, source.uniform):
                    for count in (-1, 1.5, "1", None):
                        with self.subTest(source=source.name, read=read.__name__, count=count):
                            before = source.state()
                            with self.assertRaises(ValueError):
                                read(count)
                            self.assertEqual(source.state(), before)
                            self.assertEqual(source.draws, [])
            os_rng.assert_not_called()

    def test_zero_draws_leave_ledgers_unchanged_even_for_empty_pool(self):
        with patch("entropy_source.os.urandom", return_value=b"") as os_rng:
            for source in (BitPool([], width=32), SystemRandomSource(width=32)):
                for read in (source.take_uint, source.uniform):
                    with self.subTest(source=source.name, read=read.__name__):
                        before = source.state()
                        self.assertEqual(read(0).shape, (0,))
                        self.assertEqual(source.state(), before)
                        self.assertEqual(source.draws, [])
            self.assertTrue(all(args == call(0) for args in os_rng.call_args_list))

    def test_system_random_bytes_and_ledger_support_exact_replay(self):
        for width, words in ((16, [0x0102, 0xFE80, 0xFFFF]),
                             (32, [0x01020304, 0xFEDCBA98, 0xFFFFFFFF])):
            with self.subTest(width=width):
                chunks = [b"".join(word.to_bytes(width // 8, "big") for word in words[:2]),
                          words[2].to_bytes(width // 8, "big")]
                source = SystemRandomSource(width=width)
                before = source.state()
                with patch("entropy_source.os.urandom", side_effect=chunks) as os_rng:
                    integers = source.take_uint(2)
                    uniform = source.uniform()
                self.assertEqual(os_rng.call_args_list, [call(2 * width // 8), call(width // 8)])
                np.testing.assert_array_equal(integers, words[:2])
                np.testing.assert_array_equal(uniform, [1 - 2.0 ** (-width - 1)])
                self.assertEqual(source.draws, words)
                expected = {"name": "CSPRNG", "width": width, "draws": 3,
                            "consumed_bits": 3 * width}
                after = source.state()
                self.assertEqual({key: after[key] for key in expected}, expected)
                expected.update(draws=0, consumed_bits=0)
                self.assertEqual({key: before[key] for key in expected}, expected)
                replay = BitPool(bits_for_words(source.draws, width), width=width)
                np.testing.assert_array_equal(replay.take_uint(2), integers)
                np.testing.assert_array_equal(replay.uniform(), uniform)


class FiniteSamplerTests(unittest.TestCase):
    def test_all_16_bit_values_match_finite_probabilities_and_known_counts(self):
        size = 1 << 16
        pool = BitPool(bits_for_words(range(size), 16), width=16)
        uniforms = pool.uniform(size)
        np.testing.assert_array_equal(pool.draws, np.arange(size))
        self.assertEqual(pool.state()["consumed_bits"], size * 16)
        self.assertEqual(pool.state()["remaining_bits"], 0)
        half_step = 1 / (2 * size)
        # These counts follow interval membership, including exact midpoint
        # ties going right. They do not use the implementation's threshold formula.
        cases = (
            ("point mass with zero edges", [0, 1, 0], [0, size, 0]),
            ("dyadic with interior zeros", [0, 0.25, 0, 0.5, 0.25, 0],
             [0, size // 4, 0, size // 2, size // 4, 0]),
            ("first two midpoint ties", [half_step, 2 * half_step, 0, 1 - 3 * half_step, 0],
             [0, 1, 0, size - 1, 0]),
            ("last midpoint tie", [0, 1 - half_step, 0, half_step], [0, size - 1, 0, 1]),
            ("unnormalized non-dyadic weights", [1, 2, 0, 4], [9362, 18725, 0, 37449]),
        )
        for name, probabilities, expected_counts in cases:
            with self.subTest(distribution=name):
                selected = sample_indices(probabilities, uniforms)
                counts = np.bincount(selected, minlength=len(probabilities))
                np.testing.assert_array_equal(counts, expected_counts)
                target = finite_probabilities(probabilities, width=16)
                np.testing.assert_array_equal(counts / size, target)
                self.assertEqual(float(target.sum()), 1.0)
                self.assertTrue(np.all(target >= 0))

    def test_cdf_ties_go_right_and_zero_probability_tokens_are_never_selected(self):
        uniforms = [0, np.nextafter(0.25, 0), 0.25,
                    np.nextafter(0.25, 1), np.nextafter(1.0, 0)]
        for weights in ([0, 0.25, 0, 0.75, 0], [0, 1, 0, 3, 0]):
            with self.subTest(weights=weights):
                np.testing.assert_array_equal(sample_indices(weights, uniforms), [1, 1, 3, 3, 3])

    def test_invalid_probability_distributions_are_rejected(self):
        invalid = ([], [0, 0], [-0.1, 1.1], [np.nan, 1], [np.inf, 1], [[0.5, 0.5]], 1)
        for probabilities in invalid:
            with self.subTest(probabilities=repr(probabilities)):
                with self.assertRaises(ValueError):
                    sample_indices(probabilities, [0.5])
                with self.assertRaises(ValueError):
                    finite_probabilities(probabilities, width=16)

    def test_uniforms_outside_half_open_unit_interval_are_rejected(self):
        for uniform in (-0.1, 1, np.nextafter(1.0, np.inf), np.nan, np.inf, -np.inf):
            with self.subTest(uniform=uniform):
                with self.assertRaises(ValueError):
                    sample_indices([0.5, 0.5], [0.2, uniform])


class ExternalSamplingProcessorTests(unittest.TestCase):
    def test_temperature_top_p_and_vocabulary_order_determine_the_selected_token(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                # Temperature 2 gives weights [1, 0, 4, 2, 0, 3]. Top-p 0.8
                # retains IDs [2, 3, 5], with probabilities [4/9, 2/9, 3/9].
                scores = 2 * torch.tensor([[1, 0, 4, 2, 0, 3]], dtype=dtype).log()
                original = scores.clone()
                source = BitPool(bits_for_words([0, 32768, 65535], 16), width=16)
                processor = ExternalSamplingProcessor(source, temperature=2, top_p=0.8)
                input_ids = torch.tensor([[1, 2]], dtype=torch.long)
                for token, probability, is_top in ((2, 4 / 9, True), (3, 2 / 9, False),
                                                   (5, 3 / 9, False)):
                    output = processor(input_ids, scores)
                    self.assertEqual(output.shape, scores.shape)
                    self.assertEqual(output.dtype, scores.dtype)
                    self.assertEqual(output.device, scores.device)
                    np.testing.assert_array_equal(torch.where(torch.isfinite(output[0]))[0].numpy(), [token])
                    self.assertEqual(output[0, token].item(), 0.0)
                    self.assertTrue(torch.isneginf(output[0, torch.arange(scores.shape[1]) != token]).all())
                    self.assertEqual(torch.argmax(output, dim=-1).item(), token)
                    event = processor.trace[-1]
                    self.assertEqual(event["token"], token)
                    self.assertAlmostEqual(event["probability"], probability, places=7)
                    self.assertEqual(event["top_token"], is_top)
                    self.assertEqual(event["candidates"], 3)
                torch.testing.assert_close(scores, original, rtol=0, atol=0)
                self.assertEqual(len(processor.trace), 3)
                self.assertEqual(source.draws, [0, 32768, 65535])
                self.assertEqual(source.state()["consumed_bits"], 48)
                self.assertGreaterEqual(processor.seconds, 0)

    def test_exact_cdf_boundary_selects_the_next_vocabulary_token(self):
        source = Mock()
        source.uniform.return_value = np.array([0.5])
        processor = ExternalSamplingProcessor(source, top_p=1.0)
        scores = torch.tensor([[-float("inf"), 0, -float("inf"), 0]], dtype=torch.float64)
        output = processor(torch.tensor([[0]]), scores)
        self.assertEqual(torch.argmax(output, dim=-1).item(), 3)
        self.assertEqual(processor.trace[0]["probability"], 0.5)
        source.uniform.assert_called_once_with()

    def test_only_one_sequence_and_two_dimensional_logits_are_accepted(self):
        for shape in ((2, 4), (0, 4), (4,), (1, 2, 4)):
            with self.subTest(shape=shape):
                source = Mock()
                source.uniform.side_effect = AssertionError("invalid batch consumed entropy")
                processor = ExternalSamplingProcessor(source)
                batch_size = shape[0] if len(shape) == 2 else 1
                with self.assertRaises(ValueError):
                    processor(torch.zeros((batch_size, 1), dtype=torch.long), torch.zeros(shape))
                source.uniform.assert_not_called()
                self.assertEqual(processor.trace, [])

    def test_invalid_or_empty_logits_fail_before_consuming_entropy(self):
        for logits in ([-np.inf, -np.inf], [np.nan, 0], [np.inf, 0], []):
            with self.subTest(logits=logits):
                source = BitPool(bits_for_words([0x1234], 16), width=16)
                before = source.state()
                processor = ExternalSamplingProcessor(source, top_p=1.0)
                with self.assertRaises(ValueError):
                    processor(torch.tensor([[0]]), torch.tensor([logits], dtype=torch.float64))
                self.assertEqual(source.state(), before)
                self.assertEqual(source.draws, [])
                self.assertEqual(processor.trace, [])

    def test_exhausted_source_aborts_without_another_token_or_fallback(self):
        source = BitPool(bits_for_words([0], 16), width=16)
        processor = ExternalSamplingProcessor(source, top_p=1.0)
        input_ids = torch.tensor([[0]])
        scores = torch.tensor([[0.0, 0.0]])
        self.assertEqual(torch.argmax(processor(input_ids, scores), dim=-1).item(), 0)
        before = source.state()
        trace_before = list(processor.trace)
        with patch("entropy_source.os.urandom",
                   side_effect=AssertionError("unexpected entropy fallback")) as os_rng:
            for _ in range(2):
                with self.assertRaises(PoolExhausted):
                    processor(input_ids, scores)
                self.assertEqual(source.state(), before)
                self.assertEqual(source.draws, [0])
                self.assertEqual(processor.trace, trace_before)
            os_rng.assert_not_called()


if __name__ == "__main__":
    unittest.main()
