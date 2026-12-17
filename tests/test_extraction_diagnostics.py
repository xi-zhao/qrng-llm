"""Regression checks for the scientific calculations used in the manuscript."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.special import gammaincc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from engineering import extract, wilson
from nist_sts import longest_run_of_ones
from replay_archive import ORIGINAL_SHA256, measurements_for_readers, verify_measurements


class ScientificCalculationTests(unittest.TestCase):
    def test_toeplitz_convolution_matches_direct_gf2(self):
        rng = np.random.default_rng(17)
        for n, m in [(7, 5), (32, 17), (128, 91)]:
            seed = rng.integers(0, 2, n + m - 1, dtype=np.int8)
            bits = rng.integers(0, 2, n * 4, dtype=np.int8)
            actual, error = extract(bits, seed, n, m)
            matrix = seed[np.arange(m)[:, None] - np.arange(n)[None, :] + n - 1]
            expected = (bits.reshape(-1, n).astype(np.int64) @ matrix.T.astype(np.int64)) % 2
            np.testing.assert_array_equal(actual, expected.ravel())
            self.assertLess(error, 1e-6)

    def test_reader_measurements_are_pinned_to_one_batch_and_exact_shots(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'measurements.json'
            data = measurements_for_readers()
            path.write_bytes(data)
            verify_measurements(path, ORIGINAL_SHA256)
            with self.assertRaises(ValueError):
                verify_measurements(path, '0' * 64)
            first_bit = data.index(b'"memory":["') + len(b'"memory":["')
            altered = b'1' if data[first_bit:first_bit + 1] == b'0' else b'0'
            path.write_bytes(data[:first_bit] + altered + data[first_bit + 1:])
            with self.assertRaises(ValueError):
                verify_measurements(path, ORIGINAL_SHA256)

    def test_longest_run_uses_every_complete_block(self):
        # 100 blocks, not the 49-block minimum. Counts are independently known:
        # the first 50 are all zero, and the last 50 all one.
        bits = np.r_[np.zeros(50 * 128, dtype=np.int8), np.ones(50 * 128, dtype=np.int8)]
        probabilities = np.array([.1174, .2430, .2493, .1752, .1027, .1124])
        counts = np.array([50, 0, 0, 0, 0, 50])
        chi2 = (((counts - 100 * probabilities) ** 2) / (100 * probabilities)).sum()
        expected = gammaincc(2.5, chi2 / 2)
        self.assertAlmostEqual(longest_run_of_ones(bits) / expected, 1.0, places=12)
        self.assertNotEqual(longest_run_of_ones(bits), longest_run_of_ones(bits[:49 * 128]))

    def test_simultaneous_interval_is_wider(self):
        ordinary = wilson(1000, 2000, family=1)
        adjusted = wilson(1000, 2000, family=6)
        self.assertLess(adjusted[0], ordinary[0])
        self.assertGreater(adjusted[1], ordinary[1])
        self.assertAlmostEqual(sum(adjusted), 1.0)


if __name__ == '__main__':
    unittest.main()
