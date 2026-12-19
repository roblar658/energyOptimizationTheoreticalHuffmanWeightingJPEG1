"""Enhetstester for Golin-Rote DP og Huffman-referanse."""

import unittest
import numpy as np

from src.golin_rote import (
    build_golin_rote_codebook,
    build_huffman_codebook,
    decode_symbols,
    encode_symbols,
    verify_prefix_free,
)


class TestGolinRote(unittest.TestCase):
    def test_matches_huffman_for_equal_weights(self) -> None:
        freq = {f"s{i}": int(v) for i, v in enumerate([50, 25, 18, 12, 9, 7, 4, 2, 1])}
        huff = build_huffman_codebook(freq)
        gr = build_golin_rote_codebook(freq, w0=1, w1=1, force_dp_when_equal=True)
        self.assertTrue(verify_prefix_free(gr.codebook))
        self.assertEqual(gr.raw_bit_length, huff.raw_bit_length)
        self.assertAlmostEqual(gr.weighted_cost, huff.weighted_cost, places=6)

    def test_astar_matches_exact_dijkstra_unequal_weights(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(4):
            freqs = {i: int(v) for i, v in enumerate(rng.zipf(1.5, size=14))}
            for w0, w1 in [(1, 2), (1, 3), (2, 3), (3, 1)]:
                dijk = build_golin_rote_codebook(freqs, w0=w0, w1=w1, use_astar=False)
                astar = build_golin_rote_codebook(freqs, w0=w0, w1=w1, use_astar=True)
                self.assertTrue(verify_prefix_free(astar.codebook))
                self.assertAlmostEqual(dijk.weighted_cost, astar.weighted_cost, places=6)

    def test_zero_ratio_shifts_with_weights(self) -> None:
        freq = {i: 100 // (i + 1) for i in range(15)}
        syms = [s for s, c in freq.items() for _ in range(c)]

        gr_cheap0 = build_golin_rote_codebook(freq, w0=1, w1=3)
        gr_cheap1 = build_golin_rote_codebook(freq, w0=3, w1=1)

        bits_cheap0 = encode_symbols(syms, gr_cheap0.codebook)
        bits_cheap1 = encode_symbols(syms, gr_cheap1.codebook)

        z_ratio_0 = bits_cheap0.count("0") / len(bits_cheap0)
        z_ratio_1 = bits_cheap1.count("0") / len(bits_cheap1)

        self.assertGreater(z_ratio_0, 0.65)
        self.assertLess(z_ratio_1, 0.35)

        # Eksakt dekoding
        self.assertEqual(decode_symbols(bits_cheap0, gr_cheap0.decode_tree, len(syms)), syms)
        self.assertEqual(decode_symbols(bits_cheap1, gr_cheap1.decode_tree, len(syms)), syms)


if __name__ == "__main__":
    unittest.main()
