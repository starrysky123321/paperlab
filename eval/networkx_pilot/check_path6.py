"""Caller-supplied unittest for the NetworkX six-node path demonstration."""

import json
import subprocess
import sys
import unittest


class PathExample(unittest.TestCase):
    def test_path6(self):
        raw = subprocess.check_output(
            [sys.executable, "-B", "-S", "pilot_graph.py"], text=True, timeout=10
        )
        print(raw.strip())
        result = json.loads(raw)
        self.assertEqual(result["degrees"], [1, 2, 2, 2, 2, 1])
        self.assertAlmostEqual(result["density"], 1 / 3)
        self.assertEqual(result["diameter"], 5)
        self.assertEqual(result["histogram"], [0, 2, 4])
        for actual, expected in zip(result["betweenness"], [0, .4, .6, .6, .4, 0], strict=True):
            self.assertAlmostEqual(actual, expected)
