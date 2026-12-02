"""Synthetic process snapshots; no local model processes are inspected."""
import subprocess
import unittest
from unittest.mock import patch

from local_rag.core.resources import RSSSampler, backend_rss


class ResourceSamplerTests(unittest.TestCase):
    def test_selects_backend_roots_and_transitive_descendants(self):
        rows = "10 1 100 LM Studio\n12 11 30 Python\n11 10 20 Python\n99 1 900 Other\ninvalid\n"
        with patch("local_rag.core.resources.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=rows)), patch("local_rag.core.resources.os.getpid", return_value=99):
            found = backend_rss()
        self.assertEqual([row["pid"] for row in found], [10, 11, 12])
        self.assertEqual(found[-1]["selection_reason"], "descendant")
        self.assertEqual(found[-1]["matched_root_pid"], 10)

    def test_records_sampled_peaks_and_limitations(self):
        def row(rss):
            return [{"pid": 10, "ppid": 1, "rss_kib": rss, "comm": "LM Studio", "selection_reason": "root_match", "matched_root_pid": 10}]
        sampler = RSSSampler()
        with patch("local_rag.core.resources.backend_rss", side_effect=[row(100), row(240), row(120)]):
            sampler.sample()
            sampler.sample()
            result = sampler.finish()
        self.assertEqual(result["peak_sampled_sum_rss_kib"], 240)
        self.assertEqual(result["per_pid_peak"][0]["peak_rss_kib"], 240)
        self.assertEqual(result["samples"], 3)
        self.assertTrue(any("not unique physical" in value for value in result["limitations"]))

    def test_unavailable_process_reader_is_diagnostic_not_fatal(self):
        with patch("local_rag.core.resources.backend_rss", side_effect=OSError("process listing unavailable")):
            sampler = RSSSampler()
            sampler.start()
            result = sampler.finish()
        self.assertEqual(result["samples"], 0)
        self.assertIn("OSError", result["errors"][0])
        self.assertIsNone(sampler.thread)

    def test_background_sampler_is_released(self):
        with patch("local_rag.core.resources.backend_rss", return_value=[]):
            sampler = RSSSampler()
            sampler.start()
            result = sampler.finish()
        self.assertFalse(sampler.thread.is_alive())
        self.assertGreaterEqual(result["samples"], 2)


if __name__ == "__main__":
    unittest.main()
