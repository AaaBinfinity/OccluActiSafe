import csv
from contextlib import ExitStack
import io
from pathlib import Path
import tempfile
import unittest

from occluactisafe.experiments.detector_local_training import StepJournal


def expected_bytes(rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


class StepJournalTests(unittest.TestCase):
    def test_live_visibility_quoting_amp_skip_and_resumed_append(self):
        rows = [
            dict(attempt=1, update_applied=False, gradient_norm=float('inf'), image_files='["甲,乙.jpg"]'),
            dict(attempt=2, update_applied=True, gradient_norm=2.5, image_files='含"引号"\n第二行'),
            dict(attempt=3, update_applied=True, gradient_norm=1.25, image_files='丙.jpg'),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            attempts = root / '逐批次优化尝试.csv'
            updates = root / '逐步优化指标.csv'
            with ExitStack() as stack:
                journal = StepJournal(root, stack)
                journal.record(rows[0])
                self.assertEqual(attempts.read_bytes(), expected_bytes(rows[:1]))
                self.assertFalse(updates.exists())
                journal.record(rows[1])
                self.assertEqual(updates.read_bytes(), expected_bytes(rows[1:2]))
            with ExitStack() as stack:
                StepJournal(root, stack).record(rows[2])
            self.assertEqual(attempts.read_bytes(), expected_bytes(rows))
            self.assertEqual(updates.read_bytes(), expected_bytes(rows[1:]))

    def test_applied_nonfinite_gradient_leaves_attempt_and_releases_handles(self):
        row = dict(attempt=1, update_applied=True, gradient_norm=float('nan'))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FloatingPointError), ExitStack() as stack:
                journal = StepJournal(root, stack)
                journal.record(row)
            attempt = root / '逐批次优化尝试.csv'
            self.assertEqual(attempt.read_bytes(), expected_bytes([row]))
            self.assertFalse((root / '逐步优化指标.csv').exists())
            self.assertTrue(all(stream.closed for stream in journal.streams.values()))
