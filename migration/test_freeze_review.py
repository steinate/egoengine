"""Integrity checks for the replay checkpoint tool (no simulator required)."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from migration.freeze_review import digest, runtime, verify, write


class CheckpointIntegrity(unittest.TestCase):
    def test_modified_motion_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion = root / 'worker.npz'
            motion.write_bytes(b'original motion fixture')
            write(root / 'manifest.json', {'files': {'worker.npz': {'sha256': digest(motion)}}})
            args = argparse.Namespace(snapshot=root)
            verify(args)
            motion.write_bytes(b'different motion fixture')
            with self.assertRaisesRegex(ValueError, 'worker.npz'):
                verify(args)

    def test_relocated_runtime_checks_contents_not_just_existence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root / 'scene.usda'
            asset.write_bytes(b'original scene fixture')
            record = root / 'task.json'
            write(record, {'task': {'key': 'fixture'}, 'external_inputs': [
                {'role': 'stage', 'path': '/old/scene.usda', 'expected_sha256': digest(asset)}]})
            args = argparse.Namespace(record=record, map_root=['/old=' + str(root)], output=root / 'report.json')
            runtime(args)
            self.assertEqual(json.loads(args.output.read_text())['inputs'][0]['status'], 'match')
            asset.write_bytes(b'changed scene fixture')
            with self.assertRaises(ValueError):
                runtime(args)
            self.assertEqual(json.loads(args.output.read_text())['inputs'][0]['status'], 'mismatch')


if __name__ == '__main__':
    unittest.main()
