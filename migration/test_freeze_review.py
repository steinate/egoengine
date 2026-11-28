"""Integrity checks for the replay checkpoint tool (no simulator required)."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from migration.freeze_review import capture_page, digest, runtime, verify, write


class CheckpointIntegrity(unittest.TestCase):
    def test_gallery_mixed_video_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap, evidence = root / 'snapshot', root / 'evidence'
            sha = lambda b: hashlib.sha256(b).hexdigest()
            motion, camera, video, renderer = b'motion', b'camera', b'video', b'# renderer\n'
            inputs = [sha(motion), sha(camera), 'scene', 'robot']
            receipt = {'inputs': inputs}
            cfg = {'worker_sha256': sha(motion), 'views': {'front': inputs},
                   'video': {'sha256': sha(video)}, 'worker_skin_sha256': sha(renderer),
                   'scene_renderer_sha256': sha(renderer)}
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as z:
                for name, data in {'worker.npz': motion, 'front/extrinsics.npz': camera,
                                   'worker_skin.py': renderer, 'camera_renderer.py': renderer,
                                   'config.json': json.dumps(cfg).encode(),
                                   'front/render.json': json.dumps(receipt).encode()}.items():
                    z.writestr(name, data)
            write(snap / 'manifest.json', {'files': {}, 'caveats': []})
            write(evidence / 'tasks/task.json', {'motion_sha256': sha(motion),
                  'video': cfg['video'], 'views': {'front': {'render': receipt}}})
            head = '<script type="application/json" id="data">' + json.dumps([{'k': 'task', 'sha': sha(motion)}]) + '</script>'
            tag = lambda kind, data: '<script type="application/octet-stream" id="' + kind + '-task">' + base64.b64encode(data).decode() + '</script>'
            page = root / 'review.html'
            page.write_text(head + tag('v', video) + tag('cfg', buf.getvalue()))
            args = argparse.Namespace(page=page, snapshot=snap, evidence=evidence)
            capture_page(args)
            self.assertEqual((snap / 'published-bundles/task.zip').read_bytes(), buf.getvalue())
            page.write_text(head + tag('v', b'wrong video from another solve') + tag('cfg', buf.getvalue()))
            with self.assertRaisesRegex(ValueError, 'Gallery video differs'):
                capture_page(args)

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
