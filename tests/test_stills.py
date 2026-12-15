"""外部截图的分组、匿名化与评价边界。"""
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image

from core.io import digest, read_json, write_json
from tests import FileTestCase
from ultrasound.evaluation import evaluate_predictions, import_annotations
from ultrasound.stills import review_stills


class StillReviewTests(FileTestCase):
    def test_only_unmarked_blind_frames_enter_external_evaluation(self):
        private = self.root / 'private-folder'
        private.mkdir()
        frames = []
        for i, kind in enumerate(('calipers', 'color', 'bmode', 'cursor')):
            path = private / f'private-image-{i}.jfif'
            Image.new('RGB', (24, 16), (i * 50,) * 3).save(path, 'JPEG')
            frames.append(dict(kind=kind, sha256=digest(path)))
        plan = self.root / 'selection.json'
        write_json(plan, dict(case_id='external-01', groups=[
            dict(visit='pre', shape_yx=[16, 24], crop_xyxy=[4, 3, 16, 12], frames=frames)]))
        weights = self.root / 'weights.pt'
        weights.touch()
        out = self.root / 'out'
        with patch('ultrasound.stills.load_model', return_value=(None, 384)), \
                patch('ultrasound.stills.predict_batch', side_effect=lambda _, images, *args: images / 255.):
            page = review_stills(plan, private, weights, out)
        self.assertNotIn('private-', page.read_text(encoding='utf-8'))
        group = read_json(out / 'review.json')['groups'][0]
        self.assertIsNone(group['frames'][1]['pixels'])
        pred = out / group['file'] / 'predictions.h5'
        with h5py.File(pred) as source:
            self.assertEqual(list(source['frame_id'][:]), [1, 3, 4])
            self.assertEqual(source['probability'].shape, (3, 9, 12))
            self.assertAlmostEqual(source['probability'][1, 0, 0], 100 / 255)
        ref = self.root / 'manual.json'
        review = dict(source='fixture', source_sha256=digest(plan), sweep_id=1, first_valid_row=0, label='nodule',
                      frames=[dict(frame_id=i, split='external', label_state='reviewed_empty') for i in range(1, 5)])
        write_json(ref, review)
        result = evaluate_predictions(pred, ref, self.root / 'score')
        self.assertEqual([r['frame_id'] for r in result['per_frame']], [3])
        self.assertEqual(result['skipped_frames'], 3)
        with self.assertRaisesRegex(ValueError, '二维'):
            import_annotations(pred, ref, self.root / 'fusion.h5')
        # 手工整理标注时遗漏 split 也不能把独立截图当作已跟踪帧。
        review['frames'][2].pop('split')
        write_json(ref, review)
        with self.assertRaisesRegex(ValueError, '标定位姿'):
            import_annotations(pred, ref, self.root / 'fusion.h5')
        review['frames'][2]['candidate_seen'] = True
        write_json(ref, review)
        with self.assertRaisesRegex(ValueError, '独立评价'):
            evaluate_predictions(pred, ref, self.root / 'seen')
