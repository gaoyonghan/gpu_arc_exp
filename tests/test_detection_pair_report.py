import json
from pathlib import Path
import tempfile
import unittest

from tools.report_detection_pairs import summarize


class ReportTest(unittest.TestCase):
    def test_partial_run_keeps_missing_and_invalid_evidence_out_of_pass_count(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            matrix = [dict(编号=case, 模型='det', 环境='env', 图片数=12) for case in 'abcde']
            for case in 'abce':
                pair = dict(card='6', errors=[])
                for side in ('baseline', 'candidate'):
                    folder = root / case / side
                    pair[side+'_path'] = str(folder)
                    folder.mkdir(parents=True)
                    if case == 'b' and side == 'candidate':
                        continue
                    ap = None if case == 'c' else 0.5
                    (folder/'comparison.json').write_text(json.dumps(dict(
                        case=case, model='det', card='6', state='completed',
                        metrics=dict(AP=ap, AP50=0.6), run_inference_wall_s=4)))
                    if case == 'e':
                        (folder/'profile.json').write_text(json.dumps(dict(timed_batches=[dict(
                            images=12, seconds=4 if side=='baseline' else 3,
                            torch_peak_allocated_bytes=None)])))
                (root/(case+'.json')).write_text(json.dumps(pair))
            rows = summarize(matrix, root)
            self.assertEqual([r['status'] for r in rows],
                             ['metric_match','error','error','pending','metric_match'])
            self.assertNotIn('delta_images_per_second', rows[0])
            self.assertEqual(rows[4]['delta_images_per_second'], 1)
            self.assertNotIn('delta_torch_peak_bytes', rows[4])
