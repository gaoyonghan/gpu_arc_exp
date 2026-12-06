"""Postprocessing contract tests use raw predictions; no detector weights needed."""
import unittest
from unittest.mock import Mock

import torch

from src.lineages.detection.components import postprocessors as post
from src.lineages.detection.shared_image_template_boxes.operations import owl_topk_predictions


class DetectionPostprocessors(unittest.TestCase):
    def test_query_vs_global_ranking_and_threshold_equality(self):
        logits = torch.tensor([[2., 1., 6.], [-1., -2., 0.]])
        scores, labels = post.best_per_query(post.drop_background(post.activate_scores(logits, mode='softmax')))
        self.assertEqual(labels.tolist(), [0, 0]); self.assertLess(float(scores[0]), float(scores[1]))
        values, queries, labels = post.topk_pairs(logits[:, :2].sigmoid(), 2)
        self.assertEqual(queries.tolist(), [0, 0]); self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(post.threshold_mask(values, values[0]).tolist(), [False, False]); self.assertEqual(post.threshold_mask(values, values[0], inclusive=True).tolist(), [True, False])

    def test_native_class_offsets_and_nms(self):
        boxes = torch.tensor([[0.,0.,4.,4.], [0.,0.,4.,4.], [0.,0.,4.,4.]])
        scores = torch.tensor([.8,.7,.6]); labels = torch.tensor([1,0,1])
        self.assertEqual(post.class_nms(boxes,scores,labels,.5).tolist(),[0,1])
        self.assertEqual(post.class_nms(boxes,scores,labels,.5,agnostic=True,max_wh=7680).tolist(),[0])
        kernel = Mock(return_value=torch.tensor([0,1]))
        post.class_nms(boxes,scores,labels,.5,max_wh=7680,nms_fn=kernel)
        torch.testing.assert_close(kernel.call_args.args[0], boxes + labels[:,None]*7680)

    def test_owl_matches_original_on_rectangular_image(self):
        logits = [torch.tensor([[2.,-3.],[-1.,4.]]), torch.tensor([[1.,-2.],[-2.,8.]])]; probs=post.mean_template_logits(logits).sigmoid()
        boxes = torch.tensor([[.8,.1,.05,.04],[.7,.3,0.,.1]])
        gold = owl_topk_predictions(probs[None],boxes[None],[{'id': 42,'width': 100,'height': 35}],[5,7],4)[0]
        scores, q, labels = post.topk_pairs(probs,4); fixed = post.unpad_square_cxcywh(boxes[q],(35,100)); keep=post.valid_detections(fixed,scores,box_format='cxcywh')
        pixel = post.scale_normalized(post.convert_boxes(fixed[keep],source='cxcywh',target='xyxy'),(35,100)); rows=post.detection_rows(pixel,scores[keep],post.map_labels(labels[keep],[5,7]))
        self.assertEqual(len(rows),2); self.assertEqual([x['class_id'] for x in rows],[x['category_id'] for x in gold]); self.assertEqual([x['score'] for x in rows],[x['score'] for x in gold])
        for row, ref in zip(rows,gold):
            x,y,w,h=ref['bbox']; torch.testing.assert_close(torch.tensor(row['bbox_xyxy']),torch.tensor([x,y,x+w,y+h]))
        self.assertFalse(torch.allclose(probs, sum(x.sigmoid() for x in logits)/2))

    def test_mask_filter_keeps_corresponding_box(self):
        coeff=torch.tensor([[0.,0.],[1.,0.],[0.,-1.]])
        proto=torch.ones(2,2,2); logits=post.project_masks(coeff,proto); crop=Mock(side_effect=lambda m,b:m); scale=Mock(side_effect=lambda m,hw:m)
        boxes=torch.tensor([[0.,0.,1.,1.],[0.,0.,2.,2.],[1.,1.,2.,2.]])
        mask=post.native_mask_geometry(logits,boxes,(2,2),scale_masks=scale,crop_masks=crop)
        keep=post.nonempty_mask(mask); torch.testing.assert_close(post.tensor_gather(boxes,keep),boxes[1:2]); self.assertEqual(keep.dtype,torch.bool)
        self.assertEqual(post.nonempty_mask(mask[:0]).numel(),0)

    def test_named_per_class_cutoff_and_empty_result(self):
        labels=torch.tensor([1,0]); scores=torch.tensor([.4,.6],dtype=torch.float64)
        cutoffs=post.index_thresholds(labels,['a','b'],{'a':.5,'b':.4})
        self.assertEqual(post.threshold_mask(scores,cutoffs).tolist(),[False,True]); self.assertEqual(post.detection_rows([],[],[]),[])
