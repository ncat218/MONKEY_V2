"""Semantic checks for final TEST leakage gates, frozen methods and evaluation."""
import copy
import unittest

import numpy as np
from shapely.geometry import box,mapping

from rev4.textocr_test import CELLS,GROUPS,RECIPE,bootstrap_metrics,evaluate
from rev4.textocr_test_data import audit_partitions


def partitions():
    return [[dict(source_image_id=f'{name}-{i}',clean_sha256=f'{name}-sha-{i}') for i in range(count)]
            for name,count in [('train',15222),('val',3262),('test',3263)]]


def fixture():
    return dict(source_image_id='fixture',clean_size=[100,11],roi_clean=mapping(box(0,0,100,11)),
        gt_clean=dict(valid=[dict(ann_id='word',geometry=mapping(box(0,0,10,6)),original_height=6)],
            ignored=[dict(ann_id='ignore',geometry=mapping(box(30,0,40,6)),original_height=6)]))


class TextOCRTest(unittest.TestCase):
    def test_folds_are_historical_counts_and_disjoint_by_source_and_sha(self):
        a=partitions();result=audit_partitions(*a)
        self.assertEqual(result['status'],'PASS');self.assertTrue(result['disjoint_clean_sha256'])
        a[2][0]['source_image_id']=a[0][0]['source_image_id']
        with self.assertRaisesRegex(ValueError,'Source leakage'):audit_partitions(*a)

    def test_identical_bytes_with_different_ids_cannot_leak(self):
        a=partitions();a[2][0]['clean_sha256']=a[1][0]['clean_sha256']
        with self.assertRaisesRegex(ValueError,'Clean SHA leakage'):audit_partitions(*a)

    def test_duplicate_or_missing_test_source_is_rejected(self):
        a=partitions();a[2][1]=a[2][0]
        with self.assertRaisesRegex(ValueError,'Wrong/duplicate'):audit_partitions(*a)
        a=partitions();a[2].pop()
        with self.assertRaisesRegex(ValueError,'Wrong/duplicate'):audit_partitions(*a)

    def test_ignore_duplicate_fp_and_small_bin_agree_with_frozen_evaluator(self):
        rect=lambda x:[x,0,x+10,0,x+10,6,x,6]
        pred=dict(polygons=[rect(0),rect(0),rect(30),rect(60)],scores=[.8]*4)
        r=evaluate(pred,fixture(),{'ignore_prediction_overlap':.5,'min_prediction_roi_fraction':.5,
            'match_iou':.5,'word_coverage':.5},official=True)
        self.assertEqual(r['counts'],[1,1,3])
        # 6 * floor(11/2)/11 <4. A Clean or SR canvas never changes this reference.
        self.assertEqual(r['bins'],[[1,1],[0,0],[0,0],[0,0]])

    def test_already_Q_selected_low_raw_score_is_not_filtered_again(self):
        pred=dict(polygons=[[0,0,10,0,10,6,0,6]],scores=[.22])
        r=evaluate(pred,fixture(),{'ignore_prediction_overlap':.5,'min_prediction_roi_fraction':.5,
            'match_iou':.5,'word_coverage':.5},official=True)
        self.assertEqual(r['counts'],[1,1,1])

    def test_bootstrap_pairs_sources_and_keeps_empty_bins_NA(self):
        matrix=np.array([[1,1,1,1,1,0,0,0,0,0,0],[0,1,0,1,0,0,0,0,0,0,0]])
        draws=np.array([[0,1],[1,0],[0,0]])
        result=bootstrap_metrics(matrix,draws)
        self.assertAlmostEqual(result[0,0],2/3)
        self.assertTrue(np.array_equal(result[0,:4],result[1,:4]))
        self.assertTrue(np.isnan(result[:,4:7]).all())
        np.testing.assert_allclose((result-result)[:,[0,1,2,3,7,8]],0.)

    def test_all_12_cells_are_prespecified_no_test_choice(self):
        self.assertEqual(len(CELLS),len(set(CELLS)));self.assertEqual(len(CELLS),12)
        self.assertTrue(RECIPE['no_training'] and RECIPE['no_test_tuning'] and RECIPE['no_method_selection'])
        self.assertEqual(RECIPE['primary_comparison'],['ASF/edsr_x2/Q','B1/native/F'])
        self.assertEqual(RECIPE['Q']['cutoff'],.3315908613227198)
        for cell in ['B0/frozen','B0/common','Nearest/native/F','B1/bicubic_x2/F',
                     'ASF/edsr_x2/RAW','ASF/edsr_x2/Q']:self.assertIn(cell,CELLS)


if __name__=='__main__':unittest.main()
