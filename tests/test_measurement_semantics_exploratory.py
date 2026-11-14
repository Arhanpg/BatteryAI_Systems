import unittest
from types import SimpleNamespace
from research.measurement_semantics.classify_events import classify

class ExploratoryGateTwoTests(unittest.TestCase):
 def row(self,source,cell,protocol): return SimpleNamespace(source=source,cell_id=cell,protocol=protocol)
 def test_partial_window_not_reference_by_capacity(self):
  event=classify(self.row('CALCE','CALCE:CS2_24','CS2'));self.assertEqual(event[0],'PARTIAL_VOLTAGE_WINDOW');self.assertEqual(event[2],'NOT_REFERENCE_ELIGIBLE')
 def test_a123_drive_remains_separate(self): self.assertEqual(classify(self.row('CALCE','CALCE:A123_DST-US06-FUDS-0','A123'))[0],'DYNAMIC_DRIVE_PROFILE')
 def test_mit_is_unknown_without_raw_relationship(self): self.assertEqual(classify(self.row('MIT','MIT:foo','2018-04-12'))[0],'UNKNOWN_REVIEW_REQUIRED')
 def test_xjtu_batch6_requires_review(self): self.assertEqual(classify(self.row('XJTU','XJTU:x','Batch-6'))[2],'REVIEW_REQUIRED')
if __name__=='__main__':unittest.main()
