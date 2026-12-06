import unittest
import numpy as np
from research.measurement_semantics.raw_events import integrate_abs_ah, sign_summary, cutoff_status

class Gate12RawTests(unittest.TestCase):
 def test_irregular_timestamp_integration(self):
  q,info=integrate_abs_ah([0,10,40],[2,2,2]);self.assertAlmostEqual(q,80/3600);self.assertEqual(info['status'],'OK')
 def test_repeated_time_is_reported(self):
  _,info=integrate_abs_ah([0,10,10,20],[1,1,1,1]);self.assertEqual(info['nonpositive_intervals'],1)
 def test_unknown_sign_prevents_directional_claim(self):
  s=sign_summary([0,1,2],[-1,-1,-1]);self.assertTrue(np.isnan(s['integrated_discharge_capacity_ah']));self.assertEqual(s['sign_status'],'UNRESOLVED_NO_DIRECTIONAL_INTEGRATION')
 def test_known_sign_separates_discharge(self):
  s=sign_summary([0,3600,7200],[1,1,1],'POSITIVE_DISCHARGE');self.assertAlmostEqual(s['integrated_discharge_capacity_ah'],2.0)
 def test_cutoff_missing_is_unknown(self):self.assertIsNone(cutoff_status([3.1,4.1])['reached_lower_cutoff'])
 def test_cutoff_detected(self):self.assertTrue(cutoff_status([2.99,4.2],3.0,4.2)['reached_lower_cutoff'])
if __name__=='__main__':unittest.main()
