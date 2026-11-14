import tempfile
import unittest
import zipfile
from pathlib import Path

from research.measurement_semantics.common import candidate_identity,sha256


class GateOneUnitTests(unittest.TestCase):
    def test_sha256_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'evidence.txt';path.write_bytes(b'capacity evidence')
            self.assertEqual(sha256(path),sha256(path))

    def test_calce_identity_is_candidate_not_verified(self):
        batch,channel,candidate=candidate_identity('CALCE','CS2_5.zip','8_9_13/Channel_1.xlsx')
        self.assertEqual(batch,'CS2_5');self.assertEqual(channel,'1');self.assertIn('CS2_5',candidate)

    def test_xjtu_batch_and_battery_candidate(self):
        batch,channel,candidate=candidate_identity('XJTU','drive-download.zip','Batch-6/battery-2.mat')
        self.assertEqual(batch,'Batch-6');self.assertEqual(channel,'2');self.assertIn('battery-2',candidate)

    def test_zip_members_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.zip'
            with zipfile.ZipFile(path,'w') as z:z.writestr('member.txt','evidence')
            with zipfile.ZipFile(path) as z:self.assertEqual(z.namelist(),['member.txt'])


if __name__=='__main__':unittest.main()
