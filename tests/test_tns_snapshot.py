import io
import unittest
import zipfile
from datetime import datetime,timezone
from astroscout.data.tns_snapshot import parse_zip,snapshot_lookup

def zipped(text):
    f=io.BytesIO()
    with zipfile.ZipFile(f,"w") as z:z.writestr("catalog.csv",text)
    return f.getvalue()

class SnapshotTest(unittest.TestCase):
    def test_parse(self):
        data=zipped('2026-11-29 00:00:00\nname,ra,declination\nAT 2026example,10.0,-20.0\n')
        times,rows,skipped=parse_zip(data)
        self.assertEqual(len(rows),1)
        self.assertEqual(times[0].hour,0)
        self.assertEqual(skipped,0)
    def test_empty_hourly_delta(self):
        data=zipped('2026-11-29 05:00:00 - 2026-11-29 06:00:00\n')
        times,rows,skipped=parse_zip(data)
        self.assertEqual(len(times),2)
        self.assertEqual(rows,{})
    def test_snapshot_negative_has_cutoff(self):
        when=datetime(2026,11,29,6,tzinfo=timezone.utc)
        r=snapshot_lookup(10,-20,clock=when,loader=lambda _: (when,{},[]))
        self.assertEqual(r["state"],"snapshot_no_match_only")
        self.assertEqual(r["coverage_through_utc"],when.isoformat())
    def test_coordinate_match(self):
        when=datetime(2026,11,29,6,tzinfo=timezone.utc)
        r=snapshot_lookup(359.9999,-20,clock=when,loader=lambda _: (when,{"x":("AT 2026example",0.0001,-20)},[]))
        self.assertEqual(r["state"],"match")
    def test_invalid_zip_schema(self):
        with self.assertRaises(ValueError):parse_zip(zipped('2026-11-29 00:00:00\nwrong,columns\nx,y\n'))
if __name__=="__main__":unittest.main()
