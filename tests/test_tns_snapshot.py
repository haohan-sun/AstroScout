import io
import unittest
import zipfile
from datetime import datetime,timedelta,timezone
from unittest.mock import patch
from astroscout.data.tns_snapshot import load_snapshot,parse_zip,snapshot_lookup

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
    def test_actual_abbreviated_hour_with_rows_or_eof(self):
        header="2026-12-03 00:00:00 - 01:00:00\n"
        for body,number in (("",0),('objid,name_prefix,name,ra,declination\n10,AT,2026alpx,10.0,-20.0\n',1)):
            with self.subTest(body=body):
                times,rows,skipped=parse_zip(zipped(header+body))
                self.assertEqual(times,[datetime(2026,12,3,h,tzinfo=timezone.utc) for h in (0,1)])
                self.assertEqual(len(rows),number)
                self.assertEqual(skipped,0)
    def test_reject_mixed_and_ambiguous_timestamps(self):
        for malformed in (
            "2026-12-03 00:00:00 prefix 01:00:00",
            "2026-12-03 00:00:00 - 01:00:00 - 02:00:00",
            "2026-12-03 23:00:00 - 00:00:00",
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_zip(zipped(malformed+"\nname,ra,declination\n"))
        times,_,_=parse_zip(zipped("2026-12-03 23:00:00 - 2026-12-04 00:00:00\n"))
        self.assertEqual(times[1]-times[0],timedelta(hours=1))
    def test_invalid_numeric_coordinates_cannot_wrap_as_hourangle(self):
        _,rows,skipped=parse_zip(zipped(
            '2026-12-03 00:00:00\nname,ra,declination\nAT 2026alpx,370.0,10.0\n'))
        self.assertEqual(rows,{})
        self.assertEqual(skipped,1)
    def test_contiguous_hour_boundary_and_classification_rename(self):
        day=datetime(2026,12,3,tzinfo=timezone.utc)
        schema="objid,name_prefix,name,ra,declination\n"
        epoch=lambda h:day+timedelta(hours=h)
        files={
            "tns_public_objects.csv.zip": [ [day], {str(n):("AT 2026other",40.,-20.) for n in range(10000)}, {"full":True} ],
            "tns_public_objects_01.csv.zip": [*parse_zip(zipped("2026-12-03 00:00:00 - 01:00:00\n"+schema+"25001,AT,2026alpx,10.0,-20.0\n"))[:2],{"hour":1}],
            "tns_public_objects_02.csv.zip": [*parse_zip(zipped("2026-12-03 01:00:00 - 02:00:00\n"+schema+"25001,SN,2026alpx,10.0,-20.0\n"))[:2],{"hour":2}],
            "tns_public_objects_03.csv.zip": [[epoch(1),epoch(3)],{},{"hour":3}],
            "tns_public_objects_04.csv.zip": [[epoch(3),epoch(4)],{},{"hour":4}],
        }
        load_snapshot.cache_clear()
        self.addCleanup(load_snapshot.cache_clear)
        with patch("astroscout.data.tns_snapshot.fetch_file",side_effect=files.__getitem__):
            end,rows,evidence=load_snapshot(epoch(4).isoformat())
        self.assertEqual(end,epoch(2))
        self.assertEqual(evidence,[{"full":True},{"hour":1},{"hour":2}])
        self.assertEqual([row for row in rows.values() if row[0].endswith("2026alpx")],[("SN 2026alpx",10.,-20.)])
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
