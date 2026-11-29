import unittest
from datetime import date
from astroscout.data import xingming as x

class FakeWeb:
    def __init__(self,pages):
        self.pages=pages
    def page(self,url):
        return url,self.pages[url]

class XingmingTest(unittest.TestCase):
    def test_official_project_links(self):
        self.assertEqual(set(x.ROOTS),{"PSP","NEXT","HMT","CSP","PAT","EAST","KATS"})
    def test_links_and_dates(self):
        root=x.ROOTS["HMT"][1]
        html='<a href="20261128/">today</a><a href="https://evil.example/x.fits">external</a><a href="20261128/a.FIT">fits</a><a href="?sort=date">sort</a>'
        self.assertEqual(x.links(root,html),[root+"20261128/",root+"20261128/a.FIT"])
        self.assertFalse(x.recent(root+"20261001/a.fits",date(2026,11,27)))
    def test_year_month_and_science_priority(self):
        root=x.ROOTS["HMT"][1]
        self.assertFalse(x.recent(root+"2023HMT/",date(2026,11,27)))
        self.assertFalse(x.recent(root+"2026/10/",date(2026,11,27)))
        self.assertTrue(x.recent(root+"2026/11/",date(2026,11,27)))
        self.assertGreater(x.crawl_priority(root),x.crawl_priority("https://download.china-vo.org/psp/hmt/plan/"))
    def test_crawl_recent_public_directory(self):
        root=x.ROOTS["HMT"][1]
        d=root+"20261128/"
        web=FakeWeb({x.OFFICIAL:'<a href="'+root+'">HMT</a>',
                    x.ROOTS["HMT"][0]:"<html></html>",
                    root:'<a href="20261128/">new</a><a href="20261001/">old</a>',
                    d:'<a href="../">parent</a><a href="a.fits">science</a><a href="b.fit.gz">science</a>'})
        r=x.discover(["HMT"],web=web,today=date(2026,11,29))
        self.assertEqual({f["url"] for f in r["files"]},{d+"a.fits",d+"b.fit.gz"})
        self.assertTrue(all(f["date_hint"]=="2026-11-28" for f in r["files"]))
    def test_missing_data_not_negative(self):
        r=x.discover(["HMT","KATS"],web=FakeWeb({}),today=date(2026,11,29))
        self.assertEqual(r["files"],[])
        self.assertEqual(r["no_verified_entry"],["KATS"])
        self.assertTrue(all(i["state"]=="unavailable" for i in r["requests"]))
    def test_auxiliary_excluded(self):
        root=x.ROOTS["HMT"][1]
        web=FakeWeb({x.OFFICIAL:"<html></html>",x.ROOTS["HMT"][0]:"<html></html>",
                     root:'<a href="flat/">flat</a><a href="20261128/">science</a>',
                     root+"20261128/":'<a href="a.fits">science</a>'})
        r=x.discover(["HMT"],web=web,today=date(2026,11,29))
        self.assertEqual([f["url"] for f in r["files"]],[root+"20261128/a.fits"])
        self.assertIn(root+"flat/",r["auxiliary_links"])
    def test_budget(self):
        root=x.ROOTS["PSP"][0]
        web=FakeWeb({x.OFFICIAL:"<html></html>",root:'<a href="a.fits">a</a><a href="b.fits">b</a>'})
        r=x.discover(["PSP"],max_files=1,web=web)
        self.assertEqual(len(r["files"]),1)
        self.assertTrue(r["budget_exhausted"])
if __name__=="__main__":unittest.main()
