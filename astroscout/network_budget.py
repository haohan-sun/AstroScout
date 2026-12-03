"""Persistent HTTP-attempt accounting for the isolated single-writer shadow mode.

Scope: standard requests HTTPAdapter and urllib HTTP(S) handlers in the
current thread. Counts attempted sends, not TCP packets or external tools.
No URLs, credentials, query parameters or response bodies enter the ledger.
"""
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
import threading,time

class NetworkBudgetExceeded(RuntimeError):
    pass

class NetworkBudget:
    def __init__(self,store,cycle,total=120,per_host=40):
        if type(total) is not int or type(per_host) is not int or not 1<=per_host<=total<=10000:
            raise ValueError("invalid HTTP budgets")
        self.db=store.db;self.cycle=cycle;self.total=total;self.per_host=per_host
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS http_budget_cycles(
          cycle INTEGER PRIMARY KEY,total INTEGER NOT NULL,per_host INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS http_attempts(
          id INTEGER PRIMARY KEY AUTOINCREMENT,cycle INTEGER NOT NULL REFERENCES http_budget_cycles(cycle),
          host TEXT NOT NULL,started REAL NOT NULL,ended REAL,status INTEGER);
        CREATE INDEX IF NOT EXISTS http_attempt_window ON http_attempts(cycle,host);
        CREATE TABLE IF NOT EXISTS http_cooldown(host TEXT PRIMARY KEY,until REAL NOT NULL);
        """)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO http_budget_cycles VALUES (?,?,?)",(cycle,total,per_host))
            row=self.db.execute("SELECT total,per_host FROM http_budget_cycles WHERE cycle=?",(cycle,)).fetchone()
            if tuple(row)!=(total,per_host):raise ValueError("HTTP budget changed within cycle")
    def reserve(self,url,at):
        u=urlsplit(url);host=u.hostname
        if u.scheme not in ("http","https") or not host or u.username or u.password:
            raise NetworkBudgetExceeded("unsupported HTTP destination")
        host=host.rstrip(".").lower()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cooldown=self.db.execute("SELECT until FROM http_cooldown WHERE host=?",(host,)).fetchone()
            if cooldown and cooldown[0]>at:raise NetworkBudgetExceeded("provider cooldown")
            n,h=self.db.execute("SELECT count(*),coalesce(sum(host=?),0) FROM http_attempts WHERE cycle=?",(host,self.cycle)).fetchone()
            if n>=self.total or h>=self.per_host:raise NetworkBudgetExceeded("HTTP attempt budget exhausted")
            rid=self.db.execute("INSERT INTO http_attempts(cycle,host,started) VALUES (?,?,?)",(self.cycle,host,at)).lastrowid
            self.db.commit()
            return rid
        except BaseException:
            self.db.rollback();raise
    def finish(self,rid,status,headers,at):
        # 429 or 503: honor Retry-After up to one day, default 60s.
        with self.db:
            row=self.db.execute("SELECT host,ended FROM http_attempts WHERE id=?",(rid,)).fetchone()
            if row is None or row[1] is not None:return
            self.db.execute("UPDATE http_attempts SET ended=?,status=? WHERE id=?",(at,status,rid))
            if status in (429,503):
                try:
                    value=headers.get("Retry-After","60")
                    try:delay=float(value)
                    except ValueError:delay=parsedate_to_datetime(value).timestamp()-at
                    import math
                    if not math.isfinite(delay):raise ValueError()
                    delay=max(1,min(86400,delay))
                except (ValueError,TypeError,OverflowError,AttributeError):delay=60
                self.db.execute("""INSERT INTO http_cooldown VALUES (?,?) ON CONFLICT(host)
                    DO UPDATE SET until=max(until,excluded.until)""",(row[0],at+delay))
    def summary(self):
        return {"total_limit":self.total,"per_host_limit":self.per_host,
                "attempted":self.db.execute("SELECT count(*) FROM http_attempts WHERE cycle=?",(self.cycle,)).fetchone()[0]}
    @contextmanager
    def guard(self,clock=time.time,durable=None):
        import requests.adapters
        import urllib.request
        from unittest.mock import patch
        owner=threading.get_ident()
        rs=requests.adapters.HTTPAdapter.send
        us=urllib.request.AbstractHTTPHandler.do_open
        def send(adapter,req,*a,**kw):
            if threading.get_ident()!=owner:raise NetworkBudgetExceeded("parallel HTTP is not supported in guarded mode")
            if adapter.max_retries.total not in (0,False):raise NetworkBudgetExceeded("transport retries must be disabled")
            rid=self.reserve(req.url,clock())
            if durable:durable()
            try:r=rs(adapter,req,*a,**kw)
            except Exception:
                self.finish(rid,None,{},clock());raise
            self.finish(rid,r.status_code,r.headers,clock())
            if durable:durable()
            return r
        def op(handler,http_class,req,*a,**kw):
            if threading.get_ident()!=owner:raise NetworkBudgetExceeded("parallel HTTP is not supported in guarded mode")
            rid=self.reserve(req.full_url,clock())
            if durable:durable()
            try:r=us(handler,http_class,req,*a,**kw)
            except Exception:
                self.finish(rid,None,{},clock());raise
            self.finish(rid,getattr(r,"status",None),getattr(r,"headers",{}),clock())
            if durable:durable()
            return r
        with patch.object(requests.adapters.HTTPAdapter,"send",send),patch.object(urllib.request.AbstractHTTPHandler,"do_open",op):
            yield
