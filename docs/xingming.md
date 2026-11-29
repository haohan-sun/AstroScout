# Xingming Observatory archive integration

The official Xingming links page lists six public data entrances: PSP, NEXT,
HMT, CSP, PAT and EAST. KATS is a relevant survey but its public raw-data
entry has not yet been verified. Sources:

- https://xjltp.china-vo.org/cylj.html
- https://xjltp.china-vo.org/xbo-programs-list.html
- https://download.china-vo.org/psp/hmt/PSP-HMT-DATA/data/

The discovery agent uses official HTML links, not a required API or an LLM.
It updates its list of recognized project entrances from the official index,
follows bounded HTML directory links and prioritizes recent date hints.
Only allowlisted China-VO hosts and paths are visited, with robots checks,
timeouts, redirect validation and rate limiting. It does not bypass logins
or execute JavaScript. Sites requiring dynamic searches, undocumented APIs
or a newly introduced host require an explicit adapter or human review.

```bash
astroscout-xingming --projects PSP NEXT HMT CSP PAT EAST KATS --days 3 --output outputs/xingming
astroscout-xingming --projects HMT --download 3 --max-mib 100 --output outputs/hmt
```

The inventory contains per-page access status, file URLs, filename/date
hints, missing verified entry points and budget exhaustion. Optional bounded
downloads record SHA-256 hashes and FITS header metadata. Filename dates do
not establish actual observation times. An absent link does not establish
absence of data. Exit 2 signals missing/incomplete inventory coverage.

For now, use explicitly calibrated, same-filter science and reference
images with the existing image detection pipeline:

```bash
astroscout detect science.fits reference.fits --method zogy --agent adaptive --output outputs/image-review
```

Automatic per-instrument bias/dark/flat calibration, trustworthy reference
selection, and automated new-candidate archival are separate tasks. Do not
treat archive discovery or a downloaded FITS file as a verified transient.
Respect observatory reporting and attribution rules; contact the Xingming
survey team for candidate confirmation. Do not publish unreleased candidate
coordinates or whole image caches in public CI.
