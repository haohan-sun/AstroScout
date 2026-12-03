# Design-based risk certification for a frozen scientific cohort

## Motivation and endpoint

The previous temporal evaluation showed that a learned stopping policy can
violate its class-conditional risk target under distribution change. Ordinary
historical calibration is not a guarantee for a shifted future population.
Related risk calibration work includes Learn then Test
(https://arxiv.org/abs/2110.01052) and High Probability Risk Control Under
Covariate Shift (https://proceedings.mlr.press/v266/almeida25a.html).
Here the estimand changes explicitly: certify a fixed current cohort using
randomized independent adjudication drawn from that same cohort, rather than
extrapolate historical risk. Exact hypergeometric inversion and simultaneous
inference are established statistics. Novelty of their combination with
scientific evidence revision has not been established against the literature.

Freeze the object identities and all candidate policies' decisions before
drawing a random sample or seeing audit labels. Each decision is 0, 1 or
defer. Class-wise wrong-admission risk is the proportion of all true members
of class y assigned 1-y. This is not the fraction of wrong predictions
among accepted objects, and it is not astrophysical discovery precision.
For the prospective reportability ledger, an admitted decision maps to 1
and nonadmission maps to defer, never a negative physical class. This
certificate alone does not authorize any report. A low class-0 wrong
admission rate can coexist with a high false-clearance fraction if positives
are rare; both endpoints must be considered before practical release.

## Direct uniform audit

For a fixed cohort of N objects, draw a uniform random permutation, without
replacement. Inspect only predefined prefix sizes (40,80,160,320,480 and N,
omitting values >= N). At a look of size n, let m be the number of sampled
members of a true class and k the errors in those m for one frozen policy.
The class size M is not known, but belongs to [m,N-n+m]. Conditional on m,
the within-class sample is a simple random sample of size m. For each possible
M, the error count X has hypergeometric distribution (M,K,m) for a fixed
unknown total K of errors in that class.

Invert the lower tail at per-comparison alpha to obtain the largest K
consistent with the observed k. Maximize K/M over compatible M. The interval
is conservative because it includes the true class size. For a class absent
from the observed sample return 1 rather than inventing certainty. For
unresolved sampled labels, enumerate the possible counts belonging to each
class and, for each count, maximize the number of wrong decisions. This
includes the true completion even if label availability depends on the
unobserved label. No unresolved case is discarded.

For P frozen policies, two class risks and L declared looks, use per-comparison
alpha=0.05/(2 P L). By exact one-sided inversion, conditional coverage is
at least 1-alpha for every true class size and observed sample class count.
A union bound therefore gives simultaneous coverage at least 95% over
these policies/classes/looks under the randomized audit design. Adaptive
choice of a certified policy and stopping at one of the declared looks
preserve this guarantee. No exchangeability between the past and current
cohorts, or random sampling of current objects from a wider sky population,
is required. The proof assumes the full cohort and predictions are fixed
before random sampling, a genuinely uniform permutation, accurate independent
labels where resolved, and no repeated seed shopping or unaccounted looks.
It provides no guarantee for future cohorts, incorrect adjudication, changing
predictions, or live alert arrivals outside the frozen cohort.

## Shared stratified audit comparison

Partition objects by their vector of policy decisions. Randomly permute
each stratum independently, with predetermined prefix looks 8,16,32,...,N_h.
Invert both hypergeometric tails for stratum positive counts, with a union
bound across all strata, tails and looks. The resulting simultaneous
integer count box gives conservative bounds on all policies. For example,
let F be the sum of maximal negative counts among predicted-positive
strata and G the sum of minimal negative counts in other strata. The
class-0 wrong-admission bound is F/(F+G), or 1 if undefined. This is a sharp
maximum over the count box for a defined nonempty class. Unresolved sample
labels widen the interval over all their possible completions.

Compare proportional allocation with an uncertainty-width contraction
proxy per audit cost. Neither is claimed globally optimal. The common
simultaneous count box is useful for many policy endpoints but can be
more conservative than direct risk inversion. No guarantee of lower
sample complexity is asserted.

## Real-data randomized audit replay

Reconstruct four policies from the frozen earlier ZTF nuclear-source
benchmark using its checksum-verified feature cache, 2018 training,
2019 policy fitting and 2020 calibration choices. The 709 2021+ cases
have already been observed; this is a randomized audit simulation on a
fixed real-data cohort, NOT a fresh independent test. The labels are
catalogue AGN versus SN, not independently adjudicated reportability.
Compare selected rich-feature and physical learned policies, recalibrated
rich fixed12, and conservative physical fixed12. The policy choices and
scores remain fixed across audit seeds. Randomly reveal the stored class
labels according to each audit design, and choose maximal coverage among
policies with both upper risk bounds <=0.10. Twenty seeds per design.
This tests finite-cohort risk estimation and audit efficiency, not actual
spectroscopic cost, label availability, scientific discovery, or model novelty.

Reproduce after generating the earlier verified rich feature cache:

    python -m scripts.benchmark_cohort_audit --cache <rich-feature-cache> --reference research/evidence-revision/value_stopping_replay.json --output <result.json>

## Private prospective audit procedure

An offline CLI consumes a closed preregistered prospective study from the
existing durable SQLite ledger and verifies its stored decision digests.
Only the paired comparator-available cohort is included. It freezes
current/baseline decisions, records excluded comparators, binds a random
seed into the manifest digest, and defaults to the direct uniform design.
Keep the original manifest and every successive session version in private
durable storage. Publish or independently timestamp the manifest digest
before audit labels are revealed; do not regenerate seeds until a desirable
certificate appears. Hashes detect accidental modifications but do not
authenticate operators. The CLI cannot prove independent adjudication or
an honest randomization protocol.

    python -m astroscout.cohort_audit_session freeze --state <state> --study-id <id> --output <frozen.json>
    python -m astroscout.cohort_audit_session request --session <frozen.json> --budget 40 --output <pending.json> --blind-output <blind.json>
    python -m astroscout.cohort_audit_session resolve --session <pending.json> --labels <labels.json> --output <next.json> --certificate <certificate.json>

If the cohort contains fewer than 40 objects, request its full size. Later
requests use the additional budget to reach the next declared look.
The blinded export uses id as the decision identifier. Return decision_id,
label (0 or 1), source=independent_adjudication, blinded=true, evidence_ref
and adjudicated_utc per the existing prospective label contract, or
decision_id, label=null, status=unresolved. Return exactly one record for
every requested object, even if no independent label is obtainable. Session
replay verifies the requested ordering and adjudication records. The output
is a class-wise risk bound, not an automated admission flag. It is possible
that no policy can be certified even after all obtainable audits. Existing
scientific reporting rules, private egress, numbering and deployment
restrictions remain unchanged. No real prospective session was performed.

## Completed results

| Frozen policy | Coverage | Class-0 wrong admission | Class-1 wrong admission |
|---|---:|---:|---:|
| rich_learned | 0.5599 | 0.0901 | 0.0106 |
| physical_learned | 0.7320 | 0.1171 | 0.0239 |
| rich_fixed12 | 0.4175 | 0.0901 | 0.0000 |
| physical_conservative | 0.2087 | 0.0000 | 0.0133 |

| Audit budget | Proportional: any certified | Width: any certified | Direct: any certified | Direct: mean rich-policy class-0 upper |
|---:|---:|---:|---:|---:|
| 40 | 0.00 | 0.00 | 0.00 | 0.4414 |
| 80 | 0.00 | 0.00 | 0.00 | 0.3005 |
| 160 | 0.00 | 0.00 | 0.35 | 0.2166 |
| 320 | 0.45 | 0.80 | 1.00 | 0.1657 |
| 480 | 1.00 | 1.00 | 1.00 | 0.1415 |
| 709 | 1.00 | 1.00 | 1.00 | 0.0901 |

At budget 320, the uniform direct design certifies the conservative policy in all 20 runs, versus 16/20 for width allocation and 9/20 for proportional allocation. Coverage is only 20.87% for that conservative policy. Neither design certifies the rich learned policy at 480; its actual class-0 risk of 9.01% is close to the 10% threshold. Full audit certifies that policy at 55.99% coverage and rejects the physical learned policy (11.71% class-0 risk). There are no observed bound violations across these 20-seed runs, but the runs reuse one fixed cohort and do not establish an empirical 95% guarantee. The exact design-based argument supplies the stated conditional guarantee; the experiment illustrates the substantial cost and conservatism. The direct design is the preferred offline research default, not the stratified proxy. The class-wise endpoint is not sufficient alone for safe scientific release, particularly with rare positives.

Full local regression: 271 tests and 11 subtests passed. Tests enumerate finite-population count interval coverage for population sizes up to 12 and conditional direct risk bounds for sizes up to 8, including unknown class sizes and unresolved completions. Existing main and private archive are unchanged. No independent new external cohort or published-model head-to-head was completed; this remains a statistical-method contribution, not proof of top-journal readiness.

## Targeted false-clearance audit (follow-up)

The earlier class-conditional wrong-admission risk is not the false-discovery proportion among positive decisions. The new default offline design samples each frozen policy's admitted and nonadmitted sets directly. It inverts the exact hypergeometric upper tail for the number of wrong positive decisions and the number of positives among nonadmitted objects, respectively. No positives admitted means an undefined false-clearance proportion, not a zero-risk certificate. Each set uses an independently seeded random permutation and predetermined prefix looks; Bonferroni correction across all sets and looks provides simultaneous one-sided coverage. Shared adjudications are reused only within a policy's declared random prefix, and every unresolved label counts in the adverse direction. Adaptive choice of next affordable prefix does not invalidate the simultaneous bounds. The guarantee is for fixed finite-cohort proportions, not population FDR, future discoveries, or automatic reporting.

The existing 709-object replay gives actual false-clearance proportions 11.67% (rich learned, 257 positives), 11.57% (physical learned, 337 positives), and 10.38% (rich fixed12, 289 positives). The conservative physical policy admits zero positives. Thus none passes a 10% false-clearance threshold, even with complete labels. This is a substantive negative result. The prior class-conditional certificate cannot be interpreted as a discovery purity guarantee. Twenty-seed audit replay compares targeted and uniform designs; at 320 labels the rich learned mean upper bound is 13.81% versus 19.49%, but the physical and fixed12 bounds do not consistently favor targeting. Neither design certifies a nonempty positive set. Do not tune on this previously observed cohort. No new test set introduced.

The offline session now supports --design targeted (default), uniform, or stratified. Existing sessions retain their original design. The targeted certificate reports false_clearance_upper and nonadmitted_positive_upper, not the earlier class-conditional endpoint; these are complementary, not interchangeable. No scientific gate or automatic submission changes. Results: research/evidence-revision/targeted_audit_replay.json. Full regression: 273 tests and 11 subtests passed. Actual future independent labels remain necessary.
