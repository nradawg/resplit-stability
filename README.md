# resplit-stability

Assign records to train and eval buckets so the split stays stable as the corpus grows.

```ts
import { planSplit, serializeManifest, assertStable } from 'resplit-stability';

const plan = planSplit(records, {
  buckets: [
    { name: 'eval', fraction: 0.1 },
    { name: 'train', fraction: 0.9 },
  ],
  salt: 'intent-classifier-2026',   // required, no default
  mode: 'quantile',                 // exact fold sizes
  previous: lastWeeksManifest,      // records already assigned never move
});

assertStable(lastWeeksManifest, plan.manifest, { holdout: ['eval'] });
writeFileSync('split.json', serializeManifest(plan.manifest));
```

`records` is `{ key, stratum?, supersedes? }[]`. The key is a stable identity, the stratum is a class label to balance across, and `supersedes` names the retired key a reissued record replaces.

## The shuffle is deterministic and still wrong

The obvious implementation shuffles the record array with a seeded Fisher Yates and slices the first 90 percent into train. Every property you would think to check is true of it. Same seed, same corpus, same split. Fold sizes exact on every run, no rounding, no leftovers. It is four lines long and it passes the test everybody writes.

The permutation is a function of the array. Its length, and the order of the elements in it. Append next week's 1000 rows:

```
week 1:  1000 records, seed 1234  ->  100 in eval
week 2:  2000 records, seed 1234  ->  200 in eval

of week 1's 100 eval records, 90 are now in train
```

Those 90 rows were scored. They were tuned against. They went into a number somebody reported. Now they are training data, and nothing in the pipeline says so: no error, no warning, no fold size out of place, and no diff to notice, because the only artefact anybody keeps is the seed and the seed did not change. The check that would catch it is the one nobody writes, because the naive split gives you no artefact to compare against.

The test for it lives in `test/stability.test.ts`, and the naive implementation is in there so you can watch it fail.

## Hashing fixes the migration and gives up two things

Hash a stable record key into the unit interval, compare against a threshold, done. A record's position now depends on its own key and nothing else, so the corpus can double and no existing record moves. As a bonus the holdouts nest: because bucket 0 always owns the lowest scores, a 5 percent holdout is a strict subset of the 10 percent one, and shrinking the holdout never pulls in a record that used to be in train.

What it gives up:

**Exact fold sizes.** A 10 percent holdout over 437 records lands near 44, not on it. Over 100 records the spread is wide enough to matter.

**Per class balancing.** Every stratum gets the same threshold and therefore the same expected fraction, but a rare class with 37 examples gets whatever the binomial hands it.

**Survival of a key change.** A record that gets edited and reissued under a new key hashes to a new score. The row was in eval on Monday and is in train on Friday, and the reason is a content edit somewhere upstream.

## What this module does instead

Three mechanisms, each covering what the previous one gives up.

**Hashing is the backbone.** `scoreOf(key, salt)` is SHA-256 over a length framed `(scheme, salt, key)`, read as 48 bits over 2^48. Six bytes stays under 2^53, so the score is exactly representable and the comparison against a threshold cannot land differently on two machines. The framing is not decoration: without it, salt `"ab"` with key `"c"` hashes the same bytes as salt `"a"` with key `"bc"`, and two split namespaces meant to be independent would hand out identical assignments.

The salt is required and there is no default, because a default salt is a published salt. Anyone holding the record keys could recompute the assignment and tell you which rows are in your holdout, which is the one thing a holdout exists to withhold.

**`mode: 'quantile'` recovers exact sizes.** Instead of comparing scores to the spec, it sorts them and cuts at the empirical quantile, per stratum, with integer targets from largest remainder rounding so they sum to the stratum size exactly. Records are sorted by score rather than by arrival order, which keeps the plan independent of whatever `ORDER BY` produced the corpus, and keeps the nesting property intact, because the records chosen for the first bucket are still the ones nearest zero.

That is exactly what hashing bought, given straight back: a threshold derived from the corpus moves when the corpus does.

**`options.previous` pins.** A record found in the previous manifest keeps its bucket unconditionally, and calibration only ever allocates records that have never had one. Pinned records are counted against their bucket's target first, so the new records fill whatever deficit history left. The quotas always sum to at least the number of unpinned records, so the walk never runs out of room.

Hashing gives insertion stability, calibration gives exact sizes, pinning is what lets you have both.

**`supersedes` covers the key change.** A reissued record declares the retired key it replaces and inherits its bucket, so an edit is a content change rather than a resplit. Every ambiguous form of the declaration is refused rather than guessed at, because each guess silently unpins a record: two records claiming the same retired key, a record superseding itself, a record superseding one that is still in the corpus, and a retired key no manifest has ever heard of.

**What pinning cannot repair is reported.** If enough history accumulates that the pinned records alone overfill a bucket, no allocation of new records will bring the realised sizes back to the spec. The run raises `driftExceeded` rather than quietly delivering a holdout that is nothing like the 10 percent you will describe it as.

## The manifest is the artefact the naive version never produces

```json
{
  "version": 1,
  "fingerprint": "0e3a...",
  "mode": "quantile",
  "stratified": false,
  "buckets": [{ "name": "eval", "fraction": 0.1 }, { "name": "train", "fraction": 0.9 }],
  "entries": { "r0": { "bucket": "train", "stratum": null } }
}
```

Entry keys are written in sorted order so a change to an unrelated query does not rewrite the whole file and bury the one record that actually moved. The salt is not in there: the fingerprint is a digest of the salt, the bucket layout, the mode and the stratification, which is enough for the next run to prove it is operating under the same rules without the file carrying the value that keeps holdout membership unguessable.

Handing `planSplit` a manifest built under a different salt or a different bucket layout does not fail loudly on its own. Every stored key would still be found and pinned while every new record got scored under the new rules, producing one corpus split two ways with nothing in the output to show it. So `assertManifestCompatible` refuses, and names what changed.

`compareManifests` and `assertStable` ask the question the naive split cannot answer: of the records present in both runs, how many changed bucket, and how many of those left a holdout. They run against any manifest, including one you built from a competing implementation, which is the point. A stability check that only ever runs on this module's output proves nothing except that this module agrees with itself.

## Drift is only checked where the tolerance is achievable

The best any integer allocation can do for a bucket in a scope of `n` records is about `1/(2n)` from the requested fraction. A scope smaller than `0.5 / tolerance` therefore fails the check no matter what this module does, so those scopes are reported in `plan.unmeasurable` rather than flagged as failures. Flagging them would be noise, and noise trains you to ignore the real thing.

With the default tolerance of 0.05, that floor is 10 records.

## Known limitations

**Hash mode will trip the default drift check on small corpora.** That is not a bug, it is the tradeoff being reported: a 10 percent holdout over 200 records has a standard deviation of about 2 percentage points, so a tolerance of 0.05 is only two and a half deviations wide. Use `mode: 'quantile'` if you need the sizes, raise the tolerance if the spread is acceptable, or set `onDrift: 'report'` and read `plan.drift` yourself.

**Quantile mode is only insertion stable when you pin.** With no previous manifest, growth moves the records straddling the boundary. It is a much smaller effect than a reshuffle (a corpus that doubled moved 8 records out of 1000 in the test fixture, all of them into the holdout rather than out of it) but it is not zero, and only zero is worth claiming.

**Undeclared key churn is reported, not prevented.** If a record is edited, reissued under a new key, and nobody sets `supersedes`, the old key lands in `plan.retired` and the new one in `plan.counts.fresh`. Nothing here can tell that apart from a genuine deletion followed by unrelated growth, so a batch that retires 300 keys and introduces 300 fresh ones is worth looking at by hand.

**Pinning is unconditional, including when it is wrong.** If a record's stratum changes between runs it keeps its bucket, which is what you want for stability and does shift the stratum targets. The counts in `plan.strata` are computed after pinning, so the effect is visible, but the module will not rebalance it away.

**The whole corpus has to be materialised.** `planSplit` needs every record at once to report how far the realised split is from the one you asked for. For a streaming path, `assignBucket(key, { salt, buckets })` places one record with no corpus and no manifest, in hash mode only.

**Bucket names and the salt are part of the identity of a split.** Renaming a bucket or changing the salt is a resplit, and the fingerprint check will say so rather than let it through. There is no migration path other than starting a fresh manifest and accepting that the earlier evaluation numbers belong to the old split.

## Test

```bash
npm install
npm test   # 121 tests: insertion stability, key reissue, drift, manifest tampering
```

The suite includes a working seeded Fisher Yates split so the failure mode is demonstrated rather than described.

## License

MIT
