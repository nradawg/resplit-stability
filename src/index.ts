/**
 * resplit-stability: assign records to train and eval buckets so the split
 * stays stable as the corpus grows.
 *
 * The obvious implementation shuffles the record array with a seeded Fisher
 * Yates and slices the first 90 percent into train. It is fully deterministic
 * for a fixed corpus, so the test everybody writes (same seed, same split)
 * passes, and the eval fraction is exact on every run.
 *
 * The permutation depends on the array's length and order. Append next week's
 * 1000 rows and everything reshuffles: roughly 90 percent of last week's eval
 * rows land in train. Those rows were already scored, already tuned against
 * and already reported. Nothing raises an error, no fold size looks wrong, and
 * there is no diff to notice, because the only artefact anybody keeps is the
 * seed and the seed did not change.
 *
 * Hashing a stable key into the unit interval and comparing against a
 * threshold fixes the migration, since a record's position depends on nothing
 * but its own key. It also makes a 5 percent holdout a strict subset of a 10
 * percent one. What it gives up is exact fold sizes and any per class
 * balancing, and it collapses the moment a record is edited and reissued under
 * a new key.
 *
 * This module keeps the hash as the backbone and covers what it gives up:
 *
 *   - `mode: 'quantile'` calibrates thresholds against the corpus for exact
 *     fold sizes, per stratum when the records carry one.
 *   - `options.previous` pins every record the last run already assigned, so
 *     calibration only ever places records that have never had a bucket.
 *   - `supersedes` lets a reissued record inherit the retired key's bucket,
 *     which is the one case a pure hash cannot survive.
 *   - Whatever pinning cannot repair is reported as drift, or refused, rather
 *     than delivered as a holdout that is not the size you named.
 *
 * ```ts
 * import { planSplit, serializeManifest, assertStable } from 'resplit-stability';
 *
 * const plan = planSplit(records, {
 *   buckets: [{ name: 'eval', fraction: 0.1 }, { name: 'train', fraction: 0.9 }],
 *   salt: 'intent-classifier-2026',
 *   mode: 'quantile',
 *   previous: lastWeek,
 * });
 *
 * assertStable(lastWeek, plan.manifest, { holdout: ['eval'] });
 * writeFileSync('split.json', serializeManifest(plan.manifest));
 * ```
 */

import { SplitError } from './errors.js';
import {
  assertSalt,
  bucketForScore,
  layoutBuckets,
  rawScore,
  type BucketSpec,
} from './scoring.js';

export { SplitError, type SplitErrorCode } from './errors.js';

export {
  scoreOf,
  layoutBuckets,
  bucketForScore,
  fingerprintOf,
  largestRemainder,
  type BucketSpec,
  type BucketLayout,
  type SplitMode,
  type FingerprintInput,
} from './scoring.js';

export {
  serializeManifest,
  parseManifest,
  validateManifest,
  assertManifestCompatible,
  lookupEntry,
  MANIFEST_VERSION,
  type SplitManifest,
  type ManifestEntry,
  type CompatibilityExpectation,
} from './manifest.js';

export {
  planSplit,
  type SplitRecord,
  type PlanOptions,
  type SplitPlan,
  type Assignment,
  type Origin,
  type BucketCount,
  type ScopeReport,
  type DriftFinding,
  type DriftPolicy,
  type DanglingPolicy,
} from './plan.js';

export {
  compareManifests,
  assertStable,
  type Migration,
  type StabilityReport,
  type CompareOptions,
} from './verify.js';

export interface AssignOptions {
  readonly buckets: readonly BucketSpec[];
  readonly salt: string;
}

/**
 * The bucket for a single key, with no corpus and no manifest.
 *
 * Always hash mode: there is nothing to calibrate against and nothing to pin.
 * Use it in a streaming ingest path or an online service where the record
 * arrives alone, and accept that fold sizes will be approximate. The answer
 * agrees with `planSplit` in hash mode for any record that is not pinned.
 */
export function assignBucket(key: string, options: AssignOptions): string {
  if (options === null || typeof options !== 'object') {
    throw new SplitError(
      'assignBucket needs an options object carrying the bucket list and the salt, so that a single record is placed by exactly the same rules as a whole corpus.',
      'badConfig',
      { received: options },
    );
  }
  if (typeof key !== 'string' || key.length === 0) {
    throw new SplitError(
      'assignBucket needs a non empty string key. The key is the only input that decides the bucket, so there is no sensible answer without one.',
      'badRecord',
      { key },
    );
  }
  const salt = assertSalt(options.salt);
  const layouts = layoutBuckets(options.buckets);
  return bucketForScore(layouts, rawScore(key, salt)).name;
}
