import { SplitError, describe, sample } from './errors.js';
import { lookupEntry, validateManifest, type SplitManifest } from './manifest.js';

/**
 * Comparing two manifests is how the failure becomes visible.
 *
 * A split that reshuffles on every append does not throw and does not produce
 * a diff anybody reads. The corpus grew, the fold sizes are still exactly 90
 * and 10 percent, the seed is unchanged and the "same seed, same split" test
 * still passes. The only place the damage shows up is in the answer to a
 * question nobody asks the code: of the records that were in the holdout last
 * time, how many are in training now?
 *
 * `compareManifests` asks it, and `assertStable` makes the answer a test
 * failure.
 */

export interface Migration {
  readonly key: string;
  readonly from: string;
  readonly to: string;
}

export interface StabilityReport {
  /** Records present in both manifests. Migration rates are over this count. */
  readonly compared: number;
  readonly migrations: readonly Migration[];
  /** Keys in the later manifest only. Growth, which is expected. */
  readonly added: readonly string[];
  /** Keys in the earlier manifest only. Deletions or undeclared reissues. */
  readonly removed: readonly string[];
  readonly stable: boolean;
  readonly migrationRate: number;
  /** Migrations that left one of the named holdout buckets. */
  readonly holdoutLeaks: readonly Migration[];
  readonly holdoutLeakRate: number;
  /** True when the two manifests were built under different rules. */
  readonly fingerprintChanged: boolean;
}

export interface CompareOptions {
  /**
   * Buckets whose contents have already been scored. Leaving one of these is
   * worse than an ordinary migration, because the record has been reported on.
   */
  readonly holdout?: readonly string[];
  /**
   * Allow comparing manifests built under different salts or layouts. Off by
   * default: such a comparison reports near total migration and means nothing
   * beyond "these are different splits".
   */
  readonly allowFingerprintChange?: boolean;
}

export function compareManifests(
  before: SplitManifest,
  after: SplitManifest,
  options: CompareOptions = {},
): StabilityReport {
  const earlier = validateManifest(before);
  const later = validateManifest(after);

  const fingerprintChanged = earlier.fingerprint !== later.fingerprint;
  if (fingerprintChanged && options.allowFingerprintChange !== true) {
    throw new SplitError(
      `These two manifests were built under different rules (fingerprints ${earlier.fingerprint} and ${later.fingerprint}), so almost every record will look like it migrated and the migration rate will not mean what it appears to mean. If you deliberately changed the salt, the bucket layout, the mode or the stratification and want to see the damage, pass allowFingerprintChange: true. Otherwise one of these manifests is from the wrong run.`,
      'manifestMismatch',
      { before: earlier.fingerprint, after: later.fingerprint },
    );
  }

  const holdout = normalizeHoldout(options.holdout, later);

  const migrations: Migration[] = [];
  const removed: string[] = [];
  let compared = 0;

  for (const key of Object.keys(earlier.entries)) {
    const from = lookupEntry(earlier, key);
    if (from === undefined) continue;
    const to = lookupEntry(later, key);
    if (to === undefined) {
      removed.push(key);
      continue;
    }
    compared += 1;
    if (from.bucket !== to.bucket) {
      migrations.push({ key, from: from.bucket, to: to.bucket });
    }
  }

  const added: string[] = [];
  for (const key of Object.keys(later.entries)) {
    if (lookupEntry(earlier, key) === undefined) added.push(key);
  }

  migrations.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  added.sort();
  removed.sort();

  const holdoutLeaks = migrations.filter(
    (migration) => holdout.has(migration.from) && !holdout.has(migration.to),
  );

  return {
    compared,
    migrations,
    added,
    removed,
    stable: migrations.length === 0,
    migrationRate: compared === 0 ? 0 : migrations.length / compared,
    holdoutLeaks,
    holdoutLeakRate: compared === 0 ? 0 : holdoutLeaks.length / compared,
    fingerprintChanged,
  };
}

/**
 * Throws when any record that appears in both manifests changed bucket.
 *
 * This is the assertion the naive implementation cannot pass, and the reason
 * it is a separate exported function rather than a flag on the planner: the
 * check has to be runnable against a manifest produced by something other than
 * this module, otherwise it only ever proves that this module agrees with
 * itself.
 */
export function assertStable(
  before: SplitManifest,
  after: SplitManifest,
  options: CompareOptions = {},
): StabilityReport {
  const report = compareManifests(before, after, options);
  if (report.stable) return report;

  const examples = report.migrations
    .slice(0, 5)
    .map((migration) => `${JSON.stringify(migration.key)} moved from ${migration.from} to ${migration.to}`)
    .join('; ');
  const extra = report.migrations.length > 5 ? ` and ${report.migrations.length - 5} more` : '';
  const leakNote =
    report.holdoutLeaks.length > 0
      ? ` ${report.holdoutLeaks.length} of them left a holdout bucket, which means those records were scored, tuned against and reported on before they became training data.`
      : '';

  throw new SplitError(
    `${report.migrations.length} of the ${report.compared} records present in both manifests changed bucket (${(report.migrationRate * 100).toFixed(2)} percent): ${examples}${extra}.${leakNote} A split that moves records it has already assigned is not a split that can be compared across runs. Pass the earlier manifest to planSplit as options.previous so that already assigned records stay where they are.`,
    'unstableSplit',
    {
      migrations: report.migrations.slice(),
      holdoutLeaks: report.holdoutLeaks.slice(),
      compared: report.compared,
    },
  );
}

function normalizeHoldout(
  holdout: readonly string[] | undefined,
  manifest: SplitManifest,
): Set<string> {
  if (holdout === undefined) return new Set();
  if (!Array.isArray(holdout)) {
    throw new SplitError(
      `holdout must be an array of bucket names, but it was ${describe(holdout)}.`,
      'badConfig',
      { holdout },
    );
  }
  const known = new Set(manifest.buckets.map((bucket) => bucket.name));
  const unknown = holdout.filter((name) => !known.has(name));
  if (unknown.length > 0) {
    throw new SplitError(
      `The holdout list names buckets that the manifest does not contain: ${sample(unknown)}. The manifest has ${sample(
        manifest.buckets.map((bucket) => bucket.name),
        manifest.buckets.length,
      )}. A misspelled bucket name would silently report zero leaks, which reads exactly like a clean run.`,
      'badConfig',
      { unknown, known: [...known] },
    );
  }
  return new Set(holdout);
}
