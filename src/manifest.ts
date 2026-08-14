import { SplitError, describe, sample } from './errors.js';
import type { BucketSpec, SplitMode } from './scoring.js';

/**
 * The manifest is the durable record of who is where.
 *
 * Hashing alone is insertion stable, so in principle you never need to store
 * anything. In practice you do, for the one case hashing cannot survive: a
 * record that gets edited and reissued under a new key. Its new key hashes to
 * a new score, the score lands wherever it lands, and a row you already scored
 * in eval quietly reappears in train. The manifest is what lets a later run
 * say "I have seen this record before, it stays where it was".
 *
 * It also carries the fingerprint, which is what turns a changed salt or a
 * changed bucket layout from a silent full reshuffle into a refusal.
 */

export interface ManifestEntry {
  readonly bucket: string;
  /** The stratum this record was in when it was assigned, or null if unstratified. */
  readonly stratum: string | null;
}

export interface SplitManifest {
  readonly version: 1;
  /** Digest of salt, bucket layout, mode and stratification. Not reversible. */
  readonly fingerprint: string;
  readonly mode: SplitMode;
  readonly stratified: boolean;
  readonly buckets: readonly BucketSpec[];
  readonly entries: Readonly<Record<string, ManifestEntry>>;
}

export const MANIFEST_VERSION = 1;

/**
 * Builds the entries table with a null prototype.
 *
 * A record whose split key is the literal string "__proto__" would otherwise
 * not become an own property at all: the assignment would mutate the object's
 * prototype and the record would vanish from the manifest without an error.
 * That single missing entry is enough to unpin one record on the next run.
 */
export function emptyEntries(): Record<string, ManifestEntry> {
  return Object.create(null) as Record<string, ManifestEntry>;
}

export function lookupEntry(
  manifest: SplitManifest,
  key: string,
): ManifestEntry | undefined {
  return Object.prototype.hasOwnProperty.call(manifest.entries, key)
    ? manifest.entries[key]
    : undefined;
}

/**
 * Serialises to JSON with entry keys in sorted order.
 *
 * Manifests live in version control. If the key order followed insertion order
 * it would follow the order rows came out of a query, so an unrelated change
 * to an ORDER BY clause would rewrite the whole file and bury the one record
 * that actually moved. Sorting makes the diff show exactly what changed.
 */
export function serializeManifest(manifest: SplitManifest, indent = 2): string {
  const keys = Object.keys(manifest.entries).sort();
  // Null prototype for the same reason as `emptyEntries`: a split key of
  // "__proto__" assigned onto a plain object literal never becomes an own
  // property, so the record would drop out of the serialised manifest.
  const entries = emptyEntries();
  for (const key of keys) {
    const entry = manifest.entries[key];
    if (entry === undefined) continue;
    entries[key] = { bucket: entry.bucket, stratum: entry.stratum };
  }
  const shaped = {
    version: manifest.version,
    fingerprint: manifest.fingerprint,
    mode: manifest.mode,
    stratified: manifest.stratified,
    buckets: manifest.buckets.map((bucket) => ({ name: bucket.name, fraction: bucket.fraction })),
    entries,
  };
  return `${JSON.stringify(shaped, null, indent)}\n`;
}

function bad(message: string, details: Record<string, unknown> = {}): SplitError {
  return new SplitError(message, 'malformedManifest', details);
}

/**
 * Parses and fully validates a manifest.
 *
 * Everything here is checked rather than trusted because the manifest is a
 * file on disk that people edit by hand when a split goes wrong. A silently
 * accepted bad entry does not throw, it just unpins one record, and an
 * unpinned record is the exact failure this module exists to prevent.
 */
export function parseManifest(json: string): SplitManifest {
  if (typeof json !== 'string') {
    throw bad(
      `A manifest must be parsed from a JSON string, but ${describe(json)} was supplied. Read the manifest file to a string first, or pass the object straight through if you already have one.`,
      { received: json },
    );
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(json) as unknown;
  } catch (cause) {
    throw bad(
      `The manifest is not valid JSON: ${cause instanceof Error ? cause.message : String(cause)}. A truncated or partially written manifest cannot be repaired by guessing, because the missing entries are exactly the records that would silently move. Restore the file from version control and rerun.`,
      { cause },
    );
  }
  return validateManifest(parsed);
}

export function validateManifest(value: unknown): SplitManifest {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw bad(
      `A manifest must be an object, but it was ${describe(value)}. Pass the value returned as plan.manifest, or the result of parseManifest.`,
      { received: value },
    );
  }
  const raw = value as Record<string, unknown>;

  if (raw.version !== MANIFEST_VERSION) {
    throw bad(
      `This manifest declares version ${describe(raw.version)}, but this build of resplit-stability only understands version ${MANIFEST_VERSION}. Reading it under the wrong version would risk interpreting the stored assignments against a different scoring scheme, so the split is refused rather than reinterpreted. Regenerate the manifest with a matching version of the library.`,
      { version: raw.version },
    );
  }

  const fingerprint = raw.fingerprint;
  if (typeof fingerprint !== 'string' || fingerprint.length === 0) {
    throw bad(
      `The manifest has no usable fingerprint (found ${describe(fingerprint)}). The fingerprint is the only evidence that the stored assignments were produced under the same salt and bucket layout you are about to use, so a manifest without one cannot be trusted to pin anything.`,
      { fingerprint },
    );
  }

  const mode = raw.mode;
  if (mode !== 'hash' && mode !== 'quantile') {
    throw bad(
      `The manifest declares mode ${describe(mode)}, but the only modes are "hash" and "quantile". A mode this module does not recognise means the stored assignments were produced by rules it cannot reproduce.`,
      { mode },
    );
  }

  const stratified = raw.stratified;
  if (typeof stratified !== 'boolean') {
    throw bad(
      `The manifest field "stratified" must be true or false, but it was ${describe(stratified)}. Whether the previous run balanced per stratum changes what the stored counts mean, so it cannot be inferred.`,
      { stratified },
    );
  }

  const buckets = raw.buckets;
  if (!Array.isArray(buckets) || buckets.length === 0) {
    throw bad(
      `The manifest must list the buckets it was built with, but "buckets" was ${describe(buckets)}. Without them there is no way to check that a stored assignment still names a bucket that exists.`,
      { buckets },
    );
  }
  const specs: BucketSpec[] = [];
  const known = new Set<string>();
  for (let index = 0; index < buckets.length; index += 1) {
    const bucket = buckets[index] as unknown;
    if (bucket === null || typeof bucket !== 'object') {
      throw bad(
        `Bucket at position ${index} of the manifest is ${describe(bucket)} rather than an object with a name and a fraction. Repair the manifest or regenerate it from a run you trust.`,
        { index, bucket },
      );
    }
    const entry = bucket as Record<string, unknown>;
    if (typeof entry.name !== 'string' || entry.name.length === 0) {
      throw bad(
        `Bucket at position ${index} of the manifest has name ${describe(entry.name)}, which cannot be matched against the bucket list you passed in. Repair the manifest or regenerate it.`,
        { index, name: entry.name },
      );
    }
    if (typeof entry.fraction !== 'number' || !Number.isFinite(entry.fraction)) {
      throw bad(
        `Bucket ${JSON.stringify(entry.name)} in the manifest has fraction ${describe(entry.fraction)}, which is not a finite number. Repair the manifest or regenerate it.`,
        { index, fraction: entry.fraction },
      );
    }
    specs.push({ name: entry.name, fraction: entry.fraction });
    known.add(entry.name);
  }

  const rawEntries = raw.entries;
  if (rawEntries === null || typeof rawEntries !== 'object' || Array.isArray(rawEntries)) {
    throw bad(
      `The manifest field "entries" must be an object mapping split keys to assignments, but it was ${describe(rawEntries)}. An empty object is fine for a first run; a missing one is not, because it is indistinguishable from a manifest whose contents were lost.`,
      { entries: rawEntries },
    );
  }

  const entries = emptyEntries();
  const unknownBuckets: string[] = [];
  for (const [key, candidate] of Object.entries(rawEntries as Record<string, unknown>)) {
    if (key.length === 0) {
      throw bad(
        'The manifest contains an entry under the empty string. An empty split key cannot identify a record, so there is no way to tell which row it was meant to pin. Remove the entry or regenerate the manifest.',
        { key },
      );
    }
    if (candidate === null || typeof candidate !== 'object' || Array.isArray(candidate)) {
      throw bad(
        `The manifest entry for ${JSON.stringify(key)} is ${describe(candidate)} rather than an object with a bucket and a stratum. Repair the manifest or regenerate it.`,
        { key, entry: candidate },
      );
    }
    const shaped = candidate as Record<string, unknown>;
    if (typeof shaped.bucket !== 'string' || shaped.bucket.length === 0) {
      throw bad(
        `The manifest entry for ${JSON.stringify(key)} names bucket ${describe(shaped.bucket)}, which is not a usable bucket name. Repair the manifest or regenerate it.`,
        { key, bucket: shaped.bucket },
      );
    }
    if (!known.has(shaped.bucket)) unknownBuckets.push(shaped.bucket);
    const stratum = shaped.stratum;
    if (stratum !== null && typeof stratum !== 'string') {
      throw bad(
        `The manifest entry for ${JSON.stringify(key)} has stratum ${describe(stratum)}, but a stratum must be a string or null. Repair the manifest or regenerate it.`,
        { key, stratum },
      );
    }
    entries[key] = { bucket: shaped.bucket, stratum };
  }

  if (unknownBuckets.length > 0) {
    const distinct = [...new Set(unknownBuckets)].sort();
    throw bad(
      `The manifest pins records to bucket names that its own bucket list does not contain: ${sample(distinct)}. Those records could not be placed anywhere, and dropping them would silently unpin the exact rows a hand edit was trying to protect. Fix the bucket list, or remove the stale entries deliberately.`,
      { unknownBuckets: distinct },
    );
  }

  return { version: MANIFEST_VERSION, fingerprint, mode, stratified, buckets: specs, entries };
}

export interface CompatibilityExpectation {
  readonly fingerprint: string;
  readonly mode: SplitMode;
  readonly stratified: boolean;
  readonly buckets: readonly BucketSpec[];
}

/**
 * Refuses a manifest that was produced under different rules.
 *
 * Reusing it would not fail loudly. Every stored key would still be found and
 * pinned, so the run would look successful, while every new record would be
 * scored under the new salt or laid out against new boundaries. The result is
 * a corpus split by two incompatible schemes at once, which no downstream
 * report would reveal.
 */
export function assertManifestCompatible(
  previous: SplitManifest,
  expected: CompatibilityExpectation,
): void {
  if (previous.fingerprint === expected.fingerprint) return;

  const differences: string[] = [];
  if (previous.mode !== expected.mode) {
    differences.push(
      `the mode changed from ${JSON.stringify(previous.mode)} to ${JSON.stringify(expected.mode)}`,
    );
  }
  if (previous.stratified !== expected.stratified) {
    differences.push(
      previous.stratified
        ? 'the previous run balanced per stratum and this one does not, because no record in the current corpus carries a stratum'
        : 'this run balances per stratum and the previous one did not, because the current records carry a stratum and the previous ones did not',
    );
  }
  const before = previous.buckets.map((bucket) => `${bucket.name}=${bucket.fraction}`).join(', ');
  const after = expected.buckets.map((bucket) => `${bucket.name}=${bucket.fraction}`).join(', ');
  if (before !== after) {
    differences.push(`the buckets changed from [${before}] to [${after}]`);
  }
  if (differences.length === 0) {
    differences.push(
      'the salt changed, which is the only remaining input to the fingerprint and the one the manifest deliberately does not store in the clear',
    );
  }

  throw new SplitError(
    `This manifest was produced under different rules: ${differences.join('; ')}. Pinning against it would keep every previously seen record where it was while scoring every new record under the new rules, producing one corpus split two ways with nothing in the output to show it. If the change is intended, start a fresh manifest and treat the result as a new split whose earlier evaluation numbers no longer apply.`,
    'manifestMismatch',
    {
      previousFingerprint: previous.fingerprint,
      expectedFingerprint: expected.fingerprint,
      differences,
    },
  );
}
