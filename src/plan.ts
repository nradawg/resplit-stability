import { SplitError, describe, sample } from './errors.js';
import {
  assertManifestCompatible,
  emptyEntries,
  lookupEntry,
  validateManifest,
  type ManifestEntry,
  type SplitManifest,
} from './manifest.js';
import {
  assertSalt,
  bucketForScore,
  bucketNames,
  fingerprintOf,
  largestRemainder,
  layoutBuckets,
  rawScore,
  type BucketLayout,
  type BucketSpec,
  type SplitMode,
} from './scoring.js';

/**
 * The planner.
 *
 * Three mechanisms, each covering exactly what the previous one gives up:
 *
 *  1. HASHING makes the assignment a function of the record alone, so
 *     appending next week's rows cannot move last week's. What it gives up is
 *     exact fold sizes: a 10 percent holdout over 400 records lands somewhere
 *     near 40, not on it.
 *
 *  2. QUANTILE CALIBRATION recovers exact sizes by choosing the threshold from
 *     the corpus rather than from the spec. What it gives up is precisely what
 *     hashing bought, because a threshold derived from the corpus moves when
 *     the corpus does.
 *
 *  3. PINNING reconciles them. A record that appears in the previous manifest
 *     keeps its bucket unconditionally, and calibration only ever allocates
 *     the records that have never been assigned. Old rows cannot move; new
 *     rows fill whatever deficit the old ones left.
 *
 * What pinning cannot fix, it reports. If enough history accumulates that the
 * pinned records alone overfill a bucket, no allocation of new records will
 * bring the realised sizes back to the spec, and the run raises drift rather
 * than quietly delivering a 14 percent holdout you will describe in a paper as
 * 10 percent.
 */

export type DriftPolicy = 'error' | 'report';
export type DanglingPolicy = 'error' | 'assign';

export interface SplitRecord {
  /**
   * The stable identity of the record. Anything derived from mutable content
   * will move the record when the content changes, which is the failure this
   * module is built to catch.
   */
  readonly key: string;
  /** Class label to balance across, when the split should be stratified. */
  readonly stratum?: string;
  /** The retired key this record replaces after an edit and reissue. */
  readonly supersedes?: string;
}

export interface PlanOptions {
  readonly buckets: readonly BucketSpec[];
  readonly salt: string;
  /** "hash" is insertion stable but approximate; "quantile" is exact but needs pinning. */
  readonly mode?: SplitMode;
  /** Assignments from the previous run. Records found here never move. */
  readonly previous?: SplitManifest;
  /** Allowed absolute deviation between a realised bucket fraction and its spec. */
  readonly tolerance?: number;
  readonly onDrift?: DriftPolicy;
  readonly onDanglingSupersede?: DanglingPolicy;
}

export type Origin = 'fresh' | 'carried' | 'inherited';

export interface Assignment {
  readonly key: string;
  readonly bucket: string;
  readonly stratum: string | null;
  /** The record's position on the unit interval, for debugging and for ties. */
  readonly score: number;
  /** "carried" came from the manifest by key, "inherited" via supersedes. */
  readonly origin: Origin;
}

export interface BucketCount {
  readonly bucket: string;
  /** The integer size this bucket should have, after largest remainder rounding. */
  readonly target: number;
  readonly actual: number;
  readonly expectedFraction: number;
  readonly actualFraction: number;
  /** actualFraction minus expectedFraction. Signed, so overfill is visible. */
  readonly deviation: number;
}

export interface ScopeReport {
  /** null for the whole corpus, otherwise the stratum name. */
  readonly stratum: string | null;
  readonly size: number;
  readonly buckets: readonly BucketCount[];
  /** False when the scope is too small for the tolerance to be achievable. */
  readonly measured: boolean;
}

export interface DriftFinding extends BucketCount {
  readonly stratum: string | null;
  readonly size: number;
  readonly tolerance: number;
}

export interface SplitPlan {
  readonly assignments: readonly Assignment[];
  readonly byKey: ReadonlyMap<string, Assignment>;
  readonly manifest: SplitManifest;
  readonly mode: SplitMode;
  readonly stratified: boolean;
  /** Corpus wide counts. */
  readonly totals: ScopeReport;
  /** Per stratum counts. Empty when the corpus is unstratified. */
  readonly strata: readonly ScopeReport[];
  readonly counts: { readonly fresh: number; readonly carried: number; readonly inherited: number };
  /** Keys in the previous manifest that no record accounts for. */
  readonly retired: readonly string[];
  readonly drift: readonly DriftFinding[];
  /** Scopes skipped by the drift check because no integer split could pass it. */
  readonly unmeasurable: readonly { readonly stratum: string | null; readonly size: number }[];
}

interface Prepared {
  readonly index: number;
  readonly key: string;
  readonly stratum: string | null;
  readonly score: number;
  bucket: string | null;
  origin: Origin;
}

const DEFAULT_TOLERANCE = 0.05;

export function planSplit(
  records: readonly SplitRecord[],
  options: PlanOptions,
): SplitPlan {
  if (options === null || typeof options !== 'object') {
    throw new SplitError(
      `planSplit needs an options object with at least a bucket list and a salt, but it received ${describe(options)}.`,
      'badConfig',
      { received: options },
    );
  }
  if (!Array.isArray(records)) {
    throw new SplitError(
      `planSplit needs an array of records, but it received ${describe(records)}. Materialise the corpus first: the planner has to see every record at once to report how far the realised split is from the one you asked for.`,
      'badRecord',
      { received: records },
    );
  }

  const salt = assertSalt(options.salt);
  const layouts = layoutBuckets(options.buckets);
  const mode = normalizeMode(options.mode);
  const tolerance = normalizeTolerance(options.tolerance);
  const onDrift = normalizePolicy(options.onDrift, 'onDrift', ['error', 'report'], 'error');
  const onDangling = normalizePolicy(
    options.onDanglingSupersede,
    'onDanglingSupersede',
    ['error', 'assign'],
    'error',
  );

  const prepared = prepareRecords(records, salt);
  const stratified = detectStratification(records, prepared);
  const specs: BucketSpec[] = layouts.map((layout) => ({
    name: layout.name,
    fraction: layout.fraction,
  }));
  const fingerprint = fingerprintOf({ salt, buckets: specs, mode, stratified });

  const previous = options.previous === undefined ? undefined : validateManifest(options.previous);
  if (previous !== undefined) {
    assertManifestCompatible(previous, { fingerprint, mode, stratified, buckets: specs });
    assertManifestBucketsKnown(previous, layouts);
  }

  const inheritedFrom = resolveSupersedes(records, prepared, previous, onDangling);
  pinFromHistory(prepared, previous, inheritedFrom);

  const groups = groupByStratum(prepared, stratified);
  for (const group of groups.values()) {
    if (mode === 'hash') assignByHash(group, layouts);
    else assignByQuantile(group, layouts);
  }

  const assignments = buildAssignments(prepared, layouts);
  const byKey = new Map<string, Assignment>();
  for (const assignment of assignments) byKey.set(assignment.key, assignment);

  const totals = scopeReport(null, assignments, layouts, tolerance);
  const strata: ScopeReport[] = [];
  if (stratified) {
    const names = [...groups.keys()].filter((name): name is string => name !== null).sort();
    for (const name of names) {
      const inScope = assignments.filter((assignment) => assignment.stratum === name);
      strata.push(scopeReport(name, inScope, layouts, tolerance));
    }
  }

  const drift: DriftFinding[] = [];
  const unmeasurable: { stratum: string | null; size: number }[] = [];
  for (const scope of [totals, ...strata]) {
    if (!scope.measured) {
      unmeasurable.push({ stratum: scope.stratum, size: scope.size });
      continue;
    }
    for (const count of scope.buckets) {
      if (Math.abs(count.deviation) > tolerance) {
        drift.push({ ...count, stratum: scope.stratum, size: scope.size, tolerance });
      }
    }
  }
  if (drift.length > 0 && onDrift === 'error') throw driftError(drift, mode, tolerance);

  const counts = { fresh: 0, carried: 0, inherited: 0 };
  const entries = emptyEntries();
  for (const assignment of assignments) {
    counts[assignment.origin] += 1;
    entries[assignment.key] = { bucket: assignment.bucket, stratum: assignment.stratum };
  }

  const retired = collectRetired(previous, prepared, inheritedFrom);

  const manifest: SplitManifest = {
    version: 1,
    fingerprint,
    mode,
    stratified,
    buckets: specs,
    entries,
  };

  return {
    assignments,
    byKey,
    manifest,
    mode,
    stratified,
    totals,
    strata,
    counts,
    retired,
    drift,
    unmeasurable,
  };
}

function normalizeMode(mode: SplitMode | undefined): SplitMode {
  if (mode === undefined) return 'hash';
  if (mode === 'hash' || mode === 'quantile') return mode;
  throw new SplitError(
    `mode must be "hash" or "quantile", but it was ${describe(mode)}. "hash" places each record by its own key so the split survives growth with approximate fold sizes; "quantile" calibrates thresholds against the corpus for exact fold sizes and needs a previous manifest to stay stable.`,
    'badConfig',
    { mode },
  );
}

function normalizeTolerance(tolerance: number | undefined): number {
  if (tolerance === undefined) return DEFAULT_TOLERANCE;
  if (typeof tolerance !== 'number' || !Number.isFinite(tolerance)) {
    throw new SplitError(
      `tolerance must be a finite number, but it was ${describe(tolerance)}. It is the largest absolute gap allowed between a realised bucket fraction and the fraction you asked for, so 0.05 means a 10 percent holdout may land anywhere from 5 to 15 percent without complaint.`,
      'badConfig',
      { tolerance },
    );
  }
  if (tolerance < 0 || tolerance > 1) {
    throw new SplitError(
      `tolerance is ${tolerance}, but it must be between 0 and 1 because it is compared against a difference of two fractions. A value above 1 can never be exceeded and would disable the drift check without saying so.`,
      'badConfig',
      { tolerance },
    );
  }
  return tolerance;
}

function normalizePolicy<T extends string>(
  value: T | undefined,
  label: string,
  allowed: readonly T[],
  fallback: T,
): T {
  if (value === undefined) return fallback;
  if (allowed.includes(value)) return value;
  throw new SplitError(
    `${label} must be one of ${allowed.map((option) => JSON.stringify(option)).join(' or ')}, but it was ${describe(value)}.`,
    'badConfig',
    { label, value },
  );
}

function prepareRecords(records: readonly SplitRecord[], salt: string): Prepared[] {
  const prepared: Prepared[] = [];
  const seen = new Map<string, number>();

  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (record === null || typeof record !== 'object' || Array.isArray(record)) {
      throw new SplitError(
        `Record at position ${index} must be an object with a key, but it was ${describe(record)}. Wrap bare identifiers as { key: id } so the planner can tell an identity apart from a label.`,
        'badRecord',
        { index, record },
      );
    }
    const key = record.key;
    if (typeof key !== 'string' || key.length === 0) {
      throw new SplitError(
        `Record at position ${index} has key ${describe(key)}, but every record needs a non empty string key. The key is the only thing that ties this record to its bucket across runs, so a record without one cannot be kept stable and would be reassigned from scratch every week.`,
        'badRecord',
        { index, key },
      );
    }
    const first = seen.get(key);
    if (first !== undefined) {
      throw new SplitError(
        `The split key ${JSON.stringify(key)} appears at both position ${first} and position ${index}. Duplicate keys mean one of the two records is about to be assigned a bucket it never gets to keep, and if the duplicates are genuinely different records then one of them is training data leaking into evaluation under a borrowed identity. Deduplicate the corpus, or give the records distinct keys.`,
        'duplicateKey',
        { key, first, second: index },
      );
    }
    seen.set(key, index);

    let stratum: string | null = null;
    if (record.stratum !== undefined) {
      if (typeof record.stratum !== 'string' || record.stratum.length === 0) {
        throw new SplitError(
          `Record ${JSON.stringify(key)} has stratum ${describe(record.stratum)}, but a stratum must be a non empty string. Omit the field entirely for an unstratified split; an empty label would become its own class and be balanced separately from the rest.`,
          'badRecord',
          { index, key, stratum: record.stratum },
        );
      }
      stratum = record.stratum;
    }

    if (record.supersedes !== undefined) {
      if (typeof record.supersedes !== 'string' || record.supersedes.length === 0) {
        throw new SplitError(
          `Record ${JSON.stringify(key)} has supersedes ${describe(record.supersedes)}, but it must be a non empty string naming the retired key this record replaces. Omit the field if this record is not a reissue.`,
          'badRecord',
          { index, key, supersedes: record.supersedes },
        );
      }
      if (record.supersedes === key) {
        throw new SplitError(
          `Record ${JSON.stringify(key)} supersedes itself. A record that replaces its own key is already pinned by key alone, so the field is either a copy paste mistake or the sign that two different identities were collapsed into one.`,
          'badRecord',
          { index, key },
        );
      }
    }

    prepared.push({
      index,
      key,
      stratum,
      score: rawScore(key, salt),
      bucket: null,
      origin: 'fresh',
    });
  }

  return prepared;
}

/**
 * Stratification is inferred, and a corpus that half declares it is refused.
 *
 * Treating the records without a stratum as one big unlabelled class would
 * balance the labelled classes against each other and leave the rest to
 * chance, which looks like a stratified split in the report and is not one.
 * Treating the whole corpus as unstratified would silently discard the labels
 * the caller took the trouble to attach.
 */
function detectStratification(records: readonly SplitRecord[], prepared: readonly Prepared[]): boolean {
  let withStratum: Prepared | undefined;
  let withoutStratum: Prepared | undefined;
  for (const item of prepared) {
    if (item.stratum === null) withoutStratum ??= item;
    else withStratum ??= item;
    if (withStratum !== undefined && withoutStratum !== undefined) break;
  }
  if (withStratum !== undefined && withoutStratum !== undefined) {
    throw new SplitError(
      `Record ${JSON.stringify(withStratum.key)} declares a stratum and record ${JSON.stringify(withoutStratum.key)} does not, so it is impossible to tell whether this split is meant to be balanced per class. Guessing either way is wrong: folding the unlabelled records into one implicit class balances the real classes against a bucket of leftovers, and ignoring the labels throws away the balancing you asked for. Give every record a stratum, or none of them.`,
      'mixedStratification',
      {
        labelled: withStratum.key,
        unlabelled: withoutStratum.key,
        total: records.length,
      },
    );
  }
  return withStratum !== undefined;
}

/**
 * Resolves `supersedes` into inherited buckets.
 *
 * This is the answer to the case pure hashing cannot survive. A record edited
 * and reissued under a new key hashes to a new score, and a row that was in
 * eval last week lands wherever the new score falls. Declaring the retired key
 * lets the new record inherit the old bucket, so the reissue is a content
 * change rather than a resplit.
 *
 * Every ambiguous form of the declaration is refused, because each one silently
 * unpins a record if it is guessed at instead.
 */
function resolveSupersedes(
  records: readonly SplitRecord[],
  prepared: readonly Prepared[],
  previous: SplitManifest | undefined,
  onDangling: DanglingPolicy,
): Map<string, string> {
  const inheritedFrom = new Map<string, string>();
  const claims = new Map<string, string[]>();
  const live = new Set(prepared.map((item) => item.key));

  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    const supersedes = record?.supersedes;
    if (supersedes === undefined) continue;
    const key = prepared[index]?.key;
    if (key === undefined) continue;
    const existing = claims.get(supersedes);
    if (existing === undefined) claims.set(supersedes, [key]);
    else existing.push(key);
  }

  for (const [retiredKey, claimants] of claims) {
    if (claimants.length > 1) {
      throw new SplitError(
        `The retired key ${JSON.stringify(retiredKey)} is claimed by ${claimants.length} records: ${sample(claimants.slice().sort())}. Only one of them can inherit its bucket, and picking one would hand the others a fresh assignment without saying which rows had been held out before. If the record really was split into several, decide which one continues its identity and let the rest be new records.`,
        'ambiguousSupersede',
        { retiredKey, claimants: claimants.slice().sort() },
      );
    }
    const claimant = claimants[0];
    if (claimant === undefined) continue;

    if (live.has(retiredKey)) {
      throw new SplitError(
        `Record ${JSON.stringify(claimant)} says it supersedes ${JSON.stringify(retiredKey)}, but ${JSON.stringify(retiredKey)} is still in the corpus as a record of its own. Both cannot hold the same assignment, and the older row is plainly not retired. Either drop the superseded record from the corpus, or remove the supersedes field.`,
        'ambiguousSupersede',
        { claimant, retiredKey },
      );
    }

    const entry = previous === undefined ? undefined : lookupEntry(previous, retiredKey);
    if (entry === undefined) {
      if (onDangling === 'assign') continue;
      throw new SplitError(
        previous === undefined
          ? `Record ${JSON.stringify(claimant)} says it supersedes ${JSON.stringify(retiredKey)}, but no previous manifest was supplied, so there is no assignment to inherit. Without one the reissued record gets a fresh score, and if the row it replaces had already been scored in a holdout it silently becomes training data. Pass the manifest from the run that assigned it, or set onDanglingSupersede to "assign" if you accept a fresh assignment.`
          : `Record ${JSON.stringify(claimant)} says it supersedes ${JSON.stringify(retiredKey)}, but the previous manifest has no entry for that key. Either the manifest is from the wrong run, or the retired key was never assigned. Assigning the reissue afresh would move whatever the retired row belonged to, so the run stops here. Supply the right manifest, correct the key, or set onDanglingSupersede to "assign".`,
        'danglingSupersede',
        { claimant, retiredKey, hasPrevious: previous !== undefined },
      );
    }
    inheritedFrom.set(claimant, retiredKey);
  }

  return inheritedFrom;
}

function pinFromHistory(
  prepared: readonly Prepared[],
  previous: SplitManifest | undefined,
  inheritedFrom: ReadonlyMap<string, string>,
): void {
  if (previous === undefined) return;
  for (const item of prepared) {
    const source = inheritedFrom.get(item.key);
    if (source !== undefined) {
      const entry = lookupEntry(previous, source);
      if (entry !== undefined) {
        item.bucket = entry.bucket;
        item.origin = 'inherited';
        continue;
      }
    }
    const own = lookupEntry(previous, item.key);
    if (own !== undefined) {
      item.bucket = own.bucket;
      item.origin = 'carried';
    }
  }
}

/**
 * A hand edited manifest can name a bucket the current layout does not have.
 * The fingerprint check does not catch it, because the fingerprint covers the
 * bucket list at the top of the file and not the individual entries.
 */
function assertManifestBucketsKnown(
  previous: SplitManifest,
  layouts: readonly BucketLayout[],
): void {
  const known = new Set(layouts.map((layout) => layout.name));
  const strays = new Set<string>();
  for (const key of Object.keys(previous.entries)) {
    const entry = previous.entries[key];
    if (entry !== undefined && !known.has(entry.bucket)) strays.add(entry.bucket);
  }
  if (strays.size > 0) {
    throw new SplitError(
      `The previous manifest pins records to buckets that are not in the current layout: ${sample([...strays].sort())}. The current buckets are ${bucketNames(layouts)}. Those records have nowhere to be pinned, and reassigning them would move rows that have already been evaluated. Restore the bucket that went missing, or start a fresh manifest and treat this as a new split.`,
      'malformedManifest',
      { strays: [...strays].sort(), known: [...known] },
    );
  }
}

function groupByStratum(
  prepared: readonly Prepared[],
  stratified: boolean,
): Map<string | null, Prepared[]> {
  const groups = new Map<string | null, Prepared[]>();
  for (const item of prepared) {
    const key = stratified ? item.stratum : null;
    const group = groups.get(key);
    if (group === undefined) groups.set(key, [item]);
    else group.push(item);
  }
  if (groups.size === 0) groups.set(null, []);
  return groups;
}

function assignByHash(group: readonly Prepared[], layouts: readonly BucketLayout[]): void {
  for (const item of group) {
    if (item.bucket !== null) continue;
    item.bucket = bucketForScore(layouts, item.score).name;
  }
}

/**
 * Fills each bucket up to its integer target, lowest scores first.
 *
 * Sorting by score rather than by arrival order is what keeps the result
 * independent of the order rows came out of the database: two callers with the
 * same set in different orders get identical plans. Sorting by score also
 * preserves the nesting property that hashing gives for free, because the
 * records chosen for the first bucket are still the ones nearest zero.
 *
 * Pinned records are counted against their bucket's target before any of this,
 * so a bucket that history has already filled takes no new records at all.
 * Note that the remaining quotas always sum to at least the number of unpinned
 * records (each quota is clamped at zero, and the unclamped sum is exactly the
 * unpinned count), so the walk never runs out of room.
 */
function assignByQuantile(group: readonly Prepared[], layouts: readonly BucketLayout[]): void {
  const size = group.length;
  if (size === 0) return;

  const targets = largestRemainder(
    size,
    layouts.map((layout) => layout.fraction),
  );
  const remaining: number[] = [];
  for (let index = 0; index < layouts.length; index += 1) {
    const layout = layouts[index];
    if (layout === undefined) continue;
    let pinned = 0;
    for (const item of group) if (item.bucket === layout.name) pinned += 1;
    remaining.push(Math.max(0, (targets[index] ?? 0) - pinned));
  }

  const unpinned = group.filter((item) => item.bucket === null);
  unpinned.sort((a, b) => a.score - b.score || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

  let cursor = 0;
  for (let index = 0; index < layouts.length && cursor < unpinned.length; index += 1) {
    const layout = layouts[index];
    if (layout === undefined) continue;
    let quota = remaining[index] ?? 0;
    while (quota > 0 && cursor < unpinned.length) {
      const item = unpinned[cursor];
      if (item === undefined) break;
      item.bucket = layout.name;
      cursor += 1;
      quota -= 1;
    }
  }

  // Defensive: the arithmetic above guarantees full coverage, but an
  // unassigned record would be far worse than a loud failure, because it would
  // be missing from the manifest and therefore unpinned on the next run.
  const last = layouts[layouts.length - 1];
  for (const item of unpinned) {
    if (item.bucket === null && last !== undefined) item.bucket = last.name;
  }
}

function buildAssignments(
  prepared: readonly Prepared[],
  layouts: readonly BucketLayout[],
): Assignment[] {
  const fallback = layouts[layouts.length - 1];
  return prepared.map((item) => ({
    key: item.key,
    bucket: item.bucket ?? fallback?.name ?? '',
    stratum: item.stratum,
    score: item.score,
    origin: item.origin,
  }));
}

/**
 * A scope is only checked when the tolerance is achievable inside it.
 *
 * The best any integer allocation can do for a bucket in a scope of n records
 * is about 1/(2n) away from the requested fraction, so a scope smaller than
 * 0.5/tolerance can fail the check no matter what this module does. Flagging
 * it would be noise that trains callers to ignore real drift, so those scopes
 * are reported as unmeasurable instead of as failures.
 */
function minimumMeasurableSize(tolerance: number): number {
  if (tolerance <= 0) return 1;
  return Math.ceil(0.5 / tolerance);
}

function scopeReport(
  stratum: string | null,
  assignments: readonly Assignment[],
  layouts: readonly BucketLayout[],
  tolerance: number,
): ScopeReport {
  const size = assignments.length;
  const actuals = new Map<string, number>();
  for (const assignment of assignments) {
    actuals.set(assignment.bucket, (actuals.get(assignment.bucket) ?? 0) + 1);
  }
  const targets = largestRemainder(
    size,
    layouts.map((layout) => layout.fraction),
  );
  const buckets: BucketCount[] = [];
  for (let index = 0; index < layouts.length; index += 1) {
    const layout = layouts[index];
    if (layout === undefined) continue;
    const actual = actuals.get(layout.name) ?? 0;
    const actualFraction = size === 0 ? 0 : actual / size;
    buckets.push({
      bucket: layout.name,
      target: targets[index] ?? 0,
      actual,
      expectedFraction: layout.fraction,
      actualFraction,
      deviation: size === 0 ? 0 : actualFraction - layout.fraction,
    });
  }
  return { stratum, size, buckets, measured: size >= minimumMeasurableSize(tolerance) };
}

function driftError(
  findings: readonly DriftFinding[],
  mode: SplitMode,
  tolerance: number,
): SplitError {
  const lines = findings
    .slice(0, 5)
    .map((finding) => {
      const scope = finding.stratum === null ? 'the corpus' : `stratum ${JSON.stringify(finding.stratum)}`;
      const percent = (value: number): string => `${(value * 100).toFixed(2)} percent`;
      return `bucket ${JSON.stringify(finding.bucket)} holds ${finding.actual} of ${finding.size} records in ${scope} (${percent(finding.actualFraction)} against a requested ${percent(finding.expectedFraction)}, target size ${finding.target})`;
    })
    .join('; ');
  const extra = findings.length > 5 ? ` and ${findings.length - 5} more` : '';
  const remedy =
    mode === 'hash'
      ? 'Hashing places each record by its own key, so bucket sizes are approximate by construction and small corpora deviate the most. Switch to mode "quantile" if you need the sizes to land on the spec, raise the tolerance if this much spread is acceptable, or set onDrift to "report" and read plan.drift yourself.'
      : 'In quantile mode this can only happen when the pinned records from previous runs already overfill the bucket, so no allocation of new records can bring it back. Either accept the historical shape by raising the tolerance, or start a fresh manifest and accept that every previously reported evaluation number belongs to the old split.';

  return new SplitError(
    `The realised split is further from the spec than the tolerance of ${tolerance} allows: ${lines}${extra}. Reporting a holdout as one size while it is another turns every metric computed on it into a number about a different sample than the one you named. ${remedy}`,
    'driftExceeded',
    { findings: findings.slice(), tolerance, mode },
  );
}

/**
 * Keys the previous manifest knew and this corpus does not mention.
 *
 * Worth surfacing because it is how undeclared key churn looks from the
 * outside: a batch that retires 300 keys and introduces 300 fresh ones is
 * usually not a deletion followed by unrelated growth, it is 300 records that
 * were edited and reissued without a supersedes field, and every one of them
 * just got a new bucket.
 */
function collectRetired(
  previous: SplitManifest | undefined,
  prepared: readonly Prepared[],
  inheritedFrom: ReadonlyMap<string, string>,
): string[] {
  if (previous === undefined) return [];
  const live = new Set(prepared.map((item) => item.key));
  const consumed = new Set(inheritedFrom.values());
  const retired: string[] = [];
  for (const key of Object.keys(previous.entries)) {
    if (!live.has(key) && !consumed.has(key)) retired.push(key);
  }
  retired.sort();
  return retired;
}

export type { ManifestEntry };
