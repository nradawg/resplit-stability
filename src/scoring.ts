import { createHash } from 'node:crypto';
import { SplitError, assertNonEmptyString, describe, sample } from './errors.js';

/**
 * Turning a key into a point on the unit interval, and turning the unit
 * interval into buckets.
 *
 * The score of a record depends on exactly two things: its split key and the
 * salt. It does not depend on how many records exist, what order they arrived
 * in, or what any other record's key is. That independence is the whole reason
 * this file exists, and it is what a seeded shuffle cannot offer: a shuffle is
 * a permutation of an array, so its output for record 7 is a function of the
 * array's length and contents, and next week's array is a different array.
 */

/** Bumped only if the digest construction changes, which invalidates every score. */
const SCHEME = 'resplit-stability/score/v1';

/** 2 ** 48. Six digest bytes give 281,474,976,710,656 distinct scores. */
const SCORE_DENOMINATOR = 281474976710656;

const HIGH_SHIFT = 4294967296; // 2 ** 32

export interface BucketSpec {
  /** Stable name. It appears in the manifest, so renaming it is a resplit. */
  readonly name: string;
  /** Share of the corpus this bucket should receive, strictly between 0 and 1. */
  readonly fraction: number;
}

export interface BucketLayout extends BucketSpec {
  /** Inclusive lower edge of this bucket's slice of the unit interval. */
  readonly lower: number;
  /** Exclusive upper edge. The last bucket's upper edge is exactly 1. */
  readonly upper: number;
}

/**
 * Length prefixed concatenation.
 *
 * Concatenating the parts directly would make salt "ab" with key "c" hash
 * identically to salt "a" with key "bc". Two split namespaces that were meant
 * to be independent would then hand out identical assignments, and nothing
 * would report it. The four byte length before each part removes the
 * ambiguity.
 */
function frame(parts: readonly string[]): Buffer {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    const body = Buffer.from(part, 'utf8');
    const header = Buffer.alloc(4);
    header.writeUInt32BE(body.byteLength, 0);
    chunks.push(header, body);
  }
  return Buffer.concat(chunks);
}

/** Unvalidated hot path. `scoreOf` is the checked public entry point. */
export function rawScore(key: string, salt: string): number {
  const digest = createHash('sha256').update(frame([SCHEME, salt, key])).digest();
  // Big endian read of the first six bytes. Staying under 2 ** 53 keeps every
  // score exactly representable, so the same key produces a bit identical
  // double on every platform and the comparison against a threshold can never
  // land differently on two machines.
  const high = digest.readUInt16BE(0);
  const low = digest.readUInt32BE(2);
  return (high * HIGH_SHIFT + low) / SCORE_DENOMINATOR;
}

/**
 * The uniform score of a key in [0, 1). Deterministic across processes,
 * machines and Node versions.
 */
export function scoreOf(key: string, salt: string): number {
  assertNonEmptyString(
    key,
    'A split key',
    'Pass the stable identifier of the record, such as a database primary key or a content hash you control.',
  );
  assertSalt(salt);
  return rawScore(key, salt);
}

/**
 * There is no default salt, on purpose.
 *
 * A default salt is a published salt. Anyone holding the record keys could
 * recompute the assignment and tell you which rows are in your holdout, which
 * is exactly the information a holdout is supposed to withhold. It also means
 * two unrelated projects that both took the default would produce correlated
 * splits over any overlapping corpus.
 */
export function assertSalt(salt: unknown): string {
  const value = assertNonEmptyString(
    salt,
    'The salt',
    'Choose a fixed, project specific string and commit it alongside the split configuration. There is no default because a default salt is one everybody knows, and anybody who knows it can reconstruct your holdout membership from the record keys alone.',
  );
  if (value.trim().length === 0) {
    throw new SplitError(
      'The salt is only whitespace, which is almost certainly an unfilled template value rather than a deliberate choice. Set it to a fixed project specific string and keep it unchanged for the life of the split.',
      'badConfig',
      { salt: value },
    );
  }
  return value;
}

/**
 * Validates a bucket spec and lays it out on the unit interval in declaration
 * order.
 *
 * Declaration order is load bearing and not cosmetic. Because a record's score
 * is fixed, bucket 0 owns the lowest scores forever. Declaring the holdout
 * first therefore makes a 5 percent holdout a strict subset of a 10 percent
 * one, so shrinking the holdout never introduces a record that was previously
 * in train. Declaring it last gives the opposite: shrinking pulls in fresh
 * records from the middle of the interval.
 */
export function layoutBuckets(specs: readonly BucketSpec[]): BucketLayout[] {
  if (!Array.isArray(specs)) {
    throw new SplitError(
      `The bucket list must be an array of { name, fraction } objects, but it was ${describe(specs)}. Pass something like [{ name: 'eval', fraction: 0.1 }, { name: 'train', fraction: 0.9 }].`,
      'badConfig',
      { received: specs },
    );
  }
  if (specs.length < 2) {
    throw new SplitError(
      `A split needs at least two buckets, but ${specs.length} were supplied. With fewer than two every record lands in the same place, which is not a split and would produce a manifest that quietly claims otherwise.`,
      'badConfig',
      { count: specs.length },
    );
  }

  const seen = new Map<string, string>();
  let sum = 0;
  const layouts: BucketLayout[] = [];

  for (let index = 0; index < specs.length; index += 1) {
    const spec = specs[index];
    if (spec === undefined || typeof spec !== 'object') {
      throw new SplitError(
        `Bucket at position ${index} must be an object with a name and a fraction, but it was ${describe(spec)}. Every entry needs both fields because the name is written into the manifest and the fraction sets the boundary.`,
        'badConfig',
        { index, received: spec },
      );
    }
    const name = assertNonEmptyString(
      spec.name,
      `The name of the bucket at position ${index}`,
      'Bucket names are written into the manifest and compared against it on the next run, so they have to be stable, non empty strings.',
    );
    if (name.trim() !== name) {
      throw new SplitError(
        `The bucket name ${JSON.stringify(name)} has leading or trailing whitespace. Manifest lookups compare names exactly, so a stray space would make next week's run treat this as a brand new bucket and reassign everything in it. Trim the name.`,
        'badConfig',
        { index, name },
      );
    }
    const folded = name.toLowerCase();
    const clash = seen.get(folded);
    if (clash !== undefined) {
      throw new SplitError(
        clash === name
          ? `The bucket name ${JSON.stringify(name)} is used twice. Bucket names key the manifest, so a duplicate makes it impossible to say which slice of the interval a stored assignment referred to. Give each bucket a distinct name.`
          : `The bucket names ${JSON.stringify(clash)} and ${JSON.stringify(name)} differ only by capitalisation. Manifests get read back by humans, exported to CSV and joined against case insensitive stores, so two names this close are treated as ambiguous rather than distinct. Rename one of them.`,
        'badConfig',
        { index, name, clash },
      );
    }
    seen.set(folded, name);

    const fraction = spec.fraction;
    if (typeof fraction !== 'number' || !Number.isFinite(fraction)) {
      throw new SplitError(
        `The fraction for bucket ${JSON.stringify(name)} must be a finite number, but it was ${describe(fraction)}. A non finite fraction would produce a boundary that every comparison falls on the wrong side of, silently emptying or filling the bucket.`,
        'badConfig',
        { index, name, fraction },
      );
    }
    if (fraction <= 0 || fraction >= 1) {
      throw new SplitError(
        `The fraction for bucket ${JSON.stringify(name)} is ${fraction}, but it must be strictly between 0 and 1. A bucket that is declared and then given no width is a bucket you will look for in the report and not find, and one given the whole interval leaves nothing for the others.`,
        'badConfig',
        { index, name, fraction },
      );
    }
    sum += fraction;
    layouts.push({ name, fraction, lower: 0, upper: 0 });
  }

  // 1e-9 is generous enough for hand written decimals such as 0.7 + 0.15 + 0.15
  // (which sums to 0.9999999999999999) and tight enough that a genuine typo
  // like 0.9 + 0.05 is still caught.
  if (Math.abs(sum - 1) > 1e-9) {
    throw new SplitError(
      `The bucket fractions sum to ${sum} rather than 1 (off by ${sum - 1}). Every record has to land somewhere, so a sum below 1 leaves part of the corpus unassignable and a sum above 1 means the boundaries overlap and the last buckets would be starved. Adjust the fractions so they total 1.`,
      'badConfig',
      { sum, names: layouts.map((layout) => layout.name) },
    );
  }

  // Accumulating fractions in floating point drifts: 0.1 added ten times is
  // 0.9999999999999999, not 1. Pinning the last upper edge to exactly 1
  // guarantees that every score, which is strictly below 1, finds a bucket.
  let cursor = 0;
  const result: BucketLayout[] = [];
  for (let index = 0; index < layouts.length; index += 1) {
    const layout = layouts[index];
    if (layout === undefined) continue;
    const lower = cursor;
    const upper = index === layouts.length - 1 ? 1 : cursor + layout.fraction;
    result.push({ name: layout.name, fraction: layout.fraction, lower, upper });
    cursor = upper;
  }
  return result;
}

/** The bucket owning a score. Scores are in [0, 1) so this always resolves. */
export function bucketForScore(layouts: readonly BucketLayout[], score: number): BucketLayout {
  for (const layout of layouts) {
    if (score < layout.upper) return layout;
  }
  const last = layouts[layouts.length - 1];
  if (last === undefined) {
    throw new SplitError(
      'The bucket layout is empty, so there is nowhere to put a record. This is a bug in resplit-stability: layoutBuckets should have rejected the spec before it got this far.',
      'badConfig',
      { score },
    );
  }
  return last;
}

export type SplitMode = 'hash' | 'quantile';

export interface FingerprintInput {
  readonly salt: string;
  readonly buckets: readonly BucketSpec[];
  readonly mode: SplitMode;
  readonly stratified: boolean;
}

/**
 * A short digest of everything that changes where records land.
 *
 * The manifest carries this instead of the salt itself. Manifests get
 * committed to repositories and pasted into tickets, and the salt is the one
 * value that keeps holdout membership unguessable, so it should not travel
 * with the assignments it produced. The fingerprint still lets the next run
 * prove it is operating under the same rules.
 */
export function fingerprintOf(input: FingerprintInput): string {
  const parts: string[] = [
    'resplit-stability/fingerprint/v1',
    input.salt,
    input.mode,
    input.stratified ? 'stratified' : 'flat',
    String(input.buckets.length),
  ];
  for (const bucket of input.buckets) {
    parts.push(bucket.name, String(bucket.fraction));
  }
  return createHash('sha256').update(frame(parts)).digest('hex').slice(0, 32);
}

/**
 * Integer bucket sizes that sum to exactly `total`, using largest remainder.
 *
 * Rounding each target independently is off by one often enough to matter: 7
 * records at 0.9 and 0.1 rounds to 6 and 1, losing a record, and there is no
 * obvious place to put it. Largest remainder gives the leftover to whichever
 * bucket was cheated most by the floor, and ties break toward the earlier
 * bucket so the answer does not depend on sort stability.
 */
export function largestRemainder(total: number, fractions: readonly number[]): number[] {
  const floors: number[] = [];
  const remainders: { index: number; value: number }[] = [];
  let used = 0;
  for (let index = 0; index < fractions.length; index += 1) {
    const fraction = fractions[index] ?? 0;
    const exact = fraction * total;
    const floor = Math.floor(exact);
    floors.push(floor);
    used += floor;
    remainders.push({ index, value: exact - floor });
  }
  remainders.sort((a, b) => b.value - a.value || a.index - b.index);
  let cursor = 0;
  while (used < total && remainders.length > 0) {
    const pick = remainders[cursor % remainders.length];
    if (pick === undefined) break;
    floors[pick.index] = (floors[pick.index] ?? 0) + 1;
    used += 1;
    cursor += 1;
  }
  return floors;
}

/** Human readable bucket list for error prose. */
export function bucketNames(layouts: readonly BucketLayout[]): string {
  return sample(
    layouts.map((layout) => layout.name),
    layouts.length,
  );
}
