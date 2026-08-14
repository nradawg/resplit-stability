import { describe, expect, it } from 'vitest';
import {
  SplitError,
  assignBucket,
  bucketForScore,
  fingerprintOf,
  largestRemainder,
  layoutBuckets,
  planSplit,
  scoreOf,
} from '../src/index.js';

const SALT = 'scoring-tests';
const BUCKETS = [
  { name: 'eval', fraction: 0.1 },
  { name: 'train', fraction: 0.9 },
];

describe('scoreOf', () => {
  it('is deterministic for the same key and salt', () => {
    expect(scoreOf('record-1', SALT)).toBe(scoreOf('record-1', SALT));
  });

  it('lands strictly inside [0, 1)', () => {
    for (let index = 0; index < 500; index += 1) {
      const score = scoreOf(`record-${index}`, SALT);
      expect(score).toBeGreaterThanOrEqual(0);
      expect(score).toBeLessThan(1);
    }
  });

  it('spreads keys roughly uniformly', () => {
    let below = 0;
    for (let index = 0; index < 2000; index += 1) {
      if (scoreOf(`record-${index}`, SALT) < 0.5) below += 1;
    }
    expect(below).toBeGreaterThan(900);
    expect(below).toBeLessThan(1100);
  });

  it('changes completely when the salt changes', () => {
    expect(scoreOf('record-1', 'salt-a')).not.toBe(scoreOf('record-1', 'salt-b'));
  });

  it('length frames the salt so namespaces cannot collide', () => {
    // Without the length prefix these two would hash identical bytes, which
    // would tie two split namespaces together with no error anywhere.
    expect(scoreOf('c', 'ab')).not.toBe(scoreOf('bc', 'a'));
  });

  it('handles unicode keys without changing between runs', () => {
    const key = 'ключ-記録-🧪';
    expect(scoreOf(key, SALT)).toBe(scoreOf(key, SALT));
    expect(scoreOf(key, SALT)).toBeLessThan(1);
  });

  it('refuses an empty key', () => {
    expect(() => scoreOf('', SALT)).toThrowError(SplitError);
    expect(() => scoreOf('', SALT)).toThrowError(/must not be the empty string/);
  });

  it('refuses a missing salt and explains why there is no default', () => {
    expect(() => scoreOf('k', undefined as unknown as string)).toThrowError(
      /no default because a default salt is one everybody knows/,
    );
  });

  it('refuses a whitespace only salt', () => {
    expect(() => scoreOf('k', '   ')).toThrowError(/unfilled template value/);
  });
});

describe('layoutBuckets', () => {
  it('rejects a single bucket', () => {
    expect(() => layoutBuckets([{ name: 'all', fraction: 1 }])).toThrowError(
      /at least two buckets/,
    );
  });

  it('rejects fractions that do not sum to 1', () => {
    expect(() =>
      layoutBuckets([
        { name: 'eval', fraction: 0.05 },
        { name: 'train', fraction: 0.9 },
      ]),
    ).toThrowError(/sum to .* rather than 1/);
  });

  it('accepts fractions whose float sum is off by an ulp', () => {
    const layouts = layoutBuckets([
      { name: 'a', fraction: 0.7 },
      { name: 'b', fraction: 0.15 },
      { name: 'c', fraction: 0.15 },
    ]);
    expect(layouts).toHaveLength(3);
  });

  it('pins the last upper edge to exactly 1', () => {
    const layouts = layoutBuckets(
      Array.from({ length: 10 }, (_unused, index) => ({ name: `b${index}`, fraction: 0.1 })),
    );
    expect(layouts[9]?.upper).toBe(1);
  });

  it('rejects a duplicate bucket name', () => {
    expect(() =>
      layoutBuckets([
        { name: 'eval', fraction: 0.5 },
        { name: 'eval', fraction: 0.5 },
      ]),
    ).toThrowError(/used twice/);
  });

  it('rejects names that differ only by capitalisation', () => {
    expect(() =>
      layoutBuckets([
        { name: 'Eval', fraction: 0.5 },
        { name: 'eval', fraction: 0.5 },
      ]),
    ).toThrowError(/differ only by capitalisation/);
  });

  it('rejects a name with surrounding whitespace', () => {
    expect(() =>
      layoutBuckets([
        { name: ' eval', fraction: 0.5 },
        { name: 'train', fraction: 0.5 },
      ]),
    ).toThrowError(/leading or trailing whitespace/);
  });

  it('rejects a zero width bucket', () => {
    expect(() =>
      layoutBuckets([
        { name: 'eval', fraction: 0 },
        { name: 'train', fraction: 1 },
      ]),
    ).toThrowError(/strictly between 0 and 1/);
  });

  it('rejects a non finite fraction', () => {
    expect(() =>
      layoutBuckets([
        { name: 'eval', fraction: Number.NaN },
        { name: 'train', fraction: 0.9 },
      ]),
    ).toThrowError(/must be a finite number/);
  });

  it('rejects a non array spec', () => {
    expect(() => layoutBuckets(undefined as never)).toThrowError(/must be an array/);
  });

  it('rejects an entry that is not an object', () => {
    expect(() => layoutBuckets(['eval', 'train'] as never)).toThrowError(
      /must be an object with a name and a fraction/,
    );
  });
});

describe('bucketForScore', () => {
  const layouts = layoutBuckets(BUCKETS);

  it('gives the lowest scores to the first declared bucket', () => {
    expect(bucketForScore(layouts, 0).name).toBe('eval');
    expect(bucketForScore(layouts, 0.0999).name).toBe('eval');
    expect(bucketForScore(layouts, 0.1).name).toBe('train');
    expect(bucketForScore(layouts, 0.999999).name).toBe('train');
  });
});

describe('largestRemainder', () => {
  it('always sums to the total', () => {
    for (const total of [0, 1, 3, 7, 11, 97, 1000]) {
      const parts = largestRemainder(total, [0.1, 0.2, 0.7]);
      expect(parts.reduce((a, b) => a + b, 0)).toBe(total);
    }
  });

  it('gives the leftover to the most cheated bucket', () => {
    // 7 records at 0.9 and 0.1 floors to 6 and 0, leaving one to place.
    expect(largestRemainder(7, [0.9, 0.1])).toEqual([6, 1]);
  });

  it('breaks ties toward the earlier bucket', () => {
    expect(largestRemainder(1, [0.5, 0.5])).toEqual([1, 0]);
  });
});

describe('fingerprintOf', () => {
  const base = { salt: SALT, buckets: BUCKETS, mode: 'hash' as const, stratified: false };

  it('is stable for the same inputs', () => {
    expect(fingerprintOf(base)).toBe(fingerprintOf(base));
  });

  it('changes with the salt', () => {
    expect(fingerprintOf(base)).not.toBe(fingerprintOf({ ...base, salt: 'other' }));
  });

  it('changes with the bucket order, because order sets the nesting', () => {
    const flipped = [BUCKETS[1], BUCKETS[0]] as typeof BUCKETS;
    expect(fingerprintOf(base)).not.toBe(fingerprintOf({ ...base, buckets: flipped }));
  });

  it('changes with the mode and with stratification', () => {
    expect(fingerprintOf(base)).not.toBe(fingerprintOf({ ...base, mode: 'quantile' }));
    expect(fingerprintOf(base)).not.toBe(fingerprintOf({ ...base, stratified: true }));
  });
});

describe('assignBucket', () => {
  it('agrees with planSplit in hash mode', () => {
    const records = Array.from({ length: 300 }, (_unused, index) => ({ key: `r${index}` }));
    const plan = planSplit(records, { buckets: BUCKETS, salt: SALT });
    for (const record of records) {
      expect(assignBucket(record.key, { buckets: BUCKETS, salt: SALT })).toBe(
        plan.byKey.get(record.key)?.bucket,
      );
    }
  });

  it('refuses an empty key', () => {
    expect(() => assignBucket('', { buckets: BUCKETS, salt: SALT })).toThrowError(
      /non empty string key/,
    );
  });

  it('refuses a missing options object', () => {
    expect(() => assignBucket('k', undefined as never)).toThrowError(/options object/);
  });
});

describe('nesting', () => {
  it('makes a 5 percent holdout a strict subset of a 10 percent one', () => {
    const keys = Array.from({ length: 4000 }, (_unused, index) => `r${index}`);
    const wide = new Set(
      keys.filter(
        (key) =>
          assignBucket(key, {
            salt: SALT,
            buckets: [
              { name: 'eval', fraction: 0.1 },
              { name: 'train', fraction: 0.9 },
            ],
          }) === 'eval',
      ),
    );
    const narrow = keys.filter(
      (key) =>
        assignBucket(key, {
          salt: SALT,
          buckets: [
            { name: 'eval', fraction: 0.05 },
            { name: 'train', fraction: 0.95 },
          ],
        }) === 'eval',
    );
    expect(narrow.length).toBeGreaterThan(150);
    for (const key of narrow) expect(wide.has(key)).toBe(true);
  });
});
