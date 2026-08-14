import { describe, expect, it } from 'vitest';
import {
  SplitError,
  parseManifest,
  planSplit,
  serializeManifest,
  type SplitRecord,
} from '../src/index.js';

const SALT = 'plan-tests';
const BUCKETS = [
  { name: 'eval', fraction: 0.1 },
  { name: 'train', fraction: 0.9 },
];

function keys(from: number, to: number): SplitRecord[] {
  const out: SplitRecord[] = [];
  for (let index = from; index < to; index += 1) out.push({ key: `r${index}` });
  return out;
}

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof SplitError) return error.code;
    throw error;
  }
  throw new Error('expected a SplitError but nothing was thrown');
}

describe('planSplit basics', () => {
  it('assigns every record exactly once', () => {
    const plan = planSplit(keys(0, 500), { buckets: BUCKETS, salt: SALT });
    expect(plan.assignments).toHaveLength(500);
    expect(plan.byKey.size).toBe(500);
    expect(plan.counts.fresh).toBe(500);
    expect(plan.counts.carried).toBe(0);
    expect(plan.counts.inherited).toBe(0);
  });

  it('reports counts that sum to the corpus size', () => {
    const plan = planSplit(keys(0, 500), { buckets: BUCKETS, salt: SALT });
    const total = plan.totals.buckets.reduce((sum, bucket) => sum + bucket.actual, 0);
    expect(total).toBe(500);
    expect(plan.totals.size).toBe(500);
  });

  it('does not depend on the order the records arrive in', () => {
    const forward = keys(0, 400);
    const shuffled = forward.slice().reverse();
    const a = planSplit(forward, { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    const b = planSplit(shuffled, { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    for (const assignment of a.assignments) {
      expect(b.byKey.get(assignment.key)?.bucket).toBe(assignment.bucket);
    }
  });

  it('accepts an empty corpus without inventing a split', () => {
    const plan = planSplit([], { buckets: BUCKETS, salt: SALT });
    expect(plan.assignments).toHaveLength(0);
    expect(plan.totals.size).toBe(0);
    expect(plan.totals.measured).toBe(false);
    expect(plan.drift).toHaveLength(0);
  });

  it('returns a manifest that feeds straight back in as previous', () => {
    const first = planSplit(keys(0, 300), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const round = parseManifest(serializeManifest(first.manifest));
    const second = planSplit(keys(0, 300), {
      buckets: BUCKETS,
      salt: SALT,
      previous: round,
      onDrift: 'report',
    });
    expect(second.counts.carried).toBe(300);
    expect(second.counts.fresh).toBe(0);
  });
});

describe('input validation', () => {
  it('refuses a duplicate split key and names both positions', () => {
    expect(() =>
      planSplit([{ key: 'a' }, { key: 'b' }, { key: 'a' }], { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/appears at both position 0 and position 2/);
  });

  it('gives duplicates the duplicateKey code', () => {
    expect(
      codeOf(() => planSplit([{ key: 'a' }, { key: 'a' }], { buckets: BUCKETS, salt: SALT })),
    ).toBe('duplicateKey');
  });

  it('refuses a record with no key', () => {
    expect(() =>
      planSplit([{ key: '' }], { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/every record needs a non empty string key/);
  });

  it('refuses a record that is not an object', () => {
    expect(() =>
      planSplit(['r0'] as never, { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/must be an object with a key/);
  });

  it('refuses a non array corpus', () => {
    expect(() =>
      planSplit(undefined as never, { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/needs an array of records/);
  });

  it('refuses a missing options object', () => {
    expect(() => planSplit([], undefined as never)).toThrowError(/needs an options object/);
  });

  it('refuses an unknown mode', () => {
    expect(() =>
      planSplit(keys(0, 10), { buckets: BUCKETS, salt: SALT, mode: 'kfold' as never }),
    ).toThrowError(/must be "hash" or "quantile"/);
  });

  it('refuses a tolerance outside 0 to 1', () => {
    expect(() =>
      planSplit(keys(0, 10), { buckets: BUCKETS, salt: SALT, tolerance: 1.5 }),
    ).toThrowError(/must be between 0 and 1/);
  });

  it('refuses a non numeric tolerance', () => {
    expect(() =>
      planSplit(keys(0, 10), { buckets: BUCKETS, salt: SALT, tolerance: '5%' as never }),
    ).toThrowError(/must be a finite number/);
  });

  it('refuses an unknown drift policy', () => {
    expect(() =>
      planSplit(keys(0, 10), { buckets: BUCKETS, salt: SALT, onDrift: 'warn' as never }),
    ).toThrowError(/onDrift must be one of/);
  });

  it('refuses an empty stratum label', () => {
    expect(() =>
      planSplit([{ key: 'a', stratum: '' }], { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/must be a non empty string/);
  });

  it('refuses a corpus where only some records declare a stratum', () => {
    expect(() =>
      planSplit([{ key: 'a', stratum: 'x' }, { key: 'b' }], { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/Give every record a stratum, or none of them/);
  });

  it('gives mixed stratification its own code', () => {
    expect(
      codeOf(() =>
        planSplit([{ key: 'a', stratum: 'x' }, { key: 'b' }], { buckets: BUCKETS, salt: SALT }),
      ),
    ).toBe('mixedStratification');
  });
});

describe('quantile mode', () => {
  it('hits the requested fold sizes exactly', () => {
    const plan = planSplit(keys(0, 437), { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    const evalBucket = plan.totals.buckets.find((bucket) => bucket.bucket === 'eval');
    expect(evalBucket?.actual).toBe(44);
    expect(evalBucket?.actual).toBe(evalBucket?.target);
    expect(plan.drift).toHaveLength(0);
  });

  it('hash mode does not, which is the tradeoff quantile mode exists to fix', () => {
    const hashed = planSplit(keys(0, 437), {
      buckets: BUCKETS,
      salt: SALT,
      onDrift: 'report',
    });
    const evalBucket = hashed.totals.buckets.find((bucket) => bucket.bucket === 'eval');
    expect(evalBucket?.actual).not.toBe(evalBucket?.target);
  });

  it('balances every stratum separately', () => {
    const records: SplitRecord[] = [];
    for (let index = 0; index < 500; index += 1) records.push({ key: `a${index}`, stratum: 'common' });
    for (let index = 0; index < 37; index += 1) records.push({ key: `b${index}`, stratum: 'rare' });
    const plan = planSplit(records, { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    const rare = plan.strata.find((scope) => scope.stratum === 'rare');
    const common = plan.strata.find((scope) => scope.stratum === 'common');
    expect(rare?.buckets.find((bucket) => bucket.bucket === 'eval')?.actual).toBe(4);
    expect(common?.buckets.find((bucket) => bucket.bucket === 'eval')?.actual).toBe(50);
    expect(plan.stratified).toBe(true);
  });

  it('keeps the lowest scores in the first bucket, so holdouts still nest', () => {
    const plan = planSplit(keys(0, 200), { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    const evalScores = plan.assignments
      .filter((assignment) => assignment.bucket === 'eval')
      .map((assignment) => assignment.score);
    const trainScores = plan.assignments
      .filter((assignment) => assignment.bucket === 'train')
      .map((assignment) => assignment.score);
    expect(Math.max(...evalScores)).toBeLessThan(Math.min(...trainScores));
  });
});

describe('drift', () => {
  it('refuses by default when the realised split misses the spec', () => {
    expect(() =>
      planSplit(keys(0, 1000), { buckets: BUCKETS, salt: SALT, tolerance: 0.0005 }),
    ).toThrowError(/further from the spec than the tolerance/);
  });

  it('uses the driftExceeded code', () => {
    expect(
      codeOf(() => planSplit(keys(0, 1000), { buckets: BUCKETS, salt: SALT, tolerance: 0.0005 })),
    ).toBe('driftExceeded');
  });

  it('reports instead of throwing when asked to', () => {
    const plan = planSplit(keys(0, 1000), {
      buckets: BUCKETS,
      salt: SALT,
      tolerance: 0.0005,
      onDrift: 'report',
    });
    expect(plan.drift.length).toBeGreaterThan(0);
    expect(plan.drift[0]?.tolerance).toBe(0.0005);
  });

  it('explains the hash mode remedy in the message', () => {
    expect(() =>
      planSplit(keys(0, 1000), { buckets: BUCKETS, salt: SALT, tolerance: 0.0005 }),
    ).toThrowError(/Switch to mode "quantile"/);
  });

  it('does not flag a scope too small for the tolerance to be achievable', () => {
    const plan = planSplit(keys(0, 6), { buckets: BUCKETS, salt: SALT });
    expect(plan.drift).toHaveLength(0);
    expect(plan.totals.measured).toBe(false);
    expect(plan.unmeasurable).toEqual([{ stratum: null, size: 6 }]);
  });

  it('flags per stratum drift separately from the corpus total', () => {
    const records: SplitRecord[] = [];
    for (let index = 0; index < 400; index += 1) records.push({ key: `a${index}`, stratum: 'x' });
    for (let index = 0; index < 400; index += 1) records.push({ key: `b${index}`, stratum: 'y' });
    const plan = planSplit(records, {
      buckets: BUCKETS,
      salt: SALT,
      tolerance: 0.002,
      onDrift: 'report',
    });
    const scopes = new Set(plan.drift.map((finding) => finding.stratum));
    expect(scopes.has('x')).toBe(true);
    expect(scopes.has('y')).toBe(true);
    expect(scopes.has(null)).toBe(true);
  });

  it('raises drift when history alone overfills a bucket', () => {
    const first = planSplit(keys(0, 400), { buckets: BUCKETS, salt: SALT, mode: 'quantile' });
    const held = first.assignments
      .filter((assignment) => assignment.bucket === 'eval')
      .map((assignment) => ({ key: assignment.key }));
    // Most of the training rows were dropped from the corpus. Every survivor is
    // pinned to eval, so no allocation of the handful of new rows can bring the
    // holdout back down to 10 percent.
    const shrunk = [...held, ...keys(1000, 1010)];
    expect(() =>
      planSplit(shrunk, {
        buckets: BUCKETS,
        salt: SALT,
        mode: 'quantile',
        previous: first.manifest,
      }),
    ).toThrowError(/pinned records from previous runs already overfill/);
  });
});

describe('previous manifests', () => {
  it('refuses a manifest built under a different salt', () => {
    const first = planSplit(keys(0, 300), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    expect(() =>
      planSplit(keys(0, 300), {
        buckets: BUCKETS,
        salt: 'a-different-salt',
        previous: first.manifest,
        onDrift: 'report',
      }),
    ).toThrowError(/produced under different rules/);
  });

  it('refuses a manifest built with different bucket fractions', () => {
    const first = planSplit(keys(0, 300), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    expect(
      codeOf(() =>
        planSplit(keys(0, 300), {
          buckets: [
            { name: 'eval', fraction: 0.2 },
            { name: 'train', fraction: 0.8 },
          ],
          salt: SALT,
          previous: first.manifest,
          onDrift: 'report',
        }),
      ),
    ).toBe('manifestMismatch');
  });

  it('refuses a manifest that pins to a bucket the layout no longer has', () => {
    const first = planSplit(keys(0, 300), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const tampered = {
      ...first.manifest,
      buckets: [
        { name: 'eval', fraction: 0.1 },
        { name: 'holdout', fraction: 0.9 },
      ],
    };
    // parseManifest catches the inconsistency before the planner even sees it.
    expect(() => parseManifest(serializeManifest(tampered))).toThrowError(
      /bucket names that its own bucket list does not contain/,
    );
  });

  it('lists keys the previous manifest knew and the corpus no longer mentions', () => {
    const first = planSplit(keys(0, 200), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const second = planSplit(keys(0, 190), {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    expect(second.retired).toHaveLength(10);
    expect(second.retired).toContain('r195');
  });

  it('refuses when the previous run was stratified and this one is not', () => {
    const stratified = planSplit(
      keys(0, 200).map((record) => ({ ...record, stratum: 'x' })),
      { buckets: BUCKETS, salt: SALT, onDrift: 'report' },
    );
    expect(() =>
      planSplit(keys(0, 200), {
        buckets: BUCKETS,
        salt: SALT,
        previous: stratified.manifest,
        onDrift: 'report',
      }),
    ).toThrowError(/previous run balanced per stratum and this one does not/);
  });
});

describe('supersedes', () => {
  function firstEvalKey(plan: ReturnType<typeof planSplit>): string {
    const found = plan.assignments.find((assignment) => assignment.bucket === 'eval');
    if (found === undefined) throw new Error('no eval record in fixture');
    return found.key;
  }

  it('lets a reissued record inherit the retired key bucket', () => {
    const first = planSplit(keys(0, 300), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const retiredKey = firstEvalKey(first);
    const next = keys(0, 300)
      .filter((record) => record.key !== retiredKey)
      .concat([{ key: `${retiredKey}-v2`, supersedes: retiredKey }]);
    const second = planSplit(next, {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    const reissued = second.byKey.get(`${retiredKey}-v2`);
    expect(reissued?.bucket).toBe('eval');
    expect(reissued?.origin).toBe('inherited');
    expect(second.counts.inherited).toBe(1);
    expect(second.retired).not.toContain(retiredKey);
  });

  it('refuses two records that both claim the same retired key', () => {
    const first = planSplit(keys(0, 100), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const next: SplitRecord[] = [
      ...keys(1, 100),
      { key: 'x1', supersedes: 'r0' },
      { key: 'x2', supersedes: 'r0' },
    ];
    expect(() =>
      planSplit(next, { buckets: BUCKETS, salt: SALT, previous: first.manifest, onDrift: 'report' }),
    ).toThrowError(/is claimed by 2 records/);
  });

  it('refuses a record that supersedes itself', () => {
    expect(() =>
      planSplit([{ key: 'a', supersedes: 'a' }, { key: 'b' }], { buckets: BUCKETS, salt: SALT }),
    ).toThrowError(/supersedes itself/);
  });

  it('refuses superseding a record that is still in the corpus', () => {
    const first = planSplit(keys(0, 100), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const next: SplitRecord[] = [...keys(0, 100), { key: 'x1', supersedes: 'r0' }];
    expect(() =>
      planSplit(next, { buckets: BUCKETS, salt: SALT, previous: first.manifest, onDrift: 'report' }),
    ).toThrowError(/is still in the corpus as a record of its own/);
  });

  it('refuses a supersedes with no manifest to inherit from', () => {
    expect(() =>
      planSplit([{ key: 'a', supersedes: 'old' }, { key: 'b' }], {
        buckets: BUCKETS,
        salt: SALT,
        tolerance: 1,
      }),
    ).toThrowError(/no previous manifest was supplied/);
  });

  it('refuses a supersedes the manifest has never heard of', () => {
    const first = planSplit(keys(0, 100), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    expect(
      codeOf(() =>
        planSplit([...keys(0, 100), { key: 'x1', supersedes: 'never-existed' }], {
          buckets: BUCKETS,
          salt: SALT,
          previous: first.manifest,
          onDrift: 'report',
        }),
      ),
    ).toBe('danglingSupersede');
  });

  it('assigns a dangling reissue afresh only when told to', () => {
    const first = planSplit(keys(0, 100), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const plan = planSplit([...keys(0, 100), { key: 'x1', supersedes: 'never-existed' }], {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDanglingSupersede: 'assign',
      onDrift: 'report',
    });
    expect(plan.byKey.get('x1')?.origin).toBe('fresh');
  });

  it('refuses a supersedes that is not a string', () => {
    expect(() =>
      planSplit([{ key: 'a', supersedes: 7 as never }, { key: 'b' }], {
        buckets: BUCKETS,
        salt: SALT,
      }),
    ).toThrowError(/must be a non empty string naming the retired key/);
  });
});
