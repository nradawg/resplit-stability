import { describe, expect, it } from 'vitest';
import {
  SplitError,
  assertStable,
  compareManifests,
  planSplit,
  type SplitManifest,
  type SplitRecord,
} from '../src/index.js';

/**
 * The tests the naive implementation cannot pass.
 *
 * A seeded Fisher Yates shuffle followed by a slice is deterministic, hits the
 * requested fold sizes exactly, and passes the test everybody writes. It fails
 * only when you ask the one question nobody asks the code: of the records that
 * were held out last week, how many are training data now?
 */

const SALT = 'stability-tests';
const BUCKETS = [
  { name: 'eval', fraction: 0.1 },
  { name: 'train', fraction: 0.9 },
];

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The implementation this repository exists to argue against. */
function naiveSplit(allKeys: readonly string[], seed: number, evalFraction: number): Map<string, string> {
  const random = mulberry32(seed);
  const shuffled = allKeys.slice();
  for (let index = shuffled.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1));
    const a = shuffled[index] as string;
    const b = shuffled[swap] as string;
    shuffled[index] = b;
    shuffled[swap] = a;
  }
  const cut = Math.round(shuffled.length * evalFraction);
  const out = new Map<string, string>();
  shuffled.forEach((key, position) => out.set(key, position < cut ? 'eval' : 'train'));
  return out;
}

function keys(from: number, to: number): string[] {
  const out: string[] = [];
  for (let index = from; index < to; index += 1) out.push(`r${index}`);
  return out;
}

function records(from: number, to: number): SplitRecord[] {
  return keys(from, to).map((key) => ({ key }));
}

/** Wraps a naive split as a manifest so the stability tools can be pointed at it. */
function manifestFrom(assignments: Map<string, string>, fingerprint: string): SplitManifest {
  const entries: Record<string, { bucket: string; stratum: string | null }> = Object.create(null);
  for (const [key, bucket] of assignments) entries[key] = { bucket, stratum: null };
  return { version: 1, fingerprint, mode: 'hash', stratified: false, buckets: BUCKETS, entries };
}

describe('the naive seeded shuffle', () => {
  it('passes the test everybody writes: same seed, same split', () => {
    const corpus = keys(0, 1000);
    const a = naiveSplit(corpus, 1234, 0.1);
    const b = naiveSplit(corpus, 1234, 0.1);
    for (const key of corpus) expect(a.get(key)).toBe(b.get(key));
  });

  it('hits the eval fraction exactly on every run', () => {
    const corpus = keys(0, 1000);
    const split = naiveSplit(corpus, 1234, 0.1);
    const held = corpus.filter((key) => split.get(key) === 'eval');
    expect(held).toHaveLength(100);
  });

  it('and then moves most of last week holdout into training when the corpus grows', () => {
    const week1 = keys(0, 1000);
    const week2 = keys(0, 2000);
    const before = naiveSplit(week1, 1234, 0.1);
    const after = naiveSplit(week2, 1234, 0.1);

    const heldBefore = week1.filter((key) => before.get(key) === 'eval');
    const leaked = heldBefore.filter((key) => after.get(key) === 'train');

    expect(heldBefore).toHaveLength(100);
    // Roughly 90 percent, because the new holdout is a fresh 10 percent sample
    // of a corpus twice the size and pays no attention to the old one.
    expect(leaked.length / heldBefore.length).toBeGreaterThan(0.75);
  });

  it('also loses records at the same rate when the corpus only shrinks by one', () => {
    const week1 = keys(0, 1000);
    const week2 = keys(0, 999);
    const before = naiveSplit(week1, 1234, 0.1);
    const after = naiveSplit(week2, 1234, 0.1);
    const shared = week2.filter((key) => before.get(key) !== after.get(key));
    expect(shared.length).toBeGreaterThan(100);
  });
});

describe('planSplit under growth', () => {
  it('moves nothing when last week manifest is supplied', () => {
    const first = planSplit(records(0, 1000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
    });
    const second = planSplit(records(0, 2000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
      previous: first.manifest,
    });
    const report = assertStable(first.manifest, second.manifest, { holdout: ['eval'] });
    expect(report.migrations).toHaveLength(0);
    expect(report.added).toHaveLength(1000);
    expect(report.removed).toHaveLength(0);
    expect(second.counts.carried).toBe(1000);
    expect(second.counts.fresh).toBe(1000);
  });

  it('still hits the requested fold size after growth', () => {
    const first = planSplit(records(0, 1000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
    });
    const second = planSplit(records(0, 2000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
      previous: first.manifest,
    });
    const held = second.totals.buckets.find((bucket) => bucket.bucket === 'eval');
    expect(held?.actual).toBe(200);
    expect(second.drift).toHaveLength(0);
  });

  it('is stable in hash mode with no manifest at all', () => {
    const first = planSplit(records(0, 1000), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const second = planSplit(records(0, 2000), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const report = compareManifests(first.manifest, second.manifest, { holdout: ['eval'] });
    expect(report.stable).toBe(true);
    expect(report.compared).toBe(1000);
  });

  it('is stable across ten consecutive appends', () => {
    let manifest: SplitManifest | undefined;
    let previousManifest: SplitManifest | undefined;
    for (let step = 1; step <= 10; step += 1) {
      const plan = planSplit(records(0, step * 200), {
        buckets: BUCKETS,
        salt: SALT,
        mode: 'quantile',
        previous: manifest,
      });
      previousManifest = manifest;
      manifest = plan.manifest;
      if (previousManifest !== undefined) {
        assertStable(previousManifest, manifest, { holdout: ['eval'] });
      }
    }
    expect(manifest).toBeDefined();
  });

  it('shows that quantile mode without a manifest is not insertion stable', () => {
    // This is the tradeoff calibration makes, stated as a test rather than as a
    // footnote: a threshold derived from the corpus moves when the corpus does.
    // The damage is far smaller than a reshuffle, because the records are still
    // ordered by score and only the ones straddling the boundary change sides,
    // but it is not zero, and zero is the only number worth reporting.
    const first = planSplit(records(0, 1000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
    });
    const second = planSplit(records(0, 2000), {
      buckets: BUCKETS,
      salt: SALT,
      mode: 'quantile',
    });
    const report = compareManifests(first.manifest, second.manifest, { holdout: ['eval'] });
    expect(report.stable).toBe(false);
    expect(report.migrations.length).toBeGreaterThan(0);
  });
});

describe('assertStable', () => {
  it('fails a naive split that reshuffled on growth', () => {
    const before = manifestFrom(naiveSplit(keys(0, 1000), 1234, 0.1), 'naive');
    const after = manifestFrom(naiveSplit(keys(0, 2000), 1234, 0.1), 'naive');
    expect(() => assertStable(before, after, { holdout: ['eval'] })).toThrowError(
      /changed bucket/,
    );
  });

  it('names the holdout leak explicitly', () => {
    const before = manifestFrom(naiveSplit(keys(0, 1000), 1234, 0.1), 'naive');
    const after = manifestFrom(naiveSplit(keys(0, 2000), 1234, 0.1), 'naive');
    expect(() => assertStable(before, after, { holdout: ['eval'] })).toThrowError(
      /scored, tuned against and reported on before they became training data/,
    );
  });

  it('uses the unstableSplit code', () => {
    const before = manifestFrom(naiveSplit(keys(0, 200), 7, 0.1), 'naive');
    const after = manifestFrom(naiveSplit(keys(0, 400), 7, 0.1), 'naive');
    try {
      assertStable(before, after);
      expect.unreachable('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(SplitError);
      expect((error as SplitError).code).toBe('unstableSplit');
    }
  });

  it('returns the report when nothing moved', () => {
    const plan = planSplit(records(0, 400), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const report = assertStable(plan.manifest, plan.manifest, { holdout: ['eval'] });
    expect(report.stable).toBe(true);
    expect(report.migrationRate).toBe(0);
  });
});

describe('compareManifests', () => {
  it('refuses to compare manifests built under different rules', () => {
    const a = planSplit(records(0, 200), { buckets: BUCKETS, salt: 'salt-a', onDrift: 'report' });
    const b = planSplit(records(0, 200), { buckets: BUCKETS, salt: 'salt-b', onDrift: 'report' });
    expect(() => compareManifests(a.manifest, b.manifest)).toThrowError(
      /built under different rules/,
    );
  });

  it('allows the comparison when the caller asks for it', () => {
    const a = planSplit(records(0, 200), { buckets: BUCKETS, salt: 'salt-a', onDrift: 'report' });
    const b = planSplit(records(0, 200), { buckets: BUCKETS, salt: 'salt-b', onDrift: 'report' });
    const report = compareManifests(a.manifest, b.manifest, { allowFingerprintChange: true });
    expect(report.fingerprintChanged).toBe(true);
    expect(report.migrations.length).toBeGreaterThan(0);
  });

  it('refuses a holdout name the manifest does not contain', () => {
    const plan = planSplit(records(0, 200), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    expect(() =>
      compareManifests(plan.manifest, plan.manifest, { holdout: ['holdout'] }),
    ).toThrowError(/names buckets that the manifest does not contain/);
  });

  it('separates growth from migration', () => {
    const first = planSplit(records(0, 500), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const second = planSplit(records(0, 800), {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    const report = compareManifests(first.manifest, second.manifest, { holdout: ['eval'] });
    expect(report.compared).toBe(500);
    expect(report.added).toHaveLength(300);
    expect(report.migrations).toHaveLength(0);
    expect(report.holdoutLeakRate).toBe(0);
  });

  it('counts holdout leaks separately from ordinary migration', () => {
    const before = manifestFrom(naiveSplit(keys(0, 1000), 1234, 0.1), 'naive');
    const after = manifestFrom(naiveSplit(keys(0, 2000), 1234, 0.1), 'naive');
    const report = compareManifests(before, after, { holdout: ['eval'] });
    expect(report.holdoutLeaks.length).toBeGreaterThan(80);
    expect(report.holdoutLeakRate).toBeGreaterThan(0.08);
    for (const leak of report.holdoutLeaks) {
      expect(leak.from).toBe('eval');
      expect(leak.to).toBe('train');
    }
  });

  it('does not count a move into the holdout as a leak', () => {
    const before = manifestFrom(naiveSplit(keys(0, 1000), 1234, 0.1), 'naive');
    const after = manifestFrom(naiveSplit(keys(0, 2000), 1234, 0.1), 'naive');
    const report = compareManifests(before, after, { holdout: ['eval'] });
    expect(report.migrations.length).toBeGreaterThan(report.holdoutLeaks.length);
  });

  it('lists removals without counting them as migrations', () => {
    const first = planSplit(records(0, 500), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    const second = planSplit(records(0, 450), {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    const report = compareManifests(first.manifest, second.manifest);
    expect(report.removed).toHaveLength(50);
    expect(report.migrations).toHaveLength(0);
    expect(report.stable).toBe(true);
  });
});

describe('edit and reissue', () => {
  function reissueKey(): { retired: string; bucket: string; first: ReturnType<typeof planSplit> } {
    const first = planSplit(records(0, 600), { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
    // Pick a held out record whose reissued key would land in train, which is
    // the case that matters: the row was scored, then quietly became training
    // data because its identity changed.
    for (const assignment of first.assignments) {
      if (assignment.bucket !== 'eval') continue;
      const reissued = planSplit([{ key: `${assignment.key}-v2` }, { key: 'filler' }], {
        buckets: BUCKETS,
        salt: SALT,
        tolerance: 1,
      });
      if (reissued.byKey.get(`${assignment.key}-v2`)?.bucket === 'train') {
        return { retired: assignment.key, bucket: assignment.bucket, first };
      }
    }
    throw new Error('no suitable fixture record found');
  }

  it('a plain rename moves a scored holdout row into training', () => {
    const { retired, first } = reissueKey();
    const next = records(0, 600)
      .filter((record) => record.key !== retired)
      .concat([{ key: `${retired}-v2` }]);
    const second = planSplit(next, {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    expect(second.byKey.get(`${retired}-v2`)?.bucket).toBe('train');
    // The migration check cannot see this, because the old key is simply gone.
    const report = compareManifests(first.manifest, second.manifest, { holdout: ['eval'] });
    expect(report.stable).toBe(true);
    // What does see it is the retired list, which is why the planner reports one.
    expect(second.retired).toContain(retired);
  });

  it('declaring the retired key keeps the row where it was', () => {
    const { retired, first } = reissueKey();
    const next = records(0, 600)
      .filter((record) => record.key !== retired)
      .concat([{ key: `${retired}-v2`, supersedes: retired }]);
    const second = planSplit(next, {
      buckets: BUCKETS,
      salt: SALT,
      previous: first.manifest,
      onDrift: 'report',
    });
    expect(second.byKey.get(`${retired}-v2`)?.bucket).toBe('eval');
    expect(second.retired).not.toContain(retired);
  });
});
