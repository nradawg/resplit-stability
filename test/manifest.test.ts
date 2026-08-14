import { describe, expect, it } from 'vitest';
import {
  SplitError,
  assertManifestCompatible,
  fingerprintOf,
  parseManifest,
  planSplit,
  serializeManifest,
  type SplitManifest,
} from '../src/index.js';

const SALT = 'manifest-tests';
const BUCKETS = [
  { name: 'eval', fraction: 0.1 },
  { name: 'train', fraction: 0.9 },
];

function samplePlan(count = 200) {
  const records = Array.from({ length: count }, (_unused, index) => ({ key: `r${index}` }));
  // These tests are about the manifest file, not about fold sizes, so binomial
  // spread in hash mode is reported rather than treated as a failure.
  return planSplit(records, { buckets: BUCKETS, salt: SALT, onDrift: 'report' });
}

function baseManifest(overrides: Partial<Record<string, unknown>> = {}): Record<string, unknown> {
  return {
    version: 1,
    fingerprint: 'abc123',
    mode: 'hash',
    stratified: false,
    buckets: [
      { name: 'eval', fraction: 0.1 },
      { name: 'train', fraction: 0.9 },
    ],
    entries: { r0: { bucket: 'eval', stratum: null } },
    ...overrides,
  };
}

describe('serializeManifest', () => {
  it('round trips through parseManifest', () => {
    const plan = samplePlan();
    const restored = parseManifest(serializeManifest(plan.manifest));
    expect(restored.fingerprint).toBe(plan.manifest.fingerprint);
    expect(restored.mode).toBe('hash');
    expect(Object.keys(restored.entries).length).toBe(200);
    for (const assignment of plan.assignments) {
      expect(restored.entries[assignment.key]?.bucket).toBe(assignment.bucket);
    }
  });

  it('writes entry keys in sorted order so git diffs stay readable', () => {
    const plan = planSplit(
      [{ key: 'zulu' }, { key: 'alpha' }, { key: 'mike' }],
      { buckets: BUCKETS, salt: SALT, tolerance: 1 },
    );
    const json = serializeManifest(plan.manifest);
    const order = ['alpha', 'mike', 'zulu'].map((key) => json.indexOf(`"${key}"`));
    expect(order[0]).toBeLessThan(order[1] ?? 0);
    expect(order[1]).toBeLessThan(order[2] ?? 0);
  });

  it('never writes the salt, only its fingerprint', () => {
    const json = serializeManifest(samplePlan().manifest);
    expect(json).not.toContain(SALT);
    expect(json).toContain('fingerprint');
  });

  it('keeps a record whose key is __proto__ as a real entry', () => {
    const plan = planSplit([{ key: '__proto__' }, { key: 'b' }, { key: 'c' }], {
      buckets: BUCKETS,
      salt: SALT,
      tolerance: 1,
    });
    const json = serializeManifest(plan.manifest);
    expect(json).toContain('__proto__');
    const restored = parseManifest(json);
    expect(Object.keys(restored.entries)).toContain('__proto__');
  });

  it('ends with a newline', () => {
    expect(serializeManifest(samplePlan(20).manifest).endsWith('\n')).toBe(true);
  });
});

describe('parseManifest', () => {
  it('rejects text that is not JSON', () => {
    expect(() => parseManifest('{oops')).toThrowError(/not valid JSON/);
  });

  it('rejects a non string argument', () => {
    expect(() => parseManifest({} as never)).toThrowError(/parsed from a JSON string/);
  });

  it('rejects a JSON array', () => {
    expect(() => parseManifest('[]')).toThrowError(/must be an object/);
  });

  it('rejects an unknown version', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ version: 2 })))).toThrowError(
      /only understands version 1/,
    );
  });

  it('rejects a missing fingerprint', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ fingerprint: null })))).toThrowError(
      /no usable fingerprint/,
    );
  });

  it('rejects an unknown mode', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ mode: 'kfold' })))).toThrowError(
      /the only modes are/,
    );
  });

  it('rejects a non boolean stratified flag', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ stratified: 'yes' })))).toThrowError(
      /must be true or false/,
    );
  });

  it('rejects a missing bucket list', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ buckets: [] })))).toThrowError(
      /must list the buckets/,
    );
  });

  it('rejects a bucket with a non finite fraction', () => {
    const manifest = baseManifest({ buckets: [{ name: 'eval', fraction: 'half' }] });
    expect(() => parseManifest(JSON.stringify(manifest))).toThrowError(/not a finite number/);
  });

  it('rejects a missing entries table', () => {
    expect(() => parseManifest(JSON.stringify(baseManifest({ entries: null })))).toThrowError(
      /must be an object mapping split keys/,
    );
  });

  it('rejects an entry under the empty string', () => {
    const manifest = baseManifest({ entries: { '': { bucket: 'eval', stratum: null } } });
    expect(() => parseManifest(JSON.stringify(manifest))).toThrowError(/under the empty string/);
  });

  it('rejects an entry that is not an object', () => {
    const manifest = baseManifest({ entries: { r0: 'eval' } });
    expect(() => parseManifest(JSON.stringify(manifest))).toThrowError(
      /rather than an object with a bucket and a stratum/,
    );
  });

  it('rejects an entry whose stratum is neither a string nor null', () => {
    const manifest = baseManifest({ entries: { r0: { bucket: 'eval', stratum: 7 } } });
    expect(() => parseManifest(JSON.stringify(manifest))).toThrowError(
      /must be a string or null/,
    );
  });

  it('rejects an entry naming a bucket the manifest does not declare', () => {
    const manifest = baseManifest({ entries: { r0: { bucket: 'holdout', stratum: null } } });
    expect(() => parseManifest(JSON.stringify(manifest))).toThrowError(
      /bucket names that its own bucket list does not contain/,
    );
  });

  it('accepts an empty entries table, which is a legitimate first run', () => {
    const manifest = parseManifest(JSON.stringify(baseManifest({ entries: {} })));
    expect(Object.keys(manifest.entries)).toHaveLength(0);
  });
});

describe('assertManifestCompatible', () => {
  const expectation = {
    fingerprint: fingerprintOf({ salt: SALT, buckets: BUCKETS, mode: 'hash', stratified: false }),
    mode: 'hash' as const,
    stratified: false,
    buckets: BUCKETS,
  };

  it('accepts a manifest built under the same rules', () => {
    const plan = samplePlan(50);
    expect(() => assertManifestCompatible(plan.manifest, expectation)).not.toThrow();
  });

  it('names the salt when everything visible still matches', () => {
    const plan = samplePlan(50);
    const drifted: SplitManifest = { ...plan.manifest, fingerprint: 'not-the-same' };
    expect(() => assertManifestCompatible(drifted, expectation)).toThrowError(/the salt changed/);
  });

  it('names the bucket change when the layout moved', () => {
    const plan = samplePlan(50);
    const drifted: SplitManifest = {
      ...plan.manifest,
      fingerprint: 'not-the-same',
      buckets: [
        { name: 'eval', fraction: 0.2 },
        { name: 'train', fraction: 0.8 },
      ],
    };
    expect(() => assertManifestCompatible(drifted, expectation)).toThrowError(
      /the buckets changed from \[eval=0.2, train=0.8\] to \[eval=0.1, train=0.9\]/,
    );
  });

  it('names the mode change', () => {
    const plan = samplePlan(50);
    const drifted: SplitManifest = {
      ...plan.manifest,
      fingerprint: 'not-the-same',
      mode: 'quantile',
    };
    expect(() => assertManifestCompatible(drifted, expectation)).toThrowError(
      /the mode changed from "quantile" to "hash"/,
    );
  });

  it('throws a SplitError with the manifestMismatch code', () => {
    const plan = samplePlan(50);
    const drifted: SplitManifest = { ...plan.manifest, fingerprint: 'nope' };
    try {
      assertManifestCompatible(drifted, expectation);
      expect.unreachable('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(SplitError);
      expect((error as SplitError).code).toBe('manifestMismatch');
    }
  });
});
