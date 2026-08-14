/**
 * Every refusal in this module throws `SplitError` with a code, so callers can
 * branch on the reason without matching on prose.
 *
 * The codes exist because the failure modes here are not interchangeable. A
 * `manifestMismatch` means "stop, you are about to reshuffle a corpus you
 * already reported numbers on". A `driftExceeded` means "the split you got is
 * not the split you asked for, decide which one you want". A caller that
 * catches both the same way is making the mistake this module exists to
 * prevent.
 */
export type SplitErrorCode =
  /** Options are internally inconsistent: bucket fractions, salt, tolerance. */
  | 'badConfig'
  /** A record in the input is malformed or self-contradictory. */
  | 'badRecord'
  /** Two records claim the same split key. */
  | 'duplicateKey'
  /** Records disagree about whether the corpus is stratified. */
  | 'mixedStratification'
  /** The supplied manifest was produced under a different salt or layout. */
  | 'manifestMismatch'
  /** The supplied manifest is not a manifest, or has been hand-edited badly. */
  | 'malformedManifest'
  /** Two records both claim to replace the same retired key. */
  | 'ambiguousSupersede'
  /** A record replaces a key that no manifest and no record accounts for. */
  | 'danglingSupersede'
  /** Realised bucket sizes are further from the spec than the tolerance allows. */
  | 'driftExceeded'
  /** Two manifests disagree about where already assigned records belong. */
  | 'unstableSplit';

export class SplitError extends Error {
  readonly code: SplitErrorCode;
  /** Structured companion to the message, for callers that want to render it. */
  readonly details: Readonly<Record<string, unknown>>;

  constructor(message: string, code: SplitErrorCode, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'SplitError';
    this.code = code;
    this.details = details;
  }
}

/** Renders a list of offenders for an error message without printing 40,000 keys. */
export function sample(values: readonly string[], limit = 5): string {
  const shown = values.slice(0, limit).map((value) => JSON.stringify(value));
  if (values.length <= limit) return shown.join(', ');
  return `${shown.join(', ')} (and ${values.length - limit} more)`;
}

export function assertNonEmptyString(value: unknown, label: string, remedy: string): string {
  if (typeof value !== 'string') {
    throw new SplitError(
      `${label} must be a string, but it was ${describe(value)}. ${remedy}`,
      'badConfig',
      { label, received: value },
    );
  }
  if (value.length === 0) {
    throw new SplitError(
      `${label} must not be the empty string. ${remedy}`,
      'badConfig',
      { label },
    );
  }
  return value;
}

/** A short, safe description of an unexpected runtime value for error prose. */
export function describe(value: unknown): string {
  if (value === null) return 'null';
  if (value === undefined) return 'undefined';
  if (Array.isArray(value)) return `an array of length ${value.length}`;
  if (typeof value === 'number' && !Number.isFinite(value)) return `the number ${String(value)}`;
  if (typeof value === 'object') return 'an object';
  if (typeof value === 'string') return `the string ${JSON.stringify(value)}`;
  return `the ${typeof value} ${String(value)}`;
}
