// Client-side request throttling.

interface Bucket {
  tokens: number;
  updated: number;
}

// A token-bucket rate limiter keyed by an arbitrary string (e.g. a user id or
// route). Refills continuously at `ratePerSec` and allows a request only when a
// whole token is available, so callers get smooth throttling without a timer.
export class RateLimiter {
  private buckets = new Map<string, Bucket>();

  constructor(
    private capacity: number = 10,
    private ratePerSec: number = 5,
  ) {}

  // Returns true if the request for `key` is allowed, consuming one token.
  allow(key: string, now: number = Date.now()): boolean {
    const b = this.buckets.get(key) ?? { tokens: this.capacity, updated: now };
    const elapsed = (now - b.updated) / 1000;
    b.tokens = Math.min(this.capacity, b.tokens + elapsed * this.ratePerSec);
    b.updated = now;
    if (b.tokens < 1) {
      this.buckets.set(key, b);
      return false;
    }
    b.tokens -= 1;
    this.buckets.set(key, b);
    return true;
  }
}
