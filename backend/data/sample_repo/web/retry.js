// Network resilience helpers.

// Sleep for `ms` milliseconds (Promise-based).
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Retry an async operation with exponential backoff and full jitter.
//
// Calls `fn` up to `attempts` times. After each failure it waits
// baseMs * 2**attempt, randomized with full jitter to avoid thundering-herd
// retries, then re-throws the last error if every attempt fails.
export async function retryWithBackoff(fn, { attempts = 4, baseMs = 200 } = {}) {
  let lastErr;
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const capped = baseMs * 2 ** attempt;
      const wait = Math.random() * capped; // full jitter
      await sleep(wait);
    }
  }
  throw lastErr;
}
