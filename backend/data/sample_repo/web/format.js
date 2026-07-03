// Small presentation helpers used across the web client.

// Format a numeric amount as a localized currency string for display.
export function formatCurrency(amount, currency = "USD", locale = "en-US") {
  return new Intl.NumberFormat(locale, {
    style: "currency",
    currency,
  }).format(amount);
}

// Return a debounced version of `fn` that only fires after the user has
// stopped calling it for `waitMs` milliseconds. Handy for search-as-you-type.
export function debounce(fn, waitMs = 250) {
  let timer = null;
  return function debounced(...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), waitMs);
  };
}

// Truncate a string to `max` characters, appending an ellipsis if it was cut.
export function truncate(text, max = 80) {
  if (text.length <= max) return text;
  return text.slice(0, max - 1).trimEnd() + "…";
}
