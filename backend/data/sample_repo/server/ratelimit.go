// Package server contains HTTP middleware for the sample service.
package server

import (
	"sync"
	"time"
)

// TokenBucket is a concurrency-safe token-bucket rate limiter. It refills at
// rate tokens per second up to a fixed burst capacity.
type TokenBucket struct {
	mu       sync.Mutex
	tokens   float64
	capacity float64
	rate     float64
	last     time.Time
}

// NewTokenBucket returns a bucket that permits `burst` requests immediately and
// refills at `rate` tokens per second.
func NewTokenBucket(burst, rate float64) *TokenBucket {
	return &TokenBucket{tokens: burst, capacity: burst, rate: rate, last: time.Now()}
}

// Allow reports whether a request may proceed, consuming one token if so.
func (b *TokenBucket) Allow() bool {
	b.mu.Lock()
	defer b.mu.Unlock()

	now := time.Now()
	elapsed := now.Sub(b.last).Seconds()
	b.last = now
	b.tokens += elapsed * b.rate
	if b.tokens > b.capacity {
		b.tokens = b.capacity
	}
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}
