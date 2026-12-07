// Bit-exact C++ port of numpy.random.default_rng()'s core algorithm chain:
// SeedSequence -> PCG64 bit generator -> Generator.integers()/.uniform().
//
// Every step here (SeedSequence entropy mixing, generate_state, PCG64
// seeding and output permutation, the buffered 32-bit Lemire bounded-integer
// method used by integers(), and the standard next_double() used by
// uniform()) was reverse-engineered and validated directly against a live
// NumPy installation across many seeds — not guessed from documentation.
// None of these algorithms are exposed by any public NumPy/C++ API, which is
// why they're reimplemented here rather than linked against.
//
// Scope: only what core::execution::execution_quality actually needs —
// integers(0, N) for small N (tick delay counts) and uniform(0, jitter).
// This is NOT a general port of numpy.random.Generator.
#pragma once

#include <cstdint>
#include <string>

namespace core::execution {

class NumpyRandomGenerator {
public:
    explicit NumpyRandomGenerator(uint32_t seed);

    // Matches Python's rng.integers(0, exclusive_high). Only implements the
    // 32-bit fast path NumPy itself uses for ranges that fit in 32 bits —
    // always true here (tick-delay counts are at most a few dozen).
    uint32_t integers(uint32_t exclusive_high);

    // Matches Python's rng.uniform(low, high).
    double uniform(double low, double high);

private:
    uint64_t state_hi_ = 0, state_lo_ = 0;  // 128-bit PCG64 state, as two halves
    uint64_t inc_hi_ = 0, inc_lo_ = 0;      // 128-bit PCG64 increment (fixed after seeding)
    bool has_uint32_ = false;               // 32-bit output buffering, matches PCG64's own
    uint32_t uinteger_ = 0;

    uint64_t next64();
    uint32_t next32();
};

}  // namespace core::execution
