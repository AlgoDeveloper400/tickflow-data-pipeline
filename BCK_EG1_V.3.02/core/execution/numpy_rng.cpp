#include "core/execution/numpy_rng.h"

#include <array>
#include <intrin.h>  // MSVC: _umul128 (x64 64x64->128 multiply intrinsic)

namespace core::execution {

namespace {

// --- 128-bit arithmetic (two uint64_t halves; MSVC has no native __int128) ---

struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
};

U128 add128(U128 a, U128 b) {
    U128 r;
    r.lo = a.lo + b.lo;
    const uint64_t carry = (r.lo < a.lo) ? 1 : 0;
    r.hi = a.hi + b.hi + carry;
    return r;
}

// Truncated 128x128 -> 128 multiply (mod 2^128) — all that's needed since
// PCG64's LCG step is itself mod 2^128.
U128 mul128(U128 a, U128 b) {
    uint64_t hi_lolo;
    const uint64_t lo_lolo = _umul128(a.lo, b.lo, &hi_lolo);
    const uint64_t mid = a.hi * b.lo + a.lo * b.hi;  // mod 2^64 wraparound is correct here
    return U128{hi_lolo + mid, lo_lolo};
}

U128 shl1_128(U128 a) {
    return U128{(a.hi << 1) | (a.lo >> 63), a.lo << 1};
}

uint64_t rotr64(uint64_t v, unsigned rot) {
    rot &= 63;
    if (rot == 0) return v;
    return (v >> rot) | (v << (64 - rot));
}

// PCG_DEFAULT_MULTIPLIER_128, split into halves.
constexpr uint64_t kMultHi = 0x2360ed051fc65da4ULL;
constexpr uint64_t kMultLo = 0x4385df649fccf645ULL;
const U128 kMult{kMultHi, kMultLo};

// --- numpy SeedSequence entropy mixing (pool_size=4), validated against a
// live numpy installation for many seeds — see numpy_rng.h. ---

constexpr uint32_t kXshift = 16;
constexpr uint32_t kInitA = 0x43b0d7e5;
constexpr uint32_t kMultA = 0x931e8875;
constexpr uint32_t kInitB = 0x8b51f9dd;
constexpr uint32_t kMultB = 0x58f38ded;
constexpr uint32_t kMixMultL = 0xca01f9dd;
constexpr uint32_t kMixMultR = 0x4973f715;
constexpr int kPoolSize = 4;

uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> kXshift;
    return value;
}

uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t result = (kMixMultL * x) - (kMixMultR * y);
    result ^= result >> kXshift;
    return result;
}

// entropy is always a single word here (seed < 2^32 in every call site).
std::array<uint32_t, kPoolSize> mix_entropy_single_word(uint32_t entropy_word) {
    std::array<uint32_t, kPoolSize> mixer{};
    uint32_t hash_const = kInitA;

    mixer[0] = hashmix(entropy_word, hash_const);
    for (int i = 1; i < kPoolSize; ++i) {
        mixer[i] = hashmix(0, hash_const);
    }

    for (int i_src = 0; i_src < kPoolSize; ++i_src) {
        for (int i_dst = 0; i_dst < kPoolSize; ++i_dst) {
            if (i_src != i_dst) {
                const uint32_t h = hashmix(mixer[i_src], hash_const);
                mixer[i_dst] = mix(mixer[i_dst], h);
            }
        }
    }
    return mixer;
}

// generate_state(4, dtype=uint64): produces 8 uint32 words then pairs them
// (lo, hi) -> uint64, matching numpy's generate_state exactly.
std::array<uint64_t, 4> generate_state_u64x4(const std::array<uint32_t, kPoolSize>& pool) {
    uint32_t hash_const = kInitB;
    std::array<uint32_t, 8> words{};
    for (int i = 0; i < 8; ++i) {
        uint32_t data_val = pool[i % kPoolSize];
        data_val ^= hash_const;
        hash_const *= kMultB;
        data_val *= hash_const;
        data_val ^= data_val >> kXshift;
        words[i] = data_val;
    }

    std::array<uint64_t, 4> out{};
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<uint64_t>(words[2 * i]) | (static_cast<uint64_t>(words[2 * i + 1]) << 32);
    }
    return out;
}

}  // namespace

NumpyRandomGenerator::NumpyRandomGenerator(uint32_t seed) {
    const auto pool = mix_entropy_single_word(seed);
    const auto w = generate_state_u64x4(pool);

    const U128 initstate{w[0], w[1]};
    const U128 initseq{w[2], w[3]};

    // PCG's srandom seeding procedure (pcg_setseq_128_srandom_r): inc is
    // fixed here and never changes again; state gets two LCG steps mixed
    // with initstate.
    const U128 inc = add128(shl1_128(initseq), U128{0, 1});
    inc_hi_ = inc.hi;
    inc_lo_ = inc.lo;

    U128 state{0, 0};
    state = add128(mul128(state, kMult), inc);  // step 1
    state = add128(state, initstate);
    state = add128(mul128(state, kMult), inc);  // step 2
    state_hi_ = state.hi;
    state_lo_ = state.lo;
}

uint64_t NumpyRandomGenerator::next64() {
    const U128 inc{inc_hi_, inc_lo_};
    U128 state{state_hi_, state_lo_};
    state = add128(mul128(state, kMult), inc);
    state_hi_ = state.hi;
    state_lo_ = state.lo;

    const unsigned rot = static_cast<unsigned>(state.hi >> 58);  // top 6 bits of the 128-bit state
    return rotr64(state.hi ^ state.lo, rot);
}

uint32_t NumpyRandomGenerator::next32() {
    if (!has_uint32_) {
        const uint64_t nxt = next64();
        uinteger_ = static_cast<uint32_t>(nxt >> 32);
        has_uint32_ = true;
        return static_cast<uint32_t>(nxt & 0xFFFFFFFFu);
    }
    has_uint32_ = false;
    return uinteger_;
}

uint32_t NumpyRandomGenerator::integers(uint32_t exclusive_high) {
    // Buffered 32-bit Lemire method — matches numpy's fast path for ranges
    // that fit in 32 bits (validated against live numpy.Generator.integers
    // output, including the has_uint32/uinteger buffering behavior).
    if (exclusive_high == 0) {
        return 0;
    }
    uint64_t m = static_cast<uint64_t>(next32()) * exclusive_high;
    uint32_t leftover = static_cast<uint32_t>(m & 0xFFFFFFFFu);
    if (leftover < exclusive_high) {
        uint32_t threshold = (~exclusive_high + 1u) % exclusive_high;  // (-exclusive_high) mod 2^32, then mod range
        while (leftover < threshold) {
            m = static_cast<uint64_t>(next32()) * exclusive_high;
            leftover = static_cast<uint32_t>(m & 0xFFFFFFFFu);
        }
    }
    return static_cast<uint32_t>(m >> 32);
}

double NumpyRandomGenerator::uniform(double low, double high) {
    const uint64_t raw = next64();
    const double next_double = static_cast<double>(raw >> 11) * (1.0 / 9007199254740992.0);  // 53-bit precision, [0,1)
    return low + (high - low) * next_double;
}

}  // namespace core::execution
