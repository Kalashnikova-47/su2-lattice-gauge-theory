#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include "su2.hpp"

namespace su2 {

// Blackman & Vigna (2019) xoshiro256++ 1.0 all-purpose 64-bit PRNG.
// State footprint: 32 bytes (vs. 2,504 bytes for std::mt19937_64).
struct Xoshiro256PlusPlus {
    using result_type = std::uint64_t;

    std::uint64_t s[4];

    explicit Xoshiro256PlusPlus(std::uint64_t seed_val = 1ULL) {
        seed(seed_val);
    }

    static inline std::uint64_t splitmix64_next(std::uint64_t& x) noexcept {
        std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static inline std::uint64_t rotl(std::uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    void seed(std::uint64_t seed_val) noexcept {
        std::uint64_t x = seed_val;
        s[0] = splitmix64_next(x);
        s[1] = splitmix64_next(x);
        s[2] = splitmix64_next(x);
        s[3] = splitmix64_next(x);
    }

    inline result_type next() noexcept {
        const std::uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const std::uint64_t t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline result_type operator()() noexcept { return next(); }

    static constexpr result_type min() noexcept { return 0ULL; }
    static constexpr result_type max() noexcept {
        return std::numeric_limits<result_type>::max();
    }

    // Exact 53-bit IEEE-754 double in [0, 1).
    inline double uniform01() noexcept {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }

    // Strictly open double in (0, 1) — safe for log() without branches.
    inline double uniform_open01() noexcept {
        return static_cast<double>(((next() >> 12) << 1) | 1ULL) * 0x1.0p-53;
    }

    // Advances state by 2^128 calls; guarantees non-overlapping parallel streams.
    void jump() noexcept {
        static constexpr std::uint64_t JUMP[4] = {
            0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
            0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL
        };

        std::uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 4; i++) {
            for (int b = 0; b < 64; b++) {
                if (JUMP[i] & (1ULL << b)) {
                    s0 ^= s[0];
                    s1 ^= s[1];
                    s2 ^= s[2];
                    s3 ^= s[3];
                }
                next();
            }
        }
        s[0] = s0;
        s[1] = s1;
        s[2] = s2;
        s[3] = s3;
    }
};

// 64-byte cache-line-aligned wrapper preventing false sharing across OpenMP threads.
template <typename Engine = Xoshiro256PlusPlus>
struct alignas(64) CacheAlignedRNG {
    using result_type = typename Engine::result_type;

    Engine engine;

    explicit CacheAlignedRNG(std::uint64_t seed_val = 1ULL) : engine(seed_val) {}

    void seed(std::uint64_t seed_val) noexcept { engine.seed(seed_val); }
    inline result_type operator()() noexcept { return engine(); }
    inline double uniform01() noexcept { return engine.uniform01(); }
    inline double uniform_open01() noexcept { return engine.uniform_open01(); }

    static constexpr result_type min() noexcept { return Engine::min(); }
    static constexpr result_type max() noexcept { return Engine::max(); }
};

// Salmon et al. (SC11 Random123) stateless counter-based Philox4x32-10 bijection.
// Enables thread-count-invariant and SIMD/GPU-ready deterministic site streams.
struct Philox4x32_10 {
    static inline std::array<std::uint32_t, 4>
    bijection(std::array<std::uint32_t, 4> ctr,
              std::array<std::uint32_t, 2> key) noexcept {
        constexpr std::uint32_t M0 = 0xD2511F53U;
        constexpr std::uint32_t M1 = 0xCD9E8D57U;
        constexpr std::uint32_t W0 = 0x9E3779B9U;
        constexpr std::uint32_t W1 = 0xBB67AE85U;

        for (int round = 0; round < 10; round++) {
            const std::uint64_t p0 = static_cast<std::uint64_t>(M0) * ctr[0];
            const std::uint64_t p1 = static_cast<std::uint64_t>(M1) * ctr[2];
            const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32);
            const std::uint32_t lo0 = static_cast<std::uint32_t>(p0);
            const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32);
            const std::uint32_t lo1 = static_cast<std::uint32_t>(p1);

            ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
            key[0] += W0;
            key[1] += W1;
        }
        return ctr;
    }
};

// Per-(sweep, site, direction) UniformRandomBitGenerator backed by Philox4x32-10.
struct PhiloxSiteStream {
    using result_type = std::uint64_t;

    std::array<std::uint32_t, 2> key;
    std::uint32_t sweep_tag;
    std::uint32_t site_tag;
    std::uint32_t sub_counter = 0;
    std::uint64_t buffered = 0;
    bool has_buffered = false;

    PhiloxSiteStream(std::uint64_t global_seed,
                     std::uint32_t sweep_mu,
                     std::uint32_t site_id) noexcept
        : key{static_cast<std::uint32_t>(global_seed),
              static_cast<std::uint32_t>(global_seed >> 32)},
          sweep_tag(sweep_mu),
          site_tag(site_id) {}

    inline result_type operator()() noexcept {
        if (has_buffered) {
            has_buffered = false;
            return buffered;
        }
        const auto out = Philox4x32_10::bijection(
            {sub_counter++, site_tag, sweep_tag, 0U}, key);
        const std::uint64_t first =
            (static_cast<std::uint64_t>(out[1]) << 32) | out[0];
        buffered = (static_cast<std::uint64_t>(out[3]) << 32) | out[2];
        has_buffered = true;
        return first;
    }

    static constexpr result_type min() noexcept { return 0ULL; }
    static constexpr result_type max() noexcept {
        return std::numeric_limits<result_type>::max();
    }
};

}  // namespace su2
