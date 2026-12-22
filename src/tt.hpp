#pragma once

#include "types.hpp"
#include <atomic>
#include <cstring>
#include <vector>

namespace obsidian {

constexpr U8 BOUND_NONE  = 0;
constexpr U8 BOUND_EXACT = 1;
constexpr U8 BOUND_LOWER = 2;
constexpr U8 BOUND_UPPER = 3;

// 16-byte lockless TT entry (4 entries = 64 bytes cache-line cluster)
// Stored as two 64-bit words accessed atomically; upper 32 bits of word0 hold (key32 ^ xorMix).
struct TTEntry {
    U32 key32;
    U32 move;
    I16 score;
    I16 eval;
    U8  depth;
    U8  flags; // bits 0..1: bound, bit 2: ttPv, bits 3..7: age
    U16 pad;

    U8 bound() const { return flags & 3u; }
    bool is_pv() const { return (flags & 4u) != 0; }
    U8 age() const { return flags >> 3; }
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

struct alignas(64) TTCluster {
    TTEntry entries[4];
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");

class TranspositionTable {
public:
    explicit TranspositionTable(int sizeMb = 64) {
        resize(sizeMb);
    }

    void resize(int sizeMb) {
        size_t bytes = static_cast<size_t>(std::max(1, std::min(4096, sizeMb))) * 1024ULL * 1024ULL;
        size_t numClusters = 1;
        while (numClusters * 2 * sizeof(TTCluster) <= bytes) {
            numClusters *= 2;
        }
        table_.assign(numClusters, TTCluster{});
        mask_ = numClusters - 1;
        generation_ = 0;
    }

    void clear() {
        std::memset(table_.data(), 0, table_.size() * sizeof(TTCluster));
        generation_ = 0;
    }

    void new_search() {
        generation_ = (generation_ + 1) & 31u;
    }

    void prefetch(U64 key) const {
        __builtin_prefetch(&table_[key & mask_]);
    }

    static int score_to_tt(int score, int ply) {
        if (score >= MATE_THRESHOLD) return score + ply;
        if (score <= -MATE_THRESHOLD) return score - ply;
        return score;
    }

    static int score_from_tt(int score, int ply) {
        if (score >= MATE_THRESHOLD) return score - ply;
        if (score <= -MATE_THRESHOLD) return score + ply;
        return score;
    }

    bool probe(U64 key, TTEntry& out) const {
        U32 k32 = static_cast<U32>(key >> 32);
        const TTCluster& cluster = table_[key & mask_];
        for (int i = 0; i < 4; i++) {
            TTEntry e = atomic_read(cluster.entries[i]);
            if (e.key32 == k32 && e.bound() != BOUND_NONE) {
                out = e;
                return true;
            }
        }
        return false;
    }

    void store(U64 key, Move move, int score, int eval, int depth, U8 bound, int ply, bool isPv) {
        U32 k32 = static_cast<U32>(key >> 32);
        TTCluster& cluster = table_[key & mask_];

        int replaceIdx = 0;
        int worstScore = 1'000'000;

        for (int i = 0; i < 4; i++) {
            TTEntry cur = atomic_read(cluster.entries[i]);
            if (cur.key32 == k32 && cur.bound() != BOUND_NONE) {
                if (move == MOVE_NONE) move = cur.move;
                // Overwrite same-key entry unless new is shallow bound over deep exact
                if (bound == BOUND_EXACT || depth + 3 >= cur.depth || cur.age() != generation_) {
                    TTEntry next{};
                    next.key32 = k32;
                    next.move = move;
                    next.score = static_cast<I16>(score_to_tt(score, ply));
                    next.eval = static_cast<I16>(eval);
                    next.depth = static_cast<U8>(std::max(0, depth));
                    next.flags = static_cast<U8>((bound & 3u) | (isPv ? 4u : 0u) | (generation_ << 3));
                    atomic_write(cluster.entries[i], next);
                }
                return;
            }
            if (cur.bound() == BOUND_NONE) {
                replaceIdx = i;
                break;
            }
            int ageDiff = static_cast<int>((generation_ - cur.age()) & 31u);
            int val = static_cast<int>(cur.depth) - ageDiff * 4 + (cur.bound() == BOUND_EXACT ? 2 : 0) + (cur.is_pv() ? 2 : 0);
            if (val < worstScore) {
                worstScore = val;
                replaceIdx = i;
            }
        }

        TTEntry next{};
        next.key32 = k32;
        next.move = move;
        next.score = static_cast<I16>(score_to_tt(score, ply));
        next.eval = static_cast<I16>(eval);
        next.depth = static_cast<U8>(std::max(0, depth));
        next.flags = static_cast<U8>((bound & 3u) | (isPv ? 4u : 0u) | (generation_ << 3));
        atomic_write(cluster.entries[replaceIdx], next);
    }

    int hashfull_permill() const {
        int used = 0;
        size_t sample = std::min<size_t>(250, table_.size());
        for (size_t i = 0; i < sample; i++) {
            for (int j = 0; j < 4; j++) {
                TTEntry e = atomic_read(table_[i].entries[j]);
                if (e.bound() != BOUND_NONE && e.age() == generation_) used++;
            }
        }
        return static_cast<int>((used * 1000ULL) / (sample * 4));
    }

private:
    static U32 payload_mix(U64 w1, U32 move) {
        return static_cast<U32>(w1) ^ static_cast<U32>(w1 >> 32) ^ move;
    }

    static TTEntry atomic_read(const TTEntry& src) {
        const U64* raw = reinterpret_cast<const U64*>(&src);
        U64 w0 = __atomic_load_n(&raw[0], __ATOMIC_RELAXED);
        U64 w1 = __atomic_load_n(&raw[1], __ATOMIC_RELAXED);
        TTEntry out{};
        std::memcpy(&out, &w0, 8);
        std::memcpy(reinterpret_cast<char*>(&out) + 8, &w1, 8);
        out.key32 ^= payload_mix(w1, out.move);
        return out;
    }

    static void atomic_write(TTEntry& dst, TTEntry val) {
        U64 w0 = 0, w1 = 0;
        std::memcpy(&w1, reinterpret_cast<const char*>(&val) + 8, 8);
        val.key32 ^= payload_mix(w1, val.move);
        std::memcpy(&w0, &val, 8);
        U64* raw = reinterpret_cast<U64*>(&dst);
        __atomic_store_n(&raw[0], w0, __ATOMIC_RELAXED);
        __atomic_store_n(&raw[1], w1, __ATOMIC_RELAXED);
    }

    std::vector<TTCluster> table_;
    size_t mask_ = 0;
    U8 generation_ = 0;
};

} // namespace obsidian
