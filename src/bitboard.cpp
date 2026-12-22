#include "bitboard.hpp"
#include <vector>

namespace obsidian {

namespace Bitboards {

std::array<U64, 64> KnightAttacks{};
std::array<U64, 64> KingAttacks{};
std::array<std::array<U64, 64>, 2> PawnAttacks{};
std::array<std::array<U64, 64>, 64> BetweenBB{};
std::array<std::array<U64, 64>, 64> LineBB{};

std::array<Magic, 64> RookMagics{};
std::array<Magic, 64> BishopMagics{};

static std::vector<U64> RookTable;
static std::vector<U64> BishopTable;

static U64 splitmix64(U64& state) {
    U64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static U64 rook_mask(int sq) {
    int r = rank_of(sq), f = file_of(sq);
    U64 m = 0ULL;
    for (int rr = r + 1; rr <= 6; rr++) m |= 1ULL << make_sq(f, rr);
    for (int rr = r - 1; rr >= 1; rr--) m |= 1ULL << make_sq(f, rr);
    for (int ff = f + 1; ff <= 6; ff++) m |= 1ULL << make_sq(ff, r);
    for (int ff = f - 1; ff >= 1; ff--) m |= 1ULL << make_sq(ff, r);
    return m;
}

static U64 bishop_mask(int sq) {
    int r = rank_of(sq), f = file_of(sq);
    U64 m = 0ULL;
    for (int rr = r + 1, ff = f + 1; rr <= 6 && ff <= 6; rr++, ff++) m |= 1ULL << make_sq(ff, rr);
    for (int rr = r + 1, ff = f - 1; rr <= 6 && ff >= 1; rr++, ff--) m |= 1ULL << make_sq(ff, rr);
    for (int rr = r - 1, ff = f + 1; rr >= 1 && ff <= 6; rr--, ff++) m |= 1ULL << make_sq(ff, rr);
    for (int rr = r - 1, ff = f - 1; rr >= 1 && ff >= 1; rr--, ff--) m |= 1ULL << make_sq(ff, rr);
    return m;
}

static U64 slow_rook_attacks(int sq, U64 occ) {
    int r = rank_of(sq), f = file_of(sq);
    U64 a = 0ULL;
    for (int rr = r + 1; rr <= 7; rr++) { U64 b = 1ULL << make_sq(f, rr); a |= b; if (occ & b) break; }
    for (int rr = r - 1; rr >= 0; rr--) { U64 b = 1ULL << make_sq(f, rr); a |= b; if (occ & b) break; }
    for (int ff = f + 1; ff <= 7; ff++) { U64 b = 1ULL << make_sq(ff, r); a |= b; if (occ & b) break; }
    for (int ff = f - 1; ff >= 0; ff--) { U64 b = 1ULL << make_sq(ff, r); a |= b; if (occ & b) break; }
    return a;
}

static U64 slow_bishop_attacks(int sq, U64 occ) {
    int r = rank_of(sq), f = file_of(sq);
    U64 a = 0ULL;
    for (int rr = r + 1, ff = f + 1; rr <= 7 && ff <= 7; rr++, ff++) { U64 b = 1ULL << make_sq(ff, rr); a |= b; if (occ & b) break; }
    for (int rr = r + 1, ff = f - 1; rr <= 7 && ff >= 0; rr++, ff--) { U64 b = 1ULL << make_sq(ff, rr); a |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f + 1; rr >= 0 && ff <= 7; rr--, ff++) { U64 b = 1ULL << make_sq(ff, rr); a |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; rr--, ff--) { U64 b = 1ULL << make_sq(ff, rr); a |= b; if (occ & b) break; }
    return a;
}

static void init_magics(bool isRook, std::array<Magic, 64>& magics, std::vector<U64>& table) {
    U64 rng = isRook ? 0x123456789ABCDEF0ULL : 0xFEDCBA9876543210ULL;
    std::vector<int> sizes(64);
    std::vector<int> offsets(64);
    int total = 0;
    for (int sq = 0; sq < 64; sq++) {
        U64 m = isRook ? rook_mask(sq) : bishop_mask(sq);
        int bits = popcount(m);
        offsets[sq] = total;
        sizes[sq] = 1 << bits;
        total += sizes[sq];
    }
    table.assign(total, 0ULL);

    std::vector<U64> occs(4096), refs(4096), used(4096);
    std::vector<int> epoch(4096, 0);
    int curEpoch = 0;

    for (int sq = 0; sq < 64; sq++) {
        U64 mask = isRook ? rook_mask(sq) : bishop_mask(sq);
        int bits = popcount(mask);
        int shift = 64 - bits;
        int n = 1 << bits;

        U64 sub = 0ULL;
        for (int i = 0; i < n; i++) {
            occs[i] = sub;
            refs[i] = isRook ? slow_rook_attacks(sq, sub) : slow_bishop_attacks(sq, sub);
            sub = (sub - mask) & mask;
        }

        U64* ptr = table.data() + offsets[sq];
        while (true) {
            U64 cand = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);
            if (popcount((mask * cand) & 0xFF00000000000000ULL) < 6) continue;
            curEpoch++;
            bool ok = true;
            for (int i = 0; i < n; i++) {
                U32 idx = static_cast<U32>((occs[i] * cand) >> shift);
                if (epoch[idx] != curEpoch) {
                    epoch[idx] = curEpoch;
                    used[idx] = refs[i];
                } else if (used[idx] != refs[i]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (int i = 0; i < n; i++) {
                    U32 idx = static_cast<U32>((occs[i] * cand) >> shift);
                    ptr[idx] = refs[i];
                }
                magics[sq] = {ptr, mask, cand, shift};
                break;
            }
        }
    }
}

void init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (int sq = 0; sq < 64; sq++) {
        int r = rank_of(sq), f = file_of(sq);

        U64 kn = 0ULL;
        const int kd[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
        for (auto& d : kd) {
            int nr = r + d[0], nf = f + d[1];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= 1ULL << make_sq(nf, nr);
        }
        KnightAttacks[sq] = kn;

        U64 kg = 0ULL;
        for (int dr = -1; dr <= 1; dr++) {
            for (int df = -1; df <= 1; df++) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kg |= 1ULL << make_sq(nf, nr);
            }
        }
        KingAttacks[sq] = kg;

        // Pawn attacks: square a8=0 is rank 0, a1=56 is rank 7.
        // White pawns move UP (-rank), attack r-1; Black pawns move DOWN (+rank), attack r+1.
        U64 wp = 0ULL, bp = 0ULL;
        if (r > 0) {
            if (f > 0) wp |= 1ULL << make_sq(f - 1, r - 1);
            if (f < 7) wp |= 1ULL << make_sq(f + 1, r - 1);
        }
        if (r < 7) {
            if (f > 0) bp |= 1ULL << make_sq(f - 1, r + 1);
            if (f < 7) bp |= 1ULL << make_sq(f + 1, r + 1);
        }
        PawnAttacks[WHITE][sq] = wp;
        PawnAttacks[BLACK][sq] = bp;
    }

    init_magics(true, RookMagics, RookTable);
    init_magics(false, BishopMagics, BishopTable);

    for (int s1 = 0; s1 < 64; s1++) {
        for (int s2 = 0; s2 < 64; s2++) {
            BetweenBB[s1][s2] = 0ULL;
            LineBB[s1][s2] = 0ULL;
            if (s1 == s2) continue;
            if (rook_attacks(s1, 0ULL) & (1ULL << s2)) {
                LineBB[s1][s2] = (rook_attacks(s1, 0ULL) & rook_attacks(s2, 0ULL)) | (1ULL << s1) | (1ULL << s2);
                BetweenBB[s1][s2] = rook_attacks(s1, 1ULL << s2) & rook_attacks(s2, 1ULL << s1);
            } else if (bishop_attacks(s1, 0ULL) & (1ULL << s2)) {
                LineBB[s1][s2] = (bishop_attacks(s1, 0ULL) & bishop_attacks(s2, 0ULL)) | (1ULL << s1) | (1ULL << s2);
                BetweenBB[s1][s2] = bishop_attacks(s1, 1ULL << s2) & bishop_attacks(s2, 1ULL << s1);
            }
        }
    }
}

} // namespace Bitboards

namespace Zobrist {

U64 SideKey = 0ULL;
std::array<std::array<U64, 64>, 13> PieceKeys{};
std::array<U64, 16> CastleKeys{};
std::array<U64, 8> EpFileKeys{};

static U64 sm64(U64& s) {
    U64 z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void init() {
    static bool done = false;
    if (done) return;
    done = true;

    U64 seed = 0x4F4253494449414EULL; // "OBSIDIAN"
    SideKey = sm64(seed);
    for (int p = 0; p < 13; p++) {
        for (int sq = 0; sq < 64; sq++) {
            PieceKeys[p][sq] = (p == 6) ? 0ULL : sm64(seed);
        }
    }
    for (int i = 0; i < 16; i++) CastleKeys[i] = sm64(seed);
    for (int i = 0; i < 8; i++) EpFileKeys[i] = sm64(seed);
}

} // namespace Zobrist

} // namespace obsidian
