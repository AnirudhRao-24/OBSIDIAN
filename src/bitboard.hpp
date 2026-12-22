#pragma once

#include "types.hpp"
#include <array>

namespace obsidian {

namespace Bitboards {

extern std::array<U64, 64> KnightAttacks;
extern std::array<U64, 64> KingAttacks;
extern std::array<std::array<U64, 64>, 2> PawnAttacks; // [BLACK=0, WHITE=1][sq]
extern std::array<std::array<U64, 64>, 64> BetweenBB;  // exclusive between squares
extern std::array<std::array<U64, 64>, 64> LineBB;     // full ray line if aligned

struct Magic {
    U64* ptr;
    U64 mask;
    U64 magic;
    int shift;

    U64 attack(U64 occ) const {
        return ptr[((occ & mask) * magic) >> shift];
    }
};

extern std::array<Magic, 64> RookMagics;
extern std::array<Magic, 64> BishopMagics;

void init();

inline U64 rook_attacks(int sq, U64 occ) {
    return RookMagics[sq].attack(occ);
}

inline U64 bishop_attacks(int sq, U64 occ) {
    return BishopMagics[sq].attack(occ);
}

inline U64 queen_attacks(int sq, U64 occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

} // namespace Bitboards

namespace Zobrist {

extern U64 SideKey;
extern std::array<std::array<U64, 64>, 13> PieceKeys; // [piece + 6][sq]
extern std::array<U64, 16> CastleKeys;
extern std::array<U64, 8> EpFileKeys;

void init();

} // namespace Zobrist

} // namespace obsidian
