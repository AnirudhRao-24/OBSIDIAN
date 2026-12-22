#pragma once

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <string>

namespace obsidian {

using U64 = uint64_t;
using U32 = uint32_t;
using U16 = uint16_t;
using U8  = uint8_t;
using I16 = int16_t;
using I32 = int32_t;
using I64 = int64_t;

enum Color : int {
    BLACK = 0,
    WHITE = 1
};

constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int {
    NO_TYPE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6
};

// Signed piece encoding matching Chess-Engine-v3 / CV3N convention:
// +1..+6 = White P..K, -1..-6 = Black p..k, 0 = Empty
enum Piece : int {
    EMPTY = 0,
    WP = 1, WN = 2, WB = 3, WR = 4, WQ = 5, WK = 6,
    BP = -1, BN = -2, BB = -3, BR = -4, BQ = -5, BK = -6
};

constexpr int KING_WK = 1;
constexpr int KING_WQ = 2;
constexpr int KING_BK = 4;
constexpr int KING_BQ = 8;

constexpr int MAX_PLY = 128;
constexpr int MAX_DEPTH = MAX_PLY;
constexpr int MAX_MOVES = 256;
constexpr int MATE_SCORE = 30000;
constexpr int MATE_THRESHOLD = MATE_SCORE - MAX_PLY;
constexpr int INF = 50000;

// Square indexing: a8=0 .. h8=7, ..., a1=56 .. h1=63
constexpr int rank_of(int sq) { return sq >> 3; } // 0 = rank 8, 7 = rank 1
constexpr int file_of(int sq) { return sq & 7; }  // 0 = file a, 7 = file h
constexpr int make_sq(int file, int rank) { return (rank << 3) | file; }

inline int popcount(U64 bb) {
    return __builtin_popcountll(bb);
}

inline int lsb(U64 bb) {
    return __builtin_ctzll(bb);
}

inline int pop_lsb(U64& bb) {
    int sq = lsb(bb);
    bb &= bb - 1;
    return sq;
}

// 32-bit packed move:
// bits 0..5   : from square
// bits 6..11  : to square
// bits 12..15 : promotion PieceType (0 if none, 2..5 = N..Q)
// bit 16      : capture flag
// bit 17      : en passant flag
// bit 18      : castling flag
// bit 19      : double pawn push flag
using Move = uint32_t;
constexpr Move MOVE_NONE = 0;

constexpr U32 FLAG_CAPTURE   = 1u << 16;
constexpr U32 FLAG_EP        = 1u << 17;
constexpr U32 FLAG_CASTLE    = 1u << 18;
constexpr U32 FLAG_DPUSH     = 1u << 19;

constexpr Move pack_move(int from, int to, int promo = 0, U32 flags = 0) {
    return static_cast<Move>(from | (to << 6) | (promo << 12) | flags);
}

constexpr int move_from(Move m) { return static_cast<int>(m & 63u); }
constexpr int move_to(Move m) { return static_cast<int>((m >> 6) & 63u); }
constexpr int move_promo(Move m) { return static_cast<int>((m >> 12) & 15u); }
constexpr bool move_is_capture(Move m) { return (m & FLAG_CAPTURE) != 0; }
constexpr bool move_is_ep(Move m) { return (m & FLAG_EP) != 0; }
constexpr bool move_is_castle(Move m) { return (m & FLAG_CASTLE) != 0; }
constexpr bool move_is_dpush(Move m) { return (m & FLAG_DPUSH) != 0; }
constexpr bool move_is_tactical(Move m) { return (m & (FLAG_CAPTURE | FLAG_EP | 0xF000u)) != 0; }

inline std::string sq_to_str(int sq) {
    std::string s(2, ' ');
    s[0] = static_cast<char>('a' + file_of(sq));
    s[1] = static_cast<char>('8' - rank_of(sq));
    return s;
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s = sq_to_str(move_from(m)) + sq_to_str(move_to(m));
    int pr = move_promo(m);
    if (pr != 0) {
        const char chars[] = {' ', ' ', 'n', 'b', 'r', 'q'};
        if (pr >= 2 && pr <= 5) s.push_back(chars[pr]);
    }
    return s;
}

} // namespace obsidian
