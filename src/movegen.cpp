#include "movegen.hpp"
#include <iostream>

namespace obsidian {

namespace MoveGen {

static constexpr U64 NOT_FILE_A = 0xFEFEFEFEFEFEFEFEULL;
static constexpr U64 NOT_FILE_H = 0x7F7F7F7F7F7F7F7FULL;

static inline void add_promos(Move* out, int& count, int from, int to, U32 flags) {
    out[count++] = pack_move(from, to, QUEEN, flags);
    out[count++] = pack_move(from, to, ROOK, flags);
    out[count++] = pack_move(from, to, BISHOP, flags);
    out[count++] = pack_move(from, to, KNIGHT, flags);
}

int generate_pseudo_legal(const Board& board, Move* out) {
    int count = 0;
    bool stm = board.whiteToMove;
    U64 usOcc = board.occ[stm ? WHITE : BLACK];
    U64 themOcc = board.occ[stm ? BLACK : WHITE];
    U64 allOcc = board.occ[2];
    U64 empty = ~allOcc;

    if (stm) {
        U64 pawns = board.pieceBB[WP + 6];
        constexpr U64 RANK_7 = 0x000000000000FF00ULL; // rank 7 (row 1, bits 8..15)
        constexpr U64 RANK_2 = 0x00FF000000000000ULL; // rank 2 (row 6, bits 48..55)

        // Single push
        U64 single = (pawns >> 8) & empty;
        U64 singlePromo = single & 0x00000000000000FFULL; // rank 8 (row 0)
        U64 singleQuiet = single & ~0x00000000000000FFULL;
        while (singleQuiet) {
            int to = pop_lsb(singleQuiet);
            out[count++] = pack_move(to + 8, to);
        }
        while (singlePromo) {
            int to = pop_lsb(singlePromo);
            add_promos(out, count, to + 8, to, 0);
        }

        // Double push
        U64 dbl = (((pawns & RANK_2) >> 8) & empty) >> 8 & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out[count++] = pack_move(to + 16, to, 0, FLAG_DPUSH);
        }

        // Pawn captures (NW = >>9, NE = >>7)
        U64 capL = ((pawns & NOT_FILE_A) >> 9) & themOcc;
        U64 capLPromo = capL & 0x00000000000000FFULL;
        U64 capLNorm = capL & ~0x00000000000000FFULL;
        while (capLNorm) { int to = pop_lsb(capLNorm); out[count++] = pack_move(to + 9, to, 0, FLAG_CAPTURE); }
        while (capLPromo) { int to = pop_lsb(capLPromo); add_promos(out, count, to + 9, to, FLAG_CAPTURE); }

        U64 capR = ((pawns & NOT_FILE_H) >> 7) & themOcc;
        U64 capRPromo = capR & 0x00000000000000FFULL;
        U64 capRNorm = capR & ~0x00000000000000FFULL;
        while (capRNorm) { int to = pop_lsb(capRNorm); out[count++] = pack_move(to + 7, to, 0, FLAG_CAPTURE); }
        while (capRPromo) { int to = pop_lsb(capRPromo); add_promos(out, count, to + 7, to, FLAG_CAPTURE); }

        // En passant
        if (board.epSquare >= 0) {
            U64 epAtt = Bitboards::PawnAttacks[BLACK][board.epSquare] & pawns;
            while (epAtt) {
                int from = pop_lsb(epAtt);
                out[count++] = pack_move(from, board.epSquare, 0, FLAG_CAPTURE | FLAG_EP);
            }
        }
        (void)RANK_7;
    } else {
        U64 pawns = board.pieceBB[BP + 6];
        constexpr U64 RANK_7_B = 0x000000000000FF00ULL;

        // Single push (+8 = << 8)
        U64 single = (pawns << 8) & empty;
        U64 singlePromo = single & 0xFF00000000000000ULL; // rank 1 (row 7)
        U64 singleQuiet = single & ~0xFF00000000000000ULL;
        while (singleQuiet) {
            int to = pop_lsb(singleQuiet);
            out[count++] = pack_move(to - 8, to);
        }
        while (singlePromo) {
            int to = pop_lsb(singlePromo);
            add_promos(out, count, to - 8, to, 0);
        }

        // Double push
        U64 dbl = (((pawns & RANK_7_B) << 8) & empty) << 8 & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out[count++] = pack_move(to - 16, to, 0, FLAG_DPUSH);
        }

        // Pawn captures (SW = <<7, SE = <<9)
        U64 capL = ((pawns & NOT_FILE_A) << 7) & themOcc;
        U64 capLPromo = capL & 0xFF00000000000000ULL;
        U64 capLNorm = capL & ~0xFF00000000000000ULL;
        while (capLNorm) { int to = pop_lsb(capLNorm); out[count++] = pack_move(to - 7, to, 0, FLAG_CAPTURE); }
        while (capLPromo) { int to = pop_lsb(capLPromo); add_promos(out, count, to - 7, to, FLAG_CAPTURE); }

        U64 capR = ((pawns & NOT_FILE_H) << 9) & themOcc;
        U64 capRPromo = capR & 0xFF00000000000000ULL;
        U64 capRNorm = capR & ~0xFF00000000000000ULL;
        while (capRNorm) { int to = pop_lsb(capRNorm); out[count++] = pack_move(to - 9, to, 0, FLAG_CAPTURE); }
        while (capRPromo) { int to = pop_lsb(capRPromo); add_promos(out, count, to - 9, to, FLAG_CAPTURE); }

        if (board.epSquare >= 0) {
            U64 epAtt = Bitboards::PawnAttacks[WHITE][board.epSquare] & pawns;
            while (epAtt) {
                int from = pop_lsb(epAtt);
                out[count++] = pack_move(from, board.epSquare, 0, FLAG_CAPTURE | FLAG_EP);
            }
        }
    }

    int sign = stm ? 1 : -1;
    // Knights
    U64 knights = board.pieceBB[(KNIGHT * sign) + 6];
    while (knights) {
        int from = pop_lsb(knights);
        U64 att = Bitboards::KnightAttacks[from] & ~usOcc;
        U64 caps = att & themOcc;
        U64 quiets = att & empty;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    // Bishops & Queens (diag)
    U64 bishops = board.pieceBB[(BISHOP * sign) + 6];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 att = Bitboards::bishop_attacks(from, allOcc) & ~usOcc;
        U64 caps = att & themOcc;
        U64 quiets = att & empty;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    // Rooks
    U64 rooks = board.pieceBB[(ROOK * sign) + 6];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 att = Bitboards::rook_attacks(from, allOcc) & ~usOcc;
        U64 caps = att & themOcc;
        U64 quiets = att & empty;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    // Queens
    U64 queens = board.pieceBB[(QUEEN * sign) + 6];
    while (queens) {
        int from = pop_lsb(queens);
        U64 att = Bitboards::queen_attacks(from, allOcc) & ~usOcc;
        U64 caps = att & themOcc;
        U64 quiets = att & empty;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    // King
    int kSq = board.kingSq[stm ? WHITE : BLACK];
    if (kSq >= 0) {
        U64 att = Bitboards::KingAttacks[kSq] & ~usOcc;
        U64 caps = att & themOcc;
        U64 quiets = att & empty;
        while (caps) out[count++] = pack_move(kSq, pop_lsb(caps), 0, FLAG_CAPTURE);
        while (quiets) out[count++] = pack_move(kSq, pop_lsb(quiets));

        // Castling
        if (stm && kSq == 60) {
            if ((board.castlingRights & KING_WK) && (allOcc & ((1ULL << 61) | (1ULL << 62))) == 0ULL) {
                if (!board.is_square_attacked(60, false) && !board.is_square_attacked(61, false) && !board.is_square_attacked(62, false)) {
                    out[count++] = pack_move(60, 62, 0, FLAG_CASTLE);
                }
            }
            if ((board.castlingRights & KING_WQ) && (allOcc & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) == 0ULL) {
                if (!board.is_square_attacked(60, false) && !board.is_square_attacked(59, false) && !board.is_square_attacked(58, false)) {
                    out[count++] = pack_move(60, 58, 0, FLAG_CASTLE);
                }
            }
        } else if (!stm && kSq == 4) {
            if ((board.castlingRights & KING_BK) && (allOcc & ((1ULL << 5) | (1ULL << 6))) == 0ULL) {
                if (!board.is_square_attacked(4, true) && !board.is_square_attacked(5, true) && !board.is_square_attacked(6, true)) {
                    out[count++] = pack_move(4, 6, 0, FLAG_CASTLE);
                }
            }
            if ((board.castlingRights & KING_BQ) && (allOcc & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) == 0ULL) {
                if (!board.is_square_attacked(4, true) && !board.is_square_attacked(3, true) && !board.is_square_attacked(2, true)) {
                    out[count++] = pack_move(4, 2, 0, FLAG_CASTLE);
                }
            }
        }
    }

    return count;
}

int generate_pseudo_legal_captures(const Board& board, Move* out) {
    int count = 0;
    bool stm = board.whiteToMove;
    U64 themOcc = board.occ[stm ? BLACK : WHITE];
    U64 allOcc = board.occ[2];
    U64 empty = ~allOcc;

    if (stm) {
        U64 pawns = board.pieceBB[WP + 6];
        // Quiet promotions (QSearch filters non-queen promotions in MovePicker)
        U64 singlePromo = ((pawns >> 8) & empty) & 0x00000000000000FFULL;
        while (singlePromo) {
            int to = pop_lsb(singlePromo);
            add_promos(out, count, to + 8, to, 0);
        }
        U64 capL = ((pawns & NOT_FILE_A) >> 9) & themOcc;
        U64 capLPromo = capL & 0x00000000000000FFULL;
        U64 capLNorm = capL & ~0x00000000000000FFULL;
        while (capLNorm) { int to = pop_lsb(capLNorm); out[count++] = pack_move(to + 9, to, 0, FLAG_CAPTURE); }
        while (capLPromo) { int to = pop_lsb(capLPromo); add_promos(out, count, to + 9, to, FLAG_CAPTURE); }

        U64 capR = ((pawns & NOT_FILE_H) >> 7) & themOcc;
        U64 capRPromo = capR & 0x00000000000000FFULL;
        U64 capRNorm = capR & ~0x00000000000000FFULL;
        while (capRNorm) { int to = pop_lsb(capRNorm); out[count++] = pack_move(to + 7, to, 0, FLAG_CAPTURE); }
        while (capRPromo) { int to = pop_lsb(capRPromo); add_promos(out, count, to + 7, to, FLAG_CAPTURE); }

        if (board.epSquare >= 0) {
            U64 epAtt = Bitboards::PawnAttacks[BLACK][board.epSquare] & pawns;
            while (epAtt) {
                int from = pop_lsb(epAtt);
                out[count++] = pack_move(from, board.epSquare, 0, FLAG_CAPTURE | FLAG_EP);
            }
        }
    } else {
        U64 pawns = board.pieceBB[BP + 6];
        U64 singlePromo = ((pawns << 8) & empty) & 0xFF00000000000000ULL;
        while (singlePromo) {
            int to = pop_lsb(singlePromo);
            add_promos(out, count, to - 8, to, 0);
        }
        U64 capL = ((pawns & NOT_FILE_A) << 7) & themOcc;
        U64 capLPromo = capL & 0xFF00000000000000ULL;
        U64 capLNorm = capL & ~0xFF00000000000000ULL;
        while (capLNorm) { int to = pop_lsb(capLNorm); out[count++] = pack_move(to - 7, to, 0, FLAG_CAPTURE); }
        while (capLPromo) { int to = pop_lsb(capLPromo); add_promos(out, count, to - 7, to, FLAG_CAPTURE); }

        U64 capR = ((pawns & NOT_FILE_H) << 9) & themOcc;
        U64 capRPromo = capR & 0xFF00000000000000ULL;
        U64 capRNorm = capR & ~0xFF00000000000000ULL;
        while (capRNorm) { int to = pop_lsb(capRNorm); out[count++] = pack_move(to - 9, to, 0, FLAG_CAPTURE); }
        while (capRPromo) { int to = pop_lsb(capRPromo); add_promos(out, count, to - 9, to, FLAG_CAPTURE); }

        if (board.epSquare >= 0) {
            U64 epAtt = Bitboards::PawnAttacks[WHITE][board.epSquare] & pawns;
            while (epAtt) {
                int from = pop_lsb(epAtt);
                out[count++] = pack_move(from, board.epSquare, 0, FLAG_CAPTURE | FLAG_EP);
            }
        }
    }

    int sign = stm ? 1 : -1;
    U64 knights = board.pieceBB[(KNIGHT * sign) + 6];
    while (knights) {
        int from = pop_lsb(knights);
        U64 caps = Bitboards::KnightAttacks[from] & themOcc;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
    }

    U64 bishops = board.pieceBB[(BISHOP * sign) + 6];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 caps = Bitboards::bishop_attacks(from, allOcc) & themOcc;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
    }

    U64 rooks = board.pieceBB[(ROOK * sign) + 6];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 caps = Bitboards::rook_attacks(from, allOcc) & themOcc;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
    }

    U64 queens = board.pieceBB[(QUEEN * sign) + 6];
    while (queens) {
        int from = pop_lsb(queens);
        U64 caps = Bitboards::queen_attacks(from, allOcc) & themOcc;
        while (caps) out[count++] = pack_move(from, pop_lsb(caps), 0, FLAG_CAPTURE);
    }

    int kSq = board.kingSq[stm ? WHITE : BLACK];
    if (kSq >= 0) {
        U64 caps = Bitboards::KingAttacks[kSq] & themOcc;
        while (caps) out[count++] = pack_move(kSq, pop_lsb(caps), 0, FLAG_CAPTURE);
    }

    return count;
}

int generate_pseudo_legal_quiets(const Board& board, Move* out) {
    int count = 0;
    bool stm = board.whiteToMove;
    U64 empty = ~board.occ[2];
    U64 allOcc = board.occ[2];

    if (stm) {
        U64 pawns = board.pieceBB[WP + 6];
        constexpr U64 RANK_2 = 0x00FF000000000000ULL;
        U64 singleQuiet = ((pawns >> 8) & empty) & ~0x00000000000000FFULL;
        while (singleQuiet) {
            int to = pop_lsb(singleQuiet);
            out[count++] = pack_move(to + 8, to);
        }
        U64 dbl = ((((pawns & RANK_2) >> 8) & empty) >> 8) & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out[count++] = pack_move(to + 16, to, 0, FLAG_DPUSH);
        }
    } else {
        U64 pawns = board.pieceBB[BP + 6];
        constexpr U64 RANK_7_B = 0x000000000000FF00ULL;
        U64 singleQuiet = ((pawns << 8) & empty) & ~0xFF00000000000000ULL;
        while (singleQuiet) {
            int to = pop_lsb(singleQuiet);
            out[count++] = pack_move(to - 8, to);
        }
        U64 dbl = ((((pawns & RANK_7_B) << 8) & empty) << 8) & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out[count++] = pack_move(to - 16, to, 0, FLAG_DPUSH);
        }
    }

    int sign = stm ? 1 : -1;
    U64 knights = board.pieceBB[(KNIGHT * sign) + 6];
    while (knights) {
        int from = pop_lsb(knights);
        U64 quiets = Bitboards::KnightAttacks[from] & empty;
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    U64 bishops = board.pieceBB[(BISHOP * sign) + 6];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 quiets = Bitboards::bishop_attacks(from, allOcc) & empty;
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    U64 rooks = board.pieceBB[(ROOK * sign) + 6];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 quiets = Bitboards::rook_attacks(from, allOcc) & empty;
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    U64 queens = board.pieceBB[(QUEEN * sign) + 6];
    while (queens) {
        int from = pop_lsb(queens);
        U64 quiets = Bitboards::queen_attacks(from, allOcc) & empty;
        while (quiets) out[count++] = pack_move(from, pop_lsb(quiets));
    }

    int kSq = board.kingSq[stm ? WHITE : BLACK];
    if (kSq >= 0) {
        U64 quiets = Bitboards::KingAttacks[kSq] & empty;
        while (quiets) out[count++] = pack_move(kSq, pop_lsb(quiets));

        if (stm && kSq == 60) {
            if ((board.castlingRights & KING_WK) && (allOcc & ((1ULL << 61) | (1ULL << 62))) == 0ULL) {
                if (!board.is_square_attacked(60, false) && !board.is_square_attacked(61, false) && !board.is_square_attacked(62, false)) {
                    out[count++] = pack_move(60, 62, 0, FLAG_CASTLE);
                }
            }
            if ((board.castlingRights & KING_WQ) && (allOcc & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) == 0ULL) {
                if (!board.is_square_attacked(60, false) && !board.is_square_attacked(59, false) && !board.is_square_attacked(58, false)) {
                    out[count++] = pack_move(60, 58, 0, FLAG_CASTLE);
                }
            }
        } else if (!stm && kSq == 4) {
            if ((board.castlingRights & KING_BK) && (allOcc & ((1ULL << 5) | (1ULL << 6))) == 0ULL) {
                if (!board.is_square_attacked(4, true) && !board.is_square_attacked(5, true) && !board.is_square_attacked(6, true)) {
                    out[count++] = pack_move(4, 6, 0, FLAG_CASTLE);
                }
            }
            if ((board.castlingRights & KING_BQ) && (allOcc & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) == 0ULL) {
                if (!board.is_square_attacked(4, true) && !board.is_square_attacked(3, true) && !board.is_square_attacked(2, true)) {
                    out[count++] = pack_move(4, 2, 0, FLAG_CASTLE);
                }
            }
        }
    }

    return count;
}

int generate_legal(Board& board, Move* out) {
    Move buf[MAX_MOVES];
    int pseudo = generate_pseudo_legal(board, buf);
    int legal = 0;
    bool stm = board.whiteToMove;
    for (int i = 0; i < pseudo; i++) {
        board.make_move(buf[i]);
        if (!board.is_king_in_check(stm)) {
            out[legal++] = buf[i];
        }
        board.unmake_move(buf[i]);
    }
    return legal;
}

bool is_pseudo_legal(const Board& board, Move m) {
    if (m == MOVE_NONE) return false;
    int from = move_from(m);
    int to = move_to(m);
    if (from == to) return false;

    bool stm = board.whiteToMove;
    int moved = board.squares[from];
    if (moved == EMPTY || (moved > 0) != stm) return false;

    int target = board.squares[to];
    if (target != EMPTY && (target > 0) == stm) return false;

    int pt = std::abs(moved);
    int promo = move_promo(m);
    bool isCap = move_is_capture(m);
    bool isEp = move_is_ep(m);
    bool isCastle = move_is_castle(m);
    bool isDpush = move_is_dpush(m);
    U64 allOcc = board.occ[2];

    if (isCastle) {
        if (pt != KING || promo != 0 || isCap || isEp || isDpush) return false;
        if (stm && from == 60) {
            if (to == 62) {
                return (board.castlingRights & KING_WK) && board.squares[63] == WR
                    && (allOcc & ((1ULL << 61) | (1ULL << 62))) == 0ULL
                    && !board.is_square_attacked(60, false) && !board.is_square_attacked(61, false) && !board.is_square_attacked(62, false);
            }
            if (to == 58) {
                return (board.castlingRights & KING_WQ) && board.squares[56] == WR
                    && (allOcc & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) == 0ULL
                    && !board.is_square_attacked(60, false) && !board.is_square_attacked(59, false) && !board.is_square_attacked(58, false);
            }
        } else if (!stm && from == 4) {
            if (to == 6) {
                return (board.castlingRights & KING_BK) && board.squares[7] == BR
                    && (allOcc & ((1ULL << 5) | (1ULL << 6))) == 0ULL
                    && !board.is_square_attacked(4, true) && !board.is_square_attacked(5, true) && !board.is_square_attacked(6, true);
            }
            if (to == 2) {
                return (board.castlingRights & KING_BQ) && board.squares[0] == BR
                    && (allOcc & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) == 0ULL
                    && !board.is_square_attacked(4, true) && !board.is_square_attacked(3, true) && !board.is_square_attacked(2, true);
            }
        }
        return false;
    }

    if (isEp) {
        if (pt != PAWN || promo != 0 || !isCap || isDpush || to != board.epSquare || target != EMPTY) return false;
        int capSq = stm ? (to + 8) : (to - 8);
        int capPc = board.squares[capSq];
        if (capPc != (stm ? BP : WP)) return false;
        return (Bitboards::PawnAttacks[stm ? WHITE : BLACK][from] & (1ULL << to)) != 0ULL;
    }

    if (isCap != (target != EMPTY)) return false;

    if (promo != 0) {
        if (pt != PAWN || promo < KNIGHT || promo > QUEEN || isDpush) return false;
        int pRank = stm ? 0 : 7;
        if (rank_of(to) != pRank) return false;
        if (isCap) return (Bitboards::PawnAttacks[stm ? WHITE : BLACK][from] & (1ULL << to)) != 0ULL;
        return to == (stm ? from - 8 : from + 8);
    }

    if (pt == PAWN) {
        int pRank = stm ? 0 : 7;
        if (rank_of(to) == pRank) return false;
        if (isCap) {
            if (isDpush) return false;
            return (Bitboards::PawnAttacks[stm ? WHITE : BLACK][from] & (1ULL << to)) != 0ULL;
        }
        if (isDpush) {
            int startRank = stm ? 6 : 1;
            int step = stm ? -8 : 8;
            return rank_of(from) == startRank && to == from + 2 * step && board.squares[from + step] == EMPTY;
        }
        return to == (stm ? from - 8 : from + 8);
    }

    if (isDpush) return false;
    U64 toBB = 1ULL << to;
    switch (pt) {
        case KNIGHT: return (Bitboards::KnightAttacks[from] & toBB) != 0ULL;
        case BISHOP: return (Bitboards::bishop_attacks(from, allOcc) & toBB) != 0ULL;
        case ROOK:   return (Bitboards::rook_attacks(from, allOcc) & toBB) != 0ULL;
        case QUEEN:  return (Bitboards::queen_attacks(from, allOcc) & toBB) != 0ULL;
        case KING:   return (Bitboards::KingAttacks[from] & toBB) != 0ULL;
        default:     return false;
    }
}

static U64 perft_rec(Board& board, int depth) {
    if (depth == 0) return 1ULL;
    Move moves[MAX_MOVES];
    int count = generate_pseudo_legal(board, moves);
    U64 nodes = 0ULL;
    bool stm = board.whiteToMove;
    for (int i = 0; i < count; i++) {
        board.make_move(moves[i]);
        if (!board.is_king_in_check(stm)) {
            nodes += (depth == 1) ? 1ULL : perft_rec(board, depth - 1);
        }
        board.unmake_move(moves[i]);
    }
    return nodes;
}

U64 perft(Board& board, int depth, bool divide) {
    Move moves[MAX_MOVES];
    int count = generate_pseudo_legal(board, moves);
    U64 total = 0ULL;
    bool stm = board.whiteToMove;
    for (int i = 0; i < count; i++) {
        board.make_move(moves[i]);
        if (!board.is_king_in_check(stm)) {
            U64 n = (depth <= 1) ? 1ULL : perft_rec(board, depth - 1);
            total += n;
            if (divide) {
                std::cout << move_to_uci(moves[i]) << ": " << n << "\n";
            }
        }
        board.unmake_move(moves[i]);
    }
    return total;
}

} // namespace MoveGen

} // namespace obsidian
