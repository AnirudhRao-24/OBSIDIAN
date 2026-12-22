#include "board.hpp"
#include <cstdlib>
#include <sstream>

namespace obsidian {

static constexpr int CASTLE_MASK[64] = {
    ~KING_BQ, 15, 15, 15, ~(KING_BK | KING_BQ), 15, 15, ~KING_BK,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    ~KING_WQ, 15, 15, 15, ~(KING_WK | KING_WQ), 15, 15, ~KING_WK
};

Board::Board() {
    Bitboards::init();
    Zobrist::init();
    load_fen(START_FEN);
}

void Board::clear() {
    squares.fill(EMPTY);
    pieceBB.fill(0ULL);
    occ.fill(0ULL);
    kingSq = {-1, -1};
    nonPawnCount = {0, 0};
    nonPawnMaterial = 0;
    whiteToMove = true;
    castlingRights = 0;
    epSquare = -1;
    halfMoveClock = 0;
    fullMoveNumber = 1;
    zobristKey = 0ULL;
    pawnKey = 0ULL;
    nonPawnKey = {0ULL, 0ULL};
    minorKey = 0ULL;
    majorKey = 0ULL;
    historyPly = 0;
}

void Board::put_piece(int piece, int sq) {
    U64 b = 1ULL << sq;
    squares[sq] = piece;
    pieceBB[piece + 6] |= b;
    int c = (piece > 0) ? WHITE : BLACK;
    occ[c] |= b;
    occ[2] |= b;
    int pt = std::abs(piece);
    if (pt == KING) {
        kingSq[c] = sq;
    } else if (pt > PAWN) {
        nonPawnCount[c]++;
        nonPawnMaterial += PIECE_VAL[pt];
    }
}

void Board::remove_piece(int piece, int sq) {
    U64 nb = ~(1ULL << sq);
    squares[sq] = EMPTY;
    pieceBB[piece + 6] &= nb;
    int c = (piece > 0) ? WHITE : BLACK;
    occ[c] &= nb;
    occ[2] &= nb;
    int pt = std::abs(piece);
    if (pt > PAWN && pt < KING) {
        nonPawnCount[c]--;
        nonPawnMaterial -= PIECE_VAL[pt];
    }
}

void Board::move_piece(int piece, int from, int to) {
    U64 mask = (1ULL << from) | (1ULL << to);
    squares[from] = EMPTY;
    squares[to] = piece;
    pieceBB[piece + 6] ^= mask;
    int c = (piece > 0) ? WHITE : BLACK;
    occ[c] ^= mask;
    occ[2] ^= mask;
    if (std::abs(piece) == KING) {
        kingSq[c] = to;
    }
}

void Board::recompute_hashes() {
    U64 z = 0ULL, p = 0ULL, npw = 0ULL, npb = 0ULL, mn = 0ULL, mj = 0ULL;
    for (int sq = 0; sq < 64; sq++) {
        int pc = squares[sq];
        if (pc != EMPTY) {
            U64 k = Zobrist::PieceKeys[pc + 6][sq];
            z ^= k;
            int pt = std::abs(pc);
            if (pt == PAWN) p ^= k;
            else if (pt == KNIGHT || pt == BISHOP) {
                mn ^= k;
                if (pc > 0) npw ^= k; else npb ^= k;
            } else if (pt == ROOK || pt == QUEEN) {
                mj ^= k;
                if (pc > 0) npw ^= k; else npb ^= k;
            } else if (pt == KING) {
                mn ^= k;
                mj ^= k;
            }
        }
    }
    if (!whiteToMove) z ^= Zobrist::SideKey;
    z ^= Zobrist::CastleKeys[castlingRights & 15];
    if (epSquare >= 0) z ^= Zobrist::EpFileKeys[file_of(epSquare)];
    zobristKey = z;
    pawnKey = p;
    nonPawnKey[WHITE] = npw;
    nonPawnKey[BLACK] = npb;
    minorKey = mn;
    majorKey = mj;
}

void Board::load_fen(const std::string& fen) {
    clear();
    std::istringstream iss(fen);
    std::string boardPart, stmPart, castlePart, epPart;
    iss >> boardPart >> stmPart >> castlePart >> epPart;

    int row = 0, col = 0;
    for (char c : boardPart) {
        if (c == '/') {
            row++;
            col = 0;
        } else if (c >= '1' && c <= '8') {
            col += (c - '0');
        } else {
            int piece = EMPTY;
            switch (c) {
                case 'P': piece = WP; break; case 'N': piece = WN; break;
                case 'B': piece = WB; break; case 'R': piece = WR; break;
                case 'Q': piece = WQ; break; case 'K': piece = WK; break;
                case 'p': piece = BP; break; case 'n': piece = BN; break;
                case 'b': piece = BB; break; case 'r': piece = BR; break;
                case 'q': piece = BQ; break; case 'k': piece = BK; break;
            }
            if (piece != EMPTY && row < 8 && col < 8) {
                put_piece(piece, row * 8 + col);
                col++;
            }
        }
    }

    whiteToMove = (stmPart.empty() || stmPart == "w");

    if (!castlePart.empty() && castlePart != "-") {
        for (char c : castlePart) {
            if (c == 'K') castlingRights |= KING_WK;
            else if (c == 'Q') castlingRights |= KING_WQ;
            else if (c == 'k') castlingRights |= KING_BK;
            else if (c == 'q') castlingRights |= KING_BQ;
        }
    }

    if (!epPart.empty() && epPart != "-" && epPart.size() == 2) {
        int f = epPart[0] - 'a';
        int r = '8' - epPart[1];
        if (f >= 0 && f < 8 && r >= 0 && r < 8) epSquare = r * 8 + f;
    }

    if (!(iss >> halfMoveClock)) halfMoveClock = 0;
    if (!(iss >> fullMoveNumber)) fullMoveNumber = 1;

    recompute_hashes();
}

void Board::make_move(Move m) {
    int from = move_from(m);
    int to = move_to(m);
    int promo = move_promo(m);
    bool isEp = move_is_ep(m);
    bool isCastle = move_is_castle(m);
    bool isDpush = move_is_dpush(m);

    int moved = squares[from];
    int captured = EMPTY;
    if (isEp) {
        int capSq = whiteToMove ? (to + 8) : (to - 8);
        captured = squares[capSq];
    } else {
        captured = squares[to];
    }

    if (historyPly >= MAX_GAME_HIST) {
        constexpr int KEEP = 256;
        for (int i = 0; i < KEEP; i++) hist[i] = hist[MAX_GAME_HIST - KEEP + i];
        historyPly = KEEP;
    }
    UndoState& st = hist[historyPly++];
    st.zobristKey = zobristKey;
    st.pawnKey = pawnKey;
    st.nonPawnKey[0] = nonPawnKey[0];
    st.nonPawnKey[1] = nonPawnKey[1];
    st.minorKey = minorKey;
    st.majorKey = majorKey;
    st.castlingRights = castlingRights;
    st.epSquare = epSquare;
    st.halfMoveClock = halfMoveClock;
    st.captured = captured;
    st.nonPawnMaterial = nonPawnMaterial;

    if (epSquare >= 0) {
        zobristKey ^= Zobrist::EpFileKeys[file_of(epSquare)];
        epSquare = -1;
    }
    zobristKey ^= Zobrist::CastleKeys[castlingRights];

    if (captured != EMPTY) {
        int capSq = isEp ? (whiteToMove ? (to + 8) : (to - 8)) : to;
        remove_piece(captured, capSq);
        U64 kCap = Zobrist::PieceKeys[captured + 6][capSq];
        zobristKey ^= kCap;
        int cpt = std::abs(captured);
        if (cpt == PAWN) pawnKey ^= kCap;
        else if (cpt < KING) {
            nonPawnKey[captured > 0 ? WHITE : BLACK] ^= kCap;
            if (cpt == KNIGHT || cpt == BISHOP) minorKey ^= kCap;
            else majorKey ^= kCap;
        }
    }

    if (promo != 0) {
        int promoPiece = whiteToMove ? promo : -promo;
        remove_piece(moved, from);
        put_piece(promoPiece, to);
        U64 kFrom = Zobrist::PieceKeys[moved + 6][from];
        U64 kTo = Zobrist::PieceKeys[promoPiece + 6][to];
        zobristKey ^= kFrom ^ kTo;
        pawnKey ^= kFrom;
        nonPawnKey[whiteToMove ? WHITE : BLACK] ^= kTo;
        if (promo == KNIGHT || promo == BISHOP) minorKey ^= kTo;
        else majorKey ^= kTo;
    } else {
        move_piece(moved, from, to);
        U64 kMove = Zobrist::PieceKeys[moved + 6][from] ^ Zobrist::PieceKeys[moved + 6][to];
        zobristKey ^= kMove;
        int mpt = std::abs(moved);
        if (mpt == PAWN) pawnKey ^= kMove;
        else if (mpt < KING) {
            nonPawnKey[moved > 0 ? WHITE : BLACK] ^= kMove;
            if (mpt == KNIGHT || mpt == BISHOP) minorKey ^= kMove;
            else majorKey ^= kMove;
        } else {
            minorKey ^= kMove;
            majorKey ^= kMove;
        }

        if (isCastle) {
            int rookFrom, rookTo;
            if (to == 62) { rookFrom = 63; rookTo = 61; }
            else if (to == 58) { rookFrom = 56; rookTo = 59; }
            else if (to == 6) { rookFrom = 7; rookTo = 5; }
            else { rookFrom = 0; rookTo = 3; }
            int rook = squares[rookFrom];
            move_piece(rook, rookFrom, rookTo);
            U64 kRook = Zobrist::PieceKeys[rook + 6][rookFrom] ^ Zobrist::PieceKeys[rook + 6][rookTo];
            zobristKey ^= kRook;
            nonPawnKey[rook > 0 ? WHITE : BLACK] ^= kRook;
            majorKey ^= kRook;
        }
    }

    if (isDpush) {
        epSquare = whiteToMove ? (to + 8) : (to - 8);
        zobristKey ^= Zobrist::EpFileKeys[file_of(epSquare)];
    }

    castlingRights &= CASTLE_MASK[from] & CASTLE_MASK[to];
    zobristKey ^= Zobrist::CastleKeys[castlingRights];

    if (std::abs(moved) == PAWN || captured != EMPTY) halfMoveClock = 0;
    else halfMoveClock++;

    if (!whiteToMove) fullMoveNumber++;
    whiteToMove = !whiteToMove;
    zobristKey ^= Zobrist::SideKey;
}

void Board::unmake_move(Move m) {
    int from = move_from(m);
    int to = move_to(m);
    int promo = move_promo(m);
    bool isEp = move_is_ep(m);
    bool isCastle = move_is_castle(m);

    whiteToMove = !whiteToMove;
    if (!whiteToMove) fullMoveNumber--;

    const UndoState& st = hist[--historyPly];
    int captured = st.captured;

    if (promo != 0) {
        int pawn = whiteToMove ? WP : BP;
        remove_piece(squares[to], to);
        put_piece(pawn, from);
    } else {
        move_piece(squares[to], to, from);
        if (isCastle) {
            int rookFrom, rookTo;
            if (to == 62) { rookFrom = 63; rookTo = 61; }
            else if (to == 58) { rookFrom = 56; rookTo = 59; }
            else if (to == 6) { rookFrom = 7; rookTo = 5; }
            else { rookFrom = 0; rookTo = 3; }
            move_piece(squares[rookTo], rookTo, rookFrom);
        }
    }

    if (captured != EMPTY) {
        int capSq = isEp ? (whiteToMove ? (to + 8) : (to - 8)) : to;
        put_piece(captured, capSq);
    }

    zobristKey = st.zobristKey;
    pawnKey = st.pawnKey;
    nonPawnKey[0] = st.nonPawnKey[0];
    nonPawnKey[1] = st.nonPawnKey[1];
    minorKey = st.minorKey;
    majorKey = st.majorKey;
    castlingRights = st.castlingRights;
    epSquare = st.epSquare;
    halfMoveClock = st.halfMoveClock;
    nonPawnMaterial = st.nonPawnMaterial;
}

void Board::make_null_move() {
    if (historyPly >= MAX_GAME_HIST) {
        constexpr int KEEP = 256;
        for (int i = 0; i < KEEP; i++) hist[i] = hist[MAX_GAME_HIST - KEEP + i];
        historyPly = KEEP;
    }
    UndoState& st = hist[historyPly++];
    st.zobristKey = zobristKey;
    st.pawnKey = pawnKey;
    st.nonPawnKey[0] = nonPawnKey[0];
    st.nonPawnKey[1] = nonPawnKey[1];
    st.minorKey = minorKey;
    st.majorKey = majorKey;
    st.castlingRights = castlingRights;
    st.epSquare = epSquare;
    st.halfMoveClock = halfMoveClock;
    st.captured = EMPTY;
    st.nonPawnMaterial = nonPawnMaterial;

    if (epSquare >= 0) {
        zobristKey ^= Zobrist::EpFileKeys[file_of(epSquare)];
        epSquare = -1;
    }
    halfMoveClock++;
    if (!whiteToMove) fullMoveNumber++;
    whiteToMove = !whiteToMove;
    zobristKey ^= Zobrist::SideKey;
}

void Board::unmake_null_move() {
    whiteToMove = !whiteToMove;
    if (!whiteToMove) fullMoveNumber--;

    const UndoState& st = hist[--historyPly];
    zobristKey = st.zobristKey;
    epSquare = st.epSquare;
    halfMoveClock = st.halfMoveClock;
}

bool Board::is_square_attacked(int sq, bool byWhite) const {
    if (byWhite) {
        if (Bitboards::PawnAttacks[BLACK][sq] & pieceBB[WP + 6]) return true;
        if (Bitboards::KnightAttacks[sq] & pieceBB[WN + 6]) return true;
        if (Bitboards::KingAttacks[sq] & pieceBB[WK + 6]) return true;
        U64 queens = pieceBB[WQ + 6];
        if (Bitboards::bishop_attacks(sq, occ[2]) & (pieceBB[WB + 6] | queens)) return true;
        if (Bitboards::rook_attacks(sq, occ[2]) & (pieceBB[WR + 6] | queens)) return true;
    } else {
        if (Bitboards::PawnAttacks[WHITE][sq] & pieceBB[BP + 6]) return true;
        if (Bitboards::KnightAttacks[sq] & pieceBB[BN + 6]) return true;
        if (Bitboards::KingAttacks[sq] & pieceBB[BK + 6]) return true;
        U64 queens = pieceBB[BQ + 6];
        if (Bitboards::bishop_attacks(sq, occ[2]) & (pieceBB[BB + 6] | queens)) return true;
        if (Bitboards::rook_attacks(sq, occ[2]) & (pieceBB[BR + 6] | queens)) return true;
    }
    return false;
}

U64 Board::attackers_to(int sq, U64 allOcc) const {
    U64 wQueens = pieceBB[WQ + 6], bQueens = pieceBB[BQ + 6];
    U64 res = 0ULL;
    res |= Bitboards::PawnAttacks[BLACK][sq] & pieceBB[WP + 6];
    res |= Bitboards::PawnAttacks[WHITE][sq] & pieceBB[BP + 6];
    res |= Bitboards::KnightAttacks[sq] & (pieceBB[WN + 6] | pieceBB[BN + 6]);
    res |= Bitboards::KingAttacks[sq] & (pieceBB[WK + 6] | pieceBB[BK + 6]);
    res |= Bitboards::bishop_attacks(sq, allOcc) & (pieceBB[WB + 6] | pieceBB[BB + 6] | wQueens | bQueens);
    res |= Bitboards::rook_attacks(sq, allOcc) & (pieceBB[WR + 6] | pieceBB[BR + 6] | wQueens | bQueens);
    return res;
}

bool Board::is_repetition(int searchPly) const {
    int limit = std::max(0, historyPly - halfMoveClock);
    int reps = 0;
    for (int i = historyPly - 2; i >= limit; i -= 2) {
        if (hist[i].zobristKey == zobristKey) {
            if (historyPly - i <= searchPly) return true; // 2-fold inside search tree
            if (++reps >= 2) return true;                  // 3-fold overall
        }
    }
    return false;
}

bool Board::is_insufficient_material() const {
    if ((pieceBB[WP + 6] | pieceBB[BP + 6] | pieceBB[WR + 6] | pieceBB[BR + 6] | pieceBB[WQ + 6] | pieceBB[BQ + 6]) != 0ULL) {
        return false;
    }
    int wMinors = popcount(pieceBB[WN + 6] | pieceBB[WB + 6]);
    int bMinors = popcount(pieceBB[BN + 6] | pieceBB[BB + 6]);
    if (wMinors + bMinors <= 1) return true; // KvK, KNvK, KBvK
    if (wMinors == 1 && bMinors == 1 && pieceBB[WB + 6] != 0ULL && pieceBB[BB + 6] != 0ULL) {
        constexpr U64 LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;
        bool wLight = (pieceBB[WB + 6] & LIGHT_SQUARES) != 0ULL;
        bool bLight = (pieceBB[BB + 6] & LIGHT_SQUARES) != 0ULL;
        return wLight == bLight; // KBvKB same-color bishops
    }
    return false;
}

void Board::compute_check_info(CheckInfo& ci) const {
    int us = whiteToMove ? WHITE : BLACK;
    int them = whiteToMove ? BLACK : WHITE;
    int kSq = kingSq[them];
    ci.enemyKSq = kSq;
    ci.dcCandidates = 0ULL;
    if (kSq < 0) {
        for (int i = 0; i < 7; i++) ci.checkSq[i] = 0ULL;
        return;
    }

    U64 allOcc = occ[2];
    ci.checkSq[NO_TYPE] = 0ULL;
    ci.checkSq[PAWN]    = Bitboards::PawnAttacks[them][kSq];
    ci.checkSq[KNIGHT]  = Bitboards::KnightAttacks[kSq];
    ci.checkSq[BISHOP]  = Bitboards::bishop_attacks(kSq, allOcc);
    ci.checkSq[ROOK]    = Bitboards::rook_attacks(kSq, allOcc);
    ci.checkSq[QUEEN]   = ci.checkSq[BISHOP] | ci.checkSq[ROOK];
    ci.checkSq[KING]    = 0ULL;

    int sign = whiteToMove ? 1 : -1;
    U64 usOcc = occ[us];
    U64 sliders = (pieceBB[(BISHOP * sign) + 6] | pieceBB[(QUEEN * sign) + 6]) & Bitboards::bishop_attacks(kSq, 0ULL);
    sliders |= (pieceBB[(ROOK * sign) + 6] | pieceBB[(QUEEN * sign) + 6]) & Bitboards::rook_attacks(kSq, 0ULL);
    while (sliders) {
        int sSq = pop_lsb(sliders);
        U64 between = Bitboards::BetweenBB[kSq][sSq] & allOcc;
        if (between && (between & (between - 1)) == 0ULL && (between & usOcc)) {
            ci.dcCandidates |= between;
        }
    }
}

bool Board::gives_check_fast(Move m, const CheckInfo& ci) const {
    int from = move_from(m);
    int to = move_to(m);
    int pt = std::abs(squares[from]);
    if (ci.checkSq[pt] & (1ULL << to)) return true;
    if ((ci.dcCandidates & (1ULL << from)) && !(Bitboards::LineBB[ci.enemyKSq][from] & (1ULL << to))) {
        return true;
    }
    return false;
}

} // namespace obsidian
