#pragma once

#include "types.hpp"
#include "bitboard.hpp"
#include <array>
#include <string>

namespace obsidian {

constexpr int MAX_GAME_HIST = 2048;

constexpr int PIECE_VAL[7] = {0, 100, 320, 330, 500, 900, 20000};

struct UndoState {
    U64 zobristKey;
    U64 pawnKey;
    U64 nonPawnKey[2];
    U64 minorKey;
    U64 majorKey;
    int castlingRights;
    int epSquare;
    int halfMoveClock;
    int captured;
    int nonPawnMaterial;
};

class Board {
public:
    static inline const std::string START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    std::array<int, 64> squares{};
    std::array<U64, 13> pieceBB{}; // indexed by piece + 6
    std::array<U64, 3> occ{};      // 0 = Black, 1 = White, 2 = All
    std::array<int, 2> kingSq{-1, -1};
    std::array<int, 2> nonPawnCount{0, 0};
    int nonPawnMaterial = 0;

    bool whiteToMove = true;
    int castlingRights = 0;
    int epSquare = -1;
    int halfMoveClock = 0;
    int fullMoveNumber = 1;

    U64 zobristKey = 0ULL;
    U64 pawnKey = 0ULL;
    std::array<U64, 2> nonPawnKey{0ULL, 0ULL};
    U64 minorKey = 0ULL;
    U64 majorKey = 0ULL;

    int historyPly = 0;
    std::array<UndoState, MAX_GAME_HIST> hist{};

    Board();

    void clear();
    void load_fen(const std::string& fen);
    void make_move(Move m);
    void unmake_move(Move m);
    void make_null_move();
    void unmake_null_move();

    bool is_square_attacked(int sq, bool byWhite) const;
    bool is_king_in_check(bool whiteKing) const {
        int kSq = kingSq[whiteKing ? 1 : 0];
        return kSq >= 0 && is_square_attacked(kSq, !whiteKing);
    }

    U64 attackers_to(int sq, U64 allOcc) const;

    bool is_repetition(int searchPly = 0) const;
    bool is_insufficient_material() const;
    bool has_non_pawn_material(bool white) const {
        return nonPawnCount[white ? 1 : 0] > 0;
    }

    struct CheckInfo {
        int enemyKSq;
        U64 checkSq[7];
        U64 dcCandidates;
    };
    void compute_check_info(CheckInfo& ci) const;
    bool gives_check_fast(Move m, const CheckInfo& ci) const;

private:
    void put_piece(int piece, int sq);
    void remove_piece(int piece, int sq);
    void move_piece(int piece, int from, int to);
    void recompute_hashes();
};

} // namespace obsidian
