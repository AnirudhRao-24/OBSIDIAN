#pragma once

#include "board.hpp"

namespace obsidian {

namespace Evaluator {

constexpr int PIECE_VALUES[7] = {0, 100, 320, 330, 500, 900, 20000};

inline int piece_value(int piece) {
    int pt = std::abs(piece);
    return (pt >= 0 && pt <= 6) ? PIECE_VALUES[pt] : 0;
}

inline int evaluate(const Board& board) {
    static constexpr int MG_VAL[7] = {0, 82, 337, 365, 477, 1025, 0};
    static constexpr int EG_VAL[7] = {0, 94, 281, 297, 512, 936, 0};
    int mg = 0, eg = 0, phase = 0;
    for (int sq = 0; sq < 64; sq++) {
        int pc = board.squares[sq];
        if (pc == EMPTY) continue;
        int pt = std::abs(pc);
        int s = (pc > 0) ? 1 : -1;
        mg += s * MG_VAL[pt];
        eg += s * EG_VAL[pt];
        if (pt == KNIGHT || pt == BISHOP) phase += 1;
        else if (pt == ROOK) phase += 2;
        else if (pt == QUEEN) phase += 4;
    }
    phase = std::min(24, phase);
    int score = (mg * phase + eg * (24 - phase)) / 24;
    return board.whiteToMove ? score : -score;
}

} // namespace Evaluator

} // namespace obsidian
