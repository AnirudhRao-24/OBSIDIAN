#pragma once

#include "board.hpp"
#include "types.hpp"

namespace obsidian {

namespace MoveGen {

int generate_pseudo_legal(const Board& board, Move* out);
int generate_pseudo_legal_captures(const Board& board, Move* out);
int generate_pseudo_legal_quiets(const Board& board, Move* out);
int generate_legal(Board& board, Move* out);
bool is_pseudo_legal(const Board& board, Move m);
U64 perft(Board& board, int depth, bool divide = false);

} // namespace MoveGen

} // namespace obsidian
