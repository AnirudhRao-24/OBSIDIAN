#pragma once

#include "board.hpp"
#include "tt.hpp"
#include "types.hpp"
#include <atomic>
#include <functional>
#include <string>

namespace obsidian {

namespace Search {

using InfoCallback = std::function<void(int depth, int score, U64 nodes, I64 elapsedMs, int hashfull, const std::string& pvLine)>;

struct Limits {
    int maxDepth = MAX_DEPTH;
    I64 softLimitMs = 1'000'000'000LL;
    I64 hardLimitMs = 1'000'000'000LL;
    U64 maxNodes = ~0ULL;
    bool infinite = false;
};

void init(const std::string& exeDir = "");
void resize_hash(int sizeMb);
void set_threads(int threads);
void set_use_nnue(bool enabled);
bool is_use_nnue();
void clear_hash();

void begin_uci_search();
void clear_uci_managed();
void request_stop();

Move find_best_move(const Board& board, const Limits& limits, const InfoCallback& onInfo = nullptr);
bool see_ge(const Board& board, Move m, int threshold);

void set_tune_param(const std::string& name, int val);

} // namespace Search

} // namespace obsidian
