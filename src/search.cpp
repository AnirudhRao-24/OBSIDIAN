#include "search.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace obsidian {

namespace Search {

static constexpr int TT_MOVE_SCORE   = 10'000'000;
static constexpr int GOOD_CAP_BASE   =  2'000'000;
static constexpr int PROMO_BASE      =  1'500'000;
static constexpr int MAX_HISTORY     =     32'768;
static constexpr int MAX_CAP_HISTORY =     32'768;

static constexpr int CORR_SIZE       =     16'384;
static constexpr int CORR_MASK       = CORR_SIZE - 1;
static constexpr int CORR_LIMIT      =     16'384;
static constexpr int HIST_STRIDE     =     13 * 64; // 832
static constexpr int PAWN_HIST_SIZE  =     512;
static constexpr int PAWN_HIST_MASK  =     PAWN_HIST_SIZE - 1;

static constexpr int EVAL_HASH_SIZE  = 1 << 18;
static constexpr int EVAL_HASH_MASK  = EVAL_HASH_SIZE - 1;
static constexpr int EVAL_NONE       = -32001;

static constexpr int MP_TT         = 0;
static constexpr int MP_CAP_INIT   = 1;
static constexpr int MP_GOOD_CAP   = 2;
static constexpr int MP_KILLER1    = 3;
static constexpr int MP_KILLER2    = 4;
static constexpr int MP_CM         = 5;
static constexpr int MP_QUIET_INIT = 6;
static constexpr int MP_QUIET      = 7;
static constexpr int MP_BAD_CAP    = 8;
static constexpr int MP_DONE       = 9;

static constexpr int LMR_SCALE = 1024;
static int LMR_TABLE[64][64];

static int tuneAspDelta      = 24;
static int tuneRfpMult       = 51;
static int tuneRazorMult     = 139;
static int tuneNmpBase       = 5;
static int tuneNmpDiv        = 260;
static int tuneProbCutMargin = 149;
static int tuneProbCutImp    = 80;
static int tuneFutBase       = 29;
static int tuneFutMult       = 60;
static int tuneHistPruneMult = 2133;
static int tuneSeeCapMult    = 5;
static int tuneSeeQuietMult  = 26;
static int tuneLmrBase       = 104;
static int tuneLmrDiv        = 228;
static int tuneHistLmrDiv    = 8157;
static int tuneDoubleExt     = 23;
static int tuneLmrCut        = 838;
static int tuneLmrTtpv       = 1143;
static int tuneLmrImp        = 963;
static int tuneLmrDeeper     = 58;
static int tuneMatBase       = 375;
static int tuneMatRange      = 113;

static void recompute_lmr() {
    double base = tuneLmrBase / 100.0;
    double div  = std::max(50, tuneLmrDiv) / 100.0;
    for (int d = 1; d < 64; d++) {
        for (int m = 1; m < 64; m++) {
            LMR_TABLE[d][m] = static_cast<int>(std::llround((base + std::log(d) * std::log(m) / div) * LMR_SCALE));
        }
    }
}

void set_tune_param(const std::string& name, int val) {
    if (name == "tuneaspdelta") tuneAspDelta = val;
    else if (name == "tunerfpmult") tuneRfpMult = val;
    else if (name == "tunerazormult") tuneRazorMult = val;
    else if (name == "tunenmpbase") tuneNmpBase = std::max(1, val);
    else if (name == "tunenmpdiv") tuneNmpDiv = std::max(20, val);
    else if (name == "tuneprobcutmargin") tuneProbCutMargin = val;
    else if (name == "tuneprobcutimp") tuneProbCutImp = val;
    else if (name == "tunefutbase") tuneFutBase = val;
    else if (name == "tunefutmult") tuneFutMult = val;
    else if (name == "tunehistprunemult") tuneHistPruneMult = val;
    else if (name == "tuneseecapmult") tuneSeeCapMult = val;
    else if (name == "tuneseequietmult") tuneSeeQuietMult = val;
    else if (name == "tunelmrbase") { tuneLmrBase = val; recompute_lmr(); }
    else if (name == "tunelmrdiv") { tuneLmrDiv = std::max(50, val); recompute_lmr(); }
    else if (name == "tunehistlmrdiv") tuneHistLmrDiv = std::max(512, val);
    else if (name == "tunedoubleext") tuneDoubleExt = val;
    else if (name == "tunelmrcut") tuneLmrCut = val;
    else if (name == "tunelmrttpv") tuneLmrTtpv = val;
    else if (name == "tunelmrimp") tuneLmrImp = val;
    else if (name == "tunelmrdeeper") tuneLmrDeeper = val;
    else if (name == "tunematbase") tuneMatBase = val;
    else if (name == "tunematrange") tuneMatRange = val;
}

static std::mutex gMutex;
static std::unique_ptr<TranspositionTable> gTT;
static int gHashMb = 64;
static int gThreads = 1;
static std::atomic<bool> gUseNnue{true};
static std::atomic<bool> gStopRequested{false};
static std::atomic<bool> gAborted{false};
static std::atomic<bool> gUciManagedStop{false};
static std::chrono::steady_clock::time_point gHardDeadline;
static U64 gNodeLimit = ~0ULL;

class Worker {
public:
    explicit Worker(int workerId) : id(workerId) {
        clear_heuristics();
    }

    int id;
    Board board;
    Nnue::State nnue;
    std::atomic<U64> nodes{0};
    U64 localNodes = 0;
    bool allowAbort = false;

    std::array<std::array<Move, MAX_MOVES>, MAX_DEPTH + 6> moveBuf{};
    std::array<std::array<int, MAX_MOVES>, MAX_DEPTH + 6> scoreBuf{};
    std::array<std::array<Move, 2>, MAX_DEPTH + 6> killers{};
    std::array<Move, MAX_DEPTH + 6> excluded{};
    std::array<int, MAX_DEPTH + 6> staticEvalStack{};
    std::array<Move, MAX_DEPTH + 6> moveStack{};
    std::array<int, MAX_DEPTH + 6> pieceStack{};
    std::array<int, MAX_DEPTH + 6> doubleExtStack{};
    std::array<std::array<Move, MAX_DEPTH + 6>, MAX_DEPTH + 6> pvTable{};
    std::array<int, MAX_DEPTH + 6> pvLen{};

    // MovePicker state
    std::array<int, MAX_DEPTH + 6> mpStage{};
    std::array<Move, MAX_DEPTH + 6> mpTtMove{};
    std::array<Move, MAX_DEPTH + 6> mpKiller1{};
    std::array<Move, MAX_DEPTH + 6> mpKiller2{};
    std::array<Move, MAX_DEPTH + 6> mpCm{};
    std::array<int, MAX_DEPTH + 6> mpIdx{};
    std::array<int, MAX_DEPTH + 6> mpCount{};
    std::array<int, MAX_DEPTH + 6> mpBadCapCount{};
    std::array<std::array<Move, 64>, MAX_DEPTH + 6> mpBadCaps{};
    std::array<U64, MAX_DEPTH + 6> mpEnemyPawnAtt{};

    // History tables (heap allocated cleanly once per worker)
    std::vector<int> quietHist;      // 2 * 64 * 64
    std::vector<int> capHist;        // 13 * 64 * 7
    std::vector<Move> counterMoves;  // 13 * 64
    std::vector<I16> contHist;       // 13 * 64 * 13 * 64 (~1.38MB)
    std::vector<I16> pawnHist;       // 512 * 13 * 64 (~852KB)

    // Multi-table Correction History: Pawn + NonPawn W/B + Minor + Major + 1/2-ply Cont
    std::array<std::array<int, CORR_SIZE>, 2> pawnCorr{};
    std::array<std::array<int, CORR_SIZE>, 2> npWCorr{};
    std::array<std::array<int, CORR_SIZE>, 2> npBCorr{};
    std::array<std::array<int, CORR_SIZE>, 2> minorCorr{};
    std::array<std::array<int, CORR_SIZE>, 2> majorCorr{};
    std::array<std::array<int, HIST_STRIDE>, 2> contCorr{};
    std::array<std::array<int, HIST_STRIDE>, 2> contCorr2{};

    // Eval cache (halfmove-independent)
    std::vector<U64> evalKeys;
    std::vector<int> evalVals;

    // Root stats
    std::array<U64, MAX_MOVES> rootMoveNodes{};
    std::array<Move, MAX_DEPTH + 6> prevPv{};
    int prevPvLen = 0;

    void clear_heuristics() {
        quietHist.assign(2 * 64 * 64, 0);
        capHist.assign(13 * 64 * 7, 0);
        counterMoves.assign(13 * 64, MOVE_NONE);
        contHist.assign(13 * 64 * 13 * 64, 0);
        pawnHist.assign(PAWN_HIST_SIZE * HIST_STRIDE, 0);
        for (int c = 0; c < 2; c++) {
            pawnCorr[c].fill(0);
            npWCorr[c].fill(0);
            npBCorr[c].fill(0);
            minorCorr[c].fill(0);
            majorCorr[c].fill(0);
            contCorr[c].fill(0);
            contCorr2[c].fill(0);
        }
        evalKeys.assign(EVAL_HASH_SIZE, 0ULL);
        evalVals.assign(EVAL_HASH_SIZE, 0);
    }

    void prepare(const Board& src) {
        board = src;
        localNodes = 0;
        nodes.store(0ULL, std::memory_order_relaxed);
        allowAbort = false;
        excluded.fill(MOVE_NONE);
        moveStack.fill(MOVE_NONE);
        pieceStack.fill(6);
        doubleExtStack.fill(0);
        for (auto& k : killers) k = {MOVE_NONE, MOVE_NONE};
        pvLen.fill(0);
        prevPvLen = 0;
        if (is_use_nnue()) {
            nnue.reset(board);
        }
    }

    Move run_main(int maxDepth, int rootCount, std::chrono::steady_clock::time_point startTp,
                  I64 softLimitMs, I64 hardLimitMs, bool infinite, const InfoCallback& onInfo);

    void run_helper(int maxDepth, int startDepth);

private:
    int negamax(int depth, int alpha, int beta, int ply, bool isPv, bool cutNode);
    int quiescence(int alpha, int beta, int ply, bool isPv);
    int search_aspiration(int depth, int rootCount, int prevScore);
    int search_root(int depth, int rootCount, int alpha, int beta, Move bestHint);

    void init_mp(int ply, Move ttMove, bool capOnly);
    void init_mp_after_tt(int ply, Move ttMove);
    Move next_move(int ply, bool capOnly);
    static void pick_best(Move* moves, int* scores, int start, int end);
    int score_capture(Move m) const;
    int score_quiet(Move m, int ply) const;

    void update_quiet_stats(int ply, Move bestMove, const Move* quietsTried, int quietCount, int depth);
    void update_cap_stats(Move bestMove, const Move* capsTried, int capCount, int depth);
    static inline void update_hist_entry(int& cur, int delta, int limit);
    static inline void update_hist_entry_i16(I16& cur, int delta, int limit);
    static inline int cont_idx(int prevPiece, int prevTo, int piece, int to) {
        return (((prevPiece * 64 + prevTo) * 13 + piece) * 64 + to);
    }

    int eval_static(int ply);
    int correct_static_eval(int sideIdx, int ply, int rawEval) const;
    void update_corr_hist(int sideIdx, int ply, int depth, int diff);

    bool should_abort();
    bool see_ge_worker(Move m, int threshold) const;
    std::string format_pv() const;
    void age_histories();
};

static std::vector<std::unique_ptr<Worker>> gWorkers;

static void ensure_init(const std::string& exeDir = "") {
    static bool lmrInit = false;
    if (!lmrInit) {
        recompute_lmr();
        lmrInit = true;
    }
    Bitboards::init();
    Zobrist::init();
    Nnue::init_default(exeDir);
    if (!gTT) gTT = std::make_unique<TranspositionTable>(gHashMb);
    if (static_cast<int>(gWorkers.size()) != gThreads) {
        gWorkers.clear();
        for (int i = 0; i < gThreads; i++) {
            gWorkers.push_back(std::make_unique<Worker>(i));
        }
    }
}

void init(const std::string& exeDir) {
    std::lock_guard<std::mutex> lk(gMutex);
    ensure_init(exeDir);
}

void resize_hash(int sizeMb) {
    std::lock_guard<std::mutex> lk(gMutex);
    gHashMb = std::max(1, std::min(4096, sizeMb));
    if (gTT) gTT->resize(gHashMb);
}

void set_threads(int threads) {
    std::lock_guard<std::mutex> lk(gMutex);
    gThreads = std::max(1, std::min(64, threads));
    gWorkers.clear();
}

void set_use_nnue(bool enabled) {
    gUseNnue.store(enabled, std::memory_order_relaxed);
}

bool is_use_nnue() {
    return gUseNnue.load(std::memory_order_relaxed) && Nnue::Loaded;
}

void clear_hash() {
    std::lock_guard<std::mutex> lk(gMutex);
    if (gTT) gTT->clear();
    for (auto& w : gWorkers) w->clear_heuristics();
}

void begin_uci_search() {
    gStopRequested.store(false, std::memory_order_release);
    gAborted.store(false, std::memory_order_release);
    gUciManagedStop.store(true, std::memory_order_release);
}

void clear_uci_managed() {
    gUciManagedStop.store(false, std::memory_order_release);
}

void request_stop() {
    gStopRequested.store(true, std::memory_order_release);
}

static U64 total_nodes() {
    U64 sum = 0ULL;
    for (const auto& w : gWorkers) sum += w->nodes.load(std::memory_order_relaxed);
    return sum;
}

bool see_ge(const Board& board, Move m, int threshold) {
    int from = move_from(m);
    int to = move_to(m);
    int promo = move_promo(m);
    bool isEp = move_is_ep(m);

    int swap = (isEp ? PIECE_VAL[PAWN] : PIECE_VAL[std::abs(board.squares[to])]) - threshold;
    if (promo != 0) swap += PIECE_VAL[promo] - PIECE_VAL[PAWN];
    if (swap < 0) return false;

    int nextVictim = promo != 0 ? promo : std::abs(board.squares[from]);
    swap = PIECE_VAL[nextVictim] - swap;
    if (swap <= 0) return true;

    U64 occ = board.occ[2] ^ (1ULL << from);
    if (isEp) {
        int epCapSq = board.whiteToMove ? (to + 8) : (to - 8);
        occ ^= (1ULL << epCapSq);
    }
    occ |= (1ULL << to);

    U64 queens = board.pieceBB[WQ + 6] | board.pieceBB[BQ + 6];
    U64 diagSliders = board.pieceBB[WB + 6] | board.pieceBB[BB + 6] | queens;
    U64 orthSliders = board.pieceBB[WR + 6] | board.pieceBB[BR + 6] | queens;

    U64 attackers = board.attackers_to(to, occ) & occ;
    bool stm = !board.whiteToMove;
    int res = 1;

    while (true) {
        U64 stmAtt = attackers & board.occ[stm ? WHITE : BLACK];
        if (!stmAtt) break;

        int lvaType = 0;
        U64 lvaBB = 0ULL;
        int sign = stm ? 1 : -1;
        for (int type = PAWN; type <= KING; type++) {
            U64 bb = stmAtt & board.pieceBB[(type * sign) + 6];
            if (bb) {
                lvaType = type;
                lvaBB = bb & (~bb + 1);
                break;
            }
        }
        if (!lvaBB) break;

        res ^= 1;
        swap = PIECE_VAL[lvaType] - swap;
        if (swap < res) break;

        occ ^= lvaBB;
        attackers ^= lvaBB;
        if (lvaType == PAWN || lvaType == BISHOP || lvaType == QUEEN) {
            attackers |= Bitboards::bishop_attacks(to, occ) & diagSliders;
        }
        if (lvaType == ROOK || lvaType == QUEEN) {
            attackers |= Bitboards::rook_attacks(to, occ) & orthSliders;
        }
        attackers &= occ;
        stm = !stm;
    }
    return res != 0;
}

bool Worker::see_ge_worker(Move m, int threshold) const {
    return Search::see_ge(board, m, threshold);
}

Move find_best_move(const Board& board, const Limits& limits, const InfoCallback& onInfo) {
    std::lock_guard<std::mutex> lk(gMutex);
    ensure_init();
    gTT->new_search();

    if (!gUciManagedStop.exchange(false, std::memory_order_acq_rel)) {
        gStopRequested.store(false, std::memory_order_release);
        gAborted.store(false, std::memory_order_release);
    }

    auto startTp = std::chrono::steady_clock::now();
    if (limits.hardLimitMs >= 100'000'000LL) {
        gHardDeadline = std::chrono::steady_clock::time_point::max();
    } else {
        gHardDeadline = startTp + std::chrono::milliseconds(limits.hardLimitMs);
    }
    gNodeLimit = (limits.maxNodes > 0) ? limits.maxNodes : ~0ULL;

    int maxDepth = std::max(1, std::min(MAX_DEPTH, limits.maxDepth));

    Worker* mainW = gWorkers[0].get();
    mainW->prepare(board);
    int rootCount = MoveGen::generate_legal(mainW->board, mainW->moveBuf[0].data());
    if (rootCount == 0) return MOVE_NONE;

    std::vector<std::thread> helpers;
    for (int t = 1; t < gThreads; t++) {
        Worker* h = gWorkers[t].get();
        h->prepare(board);
        int startD = 1 + (t & 1);
        helpers.emplace_back([h, maxDepth, startD]() {
            h->run_helper(maxDepth, startD);
        });
    }

    Move best = mainW->run_main(maxDepth, rootCount, startTp, limits.softLimitMs, limits.hardLimitMs, limits.infinite, onInfo);

    gAborted.store(true, std::memory_order_release);
    for (auto& th : helpers) {
        if (th.joinable()) th.join();
    }
    return best;
}

void Worker::age_histories() {
    for (int& v : quietHist) v >>= 1;
    for (int& v : capHist) v >>= 1;
}

Move Worker::run_main(int maxDepth, int rootCount, std::chrono::steady_clock::time_point startTp,
                      I64 softLimitMs, I64 hardLimitMs, bool infinite, const InfoCallback& onInfo) {
    age_histories();

    Move completedBest = moveBuf[0][0];
    int completedScore = 0;
    I64 effectiveSoft = softLimitMs;
    int stabilityCount = 0;

    for (int depth = 1; depth <= maxDepth; depth++) {
        if (depth > 1 && !infinite) {
            I64 elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTp).count();
            if (elapsed >= effectiveSoft) break;
        }
        if (depth > 1 && (total_nodes() >= gNodeLimit || gStopRequested.load(std::memory_order_acquire))) break;

        allowAbort = (depth > 1);
        Move prevBest = completedBest;
        int prevScore = completedScore;
        U64 nodesBefore = localNodes;

        int score;
        if (depth >= 4 && std::abs(completedScore) < MATE_THRESHOLD - 100) {
            score = search_aspiration(depth, rootCount, completedScore);
        } else {
            score = search_root(depth, rootCount, -INF, INF, completedBest);
        }

        nodes.store(localNodes, std::memory_order_relaxed);
        if (allowAbort && (gStopRequested.load(std::memory_order_acquire) || gAborted.load(std::memory_order_acquire))) {
            break;
        }

        completedScore = score;
        if (pvLen[0] > 0) {
            completedBest = pvTable[0][0];
            prevPvLen = pvLen[0];
            for (int i = 0; i < prevPvLen; i++) prevPv[i] = pvTable[0][i];
        }

        U64 iterNodes = std::max<U64>(1ULL, localNodes - nodesBefore);
        if (depth >= 5 && !infinite && softLimitMs < 100'000'000LL) {
            U64 bestNodes = 0ULL;
            for (int i = 0; i < rootCount; i++) {
                if (moveBuf[0][i] == completedBest) {
                    bestNodes = rootMoveNodes[i];
                    break;
                }
            }
            double bestFrac = static_cast<double>(bestNodes) / static_cast<double>(iterNodes);
            stabilityCount = (completedBest == prevBest) ? (stabilityCount + 1) : 0;

            double factor = std::max(0.55, std::min(1.40, 1.52 - 0.95 * bestFrac));
            if (completedBest != prevBest) factor *= 1.20;
            else if (stabilityCount >= 4) factor *= 0.88;
            else if (stabilityCount >= 2) factor *= 0.94;

            if (completedScore <= prevScore - 15) factor *= 1.28;
            else if (completedScore >= prevScore + 25 && stabilityCount >= 2) factor *= 0.88;

            effectiveSoft = std::min(hardLimitMs, std::max<I64>(10LL, static_cast<I64>(softLimitMs * factor)));
        }

        if (onInfo) {
            I64 elapsed = std::max<I64>(1LL, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTp).count());
            onInfo(depth, completedScore, total_nodes(), elapsed, gTT->hashfull_permill(), format_pv());
        }

        if (!infinite && std::abs(completedScore) >= MATE_THRESHOLD) break;
    }

    if (infinite && !gStopRequested.load(std::memory_order_acquire)) {
        while (!gStopRequested.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    return completedBest;
}

void Worker::run_helper(int maxDepth, int startDepth) {
    age_histories();
    allowAbort = true;
    int rootCount = MoveGen::generate_legal(board, moveBuf[0].data());
    if (rootCount == 0) return;

    int prevScore = 0;
    Move bestHint = moveBuf[0][0];
    for (int depth = startDepth; depth <= maxDepth; depth++) {
        if (gStopRequested.load(std::memory_order_acquire) || gAborted.load(std::memory_order_acquire)) break;
        int score = (depth >= 4 && std::abs(prevScore) < MATE_THRESHOLD - 100)
                  ? search_aspiration(depth, rootCount, prevScore)
                  : search_root(depth, rootCount, -INF, INF, bestHint);
        nodes.store(localNodes, std::memory_order_relaxed);
        if (gStopRequested.load(std::memory_order_acquire) || gAborted.load(std::memory_order_acquire)) break;
        prevScore = score;
        if (pvLen[0] > 0) bestHint = pvTable[0][0];
    }
}

int Worker::search_aspiration(int depth, int rootCount, int prevScore) {
    int delta = tuneAspDelta + (id & 3) * 5;
    int alpha = std::max(-INF, prevScore - delta);
    int beta = std::min(INF, prevScore + delta);
    Move hint = (prevPvLen > 0) ? prevPv[0] : moveBuf[0][0];

    while (true) {
        int score = search_root(depth, rootCount, alpha, beta, hint);
        if (allowAbort && (gStopRequested.load(std::memory_order_acquire) || gAborted.load(std::memory_order_acquire))) {
            return 0;
        }
        if (score <= alpha) {
            beta = (alpha + beta) / 2;
            alpha = std::max(-INF, alpha - delta);
        } else if (score >= beta) {
            beta = std::min(INF, beta + delta);
        } else {
            return score;
        }
        delta += delta / 2;
        if (delta >= 400) {
            alpha = -INF;
            beta = INF;
        }
    }
}

int Worker::search_root(int depth, int rootCount, int alpha, int beta, Move bestHint) {
    Move* moves = moveBuf[0].data();
    int* scores = scoreBuf[0].data();

    TTEntry tte{};
    Move ttMove = gTT->probe(board.zobristKey, tte) ? tte.move : bestHint;
    for (int i = 0; i < rootCount; i++) {
        Move m = moves[i];
        if (m == ttMove) scores[i] = TT_MOVE_SCORE;
        else if (prevPvLen > 0 && m == prevPv[0]) scores[i] = TT_MOVE_SCORE - 500'000;
        else if (move_is_capture(m)) scores[i] = GOOD_CAP_BASE + score_capture(m);
        else if (move_promo(m) != 0) scores[i] = PROMO_BASE + PIECE_VAL[move_promo(m)];
        else scores[i] = score_quiet(m, 0);
        rootMoveNodes[i] = 0ULL;
    }

    pvLen[0] = 0;
    int bestScore = -INF;
    Move bestMove = moves[0];
    int origAlpha = alpha;

    for (int i = 0; i < rootCount; i++) {
        pick_best(moves, scores, i, rootCount);
        Move m = moves[i];
        moveStack[0] = m;
        pieceStack[0] = board.squares[move_from(m)] + 6;

        U64 startNodes = localNodes;
        if (is_use_nnue()) nnue.push_move(board, m, 1);
        board.make_move(m);
        gTT->prefetch(board.zobristKey);

        int score;
        if (i == 0) {
            score = -negamax(depth - 1, -beta, -alpha, 1, true, false);
        } else {
            score = -negamax(depth - 1, -alpha - 1, -alpha, 1, false, true);
            if (!should_abort() && score > alpha && score < beta) {
                score = -negamax(depth - 1, -beta, -alpha, 1, true, false);
            }
        }

        board.unmake_move(m);
        rootMoveNodes[i] += (localNodes - startNodes);

        if (should_abort()) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
            pvTable[0][0] = m;
            int childLen = pvLen[1];
            for (int k = 0; k < childLen && k + 1 < MAX_DEPTH; k++) {
                pvTable[0][k + 1] = pvTable[1][k];
            }
            pvLen[0] = std::min(MAX_DEPTH, childLen + 1);
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    U8 bound = (bestScore >= beta) ? BOUND_LOWER : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
    int rawEval = eval_static(0);
    gTT->store(board.zobristKey, bestMove, bestScore, rawEval, depth, bound, 0, true);
    return bestScore;
}

int Worker::negamax(int depth, int alpha, int beta, int ply, bool isPv, bool cutNode) {
    if (should_abort()) return 0;
    if (ply < MAX_DEPTH) pvLen[ply] = 0;

    bool inCheck = board.is_king_in_check(board.whiteToMove);
    if (depth <= 0 && !inCheck) return quiescence(alpha, beta, ply, isPv);
    localNodes++;

    if (ply >= MAX_DEPTH - 1) return correct_static_eval(board.whiteToMove ? WHITE : BLACK, ply, eval_static(ply));
    if (board.is_repetition(ply) || (board.nonPawnMaterial <= 660 && board.is_insufficient_material())) return 0;
    if (!inCheck && board.halfMoveClock >= 100) return 0;

    int effectiveDepth = depth + (inCheck ? 1 : 0);
    if (effectiveDepth <= 0) effectiveDepth = 1;

    // Mate distance pruning
    int mateAlpha = std::max(alpha, -MATE_SCORE + ply);
    int mateBeta = std::min(beta, MATE_SCORE - ply - 1);
    if (mateAlpha >= mateBeta) return mateAlpha;

    Move excMove = excluded[ply];
    TTEntry tte{};
    bool ttHit = (excMove == MOVE_NONE) && gTT->probe(board.zobristKey, tte);
    Move ttMove = ttHit ? tte.move : MOVE_NONE;
    int ttScore = ttHit ? TranspositionTable::score_from_tt(tte.score, ply) : 0;
    int ttEval = ttHit ? tte.eval : EVAL_NONE;
    int ttDepth = ttHit ? tte.depth : -1;
    U8 ttBound = ttHit ? tte.bound() : BOUND_NONE;
    bool ttPv = isPv || (ttHit && tte.is_pv());

    if (!isPv && ttHit && ttDepth >= effectiveDepth) {
        if (ttBound == BOUND_EXACT) return ttScore;
        if (ttBound == BOUND_LOWER && ttScore >= beta) return ttScore;
        if (ttBound == BOUND_UPPER && ttScore <= alpha) return ttScore;
    }

    int sideIdx = board.whiteToMove ? WHITE : BLACK;

    int rawStaticEval;
    int staticEval;
    if (inCheck) {
        rawStaticEval = EVAL_NONE;
        staticEval = -INF;
        staticEvalStack[ply] = -INF;
    } else {
        if (ttHit && ttEval != EVAL_NONE) {
            rawStaticEval = ttEval;
        } else {
            rawStaticEval = eval_static(ply);
        }
        staticEval = correct_static_eval(sideIdx, ply, rawStaticEval);
        staticEvalStack[ply] = staticEval;
    }

    int prevEval = (ply >= 2 && staticEvalStack[ply - 2] > -INF + 1000) ? staticEvalStack[ply - 2]
                 : ((ply >= 4 && staticEvalStack[ply - 4] > -INF + 1000) ? staticEvalStack[ply - 4] : -INF);
    bool improving = !inCheck && prevEval > -INF + 1000 && staticEval > prevEval;

    // 1. Reverse Futility Pruning
    if (!isPv && !inCheck && excMove == MOVE_NONE && effectiveDepth <= 8 && std::abs(beta) < MATE_THRESHOLD - 100) {
        int rfpMargin = tuneRfpMult * (effectiveDepth - (improving ? 1 : 0));
        if (staticEval - rfpMargin >= beta) return staticEval;
    }

    // 2. Razoring
    if (!isPv && !inCheck && excMove == MOVE_NONE && effectiveDepth <= 2) {
        int razorMargin = tuneRazorMult * effectiveDepth;
        if (staticEval + razorMargin <= alpha) {
            int qScore = quiescence(alpha, alpha + 1, ply, false);
            if (should_abort()) return 0;
            if (qScore <= alpha) return qScore;
        }
    }

    // 3. Null Move Pruning
    if (!isPv && !inCheck && excMove == MOVE_NONE && effectiveDepth >= 3 &&
        (ply == 0 || moveStack[ply - 1] != MOVE_NONE) &&
        staticEval >= beta && board.has_non_pawn_material(board.whiteToMove) &&
        (!ttHit || ttBound != BOUND_UPPER || ttScore >= beta)) {
        int R = tuneNmpBase + effectiveDepth / 5 + std::min(3, (staticEval - beta) / tuneNmpDiv);
        int nDepth = std::max(0, effectiveDepth - 1 - R);

        moveStack[ply] = MOVE_NONE;
        pieceStack[ply] = 6;
        doubleExtStack[ply + 1] = doubleExtStack[ply];
        if (is_use_nnue()) nnue.push_null(ply + 1);
        board.make_null_move();
        gTT->prefetch(board.zobristKey);
        int nullScore = -negamax(nDepth, -beta, -beta + 1, ply + 1, false, !cutNode);
        board.unmake_null_move();
        if (should_abort()) return 0;

        if (nullScore >= beta) {
            if (effectiveDepth >= 14 && board.nonPawnCount[sideIdx] <= 2) {
                int ver = negamax(std::max(1, nDepth), beta - 1, beta, ply, false, false);
                if (should_abort()) return 0;
                if (ver >= beta) return (ver >= MATE_THRESHOLD) ? beta : ver;
            } else {
                return (nullScore >= MATE_THRESHOLD) ? beta : nullScore;
            }
        }
    }

    // 4. ProbCut
    if (!isPv && !inCheck && excMove == MOVE_NONE && effectiveDepth >= 5 && std::abs(beta) < MATE_THRESHOLD - 100) {
        int probBeta = beta + tuneProbCutMargin - tuneProbCutImp * (improving ? 1 : 0);
        bool skipPc = (ttHit && ttDepth >= effectiveDepth - 3 && ttScore < probBeta && (ttBound == BOUND_UPPER || ttBound == BOUND_EXACT));
        if (!skipPc) {
            Move pcMoves[MAX_MOVES];
            int pcScores[MAX_MOVES];
            int pcCount = MoveGen::generate_pseudo_legal_captures(board, pcMoves);
            for (int i = 0; i < pcCount; i++) pcScores[i] = score_capture(pcMoves[i]);
            int pcSeeMin = std::max(0, probBeta - staticEval);
            bool stm = board.whiteToMove;
            for (int i = 0; i < pcCount; i++) {
                pick_best(pcMoves, pcScores, i, pcCount);
                Move m = pcMoves[i];
                if (move_promo(m) != 0 && move_promo(m) != QUEEN) continue;
                if (!see_ge_worker(m, pcSeeMin)) continue;
                int movedIdx = board.squares[move_from(m)] + 6;
                if (is_use_nnue()) nnue.push_move(board, m, ply + 1);
                board.make_move(m);
                if (board.is_king_in_check(stm)) { board.unmake_move(m); continue; }
                moveStack[ply] = m;
                pieceStack[ply] = movedIdx;
                doubleExtStack[ply + 1] = doubleExtStack[ply];
                int pcScore = -quiescence(-probBeta, -probBeta + 1, ply + 1, false);
                if (!should_abort() && pcScore >= probBeta) {
                    pcScore = -negamax(effectiveDepth - 4, -probBeta, -probBeta + 1, ply + 1, false, !cutNode);
                }
                board.unmake_move(m);
                if (should_abort()) return 0;
                if (pcScore >= probBeta) {
                    gTT->store(board.zobristKey, m, pcScore, rawStaticEval, effectiveDepth - 3, BOUND_LOWER, ply, ttPv);
                    return pcScore;
                }
            }
        }
    }

    // 5. Internal Iterative Reduction (IIR)
    if ((effectiveDepth >= 4 && ttMove == MOVE_NONE && excMove == MOVE_NONE) ||
        (cutNode && effectiveDepth >= 7 && (!ttHit || ttDepth + 4 <= effectiveDepth))) {
        effectiveDepth--;
    }

    bool ttCap = (ttMove != MOVE_NONE && move_is_tactical(ttMove));

    init_mp(ply, ttMove, false);
    Board::CheckInfo ci{};
    board.compute_check_info(ci);

    Move quietsTried[64], capsTried[64];
    int quietTriedCount = 0, capTriedCount = 0;

    bool stm = board.whiteToMove;
    int legalMoves = 0;
    int quietSeen = 0;
    int bestScore = -INF;
    Move bestMove = MOVE_NONE;
    int origAlpha = alpha;

    while (true) {
        Move move = next_move(ply, false);
        if (move == MOVE_NONE) break;
        if (move == excMove) continue;

        bool isTactical = move_is_tactical(move);
        bool isCap = move_is_capture(move);
        bool isBadCap = isCap && (mpStage[ply] == MP_BAD_CAP);

        int from = move_from(move);
        int to = move_to(move);
        int movedPiece = board.squares[from];
        int movedIdx = movedPiece + 6;
        int qHist = isTactical ? 0 : score_quiet(move, ply);

        // Move-loop pruning
        if (!isPv && legalMoves > 0 && bestScore > -MATE_THRESHOLD + 100 && !inCheck) {
            if (!isTactical) {
                int lmpLimit = (3 + effectiveDepth * effectiveDepth) / (improving ? 1 : 2);
                if (effectiveDepth <= 6 && quietSeen >= lmpLimit) {
                    if (mpStage[ply] == MP_QUIET) {
                        mpIdx[ply] = 0;
                        mpStage[ply] = MP_BAD_CAP;
                    }
                    continue;
                }
                if (effectiveDepth <= 5 && staticEval + tuneFutBase + tuneFutMult * effectiveDepth + qHist / 64 <= alpha) {
                    continue;
                }
                if (effectiveDepth <= 3 && qHist < -tuneHistPruneMult * effectiveDepth) {
                    if (mpStage[ply] == MP_QUIET) {
                        mpIdx[ply] = 0;
                        mpStage[ply] = MP_BAD_CAP;
                    }
                    continue;
                }
            }
            if (effectiveDepth <= 6) {
                int seeThresh = isTactical ? (-tuneSeeCapMult * 2 * effectiveDepth * effectiveDepth) : (-tuneSeeQuietMult * effectiveDepth);
                if (!see_ge_worker(move, seeThresh)) continue;
            }
        }

        // Singular / Double / Triple / Negative Extension + Multi-Cut
        int extension = 0;
        if (move == ttMove && excMove == MOVE_NONE && ply > 0 && effectiveDepth >= 7 &&
            ttHit && ttDepth >= effectiveDepth - 3 &&
            (ttBound == BOUND_LOWER || ttBound == BOUND_EXACT) &&
            std::abs(ttScore) < MATE_THRESHOLD - 100) {
            int sBeta = ttScore - 2 * effectiveDepth;
            int sDepth = (effectiveDepth - 1) / 2;
            excluded[ply] = move;
            int sScore = negamax(sDepth, sBeta - 1, sBeta, ply, false, cutNode);
            excluded[ply] = MOVE_NONE;
            if (should_abort()) return 0;

            if (sScore < sBeta) {
                extension = 1;
                if (!isPv && doubleExtStack[ply] < 5 && sScore < sBeta - 3 * tuneDoubleExt && ply < MAX_DEPTH - 8) {
                    extension = 3;
                } else if (!isPv && doubleExtStack[ply] < 5 && sScore < sBeta - tuneDoubleExt && ply < MAX_DEPTH - 8) {
                    extension = 2;
                }
            } else if (sBeta >= beta) {
                board.make_move(move);
                bool ttLegal = !board.is_king_in_check(stm);
                board.unmake_move(move);
                if (ttLegal) return sBeta; // Multi-Cut
            } else if (ttScore >= beta) {
                extension = -1; // Negative extension
            } else if (cutNode) {
                extension = -1;
            }
            init_mp_after_tt(ply, ttMove);
        }

        bool isSpecialMove = (move_promo(move) != 0) || move_is_ep(move) || move_is_castle(move);
        bool fastCheck = !isSpecialMove && board.gives_check_fast(move, ci);

        if (is_use_nnue()) nnue.push_move(board, move, ply + 1);
        board.make_move(move);
        if (board.is_king_in_check(stm)) {
            board.unmake_move(move);
            continue;
        }
        gTT->prefetch(board.zobristKey);
        legalMoves++;
        if (!isTactical) quietSeen++;

        moveStack[ply] = move;
        pieceStack[ply] = movedIdx;
        doubleExtStack[ply + 1] = doubleExtStack[ply] + (extension >= 2 ? extension - 1 : 0);

        int newDepth = std::max(0, effectiveDepth - 1 + extension);
        int score;
        bool givesCheck = isSpecialMove ? board.is_king_in_check(!stm) : fastCheck;

        if (legalMoves == 1) {
            score = -negamax(newDepth, -beta, -alpha, ply + 1, isPv, isPv ? false : !cutNode);
        } else {
            int reduction = 0;
            if (effectiveDepth >= 3 && legalMoves >= 3 && !inCheck) {
                if (!isTactical) {
                    int r = LMR_TABLE[std::min(63, effectiveDepth)][std::min(63, legalMoves)];
                    if (!isPv) r += LMR_SCALE;
                    if (!improving) r += tuneLmrImp;
                    if (cutNode) r += tuneLmrCut;
                    if (ttCap) r += 700;
                    if (ttPv) r -= tuneLmrTtpv;
                    if (givesCheck) r -= 800;
                    if (move == killers[ply][0] || move == killers[ply][1]) r -= 700;
                    int absPt = std::abs(movedPiece);
                    if (absPt > PAWN && absPt < KING) {
                        U64 epa = mpEnemyPawnAtt[ply];
                        bool fromTh = (epa & (1ULL << from)) != 0;
                        bool toTh   = (epa & (1ULL << to)) != 0;
                        if (toTh && !fromTh) r += 512;
                        else if (fromTh && !toTh) r -= 512;
                    }
                    r -= (qHist * LMR_SCALE) / tuneHistLmrDiv;
                    reduction = std::max(0, std::min(newDepth - 1, (r + (LMR_SCALE / 2)) >> 10));
                } else if (isCap && !isPv && !givesCheck) {
                    int capType = move_is_ep(move) ? PAWN : std::abs(board.hist[board.historyPly - 1].captured);
                    int ch = capHist[movedIdx * 64 * 7 + to * 7 + capType];
                    int r = LMR_TABLE[std::min(63, effectiveDepth)][std::min(63, legalMoves)] / 2;
                    if (isBadCap) r += LMR_SCALE;
                    if (!improving) r += tuneLmrImp / 2;
                    if (cutNode) r += tuneLmrCut / 2;
                    r -= std::clamp((ch * LMR_SCALE) / 8192, -LMR_SCALE, LMR_SCALE);
                    reduction = std::max(0, std::min(newDepth - 1, (r + (LMR_SCALE / 2)) >> 10));
                }
            }

            score = -negamax(newDepth - reduction, -alpha - 1, -alpha, ply + 1, false, true);
            if (!should_abort() && reduction > 0 && score > alpha) {
                bool doDeeper = (score > bestScore + tuneLmrDeeper) && (newDepth + 1 < MAX_DEPTH);
                bool doShallower = (score < bestScore + newDepth) && (newDepth > 1);
                int reDepth = newDepth + (doDeeper ? 1 : (doShallower ? -1 : 0));
                score = -negamax(reDepth, -alpha - 1, -alpha, ply + 1, false, !cutNode);
            }
            if (isPv && !should_abort() && score > alpha && score < beta) {
                score = -negamax(newDepth, -beta, -alpha, ply + 1, true, false);
            }
        }

        board.unmake_move(move);
        if (should_abort()) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = move;
            if (isPv && ply < MAX_DEPTH) {
                pvTable[ply][0] = move;
                int cLen = pvLen[ply + 1];
                for (int k = 0; k < cLen && k + 1 < MAX_DEPTH; k++) {
                    pvTable[ply][k + 1] = pvTable[ply + 1][k];
                }
                pvLen[ply] = std::min(MAX_DEPTH, cLen + 1);
            }
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    int bonusDepth = effectiveDepth + ((!inCheck && (staticEval <= origAlpha || bestScore >= beta + 100)) ? 1 : 0);
                    if (!isTactical) update_quiet_stats(ply, move, quietsTried, quietTriedCount, bonusDepth);
                    else if (isCap) update_cap_stats(move, capsTried, capTriedCount, bonusDepth);
                    break;
                }
            }
        }

        if (!isTactical && quietTriedCount < 64) quietsTried[quietTriedCount++] = move;
        else if (isCap && capTriedCount < 64) capsTried[capTriedCount++] = move;
    }

    if (legalMoves == 0) {
        if (excMove != MOVE_NONE) return alpha;
        return inCheck ? (-MATE_SCORE + ply) : 0;
    }
    if (board.halfMoveClock >= 100 && excMove == MOVE_NONE) return 0;

    if (excMove == MOVE_NONE) {
        U8 bound = (bestScore >= beta) ? BOUND_LOWER : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        gTT->store(board.zobristKey, bestMove, bestScore, rawStaticEval, effectiveDepth, bound, ply, ttPv);

        if (!inCheck && std::abs(bestScore) < MATE_THRESHOLD - 100 && (bestMove == MOVE_NONE || !move_is_tactical(bestMove))) {
            bool updateCorr = (bound == BOUND_EXACT)
                           || (bound == BOUND_LOWER && bestScore > staticEval)
                           || (bound == BOUND_UPPER && bestScore < staticEval);
            if (updateCorr) {
                update_corr_hist(sideIdx, ply, effectiveDepth, bestScore - staticEval);
            }
        }
    }

    return bestScore;
}

int Worker::quiescence(int alpha, int beta, int ply, bool isPv) {
    if (should_abort()) return 0;
    localNodes++;
    if (board.is_repetition(ply) || (board.nonPawnMaterial <= 660 && board.is_insufficient_material())) return 0;
    if (ply >= MAX_DEPTH) return correct_static_eval(board.whiteToMove ? WHITE : BLACK, ply, eval_static(ply));

    bool inCheck = board.is_king_in_check(board.whiteToMove);
    if (!inCheck && board.halfMoveClock >= 100) return 0;
    TTEntry tte{};
    bool ttHit = gTT->probe(board.zobristKey, tte);
    Move ttMove = ttHit ? tte.move : MOVE_NONE;
    int ttScore = ttHit ? TranspositionTable::score_from_tt(tte.score, ply) : 0;
    U8 ttBound = ttHit ? tte.bound() : BOUND_NONE;
    bool ttPv = isPv || (ttHit && tte.is_pv());

    if (!isPv && ttHit) {
        if (ttBound == BOUND_EXACT) return ttScore;
        if (ttBound == BOUND_LOWER && ttScore >= beta) return ttScore;
        if (ttBound == BOUND_UPPER && ttScore <= alpha) return ttScore;
    }

    int sideIdx = board.whiteToMove ? WHITE : BLACK;
    int rawEval = EVAL_NONE;
    int standPat = 0;
    int bestScore = -INF;
    int origAlpha = alpha;

    if (!inCheck) {
        rawEval = (ttHit && tte.eval != EVAL_NONE) ? tte.eval : eval_static(ply);
        standPat = correct_static_eval(sideIdx, ply, rawEval);
        if (standPat >= beta) return standPat;
        if (standPat > alpha) alpha = standPat;
        bestScore = standPat;
    }

    init_mp(ply, ttMove, !inCheck);

    bool stm = board.whiteToMove;
    int legalMoves = 0;
    Move bestMove = MOVE_NONE;

    while (true) {
        Move move = next_move(ply, !inCheck);
        if (move == MOVE_NONE) break;

        if (!inCheck && move_promo(move) == 0) {
            int victim = board.squares[move_to(move)];
            int gain = (victim != EMPTY) ? Evaluator::piece_value(victim) : PIECE_VAL[PAWN];
            if (standPat + gain + 200 < alpha) continue;
            int capT = move_is_ep(move) ? PAWN : std::abs(victim);
            if (move == mpTtMove[ply] && PIECE_VAL[capT] < PIECE_VAL[std::abs(board.squares[move_from(move)])] && !see_ge_worker(move, 0)) {
                continue;
            }
        }

        int qMovedIdx = board.squares[move_from(move)] + 6;
        if (is_use_nnue()) nnue.push_move(board, move, ply + 1);
        board.make_move(move);
        if (board.is_king_in_check(stm)) { board.unmake_move(move); continue; }
        legalMoves++;

        moveStack[ply] = move;
        pieceStack[ply] = qMovedIdx;
        int score = -quiescence(-beta, -alpha, ply + 1, isPv);
        board.unmake_move(move);

        if (should_abort()) return 0;
        if (score > bestScore) {
            bestScore = score;
            bestMove = move;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (inCheck && legalMoves == 0) return -MATE_SCORE + ply;
    if (board.halfMoveClock >= 100) return 0;

    U8 bound = (bestScore >= beta) ? BOUND_LOWER : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
    gTT->store(board.zobristKey, bestMove, bestScore, rawEval, 0, bound, ply, ttPv);
    return bestScore;
}

static inline U64 enemy_pawn_attacks(const Board& b) {
    constexpr U64 FILE_A = 0x0101010101010101ULL;
    constexpr U64 FILE_H = 0x8080808080808080ULL;
    if (b.whiteToMove) {
        U64 bp = b.pieceBB[BP + 6];
        return ((bp & ~FILE_A) << 7) | ((bp & ~FILE_H) << 9);
    }
    U64 wp = b.pieceBB[WP + 6];
    return ((wp & ~FILE_A) >> 9) | ((wp & ~FILE_H) >> 7);
}

void Worker::init_mp(int ply, Move ttMove, bool capOnly) {
    mpTtMove[ply] = ttMove;
    mpKiller1[ply] = capOnly ? MOVE_NONE : killers[ply][0];
    mpKiller2[ply] = capOnly ? MOVE_NONE : killers[ply][1];
    mpEnemyPawnAtt[ply] = capOnly ? 0ULL : enemy_pawn_attacks(board);
    Move cm = MOVE_NONE;
    if (!capOnly && ply > 0 && moveStack[ply - 1] != MOVE_NONE) {
        cm = counterMoves[pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])];
    }
    mpCm[ply] = cm;
    mpStage[ply] = (ttMove != MOVE_NONE) ? MP_TT : MP_CAP_INIT;
    mpIdx[ply] = 0;
    mpCount[ply] = 0;
    mpBadCapCount[ply] = 0;
}

void Worker::init_mp_after_tt(int ply, Move ttMove) {
    mpTtMove[ply] = ttMove;
    mpKiller1[ply] = killers[ply][0];
    mpKiller2[ply] = killers[ply][1];
    mpEnemyPawnAtt[ply] = enemy_pawn_attacks(board);
    Move cm = MOVE_NONE;
    if (ply > 0 && moveStack[ply - 1] != MOVE_NONE) {
        cm = counterMoves[pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])];
    }
    mpCm[ply] = cm;
    mpStage[ply] = MP_CAP_INIT;
    mpIdx[ply] = 0;
    mpCount[ply] = 0;
    mpBadCapCount[ply] = 0;
}

Move Worker::next_move(int ply, bool capOnly) {
    Move* moves = moveBuf[ply].data();
    int* scores = scoreBuf[ply].data();
    Move tt = mpTtMove[ply];

    while (true) {
        switch (mpStage[ply]) {
            case MP_TT: {
                mpStage[ply] = MP_CAP_INIT;
                if (tt != MOVE_NONE && (!capOnly || move_is_tactical(tt)) && MoveGen::is_pseudo_legal(board, tt)) {
                    return tt;
                }
                break;
            }
            case MP_CAP_INIT: {
                int c = MoveGen::generate_pseudo_legal_captures(board, moves);
                for (int i = 0; i < c; i++) scores[i] = score_capture(moves[i]);
                mpIdx[ply] = 0;
                mpCount[ply] = c;
                mpBadCapCount[ply] = 0;
                mpStage[ply] = MP_GOOD_CAP;
                break;
            }
            case MP_GOOD_CAP: {
                int idx = mpIdx[ply];
                int n = mpCount[ply];
                if (idx >= n) {
                    mpStage[ply] = capOnly ? MP_DONE : MP_KILLER1;
                    break;
                }
                pick_best(moves, scores, idx, n);
                mpIdx[ply] = idx + 1;
                Move m = moves[idx];
                if (m == tt) break;
                if (capOnly) {
                    if (move_promo(m) != 0 && move_promo(m) != QUEEN) break;
                    if (!see_ge_worker(m, 0)) break;
                    return m;
                } else {
                    if (see_ge_worker(m, 0)) return m;
                    int bc = mpBadCapCount[ply];
                    if (bc < 64) {
                        mpBadCaps[ply][bc] = m;
                        mpBadCapCount[ply] = bc + 1;
                    }
                    break;
                }
            }
            case MP_KILLER1: {
                mpStage[ply] = MP_KILLER2;
                Move k1 = mpKiller1[ply];
                if (k1 != MOVE_NONE && k1 != tt && !move_is_tactical(k1) && MoveGen::is_pseudo_legal(board, k1)) {
                    return k1;
                }
                break;
            }
            case MP_KILLER2: {
                mpStage[ply] = MP_CM;
                Move k2 = mpKiller2[ply];
                if (k2 != MOVE_NONE && k2 != tt && k2 != mpKiller1[ply] && !move_is_tactical(k2) && MoveGen::is_pseudo_legal(board, k2)) {
                    return k2;
                }
                break;
            }
            case MP_CM: {
                mpStage[ply] = MP_QUIET_INIT;
                Move cm = mpCm[ply];
                if (cm != MOVE_NONE && cm != tt && cm != mpKiller1[ply] && cm != mpKiller2[ply] && !move_is_tactical(cm) && MoveGen::is_pseudo_legal(board, cm)) {
                    return cm;
                }
                break;
            }
            case MP_QUIET_INIT: {
                int rawQ = MoveGen::generate_pseudo_legal_quiets(board, moves);
                int qCount = 0;
                Move k1 = mpKiller1[ply], k2 = mpKiller2[ply], cm = mpCm[ply];
                int sideIdx = board.whiteToMove ? WHITE : BLACK;
                const int* qh = quietHist.data() + sideIdx * 4096;
                const I16* ph = pawnHist.data() + (board.pawnKey & PAWN_HIST_MASK) * HIST_STRIDE;
                const I16* ch1 = (ply >= 1 && moveStack[ply - 1] != MOVE_NONE)
                    ? contHist.data() + (pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])) * HIST_STRIDE : nullptr;
                const I16* ch2 = (ply >= 2 && moveStack[ply - 2] != MOVE_NONE)
                    ? contHist.data() + (pieceStack[ply - 2] * 64 + move_to(moveStack[ply - 2])) * HIST_STRIDE : nullptr;
                const I16* ch3 = (ply >= 3 && moveStack[ply - 3] != MOVE_NONE)
                    ? contHist.data() + (pieceStack[ply - 3] * 64 + move_to(moveStack[ply - 3])) * HIST_STRIDE : nullptr;
                const I16* ch4 = (ply >= 4 && moveStack[ply - 4] != MOVE_NONE)
                    ? contHist.data() + (pieceStack[ply - 4] * 64 + move_to(moveStack[ply - 4])) * HIST_STRIDE : nullptr;
                const I16* ch6 = (ply >= 6 && moveStack[ply - 6] != MOVE_NONE)
                    ? contHist.data() + (pieceStack[ply - 6] * 64 + move_to(moveStack[ply - 6])) * HIST_STRIDE : nullptr;
                U64 epa = mpEnemyPawnAtt[ply];
                for (int i = 0; i < rawQ; i++) {
                    Move m = moves[i];
                    if (m == tt || m == k1 || m == k2 || m == cm) continue;
                    int from = move_from(m);
                    int to = move_to(m);
                    int pc = board.squares[from];
                    int slot = (pc + 6) * 64 + to;
                    int s = qh[from * 64 + to] + ph[slot] / 2;
                    if (ch1) s += ch1[slot];
                    if (ch2) s += ch2[slot];
                    if (ch3) s += ch3[slot] / 2;
                    if (ch4) s += ch4[slot] / 2;
                    if (ch6) s += ch6[slot] / 4;
                    int absPt = std::abs(pc);
                    if (absPt > PAWN && absPt < KING) {
                        if (epa & (1ULL << from)) s += 3000;
                        if (epa & (1ULL << to))   s -= 3500;
                    }
                    moves[qCount] = m;
                    scores[qCount] = s;
                    qCount++;
                }
                mpIdx[ply] = 0;
                mpCount[ply] = qCount;
                mpStage[ply] = MP_QUIET;
                break;
            }
            case MP_QUIET: {
                int idx = mpIdx[ply];
                int n = mpCount[ply];
                if (idx >= n) {
                    mpIdx[ply] = 0;
                    mpStage[ply] = MP_BAD_CAP;
                    break;
                }
                pick_best(moves, scores, idx, n);
                mpIdx[ply] = idx + 1;
                return moves[idx];
            }
            case MP_BAD_CAP: {
                int idx = mpIdx[ply];
                int n = mpBadCapCount[ply];
                if (idx >= n) {
                    mpStage[ply] = MP_DONE;
                    return MOVE_NONE;
                }
                mpIdx[ply] = idx + 1;
                return mpBadCaps[ply][idx];
            }
            default:
                return MOVE_NONE;
        }
    }
}

void Worker::pick_best(Move* moves, int* scores, int start, int end) {
    int bestIdx = start;
    int bestScore = scores[start];
    for (int i = start + 1; i < end; i++) {
        if (scores[i] > bestScore) {
            bestScore = scores[i];
            bestIdx = i;
        }
    }
    if (bestIdx != start) {
        std::swap(moves[start], moves[bestIdx]);
        std::swap(scores[start], scores[bestIdx]);
    }
}

int Worker::score_capture(Move m) const {
    int from = move_from(m);
    int to = move_to(m);
    int promo = move_promo(m);
    bool isEp = move_is_ep(m);
    int attackerIdx = board.squares[from] + 6;
    int attackerPt = std::abs(board.squares[from]);
    int capPt = isEp ? PAWN : std::abs(board.squares[to]);
    int ch = capHist[attackerIdx * 64 * 7 + to * 7 + capPt];
    int s = (capPt > 0 ? (PIECE_VAL[capPt] * 10 - PIECE_VAL[attackerPt]) : 0) + (ch >> 2);
    if (promo != 0) s += PROMO_BASE + PIECE_VAL[promo];
    return s;
}

int Worker::score_quiet(Move m, int ply) const {
    int sideIdx = board.whiteToMove ? WHITE : BLACK;
    int from = move_from(m);
    int to = move_to(m);
    int pcIdx = board.squares[from] + 6;
    int slot = pcIdx * 64 + to;
    int s = quietHist[(sideIdx * 64 + from) * 64 + to]
          + pawnHist[(board.pawnKey & PAWN_HIST_MASK) * HIST_STRIDE + slot] / 2;
    if (ply >= 1 && moveStack[ply - 1] != MOVE_NONE) {
        s += contHist[cont_idx(pieceStack[ply - 1], move_to(moveStack[ply - 1]), pcIdx, to)];
    }
    if (ply >= 2 && moveStack[ply - 2] != MOVE_NONE) {
        s += contHist[cont_idx(pieceStack[ply - 2], move_to(moveStack[ply - 2]), pcIdx, to)];
    }
    if (ply >= 3 && moveStack[ply - 3] != MOVE_NONE) {
        s += contHist[cont_idx(pieceStack[ply - 3], move_to(moveStack[ply - 3]), pcIdx, to)] / 2;
    }
    if (ply >= 4 && moveStack[ply - 4] != MOVE_NONE) {
        s += contHist[cont_idx(pieceStack[ply - 4], move_to(moveStack[ply - 4]), pcIdx, to)] / 2;
    }
    if (ply >= 6 && moveStack[ply - 6] != MOVE_NONE) {
        s += contHist[cont_idx(pieceStack[ply - 6], move_to(moveStack[ply - 6]), pcIdx, to)] / 4;
    }
    return s;
}

void Worker::update_hist_entry(int& cur, int delta, int limit) {
    int clamped = std::max(-limit, std::min(limit, delta));
    cur += clamped - (cur * std::abs(clamped)) / limit;
}

void Worker::update_hist_entry_i16(I16& cur, int delta, int limit) {
    int clamped = std::max(-limit, std::min(limit, delta));
    int next = static_cast<int>(cur) + clamped - (static_cast<int>(cur) * std::abs(clamped)) / limit;
    cur = static_cast<I16>(std::max(-32767, std::min(32767, next)));
}

void Worker::update_quiet_stats(int ply, Move bestMove, const Move* quietsTried, int quietCount, int depth) {
    if (killers[ply][0] != bestMove) {
        killers[ply][1] = killers[ply][0];
        killers[ply][0] = bestMove;
    }
    if (ply > 0 && moveStack[ply - 1] != MOVE_NONE) {
        counterMoves[pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])] = bestMove;
    }

    int bonus = std::min(2048, depth * depth * 16 + depth * 32);
    int malus = -bonus;
    int sideIdx = board.whiteToMove ? WHITE : BLACK;
    int bf = move_from(bestMove), bt = move_to(bestMove);
    int bPc = board.squares[bf] + 6;

    int pBase = static_cast<int>(board.pawnKey & PAWN_HIST_MASK) * HIST_STRIDE;
    auto applyMove = [&](int mf, int mt, int mPc, int d) {
        update_hist_entry(quietHist[(sideIdx * 64 + mf) * 64 + mt], d, MAX_HISTORY);
        update_hist_entry_i16(pawnHist[pBase + mPc * 64 + mt], d / 2, MAX_HISTORY);
        if (ply >= 1 && moveStack[ply - 1] != MOVE_NONE) {
            update_hist_entry_i16(contHist[cont_idx(pieceStack[ply - 1], move_to(moveStack[ply - 1]), mPc, mt)], d, MAX_HISTORY);
        }
        if (ply >= 2 && moveStack[ply - 2] != MOVE_NONE) {
            update_hist_entry_i16(contHist[cont_idx(pieceStack[ply - 2], move_to(moveStack[ply - 2]), mPc, mt)], d, MAX_HISTORY);
        }
        if (ply >= 3 && moveStack[ply - 3] != MOVE_NONE) {
            update_hist_entry_i16(contHist[cont_idx(pieceStack[ply - 3], move_to(moveStack[ply - 3]), mPc, mt)], d / 2, MAX_HISTORY);
        }
        if (ply >= 4 && moveStack[ply - 4] != MOVE_NONE) {
            update_hist_entry_i16(contHist[cont_idx(pieceStack[ply - 4], move_to(moveStack[ply - 4]), mPc, mt)], d / 2, MAX_HISTORY);
        }
        if (ply >= 6 && moveStack[ply - 6] != MOVE_NONE) {
            update_hist_entry_i16(contHist[cont_idx(pieceStack[ply - 6], move_to(moveStack[ply - 6]), mPc, mt)], d / 4, MAX_HISTORY);
        }
    };

    applyMove(bf, bt, bPc, bonus);
    for (int i = 0; i < quietCount; i++) {
        Move m = quietsTried[i];
        int mf = move_from(m), mt = move_to(m);
        applyMove(mf, mt, board.squares[mf] + 6, malus);
    }
}

void Worker::update_cap_stats(Move bestMove, const Move* capsTried, int capCount, int depth) {
    int bonus = std::min(2048, depth * depth * 16 + depth * 32);
    int bf = move_from(bestMove), bt = move_to(bestMove);
    int bAtt = board.squares[bf] + 6;
    int bCap = move_is_ep(bestMove) ? PAWN : std::abs(board.squares[bt]);
    update_hist_entry(capHist[bAtt * 64 * 7 + bt * 7 + bCap], bonus, MAX_CAP_HISTORY);

    for (int i = 0; i < capCount; i++) {
        Move m = capsTried[i];
        int mf = move_from(m), mt = move_to(m);
        int mAtt = board.squares[mf] + 6;
        int mCap = move_is_ep(m) ? PAWN : std::abs(board.squares[mt]);
        update_hist_entry(capHist[mAtt * 64 * 7 + mt * 7 + mCap], -bonus, MAX_CAP_HISTORY);
    }
}

int Worker::eval_static(int ply) {
    int val;
    if (is_use_nnue()) {
        U64 key = board.zobristKey;
        int idx = static_cast<int>(key & EVAL_HASH_MASK);
        if (evalKeys[idx] == key) {
            val = evalVals[idx];
        } else {
            int npm = std::min(6400, board.nonPawnMaterial);
            int matScale = tuneMatBase + (npm * tuneMatRange) / 6400;
            val = (nnue.evaluate(board, ply) * matScale) >> 10;
            evalKeys[idx] = key;
            evalVals[idx] = val;
        }
    } else {
        val = Evaluator::evaluate(board);
    }
    if (board.halfMoveClock >= 20) {
        val = (val * (200 - board.halfMoveClock)) / 200;
    }
    return val;
}

int Worker::correct_static_eval(int sideIdx, int ply, int rawEval) const {
    int idxP = static_cast<int>(board.pawnKey & CORR_MASK);
    int idxW = static_cast<int>(board.nonPawnKey[WHITE] & CORR_MASK);
    int idxB = static_cast<int>(board.nonPawnKey[BLACK] & CORR_MASK);
    int idxMn = static_cast<int>(board.minorKey & CORR_MASK);
    int idxMj = static_cast<int>(board.majorKey & CORR_MASK);
    int corr = pawnCorr[sideIdx][idxP] + npWCorr[sideIdx][idxW] + npBCorr[sideIdx][idxB]
             + minorCorr[sideIdx][idxMn] / 2 + majorCorr[sideIdx][idxMj] / 2;
    if (ply > 0 && moveStack[ply - 1] != MOVE_NONE) {
        corr += contCorr[sideIdx][pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])];
    }
    if (ply > 1 && moveStack[ply - 2] != MOVE_NONE) {
        corr += contCorr2[sideIdx][pieceStack[ply - 2] * 64 + move_to(moveStack[ply - 2])] / 2;
    }
    int corrected = rawEval + corr / 256;
    return std::max(-MATE_THRESHOLD + 200, std::min(MATE_THRESHOLD - 200, corrected));
}

void Worker::update_corr_hist(int sideIdx, int ply, int depth, int diff) {
    int weight = std::min(depth + 1, 16);
    int invWeight = 256 - weight;
    int scaled = std::max(-256, std::min(256, diff)) * 64;
    auto updateTbl = [&](std::array<int, CORR_SIZE>& tbl, U64 key) {
        int idx = static_cast<int>(key & CORR_MASK);
        int cur = tbl[idx];
        tbl[idx] = std::max(-CORR_LIMIT, std::min(CORR_LIMIT, (cur * invWeight + scaled * weight) / 256));
    };
    updateTbl(pawnCorr[sideIdx], board.pawnKey);
    updateTbl(npWCorr[sideIdx], board.nonPawnKey[WHITE]);
    updateTbl(npBCorr[sideIdx], board.nonPawnKey[BLACK]);
    updateTbl(minorCorr[sideIdx], board.minorKey);
    updateTbl(majorCorr[sideIdx], board.majorKey);
    if (ply > 0 && moveStack[ply - 1] != MOVE_NONE) {
        int& c1 = contCorr[sideIdx][pieceStack[ply - 1] * 64 + move_to(moveStack[ply - 1])];
        c1 = std::max(-CORR_LIMIT, std::min(CORR_LIMIT, (c1 * invWeight + scaled * weight) / 256));
    }
    if (ply > 1 && moveStack[ply - 2] != MOVE_NONE) {
        int& c2 = contCorr2[sideIdx][pieceStack[ply - 2] * 64 + move_to(moveStack[ply - 2])];
        c2 = std::max(-CORR_LIMIT, std::min(CORR_LIMIT, (c2 * invWeight + scaled * weight) / 256));
    }
}

bool Worker::should_abort() {
    if ((localNodes & 1023ULL) == 0ULL) {
        nodes.store(localNodes, std::memory_order_relaxed);
    }
    if (!allowAbort) return false;
    if (gStopRequested.load(std::memory_order_acquire) || gAborted.load(std::memory_order_acquire)) return true;
    if (id == 0 && (localNodes & 1023ULL) == 0ULL) {
        if (total_nodes() >= gNodeLimit || std::chrono::steady_clock::now() >= gHardDeadline) {
            gAborted.store(true, std::memory_order_release);
            return true;
        }
    }
    return false;
}

std::string Worker::format_pv() const {
    std::string out;
    int n = pvLen[0];
    for (int i = 0; i < n; i++) {
        if (i > 0) out.push_back(' ');
        out += move_to_uci(pvTable[0][i]);
    }
    return out;
}

} // namespace Search

} // namespace obsidian
