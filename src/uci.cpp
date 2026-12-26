#include "board.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "types.hpp"
#include "uci.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace obsidian {

static constexpr const char* ENGINE_NAME   = "Pyrox v4.1.2";
static constexpr const char* ENGINE_AUTHOR = "Anirudh";

static std::string dirname_of(const std::string& p) {
    std::string path = p;
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) path.assign(buf, len);
#endif
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? "" : path.substr(0, pos);
}

static std::string trim_copy(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

Uci::Uci(const std::string& exePath) : exeDir_(dirname_of(exePath)) {
    Search::init(exeDir_);
}

void Uci::loop() {
    std::thread searchThread;

    auto stop_and_join = [&]() {
        if (searchThread.joinable()) {
            Search::request_stop();
            searchThread.join();
        }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() >= 3 && static_cast<U8>(line[0]) == 0xEF && static_cast<U8>(line[1]) == 0xBB && static_cast<U8>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        line = trim_copy(line);
        if (line.empty()) continue;

        if (line == "uci") {
            std::cout << "id name " << ENGINE_NAME << "\n"
                      << "id author " << ENGINE_AUTHOR << "\n"
                      << "option name Hash type spin default 64 min 1 max 4096\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name EvalFile type string default pyrox.nnue\n"
                      << "option name UseNNUE type check default true\n"
                      << "option name Move Overhead type spin default 50 min 0 max 5000\n"
                      << "option name Clear Hash type button\n"
#ifdef TUNE_UCI
                      << "option name tuneaspdelta type spin default 18 min 1 max 200\n"
                      << "option name tunerfpmult type spin default 57 min 1 max 300\n"
                      << "option name tunerazormult type spin default 144 min 1 max 600\n"
                      << "option name tunenmpbase type spin default 5 min 1 max 20\n"
                      << "option name tunenmpdiv type spin default 256 min 20 max 1000\n"
                      << "option name tuneprobcutmargin type spin default 160 min 20 max 600\n"
                      << "option name tuneprobcutimp type spin default 77 min 0 max 300\n"
                      << "option name tunefutbase type spin default 27 min -100 max 300\n"
                      << "option name tunefutmult type spin default 62 min 1 max 300\n"
                      << "option name tunehistprunemult type spin default 2172 min 100 max 10000\n"
                      << "option name tuneseecapmult type spin default 4 min 1 max 30\n"
                      << "option name tuneseequietmult type spin default 20 min 1 max 100\n"
                      << "option name tunelmrbase type spin default 96 min 10 max 300\n"
                      << "option name tunelmrdiv type spin default 249 min 50 max 600\n"
                      << "option name tunehistlmrdiv type spin default 7878 min 512 max 30000\n"
                      << "option name tunedoubleext type spin default 25 min 1 max 200\n"
                      << "option name tunelmrcut type spin default 821 min 0 max 3000\n"
                      << "option name tunelmrttpv type spin default 1116 min 0 max 3000\n"
                      << "option name tunelmrimp type spin default 1013 min 0 max 3000\n"
                      << "option name tunelmrdeeper type spin default 53 min 1 max 300\n"
                      << "option name tunematbase type spin default 399 min 100 max 800\n"
                      << "option name tunematrange type spin default 137 min 0 max 500\n"
#endif
                      << "uciok\n" << std::flush;
        } else if (line == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (line == "ucinewgame") {
            stop_and_join();
            Search::clear_hash();
            board_.load_fen(Board::START_FEN);
        } else if (line.rfind("setoption", 0) == 0) {
            stop_and_join();
            handle_setoption(line);
        } else if (line.rfind("position", 0) == 0) {
            stop_and_join();
            handle_position(line);
        } else if (line.rfind("go", 0) == 0) {
            stop_and_join();
            if (line.find("perft") != std::string::npos) {
                std::istringstream iss(line);
                std::string tok;
                int pDepth = 1;
                while (iss >> tok) {
                    if (tok == "perft" && (iss >> pDepth)) break;
                }
                auto t0 = std::chrono::steady_clock::now();
                U64 nodes = MoveGen::perft(board_, std::max(1, pDepth), true);
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "Total nodes: " << nodes << " (" << ms << " ms)\n" << std::flush;
            } else {
                Search::Limits lim;
                std::istringstream iss(line);
                std::string tok;
                iss >> tok; // "go"
                int depth = -1, movestogo = -1;
                I64 wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
                U64 maxNodes = ~0ULL;
                bool infinite = false;

                while (iss >> tok) {
                    if (tok == "infinite") infinite = true;
                    else if (tok == "depth") iss >> depth;
                    else if (tok == "wtime") iss >> wtime;
                    else if (tok == "btime") iss >> btime;
                    else if (tok == "winc") iss >> winc;
                    else if (tok == "binc") iss >> binc;
                    else if (tok == "movetime") iss >> movetime;
                    else if (tok == "movestogo") iss >> movestogo;
                    else if (tok == "nodes") iss >> maxNodes;
                }

                if (infinite) {
                    lim.maxDepth = (depth > 0) ? depth : MAX_DEPTH;
                    lim.infinite = true;
                } else if (movetime > 0) {
                    lim.maxDepth = (depth > 0) ? depth : MAX_DEPTH;
                    lim.hardLimitMs = std::max<I64>(5, movetime - moveOverheadMs_);
                    lim.softLimitMs = lim.hardLimitMs;
                } else if (wtime >= 0 || btime >= 0) {
                    lim.maxDepth = (depth > 0) ? depth : MAX_DEPTH;
                    I64 rem = board_.whiteToMove ? wtime : btime;
                    I64 inc = board_.whiteToMove ? winc : binc;
                    if (rem < 0) rem = 1000;
                    I64 overhead = moveOverheadMs_;
                    if (inc == 0 && movestogo <= 0) {
                        if (rem < 1500) overhead = std::max<I64>(overhead, 100);
                        I64 usable = std::max<I64>(5, rem - overhead);
                        I64 base = usable / 36;
                        if (base < 15) base = std::min<I64>(usable, std::max<I64>(5, usable / 8));
                        I64 maxHard = (rem < 3000) ? std::max<I64>(5, usable / 8) : std::max<I64>(5, usable / 6);
                        lim.hardLimitMs = std::min<I64>(usable, std::max<I64>(5, std::min<I64>(maxHard, (base * 22) / 10)));
                        lim.softLimitMs = std::min<I64>(lim.hardLimitMs, std::max<I64>(5, (base * 80) / 100));
                    } else {
                        if (rem < 1000) overhead = std::max<I64>(overhead, 75);
                        I64 usable = std::max<I64>(5, rem - overhead);
                        int div = (movestogo > 0) ? std::min(movestogo, 30) : 20;
                        I64 base = rem / div + (inc * 3) / 4;
                        if (base < 15) base = std::min<I64>(usable, std::max<I64>(10, rem / 2));
                        lim.hardLimitMs = std::min<I64>(usable, std::max<I64>(5, std::min<I64>(rem / 3 + inc, (base * 22) / 10)));
                        lim.softLimitMs = std::min<I64>(lim.hardLimitMs, std::max<I64>(5, (base * 80) / 100));
                    }
                } else if (maxNodes != ~0ULL) {
                    lim.maxDepth = (depth > 0) ? depth : MAX_DEPTH;
                    lim.maxNodes = maxNodes;
                } else {
                    lim.maxDepth = (depth > 0) ? depth : 6;
                }
                lim.maxNodes = maxNodes;

                Board searchBoard = board_;
                Search::begin_uci_search();
                searchThread = std::thread([searchBoard, lim]() mutable {
                    Move best = Search::find_best_move(searchBoard, lim,
                        [](int d, int score, U64 n, I64 ms, int hf, const std::string& pv) {
                            std::string scoreStr;
                            if (std::abs(score) >= MATE_THRESHOLD) {
                                int plies = MATE_SCORE - std::abs(score);
                                int mateIn = (plies + 1) / 2;
                                scoreStr = "mate " + std::to_string(score > 0 ? mateIn : -mateIn);
                            } else {
                                scoreStr = "cp " + std::to_string(score);
                            }
                            U64 nps = (n * 1000ULL) / static_cast<U64>(std::max<I64>(1, ms));
                            std::cout << "info depth " << d << " score " << scoreStr
                                      << " nodes " << n << " nps " << nps
                                      << " hashfull " << hf << " time " << ms
                                      << " pv " << pv << "\n" << std::flush;
                        });
                    std::cout << "bestmove " << move_to_uci(best) << "\n" << std::flush;
                    Search::clear_uci_managed();
                });
            }
        } else if (line == "stop") {
            Search::request_stop();
        } else if (line == "bench") {
            stop_and_join();
            run_bench();
        } else if (line == "eval") {
            int cp = Search::is_use_nnue() ? Nnue::evaluate_direct(board_) : Evaluator::evaluate(board_);
            std::cout << "eval " << cp << " cp\n" << std::flush;
        } else if (line == "quit") {
            stop_and_join();
            break;
        }
    }
}

void Uci::handle_setoption(const std::string& line) {
    std::string low = to_lower_copy(line);
    if (low.find("name clear hash") != std::string::npos) {
        Search::clear_hash();
        return;
    }
    size_t valPos = low.rfind("value");
    if (valPos == std::string::npos) return;
    std::string valStr = trim_copy(line.substr(valPos + 5));

    if (low.find("name evalfile") != std::string::npos) {
        if (Nnue::load_from_file(valStr) ||
            ((valStr == "pyrox.nnue" || valStr == "obsidian.nnue") && !exeDir_.empty() &&
             (Nnue::load_from_file(exeDir_ + "/pyrox.nnue") || Nnue::load_from_file(exeDir_ + "/obsidian.nnue")))) {
            Search::clear_hash();
        } else {
            std::cout << "info string Failed to load EvalFile: " << valStr << "\n" << std::flush;
        }
        return;
    }
    if (low.find("name usennue") != std::string::npos) {
        Search::set_use_nnue(to_lower_copy(valStr) == "true");
        Search::clear_hash();
        return;
    }
    try {
        int val = std::stoi(valStr);
        if (low.find("name hash") != std::string::npos) Search::resize_hash(val);
        else if (low.find("name threads") != std::string::npos) Search::set_threads(val);
        else if (low.find("name move overhead") != std::string::npos) moveOverheadMs_ = std::max(0, std::min(5000, val));
        else {
            size_t namePos = low.find("name ");
            if (namePos != std::string::npos && valPos > namePos + 5) {
                std::string opt = trim_copy(low.substr(namePos + 5, valPos - (namePos + 5)));
                if (opt.rfind("tune", 0) == 0) Search::set_tune_param(opt, val);
            }
        }
    } catch (...) {}
}

void Uci::handle_position(const std::string& line) {
    std::istringstream iss(line);
    std::string tok;
    iss >> tok; // "position"
    if (!(iss >> tok)) return;

    if (tok == "startpos") {
        board_.load_fen(Board::START_FEN);
        iss >> tok;
    } else if (tok == "fen") {
        std::string fen;
        while (iss >> tok && tok != "moves") {
            if (!fen.empty()) fen.push_back(' ');
            fen += tok;
        }
        board_.load_fen(fen);
    }

    if (tok == "moves") {
        while (iss >> tok) {
            Move legal[MAX_MOVES];
            int cnt = MoveGen::generate_legal(board_, legal);
            for (int i = 0; i < cnt; i++) {
                if (move_to_uci(legal[i]) == tok) {
                    board_.make_move(legal[i]);
                    if (board_.halfMoveClock == 0 && board_.historyPly > 1024) {
                        board_.historyPly = 0;
                    }
                    break;
                }
            }
        }
    }
}

void Uci::run_bench() {
    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 6",
        "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPPQ1PPP/R3K2R w KQ - 0 9",
        "4rrk1/1pp1qppp/p1np4/3n1b2/2BP4/2N2N2/PP2QPPP/R3R1K1 w - - 0 14"
    };
    U64 totalNodes = 0;
    I64 totalMs = 0;
    for (const char* fen : fens) {
        Search::clear_hash();
        Board b;
        b.load_fen(fen);
        Search::Limits lim;
        lim.maxDepth = 11;
        U64 lastN = 0;
        auto t0 = std::chrono::steady_clock::now();
        Search::find_best_move(b, lim, [&](int, int, U64 n, I64, int, const std::string&) { lastN = n; });
        totalMs += std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        totalNodes += lastN;
    }
    auto ms = std::max<I64>(1, totalMs);
    U64 nps = (totalNodes * 1000ULL) / static_cast<U64>(ms);
    std::cout << "info string bench nodes " << totalNodes << " time " << ms << " ms nps " << nps << "\n" << std::flush;
}

} // namespace obsidian
