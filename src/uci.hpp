#pragma once

#include "board.hpp"
#include <string>

namespace obsidian {

class Uci {
public:
    explicit Uci(const std::string& exePath = "");
    void loop();
    void run_bench();

private:
    std::string exeDir_;
    Board board_;
    int moveOverheadMs_ = 50;

    void handle_setoption(const std::string& line);
    void handle_position(const std::string& line);
};

} // namespace obsidian
