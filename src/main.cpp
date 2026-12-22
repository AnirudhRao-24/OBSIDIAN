#include "search.hpp"
#include "uci.hpp"
#include <string>

int main(int argc, char** argv) {
    std::string exePath = (argc > 0 && argv[0]) ? argv[0] : "";
    obsidian::Uci uci(exePath);

    bool benchMode = false;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "bench") {
            benchMode = true;
            continue;
        }
        size_t eq = arg.find('=');
        if (eq != std::string::npos && eq > 0) {
            try {
                std::string k = arg.substr(0, eq);
                for (char& c : k) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                int v = std::stoi(arg.substr(eq + 1));
                obsidian::Search::set_tune_param(k, v);
            } catch (...) {}
        }
    }

    if (benchMode) {
        uci.run_bench();
        return 0;
    }
    uci.loop();
    return 0;
}
