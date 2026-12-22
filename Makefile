CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -march=native -pthread -Wall -Wextra
LDFLAGS  ?= -pthread -static

SRCS = src/main.cpp src/bitboard.cpp src/board.cpp src/movegen.cpp src/nnue.cpp src/search.cpp src/uci.cpp

ifeq ($(OS),Windows_NT)
EXE ?= obsidian.exe
else
EXE ?= obsidian
endif

all: $(EXE)

$(EXE): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(EXE) $(LDFLAGS)

avx2: $(SRCS)
	$(CXX) -O3 -std=c++20 -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -pthread -Wall -Wextra $(SRCS) -o $(EXE) $(LDFLAGS)

bench: $(EXE)
	./$(EXE) bench

clean:
	rm -f $(EXE)

.PHONY: all avx2 bench clean
