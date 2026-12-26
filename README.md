<div align="center">
  <h1>Pyrox (Chess Engine v4)</h1>
  <p><strong>A native C++20 64-bit bitboard + AVX-512/AVX2 SIMD NNUE UCI chess engine — successor to <a href="https://github.com/AnirudhRao-24/ANVYRX">ANVYRX</a>, rated ~3,578 ± 33 CCRL-scale Elo.</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Language-C%2B%2B20-00599C?style=flat-square" alt="Language" />
    <img src="https://img.shields.io/badge/Protocol-UCI-blue?style=flat-square" alt="Protocol" />
    <img src="https://img.shields.io/badge/NNUE-(16%C3%97768%E2%86%922048)%C3%972%20Pairwise%E2%86%928-purple?style=flat-square" alt="NNUE" />
    <img src="https://img.shields.io/badge/CCRL%20Scale-~3578%20Elo-brightgreen?style=flat-square" alt="Rating" />
    <img src="https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square" alt="License" />
  </p>
</div>

---

## About the Engine

**Pyrox** (**Pyrox v4.1.2**, Chess Engine v4) is the native **C++20** successor to [**ANVYRX (Chess Engine v3)**](https://github.com/AnirudhRao-24/ANVYRX) by Anirudh. Built from scratch without external chess libraries, Pyrox pairs a 64-bit bitboard & magic-slider core with a lockless 4-way cache-line Transposition Table, embedded `16 KB × 768 → 2048` Pairwise SIMD NNUE evaluation, 7-table Correction History, and SPSA-tuned selective search.

*(Note: Releases `v4.0`–`v4.1.1` were temporarily published under the name `OBSIDIAN` and renamed to **Pyrox** starting in `v4.1.2` to avoid colliding with Gabriele Lombardo's Obsidian on CCRL and TalkChess.)*

### How Pyrox Thinks

1. **64-Bit Bitboards & Magic Sliders (`src/bitboard.*`, `src/board.*`, `src/movegen.*`)**
   Uses 64-bit piece and occupancy bitboards, magic sliding attack tables, incremental Zobrist + pawn/minor/major/non-pawn keys, 32-bit packed moves, `CheckInfo` fast check detection, staged legal/pseudo-legal move generation, and verified perft (`4,865,609` nodes at depth 5).

2. **Embedded SIMD Pairwise NNUE (`src/nnue.*`, `src/embedded_nnue.S`, `pyrox.nnue`)**
   - Supports `CV3N` (`(16 KB × 768 → 2048)×2 Pairwise → 8` output buckets, `QA=255`, `QB=64`, `SCALE=400`) and `CV4N` multi-layer networks.
   - Evaluates with lazy **Finny-table** accumulator materialization, 64-byte aligned **AVX-512 / AVX2** SIMD kernels with scalar fallback, and `-DEMBED_NNUE` binary embedding so standalone release executables run with zero external files.

3. **4-Way Cache-Line TT, Staged Search & 7-Table Correction History (`src/search.*`, `src/tt.hpp`)**
   - Lockless atomic+XOR 4-way 64-byte cache-line Transposition Table with age/bound/PV replacement.
   - Staged `MovePicker` (`TT` → good captures/SEE + Capture History → killers → countermove → quiets via Quiet, Pawn, and 1/2/3/4/6-ply Continuation History + enemy pawn-threat awareness → bad captures).
   - 7-table Correction History (Pawn, White/Black Non-Pawn, Minor, Major, and 1/2-ply Continuation), Reverse Futility Pruning, Razoring, Null Move Pruning + verification, ProbCut, Internal Iterative Reduction, 1024-scale fractional LMR, QSearch TT probing, Singular / Double / Triple / Negative extensions + Multi-Cut, and SPSA-tuned parameters.

4. **Lazy SMP & Bullet-Safe Time Management (`src/uci.cpp`)**
   Supports multi-threaded `Threads` Lazy SMP (`1–64`), configurable `Hash` (`1–4096 MB`), and `Move Overhead` (`0–5000 ms`) with dedicated sudden-death (`inc == 0`) reserve management to prevent low-clock flagging in `1+0` / `4+0` bullet.

---

## Verified Strength & Testing

- **Anchored CCRL-Scale Strength:**
  - `v4.0`: **`3,561.7 ± 35.1` CCRL-scale Ordo** across **850 games** (`8s + 0.08s`, 1 thread) against `Koivisto 8.0/9.0` and `Berserk 11.1/12/13`.
  - `v4.1`: **`3,578.3 ± 32.5` CCRL-scale Elo** (TT `EVAL_NONE` sentinel fix + LMR shallower re-search + history cutoff bonus).
- **Sudden-Death Time Control Fix (`v4.1.1` / `v4.1.2` vs `v4.1`):**
  - `4+0` sudden-death (400 games, `UHO_2024_8mvs_+085_+094.epd`, 1T, `32 MB` Hash): **`330.0 / 400` (`82.50%`)**, **`+269.37 ± 34.38` Elo** (`100.00%` LOS), **`0` vs `254` timeouts**.
  - `2+0.02` increment parity (200 games, 1T, `32 MB` Hash): **`103.5 / 200` (`51.75%`)**, **`+12.17 ± 30.28` Elo**, `0` timeouts.

---

## Easy Setup (Windows, macOS & Linux)

Standalone binaries on [**Releases**](../../releases) already embed `pyrox.nnue` directly—no compiler, runtime, or separate weight file is required.

1. **Download** the binary for your OS from [**Releases**](../../releases):
   - **Windows (AVX2, recommended):** `pyrox-windows-x64.exe`
   - **Windows (AVX-512):** `pyrox-windows-x64-avx512.exe`
   - **Linux (x64 AVX2 / AVX-512):** `pyrox-linux-x64` / `pyrox-linux-x64-avx512`
   - **macOS (Apple Silicon):** `pyrox-macos-arm64`
2. **Add to any UCI GUI or match runner** (**CuteChess**, **En Croissant**, **Arena**, **BanksiaGUI**, **fastchess**):
   - Add the downloaded executable as a UCI engine and start playing.

---

## Supported UCI Options

| Option | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `Hash` | spin (`1–4096` MB) | `64` | Lockless 4-way cluster TT size |
| `Threads` | spin (`1–64`) | `1` | Lazy SMP search threads |
| `EvalFile` | string | `pyrox.nnue` | Optional external `CV3N`/`CV4N` weights override |
| `UseNNUE` | check | `true` | Toggle NNUE vs. classical evaluation fallback |
| `Move Overhead` | spin (`0–5000` ms) | `50` | Safety buffer subtracted from clock per move |
| `Clear Hash` | button | — | Clear transposition table & search state |

---

## Building from Source

### Windows (`build.ps1` / w64devkit / MSYS2)
```powershell
.\build.ps1 -RunBench
```

### Linux / macOS / Make
```bash
make -j
./pyrox bench
```

---

## Project Structure

```text
src/
 ├── main.cpp              # Entry point & CLI bench invocation
 ├── uci.cpp / uci.hpp     # UCI loop, options & time management
 ├── board.cpp / board.hpp # 64-bit bitboard state, incremental keys & repetition
 ├── bitboard.cpp / .hpp   # Magic sliding tables & attack masks
 ├── movegen.cpp / .hpp    # Legal & staged pseudo-legal move generation
 ├── tt.hpp                # Lockless 4-way cache-line transposition table
 ├── nnue.cpp / nnue.hpp   # SIMD AVX-512/AVX2 Pairwise NNUE + Finny tables
 ├── embedded_nnue.S       # Embeds pyrox.nnue into standalone release binaries
 ├── eval.hpp              # Classical fallback evaluator
 ├── search.cpp / .hpp     # Lazy SMP, MovePicker, 7-table CorrHist, LMR & extensions
 └── types.hpp             # Core piece, square & packed move types
pyrox.nnue                 # Trained CV3N HL=2048 Pairwise NNUE network
```

---

## License

Licensed under the [MIT License](LICENSE).
