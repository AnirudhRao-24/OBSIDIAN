# Pyrox v4.1.2

A native **C++20** 64-bit bitboard + AVX-512/AVX2 SIMD NNUE UCI chess engine (successor to **ANVYRX**; earlier v4.0–v4.1.1 releases were previously tagged under `OBSIDIAN` and renamed to **Pyrox** to avoid colliding with Gabriele Lombardo's *Obsidian*).

---

## Architecture Highlights

- **64-bit Bitboard & Magic Sliders Core (`src/bitboard.*`, `src/board.*`, `src/movegen.*`)**: Incremental Zobrist, pawn, minor, major, and non-pawn hashes; 32-bit packed moves; `CheckInfo` fast check detection; legal & pseudo-legal capture/quiet generators (including quiet underpromotions); verified perft (`4,865,609` at d5) and incremental unmake parity.
- **Native SIMD Pairwise NNUE (`src/nnue.*`, `pyrox.nnue`)**: Supports `CV3N` (`16 KB x 768 -> HL` Pairwise -> `8` output buckets, `QA=255`, `QB=64`, `SCALE=400`, trained `HL=2048` network) and `CV4N` multi-layer networks, with lazy Finny-table accumulator materialization, 64-byte aligned AVX-512 (`-march=native`) / AVX2 SIMD kernels, embedded NNUE support (`-DEMBED_NNUE`), and scalar fallback.
- **Selective Search & Lazy SMP (`src/search.*`, `src/tt.hpp`)**:
  - 4-way 64-byte cache-line lockless atomic+XOR Transposition Table with age/bound/PV replacement
  - Staged `MovePicker` (TT -> good captures/SEE + Capture History -> killers -> countermove -> quiets via Quiet, Pawn, and 1/2/3/4/6-ply Continuation History + enemy pawn-threat awareness -> bad captures)
  - 7-table Correction History (Pawn, White/Black Non-Pawn, Minor, Major, and 1/2-ply Continuation)
  - Reverse Futility Pruning, Razoring, Null Move Pruning + verification, ProbCut, Internal Iterative Reduction, LMR (1024-scale fractional table + threat & `capHist`-scaled capture reductions), QSearch TT probing, Singular / Double / Triple / Negative extensions + Multi-Cut, and SPSA-tuned parameters
  - Multi-threaded `Threads` Lazy SMP (`1–64`), `Hash` (`1–4096 MB`), and sudden-death-safe `Move Overhead` time management
  - **Benchmarked Strength**: **`3578.3 ± 32.5` CCRL-scale Elo** (`v4.1` baseline) plus verified `4+0` sudden-death time management fix (`0 / 400` timeouts vs `254 / 400` in `v4.1`)

---

## Building

### Windows (PowerShell / w64devkit / MSYS2)
```powershell
.\build.ps1 -RunBench
```

### Linux / macOS / Make
```bash
make -j
./pyrox bench
```

Prebuilt standalone executables (with `pyrox.nnue` embedded directly inside the binary) are available on the [Releases](../../releases) page.
