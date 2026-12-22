#pragma once

#include "board.hpp"
#include "types.hpp"
#include <array>
#include <cstddef>
#include <new>
#include <string>
#include <vector>

namespace obsidian {

namespace Nnue {

template <typename T>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64)));
    }
    void deallocate(T* p, std::size_t) noexcept {
        ::operator delete(p, std::align_val_t(64));
    }
    template <typename U>
    bool operator==(const AlignedAllocator<U>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U>&) const noexcept { return false; }
};

template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T>>;

constexpr int KB = 16;
constexpr int OB = 8;
constexpr int INPUT_SIZE = KB * 768; // 12288
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;
constexpr I64 PAIRWISE_DENOM = static_cast<I64>(QA) * QA * QB; // 4,161,600
constexpr int L2 = 16;
constexpr int L3 = 32;

extern int HL;
extern bool Loaded;
extern std::string LoadedName;
extern int NetVersion;

bool init_default(const std::string& exeDir = "");
bool load_from_file(const std::string& path);

int feature_index(int persp, int bucketHmCode, int piece, int sq);
int bucket_hm_code(const Board& board, int persp);
int evaluate_direct(const Board& board);

struct DirtyOp {
    int piece[4];
    int sq[4];
    bool add[4];
    int count = 0;
};

class State {
public:
    State() = default;

    void reset(const Board& board);
    void push_move(const Board& board, Move m, int nextPly);
    void push_null(int nextPly);
    int evaluate(const Board& board, int ply);

private:
    static constexpr int STATE_MAX_PLY = MAX_PLY + 10;

    AlignedVec<I16> accStorage_; // STATE_MAX_PLY * 2 * hl
    std::array<std::array<I16*, 2>, STATE_MAX_PLY> acc_{};
    std::array<std::array<bool, 2>, STATE_MAX_PLY> valid_{};
    std::array<std::array<int, 2>, STATE_MAX_PLY> bHmCode_{};
    std::array<DirtyOp, STATE_MAX_PLY> dirty_{};

    // Finny tables: [persp][bucket][hmBit]
    AlignedVec<I16> finnyStorage_; // 2 * KB * 2 * hl
    std::array<std::array<std::array<std::array<U64, 12>, 2>, KB>, 2> finnyBB_{};

    AlignedVec<I16> cv4nXBuf_;
    std::array<float, L3> cv4nScratch_{};
    std::array<float, L2> cv4nL2h_{};
    int allocHl_ = 0;

    void ensure_alloc();
    I16* pool_ptr(int ply, int persp) {
        return accStorage_.data() + ((ply * 2 + persp) * allocHl_);
    }
    I16* finny_ptr(int persp, int bucket, int hmBit) {
        return finnyStorage_.data() + (((persp * KB + bucket) * 2 + hmBit) * allocHl_);
    }
    void materialize(const Board& board, int ply, int persp);
    void refresh_from_finny(const Board& board, int ply, int persp, int targetBhm);
};

} // namespace Nnue

} // namespace obsidian
