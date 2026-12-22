#ifdef EMBED_NNUE
#if defined(__APPLE__)
    .const_data
    .globl _gEmbeddedNnueData
    .globl _gEmbeddedNnueSize
    .p2align 4
_gEmbeddedNnueData:
    .incbin "obsidian.nnue"
_gEmbeddedNnueEnd:
    .p2align 3
_gEmbeddedNnueSize:
    .quad _gEmbeddedNnueEnd - _gEmbeddedNnueData
#else
    .section .rodata
    .globl gEmbeddedNnueData
    .globl gEmbeddedNnueSize
    .p2align 4
gEmbeddedNnueData:
    .incbin "obsidian.nnue"
gEmbeddedNnueEnd:
    .p2align 3
gEmbeddedNnueSize:
    .quad gEmbeddedNnueEnd - gEmbeddedNnueData
#endif
#endif
