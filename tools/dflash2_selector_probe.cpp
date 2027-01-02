#include "dflash_selector.h"
#include <cstdio>
#include <vector>
#include <string>
int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: probe <gguf> <hidden.bin> <logits.bin> <anchor>\n"); return 1; }
    DFlash2Selector sel; std::string err;
    if (!sel.load(argv[1], err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    int B = 8; int anchor = atoi(argv[4]);
    std::vector<float> hidden((size_t)B * sel.hidden_dim), logits((size_t)B * sel.vocab);
    FILE* f = fopen(argv[2], "rb"); if (!f) return 2; size_t n = fread(hidden.data(), 4, hidden.size(), f); fclose(f);
    f = fopen(argv[3], "rb"); if (!f) return 3; size_t m = fread(logits.data(), 4, logits.size(), f); fclose(f);
    if (n != hidden.size() || m != logits.size()) { fprintf(stderr, "short read %zu %zu\n", n, m); return 4; }
    std::vector<int> path(B);
    sel.select(hidden.data(), logits.data(), B, anchor, path.data());
    printf("rank=%d vocab=%d hidden=%d path:", sel.rank, sel.vocab, sel.hidden_dim);
    for (int i = 0; i < B; ++i) printf(" %d", path[i]);
    printf("\n");
    FILE* o = fopen("E:\\qwen4_tmp\\cpp_selector_path.bin", "wb"); if (o) { fwrite(path.data(), 4, B, o); fclose(o); }
    return 0;
}
