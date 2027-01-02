#include "dflash2_draft.h"
#include <cstdio>
#include <vector>
#include <string>
#include <cmath>
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: probe <gguf> <feat.bin> <emb.bin> <T> <B> <out.bin> [hyd.bin]\n"); return 1; }
    std::string gguf = argv[1], featp = argv[2], embp = argv[3], outp = argv[6], hydp = argc > 7 ? argv[7] : "";
    int T = atoi(argv[4]), B = atoi(argv[5]);
    DFlash2Draft d; std::string err;
    if (!d.load(gguf, err)) { fprintf(stderr, "load fail: %s\n", err.c_str()); return 1; }
    std::vector<float> feat((size_t)T * 5 * d.hidden_dim), emb((size_t)B * d.hidden_dim), hid((size_t)B * d.hidden_dim);
    FILE* f = fopen(featp.c_str(), "rb"); if (!f) return 2; if (fread(feat.data(), 4, feat.size(), f) != feat.size()) return 2; fclose(f);
    f = fopen(embp.c_str(), "rb"); if (!f) return 3; if (fread(emb.data(), 4, emb.size(), f) != emb.size()) return 3; fclose(f);
    std::vector<int> pos(B); for (int i = 0; i < B; ++i) pos[i] = T + i;
    d.forward(feat.data(), T, emb.data(), B, pos.data(), hid.data());
    FILE* o = fopen(outp.c_str(), "wb"); fwrite(hid.data(), 4, hid.size(), o); fclose(o);
    double maxerr = 0, mean = 0;
    std::vector<float> ref((size_t)B * d.hidden_dim);
    if (!hydp.empty()) {
        FILE* r = fopen(hydp.c_str(), "rb"); if (r) {
            if (fread(ref.data(), 4, ref.size(), r) == ref.size()) {
                for (size_t i = 0; i < ref.size(); ++i) { double e = fabs((double)hid[i] - ref[i]); if (e > maxerr) maxerr = e; mean += e; }
                mean /= ref.size();
                printf("max_abs_err=%.6e mean_abs_err=%.6e finite=%d\n", maxerr, mean, (int)std::isfinite(hid[0]));
            }
            fclose(r);
        }
    }
    printf("hidden_shape=%d x %d first=%.6f\n", B, d.hidden_dim, hid[0]);
    return 0;
}
