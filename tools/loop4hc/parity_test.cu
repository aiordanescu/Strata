// tools/loop4hc/parity_test.cu (Strata) - Loop4-HC v3.0 bridge parity against the reference (make_parity_case.py's cases).
//
// Loads the random sidecar through strata-q4-lite's loader (LoopAdapter::load: the format checks, the per-pass folds,
// the k_proj transpose), runs every case through LoopAdapter::entry4 / mixer4 (the depth attention and combine of
// loop4hc_bridge.cuh, shared with Talus, and q4_loop.cu's low-rank kernels) and compares with the reference output:
// err = max |out - ref| / max |ref - base| (the bridge's own effect).  Exit 0 when every case is within --tol (1e-3).
// Bits: every case also runs through an adapter loaded with prefer_l4_fast(false) (the kernels as before 2026-12-08:
// depth_attn_kernel at any row count, B [hd, rank]) and the outputs must be the same bits as the default path's (the
// 1..4-row kernels of loop4hc_bridge_fast.cuh, B transposed), over all n rows and over the first 1, 2, 3 and 4 rows.
// run_parity.sh builds it twice: as is (must pass) and with -DLOOP4HC_BREAK_FOR_TEST (must fail).
#include "q4_loop.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::vector<float> read_f32(const std::string& path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
    if (!f) { std::fprintf(stderr, "parity: cannot read %zu floats from %s\n", n, path.c_str()); std::exit(2); }
    return v;
}
float* up(const std::vector<float>& v) {
    float* d = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d), v.size() * 4);
    cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: parity_test CASE_DIR [--tol 1e-3]\n"); return 2; }
    const std::string dir = argv[1];
    double tol = 1e-3;
    for (int i = 2; i + 1 < argc; ++i) if (std::string(argv[i]) == "--tol") tol = std::atof(argv[i + 1]);
    const int HD = 4 * 2048;
    std::ifstream cf(dir + "/cases.txt");
    std::string line;
    std::map<int, std::vector<std::string>> by_T;
    while (std::getline(cf, line)) if (!line.empty()) by_T[std::atoi(line.c_str())].push_back(line);
    if (by_T.empty()) { std::fprintf(stderr, "parity: no cases in %s/cases.txt\n", dir.c_str()); return 2; }
    int fails = 0, n_cases = 0, bit_runs = 0, bit_fails = 0;
    double worst = 0.0;
    {   // the loader refuses a missing, an unexpected and a wrong-shaped tensor, naming it
        std::ifstream lf(dir + "/loader_cases.txt");
        std::string file, name;
        while (lf >> file >> name) {
            strata::q4lite::LoopAdapter bad;
            std::string err;
            const bool loaded = bad.load(dir + "/" + file, "universal", 3, 2048, 4, 40, 256, 0, err);
            const bool ok = !loaded && err.find(name) != std::string::npos;
            std::printf("  loader %-32s: %s  %s\n", file.c_str(), loaded ? "LOADED" : err.c_str(), ok ? "ok" : "FAIL");
            bad.destroy();
            fails += ok ? 0 : 1;
            ++n_cases;
        }
    }
    for (const auto& kv : by_T) {
        const int T = kv.first;
        strata::q4lite::LoopAdapter la;
        std::string err;
        if (!la.load(dir + "/l4_random.safetensors", "universal", T, 2048, 4, 40, 256, 0, err)) {
            std::fprintf(stderr, "parity: load at T=%d failed: %s\n", T, err.c_str());
            return 2;
        }
        std::printf("T=%d: %s\n", T, la.summary().c_str());
        strata::q4lite::LoopAdapter lo;   // the kernels as before: the bits must be the same
        lo.prefer_l4_fast(false);
        if (!lo.load(dir + "/l4_random.safetensors", "universal", T, 2048, 4, 40, 256, 0, err)) {
            std::fprintf(stderr, "parity: load (old kernels) at T=%d failed: %s\n", T, err.c_str());
            return 2;
        }
        if (!la.l4_fast() || lo.l4_fast()) { std::fprintf(stderr, "parity: the fast path is %s / %s (want on / off)\n", la.l4_fast() ? "on" : "off", lo.l4_fast() ? "on" : "off"); return 2; }
        for (const std::string& ln : kv.second) {
            std::istringstream is(ln);
            int t_, pass, layer, n;
            std::string kind, fbase, fref;
            is >> t_ >> kind >> pass >> layer >> n >> fbase >> fref;
            const size_t cnt = static_cast<size_t>(n) * HD;
            const std::vector<float> base = read_f32(dir + "/" + fbase, cnt), ref = read_f32(dir + "/" + fref, cnt);
            std::vector<float*> prev;
            std::string fp;
            while (is >> fp) prev.push_back(up(read_f32(dir + "/" + fp, cnt)));
            float* d_base = up(base);
            // run(adapter, rows): the bridge over the first `rows` rows (rows are independent), the output on the host
            auto run = [&](strata::q4lite::LoopAdapter& A, int rows, cudaError_t& e) {
                float* d_out = up(base);   // the mixer runs in place
                if (kind == "entry") A.entry4(pass, d_base, prev.data(), d_out, rows, nullptr);
                else A.mixer4(layer, pass, d_out, prev.data(), rows, nullptr);
                cudaDeviceSynchronize();
                e = cudaGetLastError();
                std::vector<float> o(static_cast<size_t>(rows) * HD);
                cudaMemcpy(o.data(), d_out, o.size() * 4, cudaMemcpyDeviceToHost);
                cudaFree(d_out);
                return o;
            };
            cudaError_t e = cudaSuccess, e2 = cudaSuccess;
            const std::vector<float> out = run(la, n, e);
            int bits_ok = 0, bits_n = 0;
            for (int rows : {n, 1, 2, 3, 4}) {
                if (rows > n || (rows == n && bits_n > 0)) continue;
                const std::vector<float> fa = rows == n ? out : run(la, rows, e2), ol = run(lo, rows, e2);
                const bool same = e2 == cudaSuccess && std::memcmp(fa.data(), ol.data(), fa.size() * 4) == 0;
                bits_ok += same ? 1 : 0;
                ++bits_n;
            }
            bit_runs += bits_n;
            bit_fails += bits_n - bits_ok;
            double emax = 0.0, eff = 0.0, rmax = 0.0;
            bool finite = true;
            for (size_t i = 0; i < cnt; ++i) {
                finite = finite && std::isfinite(out[i]);
                emax = std::fmax(emax, std::fabs(static_cast<double>(out[i]) - ref[i]));
                eff = std::fmax(eff, std::fabs(static_cast<double>(ref[i]) - base[i]));
                rmax = std::fmax(rmax, std::fabs(static_cast<double>(ref[i])));
            }
            const double rel = eff > 0 ? emax / eff : emax;
            const bool ok = finite && rel <= tol && e == cudaSuccess && bits_ok == bits_n;
            std::printf("  %-5s T=%d pass=%d layer=%3d n=%3d: max|out-ref| %.3e, effect %.3e (|ref| %.2f) -> rel %.3e, bits = old kernels %d/%d  %s%s\n", kind.c_str(), T, pass,
                        layer, n, emax, eff, rmax, rel, bits_ok, bits_n, ok ? "ok" : "FAIL", e == cudaSuccess ? "" : cudaGetErrorString(e));
            worst = std::fmax(worst, rel);
            fails += ok ? 0 : 1;
            ++n_cases;
            cudaFree(d_base);
            for (float* p : prev) cudaFree(p);
        }
        la.destroy();
        lo.destroy();
    }
    std::printf("bits: %d of %d runs of the fast bridge path identical to the old kernels'%s\n", bit_runs - bit_fails, bit_runs, bit_fails ? " - FAILED" : "");
    std::printf("parity: %d of %d cases within %.1e (worst rel %.3e)%s\n", n_cases - fails, n_cases, tol, worst, fails ? " - FAILED" : "");
    return fails ? 1 : 0;
}
