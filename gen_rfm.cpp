#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long n = (argc > 1) ? atol(argv[1]) : 1200000;
    std::mt19937 rng(42);

    // 5 segmen pelanggan: (frekuensi/thn, total belanja juta Rp/thn)
    const double mf[5] = {  2.0,  6.5, 15.0, 26.0, 22.0 };
    const double sf[5] = {  0.8,  1.6,  2.5,  3.0,  3.5 };
    const double mm[5] = {  0.4,  2.2,  6.0,  4.5, 16.5 };
    const double sm[5] = {  0.2,  0.6,  1.2,  1.0,  2.5 };

    std::uniform_int_distribution<int> pickSeg(0, 4);
    std::uniform_real_distribution<double> pickReg(0.0, 1.0);
    std::normal_distribution<double> z(0.0, 1.0);

    FILE* fb = fopen("barat.csv", "w");
    FILE* ft = fopen("tengah.csv", "w");
    FILE* fe = fopen("timur.csv", "w");
    if (!fb || !ft || !fe) {
        fprintf(stderr, "Gagal membuat file output CSV\n");
        return 1;
    }

    long cb = 0, ct = 0, ce = 0;
    for (long i = 1; i <= n; i++) {
        int s = pickSeg(rng);
        double freq  = std::max(0.5,  mf[s] + sf[s] * z(rng));
        double spend = std::max(0.05, mm[s] + sm[s] * z(rng));

        double r = pickReg(rng);
        if (r < 0.50)      { fprintf(fb, "%ld,BARAT,%.2f,%.4f\n", i, freq, spend); cb++; }
        else if (r < 0.75) { fprintf(ft, "%ld,TENGAH,%.2f,%.4f\n", i, freq, spend); ct++; }
        else               { fprintf(fe, "%ld,TIMUR,%.2f,%.4f\n", i, freq, spend); ce++; }
    }
    fclose(fb); fclose(ft); fclose(fe);
    printf("Selesai! Total=%ld | BARAT=%ld, TENGAH=%ld, TIMUR=%ld\n", n, cb, ct, ce);
    return 0;
}
