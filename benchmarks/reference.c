#include <stdio.h>
#include <time.h>
#include <stdint.h>
enum { N = 8192, H = N/2 };
static double stay[N], left[N], right[N], cross[N], a[N+2], b[N+2];

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static void step(const double *restrict x, double *restrict y) {
    for (int base = 0; base < N; base += H) {
        for (int j = 0; j < H; ++j) {
            int i = base+j;
            y[i+1] = stay[i]*x[i+1] + left[i]*x[i] + right[i]*x[i+2] +
                     cross[i]*x[H-base+j+1];
        }
    }
}
int main(void) {
    FILE *f = fopen("target/stencil.bin","rb");
    if (!f || fread(stay,sizeof(double),N,f)!=N || fread(left,sizeof(double),N,f)!=N ||
        fread(right,sizeof(double),N,f)!=N || fread(cross,sizeof(double),N,f)!=N)
        return 1;
    fclose(f);
    for (int trial=0; trial<10; ++trial) {
        double *x=a, *y=b;
        for (int i=1; i<=N; ++i) x[i]=1.0/N;
        uint64_t start=now();
        for (int t=0; t<1000; ++t) {
            step(x,y);
            double *swap=x; x=y; y=swap;
        }
        uint64_t elapsed=now()-start;
        unsigned long long checksum=0;
        for (int i=1; i<=N; ++i) checksum+=i*(uint64_t)(x[i]*1e12+0.5);
        if (trial) printf("%llu %llu\n",(unsigned long long)elapsed,checksum);
    }
    f = fopen("target/clang.bin","wb");
    if (!f || fwrite(a+1,sizeof(double),N,f)!=N) return 1;
    return fclose(f);
}
