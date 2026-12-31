#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

/* Two-income block Thomas solve, income-major RHS and output. */
static int solve(size_t n, const double (*restrict block)[8], const double *restrict rhs,
                 double *restrict out, double (*restrict work)[6]) {
    double a=0, b=0, c=0, d=0, x=0, y=0;
    for (size_t i=0; i<n; i++) {
        const double *v=block[i];
        double p=v[0], q=v[2], r=v[3], s=v[1], h=rhs[i], k=rhs[i+n];
        if (v[4]!=0 || v[5]!=0) {
            p-=v[4]*a; q+=v[4]*b;
            r+=v[5]*c; s-=v[5]*d;
            h+=v[4]*x; k+=v[5]*y;
        }
        double det=p*s-q*r;
        if (!(det>0) || !isfinite(det)) return 1;
        double inv=1.0/det;
        a=s*v[6]*inv; b=q*v[7]*inv;
        c=r*v[6]*inv; d=p*v[7]*inv;
        x=(s*h+q*k)*inv; y=(r*h+p*k)*inv;
        work[i][0]=a; work[i][1]=b; work[i][2]=c;
        work[i][3]=d; work[i][4]=x; work[i][5]=y;
    }
    x=y=0;
    for (size_t i=n; i-->0;) {
        const double *w=work[i];
        double lo=w[4]+w[0]*x+w[1]*y, hi=w[5]+w[2]*x+w[3]*y;
        out[i]=x=lo;
        out[i+n]=y=hi;
    }
    return !isfinite(x) || !isfinite(y);
}

int main(int argc, char **argv) {
    if (argc!=3) return 1;
    size_t n=strtoul(argv[1],NULL,10), steps=strtoul(argv[2],NULL,10);
    if (n<2 || steps<1 || n>SIZE_MAX/sizeof(double[8])/steps) return 1;
    double (*block)[8]=malloc(n*steps*sizeof(*block));
    double (*work)[6]=malloc(n*sizeof(*work));
    double *initial=malloc(2*n*sizeof(double)), *mass=malloc(2*n*steps*sizeof(double));
    FILE *f=fopen("target/blocks.bin","rb");
    if (!f || !initial || !work || !block || !mass ||
        fread(initial,sizeof(double),2*n,f)!=2*n ||
        fread(block,sizeof(*block),n*steps,f)!=n*steps || fgetc(f)!=EOF) return 1;
    fclose(f);
    for (int trial=0; trial<10; trial++) {
        const double *rhs=initial;
        uint64_t start=now();
        for (size_t t=0; t<steps; t++) {
            double *out=mass+2*n*t;
            if (solve(n,block+n*t,rhs,out,work)) return 1;
            rhs=out;
        }
        uint64_t elapsed=now()-start;
        double checksum=0;
        for (size_t i=0; i<2*n*steps; i++)
            checksum+=mass[i]*(i%(2*n)+1)/(2*n);
        if (trial) printf("%llu %.17g\n",(unsigned long long)elapsed,checksum);
    }
    f=fopen("target/clang.bin","wb");
    if (!f || fwrite(mass,sizeof(double),2*n*steps,f)!=2*n*steps) return 1;
    free(block); free(work); free(initial); free(mass);
    return fclose(f);
}
