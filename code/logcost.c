/* Optional: log(1+exp(-x)) in place for single precision, used by e38.py if it has been compiled; without it e38.py does the same in numpy, about four times slower.
   gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC logcost.c -o logcost.so -lmvec -lm */
#include <math.h>
void logcost(float *x, long n) {
    #pragma omp parallel for simd schedule(static)
    for (long i = 0; i < n; i++) { float a = x[i], y = expf(a < -30.f ? 30.f : -a); x[i] = a < -30.f ? -a : log1pf(y); }
}
