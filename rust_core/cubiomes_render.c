// cubiomes_render.c - True-sample coordinate-rotation biome renderer and
//                     getBiomeAt(scale=1) benchmark built on cubiomes.
//
// Build (from repo root, or via ./scripts/prepare_data.sh):
//   gcc -O3 -march=native -fopenmp -I vendor/cubiomes \
//       rust_core/cubiomes_render.c $(ls vendor/cubiomes/*.c | grep -v tests.c) \
//       -o rust_core/cubiomes_render -lm
//
// Usage:
//   cubiomes_render sample <mc_ver|NEWEST> <seed> <cx> <cz> <angle_deg> \
//                          <scale> <mirror> <out_w> <out_h> <out_ids.bin>
//   cubiomes_render batch  <mc_ver|NEWEST> <seed> <out_w> <out_h>
//                          (reads "cx cz angle_deg scale mirror" lines from stdin,
//                           writes out_w*out_h uint8 biome IDs per frame to stdout)
//   cubiomes_render bench  <mc_ver|NEWEST> <seed> <n_frames> <out_w> <out_h>

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "generator.h"
#include "util.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void sample_rotated_grid(const Generator *g,
                                double cx,
                                double cz,
                                double angle_deg,
                                double scale,
                                int mirror,
                                int out_w,
                                int out_h,
                                unsigned char *out_ids) {
    double rad = angle_deg * (M_PI / 180.0);
    double ca = cos(rad);
    double sa = sin(rad);

    double half_x = (out_w - 1) * 0.5;
    double half_z = (out_h - 1) * 0.5;

    #pragma omp parallel for schedule(static)
    for (int v = 0; v < out_h; ++v) {
        double dv = (v - half_z) * scale;
        unsigned char *row = out_ids + (size_t)v * (size_t)out_w;

        for (int u = 0; u < out_w; ++u) {
            double du = (u - half_x) * scale;
            if (mirror) {
                du = -du;
            }

            int wx = (int)llround(cx + ca * du - sa * dv);
            int wz = (int)llround(cz + sa * du + ca * dv);

            /* scale = 1 includes Minecraft's block-level biome border jitter; y = 60 is sea level. */
            int id = getBiomeAt(g, 1, wx, 60, wz);
            row[u] = (unsigned char)(id < 0 ? 0 : id);
        }
    }
}

static int run_sample(char **argv) {
    int mc = (strcmp(argv[2], "NEWEST") == 0) ? MC_NEWEST : str2mc(argv[2]);
    if (mc < 0) {
        fprintf(stderr, "error: unrecognized Minecraft version '%s'\n", argv[2]);
        return 1;
    }

    uint64_t seed = (uint64_t)strtoll(argv[3], NULL, 10);
    double cx = atof(argv[4]);
    double cz = atof(argv[5]);
    double angle_deg = atof(argv[6]);
    double scale = atof(argv[7]);
    int mirror = atoi(argv[8]);
    int out_w = atoi(argv[9]);
    int out_h = atoi(argv[10]);

    Generator g;
    setupGenerator(&g, mc, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    size_t n = (size_t)out_w * (size_t)out_h;
    unsigned char *buf = (unsigned char *)malloc(n);
    if (!buf) {
        fprintf(stderr, "error: failed to allocate output buffer\n");
        return 2;
    }

    sample_rotated_grid(&g, cx, cz, angle_deg, scale, mirror, out_w, out_h, buf);

    FILE *f = fopen(argv[11], "wb");
    if (!f) {
        fprintf(stderr, "error: failed to open %s for writing\n", argv[11]);
        free(buf);
        return 1;
    }

    fwrite(buf, 1, n, f);
    fclose(f);
    free(buf);
    return 0;
}

static int run_bench(char **argv) {
    int mc = (strcmp(argv[2], "NEWEST") == 0) ? MC_NEWEST : str2mc(argv[2]);
    if (mc < 0) {
        fprintf(stderr, "error: unrecognized Minecraft version '%s'\n", argv[2]);
        return 1;
    }

    uint64_t seed = (uint64_t)strtoll(argv[3], NULL, 10);
    int n_frames = atoi(argv[4]);
    int out_w = atoi(argv[5]);
    int out_h = atoi(argv[6]);

    Generator g;
    setupGenerator(&g, mc, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    unsigned char *buf = (unsigned char *)malloc((size_t)out_w * (size_t)out_h);
    if (!buf) {
        fprintf(stderr, "error: failed to allocate output buffer\n");
        return 2;
    }

    double t0 = omp_get_wtime();
    for (int i = 0; i < n_frames; ++i) {
        sample_rotated_grid(&g, i * 17.0, i * 23.0, i * 5.0, 4.0, 0, out_w, out_h, buf);
    }
    double dt = omp_get_wtime() - t0;

    double ms_per_frame = (dt / (double)n_frames) * 1e3;
    printf("getBiomeAt(scale=1) %dx%d (%d threads, %d frames): %.2f ms/frame -> 6572 frames = %.1f s\n",
           out_w, out_h, omp_get_max_threads(), n_frames, ms_per_frame,
           (ms_per_frame * 6572.0) / 1e3);

    free(buf);
    return 0;
}

static int run_batch(char **argv) {
    int mc = (strcmp(argv[2], "NEWEST") == 0) ? MC_NEWEST : str2mc(argv[2]);
    if (mc < 0) {
        fprintf(stderr, "error: unrecognized Minecraft version '%s'\n", argv[2]);
        return 1;
    }

    uint64_t seed = (uint64_t)strtoll(argv[3], NULL, 10);
    int out_w = atoi(argv[4]);
    int out_h = atoi(argv[5]);

    Generator g;
    setupGenerator(&g, mc, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    size_t n = (size_t)out_w * (size_t)out_h;
    unsigned char *buf = (unsigned char *)malloc(n);
    if (!buf) {
        fprintf(stderr, "error: failed to allocate output buffer\n");
        return 2;
    }

    double cx, cz, angle_deg, scale;
    int mirror;
    while (scanf("%lf %lf %lf %lf %d", &cx, &cz, &angle_deg, &scale, &mirror) == 5) {
        sample_rotated_grid(&g, cx, cz, angle_deg, scale, mirror, out_w, out_h, buf);
        if (fwrite(buf, 1, n, stdout) != n) {
            break;
        }
        fflush(stdout);
    }

    fflush(stdout);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s sample|batch|bench ...\n", argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "sample") == 0 && argc >= 12) {
        return run_sample(argv);
    }

    if (strcmp(argv[1], "batch") == 0 && argc >= 6) {
        return run_batch(argv);
    }

    if (strcmp(argv[1], "bench") == 0 && argc >= 7) {
        return run_bench(argv);
    }

    fprintf(stderr, "error: invalid arguments for subcommand '%s'\n", argv[1]);
    return 1;
}
