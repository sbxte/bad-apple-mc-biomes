/*
 * genmap.c - Vanilla Minecraft biome-ID grid generator built on cubiomes.
 *
 * Usage:
 *   genmap version
 *   genmap colors <out.bin>
 *   genmap tables <out.bin>
 *   genmap <mc_version|NEWEST> <seed> <x0> <z0> <sx> <sz> <scale> <y> <out.bin>
 *
 * Coordinates (x0, z0, sx, sz) are in cells of the requested horizontal scale.
 * Vertical coordinate y is in 1:4 units for all scales >= 4 (sea level: y = 15).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "generator.h"
#include "util.h"

static int dump_colors(const char *out_path) {
    unsigned char colors[256][3];
    initBiomeColors(colors);

    FILE *f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "error: failed to open %s for writing\n", out_path);
        return 1;
    }

    fwrite(colors, 1, sizeof(colors), f);
    fclose(f);
    return 0;
}

static int dump_tables(const char *out_path) {
    unsigned char tables[256][5];
    memset(tables, 0, sizeof(tables));

    for (int id = 0; id < 256; ++id) {
        tables[id][0] = (unsigned char)isOceanic(id);
        tables[id][1] = (unsigned char)isDeepOcean(id);
        tables[id][2] = (unsigned char)isSnowy(id);
        tables[id][3] = (unsigned char)isMesa(id);

        int cat = getCategory(MC_NEWEST, id);
        tables[id][4] = (cat < 0 || cat > 255) ? 255 : (unsigned char)cat;
    }

    FILE *f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "error: failed to open %s for writing\n", out_path);
        return 1;
    }

    fwrite(tables, 1, sizeof(tables), f);
    fclose(f);
    return 0;
}

static int generate_region(char **argv) {
    int mc = (strcmp(argv[1], "NEWEST") == 0) ? MC_NEWEST : str2mc(argv[1]);
    if (mc < 0) {
        fprintf(stderr, "error: unrecognized Minecraft version '%s'\n", argv[1]);
        return 1;
    }

    uint64_t seed = (uint64_t)strtoll(argv[2], NULL, 10);

    Range r;
    r.x = atoi(argv[3]);
    r.z = atoi(argv[4]);
    r.sx = atoi(argv[5]);
    r.sz = atoi(argv[6]);
    r.scale = atoi(argv[7]);
    r.y = atoi(argv[8]);
    r.sy = 1;

    Generator g;
    setupGenerator(&g, mc, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    int *cache = allocCache(&g, r);
    if (!cache) {
        fprintf(stderr, "error: failed to allocate cubiomes cache\n");
        return 2;
    }

    if (genBiomes(&g, cache, r) != 0) {
        fprintf(stderr, "error: genBiomes failed\n");
        free(cache);
        return 2;
    }

    size_t n = (size_t)r.sx * (size_t)r.sz;
    unsigned char *out = (unsigned char *)malloc(n);
    if (!out) {
        fprintf(stderr, "error: failed to allocate output buffer\n");
        free(cache);
        return 2;
    }

    for (size_t i = 0; i < n; ++i) {
        out[i] = (unsigned char)cache[i];
    }

    FILE *f = fopen(argv[9], "wb");
    if (!f) {
        fprintf(stderr, "error: failed to open %s for writing\n", argv[9]);
        free(out);
        free(cache);
        return 1;
    }

    fwrite(out, 1, n, f);
    fclose(f);

    free(out);
    free(cache);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "version") == 0) {
        printf("%s\n", mc2str(MC_NEWEST));
        return 0;
    }

    if (argc == 3 && strcmp(argv[1], "colors") == 0) {
        return dump_colors(argv[2]);
    }

    if (argc == 3 && strcmp(argv[1], "tables") == 0) {
        return dump_tables(argv[2]);
    }

    if (argc < 10) {
        fprintf(stderr,
                "usage:\n"
                "  %s version\n"
                "  %s colors <out.bin>\n"
                "  %s tables <out.bin>\n"
                "  %s <mc_ver|NEWEST> <seed> <x0> <z0> <sx> <sz> <scale> <y> <out.bin>\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    return generate_region(argv);
}
