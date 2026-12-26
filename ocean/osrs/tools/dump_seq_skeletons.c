/* Cache facts for gen_world_combat_anims.py: the skeleton (framebase, or keyframe skeleton) every seq animates. Seqs whose first frame
 * is missing from the cache are left out.
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/dump_seq_skeletons ocean/osrs/tools/dump_seq_skeletons.c -lz -lbz2 -lm
 *   /tmp/dump_seq_skeletons <cache_dir> > ocean/osrs/tools/combat_data/seq_skeletons.tsv */

#include <stdio.h>
#include <stdlib.h>

#include "ocean/osrs/cache/osrs_cache_anim.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <cache_dir>\n", argv[0]);
        return 1;
    }
    OsrsCache* cache = osrs_cache_open(argv[1]);
    CacheGroup seqs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_SEQ);
    printf("seq\tskeleton\n");
    for (int i = 0; i < seqs.file_count; i++) {
        SeqDef d = seq_decode(&seqs.files[i]);
        CacheFile raw = d.maya >= 0 ? cache_read_file(cache, CACHE_INDEX_MAYA, (d.maya >> 16) & 0xFFFF, d.maya & 0xFFFF)
                        : d.frame_count ? cache_read_file(cache, CACHE_INDEX_ANIMS, d.frames[0] >> 16, d.frames[0] & 0xFFFF)
                                        : (CacheFile){0};
        if (raw.data) printf("%d\t%d\n", seqs.file_ids[i], d.maya >= 0 ? raw.data[1] << 8 | raw.data[2] : raw.data[0] << 8 | raw.data[1]);
        free(raw.data);
        free(d.delays);
        free(d.frames);
    }
    return 0;
}
