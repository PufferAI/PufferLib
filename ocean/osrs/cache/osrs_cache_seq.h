#ifndef OSRS_CACHE_SEQ_H
#define OSRS_CACHE_SEQ_H

#include "osrs_cache_maya.h"

/* Skeletons (index 1) decoded once and shared by every seq baked against the set, by skeleton id. */
typedef struct {
    Skeleton* by_id;
    uint8_t* used;
    int limit;
} SkeletonSet;

static SkeletonSet skeleton_set_create(OsrsCache* cache) {
    SkeletonSet s = {.limit = cache_index(cache, CACHE_INDEX_BASES)->id_limit};
    s.by_id = calloc((size_t)s.limit, sizeof(Skeleton));
    s.used = calloc((size_t)s.limit, 1);
    return s;
}

static const Skeleton* skeleton_set_get(SkeletonSet* s, OsrsCache* cache, int id) {
    assert(id >= 0 && id < s->limit);
    if (!s->used[id]) {
        CacheFile sk = cache_read_file(cache, CACHE_INDEX_BASES, id, 0);
        assert(sk.data);
        s->by_id[id] = skeleton_decode(&sk);
        free(sk.data);
        s->used[id] = 1;
    }
    return &s->by_id[id];
}

static inline void skeleton_set_free(SkeletonSet* s) {
    for (int id = 0; id < s->limit; id++)
        for (int k = 0; s->used[id] && k < s->by_id[id].count; k++) free(s->by_id[id].labels[k]);
    free(s->by_id), free(s->used);
    *s = (SkeletonSet){0};
}

/* One seq baked for playback. def.frame_count frames: a frame seq's skeleton transforms (frames, delays def.delays), or a Maya keyframe
   seq's bind model posed at each keyframe maya_start..maya_end-1 (maya: frame_count x vertex_count x 3, scaled by the NPC's width and
   height scale; the client plays one keyframe per client cycle). */
typedef struct {
    SeqDef def;
    Frame* frames;
    int16_t* maya;
    int vertex_count;
} BakedSeq;

/** Decodes seq and bakes its frames. bind (with its NPC width_scale, height_scale) is the model a Maya seq poses (none: it bakes no frames);
    a frame seq ignores it. */
static BakedSeq seq_bake(OsrsCache* cache, const CacheGroup* seq_files, int seq, SkeletonSet* skeletons, const Model* bind, int width_scale,
                         int height_scale) {
    const CacheFile* file = cache_group_file(seq_files, seq);
    assert(file);
    BakedSeq out = {.def = seq_decode(file)};
    SeqDef* d = &out.def;
    if (d->maya >= 0) {
        assert(d->maya_end > d->maya_start);
        d->interleave_count = 0;
        d->frame_count = bind ? d->maya_end - d->maya_start : 0;
        if (!bind) return out;
        out.vertex_count = bind->vertex_count;
        out.maya = malloc(sizeof(int16_t) * (size_t)out.vertex_count * 3 * (size_t)d->frame_count);
        MayaAnimation anim = maya_animation_decode(cache, d->maya);
        for (int k = 0; k < d->frame_count; k++) {
            int16_t* f = out.maya + (size_t)k * (size_t)out.vertex_count * 3;
            maya_bake_frame(&anim, bind, d->maya_start + k, f);
            maya_apply_npc_scale(f, out.vertex_count, width_scale, height_scale);
        }
        maya_animation_free(&anim);
        return out;
    }
    out.frames = calloc((size_t)d->frame_count + 1, sizeof(Frame));
    CacheGroup group = {0};
    int group_id = -1;
    for (int k = 0; k < d->frame_count; k++) {
        int gid = d->frames[k] >> 16;
        if (gid != group_id) {
            cache_group_free(&group);
            group = cache_read_group(cache, CACHE_INDEX_ANIMS, gid);
            group_id = gid;
        }
        const CacheFile* raw = cache_group_file(&group, d->frames[k] & 0xFFFF);
        assert(raw);
        out.frames[k] = frame_decode(raw, skeleton_set_get(skeletons, cache, raw->data[0] << 8 | raw->data[1]));
    }
    cache_group_free(&group);
    return out;
}

static void baked_seq_free(BakedSeq* b) {
    free(b->def.delays), free(b->def.frames), free(b->frames), free(b->maya);
    *b = (BakedSeq){0};
}

#endif
