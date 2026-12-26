#ifndef OSRS_CACHE_ITEM_H
#define OSRS_CACHE_ITEM_H

#include "osrs_cache_anim.h"

typedef enum { OBJ_STACK_NO, OBJ_STACK_YES, OBJ_STACK_NEVER } ObjStack;

typedef struct {
    int inv_model;
    int male_model[3];
    int male_offset;
    int wearpos1, wearpos2, wearpos3;
    int recolor_count;
    uint16_t recolor_from[32], recolor_to[32];
    int retexture_count;
    uint16_t retexture_from[32], retexture_to[32];
    int ambient, contrast;
    int zoom2d, xan2d, yan2d, zan2d, xoff2d, yoff2d;
    int resize_x, resize_y, resize_z;
    int count_obj[10], count_co[10];
    int note, note_template, bought, bought_template, placeholder, placeholder_template;
    ObjStack stackable;
    int members, untradeable, ge_tradeable;
    int cost, weight;
    int param_count;
    int param_key[64], param_value[64];
    char name[128];
    const char* iops[5];
    const char* ops[5];
    int category;
} ItemDef;

static inline int item_param(const ItemDef* d, int key, int fallback) {
    for (int i = 0; i < d->param_count; i++)
        if (d->param_key[i] == key) return d->param_value[i];
    return fallback;
}

static ItemDef item_decode(const CacheFile* file) {
    ItemDef d = {.inv_model = -1, .male_model = {-1, -1, -1}, .wearpos1 = -1, .wearpos2 = -1, .wearpos3 = -1,
        .zoom2d = 2000, .resize_x = 128, .resize_y = 128, .resize_z = 128, .note = -1, .note_template = -1,
        .bought = -1, .bought_template = -1, .placeholder = -1, .placeholder_template = -1, .cost = 1, .name = "null", .category = -1};
    CacheBuf b = {file->data, file->data + file->size};
    for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
        if (op == 1) d.inv_model = cache_u16(&b);
        else if (op == 2) {
            size_t n = 0;
            for (uint8_t c = cache_u8(&b); c; c = cache_u8(&b)) {
                assert(n + 1 < sizeof(d.name));
                d.name[n++] = (char)c;
            }
            d.name[n] = 0;
        } else if (op >= 35 && op < 40) d.iops[op - 35] = (const char*)b.p, cache_skip_string(&b);
        else if (op >= 30 && op < 35) d.ops[op - 30] = (const char*)b.p, cache_skip_string(&b);
        else if (op == 3 || op == 9) cache_skip_string(&b);
        else if (op == 4) d.zoom2d = cache_u16(&b);
        else if (op == 5) d.xan2d = cache_u16(&b);
        else if (op == 6) d.yan2d = cache_u16(&b);
        else if (op == 7) d.xoff2d = cache_i16(&b);
        else if (op == 8) d.yoff2d = cache_i16(&b);
        else if (op == 11) d.stackable = OBJ_STACK_YES;
        else if (op == 15) d.untradeable = 1;
        else if (op == 16) d.members = 1;
        else if (op == 65) d.ge_tradeable = 1;
        else if (op == 160) d.stackable = OBJ_STACK_NEVER;
        else if (op == 251) {}
        else if (op == 12) d.cost = (int)cache_u32(&b);
        else if (op == 13) d.wearpos1 = cache_i8(&b);
        else if (op == 14) d.wearpos2 = cache_i8(&b);
        else if (op == 23) d.male_model[0] = cache_u16(&b), d.male_offset = cache_u8(&b);
        else if (op == 24) d.male_model[1] = cache_u16(&b);
        else if (op == 25) cache_u16(&b), cache_u8(&b);
        else if (op == 26) cache_u16(&b);
        else if (op == 27) d.wearpos3 = cache_i8(&b);
        else if (op == 40) cache_pairs(&b, &d.recolor_count, d.recolor_from, d.recolor_to);
        else if (op == 41) cache_pairs(&b, &d.retexture_count, d.retexture_from, d.retexture_to);
        else if (op == 42) cache_i8(&b);
        else if (op == 43) {
            cache_u8(&b);
            for (int sub = cache_u8(&b); sub; sub = cache_u8(&b)) cache_skip_string(&b);
        } else if (op == 44) d.inv_model = (int)cache_u32(&b);
        else if (op == 45) d.male_model[0] = (int)cache_u32(&b), d.male_offset = cache_u8(&b);
        else if (op == 46) d.male_model[1] = (int)cache_u32(&b);
        else if (op == 47) d.male_model[2] = (int)cache_u32(&b);
        else if (op == 48) cache_u32(&b), cache_u8(&b);
        else if (op == 49 || op == 50 || op == 51 || op == 52 || op == 53 || op == 54) cache_u32(&b);
        else if (op == 75) d.weight = cache_i16(&b);
        else if (op == 78) d.male_model[2] = cache_u16(&b);
        else if (op == 94) d.category = cache_u16(&b);
        else if (op == 79 || op == 90 || op == 91 || op == 92 || op == 93 || op == 99) cache_u16(&b);
        else if (op == 95) d.zan2d = cache_u16(&b);
        else if (op == 97) d.note = cache_u16(&b);
        else if (op == 98) d.note_template = cache_u16(&b);
        else if (op == 139) d.bought = cache_u16(&b);
        else if (op == 140) d.bought_template = cache_u16(&b);
        else if (op == 148) d.placeholder = cache_u16(&b);
        else if (op == 149) d.placeholder_template = cache_u16(&b);
        else if (op >= 100 && op < 110) d.count_obj[op - 100] = cache_u16(&b), d.count_co[op - 100] = cache_u16(&b);
        else if (op == 110) d.resize_x = cache_u16(&b);
        else if (op == 111) d.resize_y = cache_u16(&b);
        else if (op == 112) d.resize_z = cache_u16(&b);
        else if (op == 113) d.ambient = cache_i8(&b);
        else if (op == 114) d.contrast = cache_i8(&b);
        else if (op == 115) cache_u8(&b);
        else if (op == 161) cache_skip(&b, 2 * cache_u16(&b));
        else if (op == 200) {
            cache_skip(&b, 2);
            cache_skip_string(&b);
        } else if (op == 201) {
            cache_skip(&b, 5);
            cache_u32(&b);
            cache_u32(&b);
            cache_skip_string(&b);
        } else if (op == 202) {
            cache_skip(&b, 7);
            cache_u32(&b);
            cache_u32(&b);
            cache_skip_string(&b);
        } else if (op == 249) {
            for (int n = cache_u8(&b); n; n--) {
                int is_string = cache_u8(&b);
                int key = (int)cache_u24(&b);
                if (is_string) {
                    cache_skip_string(&b);
                    continue;
                }
                assert(d.param_count < 64);
                d.param_key[d.param_count] = key;
                d.param_value[d.param_count++] = (int)cache_u32(&b);
            }
        } else {
            fprintf(stderr, "item_decode: unknown opcode %d\n", op);
            abort();
        }
    }
    assert(b.p == b.end);
    return d;
}

typedef struct {
    int body_part;
    int model_count;
    int model_ids[32];
    int recolor_count;
    uint16_t recolor_from[32], recolor_to[32];
    int retexture_count;
    uint16_t retexture_from[32], retexture_to[32];
} IdentityKitDef;

static IdentityKitDef kit_decode(const CacheFile* file) {
    IdentityKitDef d = {.body_part = -1};
    CacheBuf b = {file->data, file->data + file->size};
    for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
        if (op == 1) d.body_part = cache_u8(&b);
        else if (op == 2 || op == 5) {
            d.model_count = cache_u8(&b);
            assert(d.model_count <= 32);
            for (int i = 0; i < d.model_count; i++) d.model_ids[i] = op == 2 ? cache_u16(&b) : (int)cache_u32(&b);
        } else if (op == 3) {}
        else if (op == 40) cache_pairs(&b, &d.recolor_count, d.recolor_from, d.recolor_to);
        else if (op == 41) cache_pairs(&b, &d.retexture_count, d.retexture_from, d.retexture_to);
        else if (op >= 60 && op < 70) cache_u16(&b);
        else if (op >= 70 && op < 80) cache_u32(&b);
        else {
            fprintf(stderr, "kit_decode: unknown opcode %d\n", op);
            abort();
        }
    }
    assert(b.p == b.end);
    return d;
}

#endif
