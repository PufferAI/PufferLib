// Host sim vs real-game traces (ocean/isaac/isaac_trace.py records them).
//
// clang -O2 -ffp-contract=off -Iocean/isaac -Ibuild/isaac tests/test_isaac_parity.c -lm \
//     -o build/isaac/test_isaac_parity
// build/isaac/test_isaac_parity TEST TRACE...      (TEST: mt, frames)
// build/isaac/test_isaac_parity states TRACE... OUT (imported states for test_isaac_gpu)
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <math.h>
#include <setjmp.h>
#include <unistd.h>
#include "isaac.h"

typedef struct Ent {
    uint64_t addr;
    int type;
    uint32_t size;
    const uint8_t* b;
} Ent;

typedef struct Blob {
    uint32_t tag;
    uint64_t addr;
    uint32_t size;
    const uint8_t* b;
} Blob;

#define MAX_ENTS 1024
#define MAX_BLOBS 1024

typedef struct Rec {
    char kind;
    int isaac_frame, game_frame;
    uint32_t held, mt_index;
    const uint32_t* mt;
    int n_ents, n_blobs;
    Ent ents[MAX_ENTS];
    Blob blobs[MAX_BLOBS];
} Rec;

typedef struct Trace {
    const uint8_t* p;
    const uint8_t* end;
} Trace;

// A trace file, raw or zstd-compressed (isaac_trace.py compresses a trace in place when its
// recording ends; the records are highly repetitive, ~300x). The drivers read one trace at
// a time, so opening one releases the previous one (a decompressed trace is GBs of heap)
static Trace trace_open(const char* path) {
    static const uint8_t* open_mem;
    static size_t open_len;
    static int open_heap;
    if (open_mem) {
        if (open_heap) {
            free((void*)open_mem);
        } else {
            munmap((void*)open_mem, open_len);
        }
        open_mem = NULL;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        exit(1);
    }
    struct stat st;
    fstat(fd, &st);
    size_t size = st.st_size;
    const uint8_t* m = (const uint8_t*)mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    open_heap = 0;
    if (size >= 4 && memcmp(m, "\x28\xb5\x2f\xfd", 4) == 0) {
        munmap((void*)m, size);
        assert(strchr(path, '\'') == NULL);
        char cmd[4096];
        // -f: zstd skips symbolic links otherwise, and the slices' traces are symlinks
        snprintf(cmd, sizeof(cmd), "zstd -dcqf -- '%s'", path);
        FILE* z = popen(cmd, "r");
        assert(z);
        size_t cap = (size_t)1 << 26, n = 0, k;
        uint8_t* buf = (uint8_t*)malloc(cap);
        while ((k = fread(buf + n, 1, cap - n, z)) > 0) {
            n += k;
            if (n == cap) {
                cap *= 2;
                buf = (uint8_t*)realloc(buf, cap);
            }
        }
        assert(pclose(z) == 0);
        m = buf;
        size = n;
        open_heap = 1;
    }
    assert(memcmp(m, "ISTR", 4) == 0);
    open_mem = m;
    open_len = size;
    Trace t = {m + 8, m + size};
    return t;
}

#define RD(T) (p += sizeof(T), *(const T*)(p - sizeof(T)))

static int trace_next(Trace* t, Rec* r) {
    const uint8_t* p = t->p;
    if (p >= t->end) {
        return 0;
    }
    r->kind = RD(uint8_t);
    r->isaac_frame = RD(int32_t);
    r->game_frame = RD(int32_t);
    r->held = RD(uint32_t);
    r->mt_index = RD(uint32_t);
    r->mt = (const uint32_t*)p;
    p += 624 * 4;
    r->n_ents = RD(uint16_t);
    for (int i = 0; i < r->n_ents; i++) {
        Ent* e = &r->ents[i];
        e->addr = RD(uint64_t);
        e->type = RD(int32_t);
        e->size = RD(uint32_t);
        e->b = p;
        p += e->size;
    }
    r->n_blobs = RD(uint16_t);
    for (int i = 0; i < r->n_blobs; i++) {
        Blob* b = &r->blobs[i];
        b->tag = RD(uint32_t);
        b->addr = RD(uint64_t);
        b->size = RD(uint32_t);
        b->b = p;
        p += b->size;
    }
    t->p = p;
    return 1;
}

// MT: between two records the game drew some numbers; whenever the state array was
// regenerated in between, ours must regenerate it identically and land on the same index
static int test_mt(int argc, char** argv) {
    long checked = 0, bad = 0, regen = 0;
    for (int a = 0; a < argc; a++) {
        Trace t = trace_open(argv[a]);
        static Rec r;
        IsMt prev = {{0}, -1};
        while (trace_next(&t, &r)) {
            IsMt cur;
            memcpy(cur.mt, r.mt, sizeof(cur.mt));
            cur.mti = r.mt_index;
            if (prev.mti >= 0) {
                IsMt sim = prev;
                // draws until the state matches, at most two regenerations away
                int ok = 0;
                for (int k = 0; k < 3 * 624 && !ok; k++) {
                    ok = sim.mti == cur.mti && memcmp(sim.mt, cur.mt, sizeof(cur.mt)) == 0;
                    if (!ok) {
                        is_mt_u32(&sim);
                    }
                }
                regen += memcmp(prev.mt, cur.mt, sizeof(cur.mt)) != 0;
                bad += !ok;
                checked++;
            }
            prev = cur;
        }
    }
    printf("mt: %ld transitions (%ld with regeneration), %ld unexplained\n", checked, regen, bad);
    return bad != 0;
}

#define G(T, b, off) (*(const T*)((b) + (off)))

// Entity pointers become slots through the record's addresses (-1 when not modelled)
#define MAX_SLOTS 1024
static uint64_t slot_addr[IS_MAX_ENT];

static int addr_slot(uint64_t a) {
    if (!a) {
        return -1;
    }
    for (int s = 0; s < IS_MAX_ENT; s++) {
        if (slot_addr[s] == a) {
            return s;
        }
    }
    return -1;
}

// An ANM2 AnimationState (base +0x10, overlay +0x230 of the ANM2 at Entity+0x48); the
// selected animation is a pointer into the shared AnimationData array (ANM2+0x458)
static void import_anim(IsAnimState* s, const uint8_t* b, int anm2, int st, int first_anim) {
    uint64_t a = G(uint64_t, b, anm2 + st + 0x8), base = G(uint64_t, b, anm2 + 0x458);
    s->anim = a ? (int16_t)(first_anim + (a - base) / 0x140) : -1;
    s->position = G(float, b, anm2 + st + 0x210);
    s->playing = G(uint8_t, b, anm2 + st + 0x214);
    s->events_now = G(uint32_t, b, anm2 + st + 0x218);
    s->events_seen = G(uint32_t, b, anm2 + st + 0x21c);
}

// An NPCAI_Pathfinder at `at` (Entity_NPC+0x748, Entity_Familiar+0x930). FindGridPath's
// cost cells (the game's int32 array at +0x30) are imported by import_game into IsGame's
// pool: their negative visited marks steer the follow-up steps, so they are sim state the
// trace has to carry
static void import_pf(IsPf* pf, const uint8_t* b, int at) {
    pf->target = G(V2, b, at + 0x8);
    pf->dir = G(V2, b, at + 0x10);
    pf->axis = G(int, b, at + 0x18);
    pf->axis_stuck = G(int, b, at + 0x1c);
    pf->frame = G(int, b, at + 0x20);
    pf->grid = G(int, b, at + 0x24);
    pf->repath = G(int, b, at + 0x28);
    pf->random = G(int, b, at + 0x2c);
    pf->direct = G(uint8_t, b, at + 0x730);
    pf->found = G(uint8_t, b, at + 0x731);
    pf->last = G(V2, b, at + 0x734);
    pf->crush = G(uint8_t, b, at + 0x73c);
    pf->evade = G(int, b, at + 0x740);
    pf->penalty = G(float, b, at + 0x744);
    pf->fear = G(float, b, at + 0x748);
}

static void import_ent(IsEnt* e, const uint8_t* b) {
    memset(e, 0, sizeof(*e));
    e->index = G(int, b, 0x28);
    e->type = G(int, b, 0x30);
    e->variant = G(int, b, 0x34);
    e->subtype = G(int, b, 0x38);
    e->spawner_type = G(int, b, 0x3c);
    e->spawner_variant = G(int, b, 0x40);
    e->flags = G(uint64_t, b, 0x540) & ~0x4000ull;
    e->visible = G(uint8_t, b, 0x549);
    e->exists = G(uint8_t, b, 0x54a);
    e->dead = G(uint8_t, b, 0x54b);
    e->grid_coll = G(int, b, 0x568);
    e->ent_coll = G(int, b, 0x56c);
    e->ent_hit = G(uint8_t, b, 0x570);
    e->grid_hit = G(uint8_t, b, 0x574);
    e->flip_x = G(uint8_t, b, 0x51c);
    e->pre_grid_vel = G(V2, b, 0x578);
    e->grid_normal = G(V2, b, 0x580);
    e->birth_frame = G(int, b, 0x644);
    e->spawn_grid = G(int, b, 0x648);
    e->pos = G(V2, b, 0x660);
    e->pos_offset = G(V2, b, 0x670);
    e->vel = G(V2, b, 0x684);
    e->base_friction = G(float, b, 0x68c);
    e->friction = G(float, b, 0x690);
    e->size = G(float, b, 0x694);
    e->size_multi = G(V2, b, 0x698);
    e->mass = G(float, b, 0x6a0);
    e->hp = G(float, b, 0x6a4);
    e->max_hp = G(float, b, 0x6a8);
    e->coll_damage = G(float, b, 0x6ac);
    e->parent = addr_slot(G(uint64_t, b, 0x6c0));
    e->child = addr_slot(G(uint64_t, b, 0x6c8));
    e->target = addr_slot(G(uint64_t, b, 0x6d0));
    e->spawner_ent = addr_slot(G(uint64_t, b, 0x6d8));
    e->drop_rng = G(IsRng, b, 0x710);
    e->init_seed = G(uint32_t, b, 0x720);
    e->config = is_config(e->type, e->variant, e->subtype);
    e->shadow = G(float, b, 0x530);
    e->x54c = G(uint8_t, b, 0x54c);
    for (int i = 0; i < 12; i++) {
        e->status[i] = G(int, b, 0x600 + 4 * i);
    }
    e->stop_pos = G(V2, b, 0x630);
    e->stop_timer = G(int, b, 0x638);
    e->target_pos = G(V2, b, 0x658);
    e->invincible = G(uint8_t, b, 0x6b4);
    e->scale_now = G(float, b, 0x6b8);
    e->scale_goal = G(float, b, 0x6bc);
    e->pause_timer = G(int, b, 0x724);
    e->pause_pos = G(V2, b, 0x728);
    e->damage_taken = G(float, b, 0x20);
    e->damage_flags = G(uint32_t, b, 0x24);
    e->n_damage = (int)((G(uint64_t, b, 0x10) - G(uint64_t, b, 0x8)) / 0x38);
    e->sprite.file = -1;
    e->sprite.base.anim = e->sprite.overlay.anim = -1;
    // the sample vector at +0x550..+0x558 holds 8-byte points
    e->n_points = (int)((G(uint64_t, b, 0x558) - G(uint64_t, b, 0x550)) / 8);
    if (e->type == 2) {
        IsTear* t = &e->u.tear;
        t->height = G(float, b, 0x740);
        t->falling_speed = G(float, b, 0x744);
        t->falling_accel = G(float, b, 0x748);
        t->homing_friction = G(float, b, 0x74c);
        t->scale = G(float, b, 0x750);
        t->base_scale = G(float, b, 0x754);
        t->tear_flags = G(uint64_t, b, 0x758);
        t->wait_frames = G(int, b, 0x760);
        t->wait_vel = G(V2, b, 0x764);
        t->tear_index = G(uint32_t, b, 0x7a0);
        t->base_damage = G(float, b, 0x7a4);
        t->knockback_mult = G(float, b, 0x7b0);
        t->multidim = G(uint8_t, b, 0x7b8);
        t->bounces = G(int, b, 0x7bc);
        t->death_reason = G(uint32_t, b, 0x7c0);
        t->stick_target = addr_slot(G(uint64_t, b, 0x7c8));
        t->stick_diff = G(V2, b, 0x7d0);
        t->stick_timer = G(int, b, 0x7d8);
        t->tz_laser = addr_slot(G(uint64_t, b, 0x7e0));
        t->tz_partner = addr_slot(G(uint64_t, b, 0x7e8));
        t->can_trigger_streak_end = G(uint8_t, b, 0x16b0);
        t->displacement = G(V2, b, 0x16b4);
    }
    if (e->type == 9) {
        IsProj* p = &e->u.proj;
        p->height = G(float, b, 0x740);
        p->falling_speed = G(float, b, 0x744);
        p->falling_accel = G(float, b, 0x748);
        p->damage = G(float, b, 0x74c);
        p->scale = G(float, b, 0x750);
        p->homing = G(float, b, 0x754);
        p->curving = G(float, b, 0x758);
        p->accel = G(float, b, 0x75c);
        p->flags = G(uint64_t, b, 0x760);
        p->anim_key = G(int, b, 0x768);
        p->wiggle_offset = G(int, b, 0x76c);
        p->change_flags = G(uint64_t, b, 0x778);
        p->change_velocity = G(float, b, 0x780);
        p->change_timeout = G(int, b, 0x784);
        p->frozen_vel = G(V2, b, 0x788);
    }
    if (e->type == 5) {
        // a card pickup's config is (5,300,card type) while SubType holds the card id
        int cfg = e->variant == 300 ? is_config(5, 300, is_card_type(e->subtype)) : e->config;
        int f = IS_TAB(IS_CONFIGS)[cfg].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x48, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x48, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
        IsPickup* k = &e->u.pickup;
        k->charge = G(int, b, 0xc28);
        k->touched = G(uint8_t, b, 0xc2c);
        k->options = G(uint8_t, b, 0xc2d);
        k->c2e = G(uint8_t, b, 0xc2e);
        k->price = G(int, b, 0xc30);
        k->auto_update_price = G(uint8_t, b, 0xc34);
        k->shop_item_id = G(int, b, 0xc38);
        k->timeout = G(int, b, 0xc3c);
        k->wait = G(int, b, 0xc40);
        k->c44 = G(int, b, 0xc44);
        k->delay = G(int, b, 0xc48);
        k->magnet = G(int, b, 0xc4c);
        k->anim_state = G(int, b, 0xc7c);
    }
    if (e->type == 6) {
        int f = IS_TAB(IS_CONFIGS)[e->config].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x48, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x48, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
        IsSlot* sl = &e->u.slot;
        sl->state = G(int, b, 0x740);
        sl->prize = G(int, b, 0x744);
        sl->cup = G(int16_t, b, 0x748);
        sl->timer = G(int16_t, b, 0x74a);
        sl->paid = G(int, b, 0x74c);
        sl->inserts = G(int, b, 0x750);
        sl->jam = G(int16_t, b, 0x754);
        sl->jam_count = G(int16_t, b, 0x756);
    }
    if (e->type == 1000) {
        int f = IS_TAB(IS_CONFIGS)[e->config].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x48, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x48, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
        IsEffect* ef = &e->u.eff;
        ef->height = G(float, b, 0x740);
        ef->falling_speed = G(float, b, 0x744);
        ef->falling_accel = G(float, b, 0x748);
        ef->sprite_scale = G(V2, b, 0x4e4);
        ef->state = G(int, b, 0x788);
        ef->min_radius = G(float, b, 0x78c);
        ef->max_radius = G(float, b, 0x790);
        ef->timeout = G(int, b, 0x794);
        ef->lifespan = G(int, b, 0x798);
        ef->is_following = G(uint8_t, b, 0x79c);
        ef->follow_offset = G(V2, b, 0x7a0);
        ef->rotation = G(float, b, 0x7ac);
        ef->scale = G(float, b, 0x7b0);
        if (e->spawner_type == 3 && e->spawner_variant == 0x7d) {
            // Lil Spewer's creep chain (ShootSpewerCreep's +0x750..+0x780)
            ef->spew_dir = G(V2, b, 0x750);
            ef->spew_left = G(int, b, 0x758);
            ef->spew_step = G(float, b, 0x75c);
            ef->spew_damage = G(float, b, 0x760);
            ef->spew_scale = G(float, b, 0x764);
            ef->spew_delay = G(int, b, 0x768);
            ef->spew_timeout = G(int, b, 0x76c);
            ef->spew_state = G(int, b, 0x770);
            ef->spew_owner = addr_slot(G(uint64_t, b, 0x778));
            ef->spew_turn = G(float, b, 0x780);
        }
    }
    if (e->type == 7) {
        IsLaser* l = &e->u.laser;
        l->offset = G(V2, b, 0x670);
        l->depth = G(float, b, 0x67c);
        l->sprite_scale = G(float, b, 0x4e4);
        l->parent_offset = G(V2, b, 0x740);
        l->start_angle = G(float, b, 0x748);
        l->angle = G(float, b, 0x74c);
        l->last_angle = G(float, b, 0x750);
        l->tear_flags = G(uint64_t, b, 0x758);
        l->sample_flags = G(uint64_t, b, 0x788);
        l->homing = -1;
        l->bounce = (int16_t)addr_slot(G(uint64_t, b, 0x828));
        l->timeout = G(int, b, 0x760);
        l->first_update = G(uint8_t, b, 0x764);
        l->sample = G(uint8_t, b, 0x765);
        l->shrink = G(uint8_t, b, 0x766);
        l->length = G(float, b, 0x768);
        l->curve = G(float, b, 0x7f8);
        l->radius = G(float, b, 0x7fc);
        l->rotating = G(uint8_t, b, 0x800);
        l->rot_delay = G(int, b, 0x804);
        l->rot_degrees = G(float, b, 0x808);
        l->rot_speed = G(float, b, 0x80c);
        l->max_distance = G(float, b, 0x810);
        l->homing_type = G(int, b, 0x814);
        l->end = G(V2, b, 0x818);
        l->no_follow = G(uint8_t, b, 0x820);
        l->black_hp_chance = G(float, b, 0x83c);
        l->multidim = G(uint8_t, b, 0x850);
        l->c878 = G(uint8_t, b, 0x878);
        l->one_hit = G(uint8_t, b, 0x879);
        l->grid_hit = G(uint8_t, b, 0x87a);
        l->c87b = G(uint8_t, b, 0x87b);
    }
    if (e->type == 4) {
        int f = IS_TAB(IS_CONFIGS)[e->config].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x48, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x48, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
        IsBomb* bb = &e->u.bomb;
        bb->pit_state = G(int, b, 0x730);
        bb->pit_timer = G(int, b, 0x734);
        bb->countdown = G(int, b, 0x740);
        bb->c744 = G(int, b, 0x744);
        bb->explosion_damage = G(float, b, 0x748);
        bb->arc_vel = G(float, b, 0x74c);
        bb->bounces = G(int, b, 0x750);
        bb->c754 = G(int, b, 0x754);
        bb->flags = G(uint64_t, b, 0x758);
        bb->is_fetus = G(uint8_t, b, 0x760);
        bb->radius_mult = G(float, b, 0x764);
        bb->follow = addr_slot(G(uint64_t, b, 0x768));
        bb->c770 = G(int, b, 0x770);
        bb->c774 = G(uint8_t, b, 0x774);
        bb->c775 = G(uint8_t, b, 0x775);
    }
    if (e->type == 3) {
        IsFamiliar* f = &e->u.familiar;
        f->player = addr_slot(G(uint64_t, b, 0x740));
        f->fire_cooldown = G(int, b, 0x10b0);
        f->head_frame_delay = G(int, b, 0x10b4);
        f->move_direction = G(int, b, 0x10b8);
        f->shoot_direction = G(int, b, 0x10bc);
        f->last_direction = G(int, b, 0x10c0);
        f->orbit_angle_offset = G(float, b, 0x10c4);
        f->orbit_dist = G(V2, b, 0x10c8);
        f->orbit_speed = G(float, b, 0x10d0);
        f->orbit_layer = G(int, b, 0x10d4);
        f->is_follower = G(uint8_t, b, 0x10d8);
        f->is_delayed = G(uint8_t, b, 0x10d9);
        f->coins = G(int, b, 0x10dc);
        f->hearts = G(int, b, 0x10e0);
        f->keys = G(int, b, 0x10e4);
        f->state = G(int, b, 0x10e8);
        f->room_clear_count = G(int, b, 0x10ec);
        f->f_10f0 = G(V2, b, 0x10f0);
        f->f_10f8 = G(int, b, 0x10f8);
        // the sprite's layer state is not in the record: a BBF caught regrowing after its
        // blast would import at full scale
        f->layer_scale = 1.0f;
        f->spawn_countdown = G(int, b, 0x1130);
        f->fly = addr_slot(G(uint64_t, b, 0x1138));
        f->f_1140 = G(uint64_t, b, 0x1140);
        f->delirium = G(uint8_t, b, 0x114c);
        f->delayed_idx = G(int, b, 0x928);
        for (int i = 0; i < 60; i++) {
            f->delayed_pos[i] = G(V2, b, 0x748 + i * 8);
        }
        import_pf(&f->pf, b, 0x930);
    }
    // Lasers and the AIs that steer by the sprite's rotation
    if (e->type == 7 || e->type == 0x19 || e->type == 27 || e->type == 225 || e->type == 240
            || e->type == 241 || e->type == 242 || e->type == 304 || e->type == 281) {
        e->sprite_rotation = G(float, b, 0x4ec);
    }
    if (e->type == 1 || e->type == 3 || is_enemy(e)) {
        e->slow_speed = G(float, b, 0x6b0);
        int f = IS_TAB(IS_CONFIGS)[e->config].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x48, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x48, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
    }
    if (is_enemy(e)) {
        IsNpc* n = &e->u.npc;
        n->state_frame = G(int, b, 0x740);
        n->ed0 = G(int, b, 0xed0);
        n->state = G(uint32_t, b, 0xec8);
        n->saved_state = G(uint32_t, b, 0xecc);
        n->appear_frame = G(int, b, 0xed4);
        n->ed8 = G(int, b, 0xed8);
        n->projectile_cooldown = G(int, b, 0xedc);
        n->projectile_delay = G(int, b, 0xee0);
        n->ee4 = G(int, b, 0xee4);
        n->champion_friction = G(float, b, 0xee8);
        n->v1 = G(V2, b, 0xeec);
        n->v2 = G(V2, b, 0xef4);
        n->i1 = G(int, b, 0xefc);
        n->i2 = G(int, b, 0xf00);
        n->entity_ref = addr_slot(G(uint64_t, b, 0xf28));
        n->held_target = G(V2, b, 0xfd0);
        n->ai_speed = G(float, b, 0xfd8);
        n->scale = G(float, b, 0xfdc);
        n->sprite_scale = G(float, b, 0x4e4);
        n->can_shut_doors = G(uint8_t, b, 0xfe0);
        n->boss = G(uint8_t, b, 0xfe1);
        n->stuck = G(uint8_t, b, 0xfe2);
        n->fe4 = G(float, b, 0xfe4);
        n->champion = G(uint8_t, b, 0x1041);
        n->champion_color = G(int, b, 0x1044);
        n->champ_timer = G(int, b, 0x1048);
        n->champ_phase = G(int, b, 0x104c);
        n->champ_alpha = G(float, b, 0x1050);
        n->regen = G(int, b, 0x1054);
        n->boss_color = G(int, b, 0x1058);
        n->group = G(int, b, 0x105c);
        import_pf(&n->pf, b, 0x748);
    }
}

// The pending DamageEntry vector (blob 5 of 'F' records) of the entity at addr
static void import_damage(IsEnt* e, const Rec* r, uint64_t addr) {
    for (int i = 0; i < r->n_blobs; i++) {
        const Blob* bl = &r->blobs[i];
        if (bl->tag == 5 && bl->addr == addr) {
            assert(e->n_damage == (int)(bl->size / 0x38) && e->n_damage <= IS_MAX_DAMAGE);
            for (int k = 0; k < e->n_damage; k++) {
                e->damage[k].amount = G(float, bl->b, 0x38 * k);
                e->damage[k].flags = G(uint32_t, bl->b, 0x38 * k + 4);
                e->damage[k].src_type = G(int, bl->b, 0x38 * k + 8);
                e->damage[k].src_variant = G(int, bl->b, 0x38 * k + 0xc);
                e->damage[k].src_spawner = G(int, bl->b, 0x38 * k + 0x10);
                e->damage[k].src = (int16_t)addr_slot(G(uint64_t, bl->b, 0x38 * k + 0x30));
            }
        }
    }
}

// ai_larryjr's and ai_pin's two Vector2 deques (blob 11 of 'F' records): the real size,
// which decides whether a segment follows and how deep a body reads, and the top entries
// (the deque itself lives on the heap, so the entity blob does not carry it). Traces
// recorded before ai_pin kept 8 entries, newer ones TRAIL_TOP (16): the blob's size says
// how many
static void import_trail(IsEnt* e, const Rec* r, uint64_t addr) {
    for (int i = 0; i < r->n_blobs; i++) {
        const Blob* bl = &r->blobs[i];
        if (bl->tag != 11 || bl->addr != addr) {
            continue;
        }
        int n = (int)G(uint32_t, bl->b, 0);
        int k = (int)(bl->size - 4) / 16;
        assert(4 + 16 * k == bl->size && k <= IS_TRAIL);
        e->u.npc.n_trail = n;
        for (int j = 0; j < k; j++) {
            e->u.npc.trail_pos[j] = G(V2, bl->b, 4 + 16 * j);
            e->u.npc.trail_vel[j] = G(V2, bl->b, 12 + 16 * j);
        }
        return;
    }
}

// Blob 21 carries the four vectors in HomingLaser, whose backing memory is outside
// the entity snapshot. Older traces have no such blob.
static const Blob* homing_blob(const Rec* r, uint64_t addr) {
    for (int i = 0; i < r->n_blobs; i++) {
        if (r->blobs[i].tag == 21 && r->blobs[i].addr == addr) {
            return &r->blobs[i];
        }
    }
    return NULL;
}

static void decode_homing(IsHomingLaser* h, const uint8_t* b, const Blob* bl) {
    h->start = G(V2, b, 0x770);
    h->end = G(V2, b, 0x778);
    h->radius = G(float, b, 0x780);
    h->laser_type = G(int, b, 0x7d8);
    h->length = G(float, b, 0x7dc);
    int* counts[] = {&h->sample_count, &h->original_count, &h->previous_count,
        &h->bezier_count};
    void* arrays[] = {h->samples, h->original, h->previous, h->bezier};
    const int stride[] = {8, 8, 8, 24}, limits[] = {
        IS_HOMING_SAMPLES, IS_HOMING_SAMPLES, IS_HOMING_SAMPLES, IS_HOMING_BEZIER_POINTS};
    uint32_t pos = 0;
    for (int i = 0; i < 4; i++) {
        assert(pos + 4 <= bl->size);
        uint32_t n = G(uint32_t, bl->b, pos);
        pos += 4;
        assert(n <= (uint32_t)limits[i] && pos + n * stride[i] <= bl->size);
        *counts[i] = (int)n;
        memcpy(arrays[i], bl->b + pos, n * stride[i]);
        pos += n * stride[i];
    }
    assert(pos == bl->size);
}

static void import_player(IsPlayer* p, const uint8_t* b, int file) {
    p->controls_enabled = G(uint8_t, b, 0x740);
    p->controls_cooldown = G(int, b, 0x744);
    p->shooting_cooldown = G(int, b, 0x748);
    p->head_frame_delay = G(int, b, 0x25b0);
    p->num_blue_flies = G(int, b, 0x25e0);
    p->num_blue_spiders = G(int, b, 0x25e4);
    p->damage_cooldown = G(int, b, 0x2614);
    p->player_type = G(int, b, 0x2618);
    p->delayed_sound = G(int, b, 0x2eb0);
    p->delayed_sound_timer = G(int, b, 0x2eb8);
    p->delayed_sound_delay = G(int, b, 0x2ebc);
    p->last_pill_colour = G(int, b, 0x294c);
    p->last_action_triggers = G(uint32_t, b, 0x25ec);
    p->weapon_tears = G(uint8_t, b, 0x2629);
    p->wflags.brimstone = G(int8_t, b, 0x262a);
    p->wflags.laser = G(int8_t, b, 0x262b);
    p->wflags.knife = G(int8_t, b, 0x262c);
    p->wflags.bombs = G(int8_t, b, 0x262d);
    p->wflags.rockets = G(int8_t, b, 0x262e);
    p->wflags.lungs = G(int8_t, b, 0x262f);
    p->wflags.ludovico = G(int8_t, b, 0x2630);
    p->wflags.techx = G(int8_t, b, 0x2631);
    p->wflags.bone = G(int8_t, b, 0x2632);
    p->tech5_timer = (int8_t)G(int, b, 0x26e8);
    p->fire_delay = G(int, b, 0x26dc);
    p->tear_counter = G(int, b, 0x26ec);
    p->eye = G(int8_t, b, 0x27f4);
    p->item_state = G(int, b, 0x2808);
    p->item_state_timer = G(int, b, 0x280c);
    p->vampire_kills = G(int, b, 0x2810);
    p->active_item = G(int, b, 0x27fc);
    p->active_charge = G(int, b, 0x2800);
    p->active_sub_charge = G(int, b, 0x2804);
    p->battery_charge = G(int, b, 0x2818);
    p->canned_item = G(int, b, 0x38e8);
    p->canned_charge = G(int, b, 0x38ec);
    p->canned_battery = G(int, b, 0x38f0);
    p->firing = G(uint8_t, b, 0x2824);
    p->movement_direction = G(int, b, 0x282c);
    p->head_direction = G(int, b, 0x2830);
    p->fire_direction = G(int, b, 0x2834);
    p->shoot_input = G(V2, b, 0x2838);
    p->shoot_opposite = G(uint8_t, b, 0x2840);
    p->last_fire_dir = G(V2, b, 0x2844);
    p->move_input = G(V2, b, 0x284c);
    p->tears_offset = G(V2, b, 0x2854);
    p->last_move_input = G(V2, b, 0x285c);
    p->ice_frames = G(int, b, 0x2864);
    p->prev_vel = G(V2, b, 0x2868);
    p->item_hold_cooldown = G(int, b, 0x2a84);
    p->can_shoot = G(uint8_t, b, 0x2a25);
    p->shots = G(int, b, 0x2aec);
    p->shoot_frames = G(int, b, 0x2af0);
    {
        int n2 = G(int, b, 0x2ab8);   // No. 2's counter: the sim's stops at 151
        p->no2_frames = (uint16_t)(n2 < 151 ? n2 : 151);
    }
    p->tear_delay_short = G(int16_t, b, 0x2a90);
    p->epiphora_timer = (int16_t)G(int, b, 0x2aa4);
    p->epiphora_grace = (int8_t)G(int, b, 0x2aa8);
    p->epiphora_dir = (int8_t)G(int, b, 0x2aac);
    p->max_hearts = G(int, b, 0x25b4);
    p->hearts = G(int, b, 0x25b8);
    p->eternal_hearts = G(int, b, 0x25bc);
    p->soul_hearts = G(int, b, 0x25c0);
    p->black_hearts = G(int, b, 0x25c4);
    p->bone_hearts = G(int, b, 0x38f8);
    p->golden_hearts = G(int, b, 0x2b48);
    p->num_keys = G(int, b, 0x25d0);
    p->num_bombs = G(int, b, 0x25d8);
    p->num_coins = G(int, b, 0x25dc);
    p->total_damage_taken = G(int, b, 0x28b4);
    p->last_damage_flags = G(uint32_t, b, 0x28b0);
    p->extra_anim = G(uint8_t, b, 0x2604);
    p->monkey_paw = G(int, b, 0x2600);
    p->extra_item = G(uint8_t, b, 0x2605);
    p->held_visible = G(uint8_t, b, 0x29e0);
    p->golden_slots = G(int, b, 0x2b4c);
    p->bone_mask = G(int, b, 0x38fc);
    p->golden_key = G(uint8_t, b, 0x25d4);
    p->golden_bomb = G(uint8_t, b, 0x25d5);
    p->dirty = G(uint32_t, b, 0x27f0);
    p->speed_up = G(int, b, 0x27a8);
    p->tears_up = G(int, b, 0x27ac);
    p->damage_up = G(int, b, 0x27b0);
    p->tear_range_modifier = G(int, b, 0x27b4);
    p->shotspeed_up = G(int, b, 0x27b8);
    p->luck_up = G(int, b, 0x27bc);
    p->damage_up_3 = G(int, b, 0x29f8);
    p->stompy_count = G(int, b, 0x2a18);
    p->leprosy = G(int, b, 0x25f8);
    p->donate_luck = G(int, b, 0x27c0);
    p->trinkets[0] = G(int, b, 0x28b8);
    p->trinkets[1] = G(int, b, 0x28bc);
    p->pocket_id[0] = G(int, b, 0x29b8);
    p->pocket_card[0] = G(uint8_t, b, 0x29bc);
    p->pocket_id[1] = G(int, b, 0x29c0);
    p->pocket_card[1] = G(uint8_t, b, 0x29c4);
    p->delayed_sound = G(int, b, 0x2eb0);
    p->delayed_sound_timer = G(int, b, 0x2eb8);
    p->delayed_sound_delay = G(int, b, 0x2ebc);
    p->trinket_timer[0] = G(int, b, 0x2adc);
    p->trinket_timer[1] = G(int, b, 0x2ae0);
    // the item animation ANM2 at +0x750 is a copy of the player's
    p->item_sprite.file = file;
    p->item_sprite.loaded = G(uint8_t, b, 0x750 + 0x4dd);
    p->item_sprite.speed = G(float, b, 0x750 + 0x4d8);
    import_anim(&p->item_sprite.base, b, 0x750, 0x10, IS_TAB(IS_ANM2)[file].first_anim);
    import_anim(&p->item_sprite.overlay, b, 0x750, 0x230, IS_TAB(IS_ANM2)[file].first_anim);
    // TemporaryEffects' cache flags and dirty byte (the vector comes from blob 20), the
    // broken-mantle mark and Purity's stat
    p->effect_cache = G(uint32_t, b, 0x2778);
    p->effect_dirty = G(uint8_t, b, 0x2798);
    p->mantle_used = G(uint8_t, b, 0x2610);
    p->decoy = addr_slot(G(uint64_t, b, 0x26a8));   // Isaac's Heart
    p->tractor = addr_slot(G(uint64_t, b, 0x2690));   // Tractor Beam's laser
    p->tech2 = addr_slot(G(uint64_t, b, 0x2670));   // Technology 2's beam
    p->taurus_speed = G(float, b, 0x27e0);
    p->purity = G(int, b, 0x2b28);
    p->hallowed = G(int, b, 0x3900);   // Hallowed Ground's countdown
    p->kidney_burst = G(int, b, 0x2af8);   // Kidney Stone's burst, charge and next frame
    p->kidney_burst_len = G(int, b, 0x2afc);
    p->kidney_charge = G(int, b, 0x2b00);
    p->kidney_charge_len = G(int, b, 0x2b04);
    p->kidney_charging = G(uint8_t, b, 0x2b08);
    p->kidney_next = G(int, b, 0x2b0c);
    p->charge = G(int, b, 0x2634);   // the charge weapons' counter
}

// Room object + grid entity blobs of an 'F' record; returns the RoomDescriptor pointer
static const Blob* rec_blob(const Rec* r, uint32_t tag) {
    for (int i = 0; i < r->n_blobs; i++) {
        if (r->blobs[i].tag == tag) {
            return &r->blobs[i];
        }
    }
    return NULL;
}

// The player's TemporaryEffects vector (blob 20: per effect the item's i32 ItemType and id,
// then its count and cooldown); a trace without it has none
static void import_effects(IsPlayer* p, const Blob* bl) {
    p->n_effects = 0;
    if (bl == NULL) {
        return;
    }
    assert(bl->size % 16 == 0 && bl->size / 16 <= IS_MAX_TEMP_EFFECTS);
    for (uint32_t k = 0; k < bl->size / 16; k++) {
        int type = G(int, bl->b, 16 * k);
        int id = G(int, bl->b, 16 * k + 4);
        IsTempEffect* t = &p->effects[p->n_effects++];
        t->item = (int16_t)(type == 2 ? IS_EFFECT_TRINKET + id
            : type == 0 ? IS_EFFECT_NULL + id : id);
        t->count = G(int, bl->b, 16 * k + 8);
        t->cooldown = G(int, bl->b, 16 * k + 12);
    }
}

// The trace's collectible counts (blob 8, absent in traces without it)
static const Blob* items_of(const Rec* r) {
    const Blob* bl = rec_blob(r, 8);
    return bl && bl->tag == 8 ? bl : NULL;
}

// One grid entity's members (GridEntity and the subclass' fields)
static void import_grid(IsGrid* e, const uint8_t* b) {
    e->index = G(int, b, 0x28);
    e->type = G(int, b, 0x8);
    e->variant = G(int, b, 0xc);
    e->state = G(int, b, 0x10);
    e->spawn_count = G(int, b, 0x14);
    e->init_seed = G(uint32_t, b, 0x18);
    e->vardata = G(int, b, 0x1c);
    e->initialized = G(uint8_t, b, 0x20);
    e->spawn_seed = G(uint32_t, b, 0x24);
    e->created_frame = G(int, b, 0x2c);
    e->rng = G(IsRng, b, 0x30);
    e->coll = G(int, b, 0x40);
    switch (e->type) {
    case IS_GRID_ROCK: case IS_GRID_ROCKB: case IS_GRID_ROCKT: case IS_GRID_ROCK_BOMB:
    case IS_GRID_ROCK_ALT: case IS_GRID_ROCK_SS:
        e->timer = G(int, b, 0x558);
        break;
    case IS_GRID_SPIKES: case IS_GRID_SPIKES_ONOFF: case IS_GRID_TNT: case IS_GRID_POOP:
        e->timer = G(int, b, 0x530);
        break;
    }
    if (e->type == IS_GRID_TNT) {
        IsAnimState anim;
        int file = IS_ANM2_grid_grid_tnt_anm2;
        import_anim(&anim, b, 0x48, 0x10, IS_TAB(IS_ANM2)[file].first_anim);
        e->blown = anim.anim >= 0 && anim.playing
            && IS_TAB(IS_ANIMS)[anim.anim].name == IS_AN_Blown;
    }
    if (e->type == IS_GRID_FIREPLACE) {
        e->fire_cooldown = G(int, b, 0xa18);
        e->fire_frame = (uint8_t)G(int, b, 0xa1c);
    }
    if (e->type == IS_GRID_POOP) {
        e->under_player = G(uint8_t, b, 0x540);
        e->reduced_spawn = G(uint8_t, b, 0x541);
        e->pose = G(uint8_t, b, 0x51c);
    }
    if (e->type == IS_GRID_SPIDERWEB) {
        e->pose = G(uint8_t, b, 0x51c);
    }
    if (e->type == IS_GRID_PIT) {
        e->has_ladder = G(uint8_t, b, 0x540);
    }
    if (e->type == IS_GRID_DOOR) {
        e->door = (uint8_t)G(int, b, 0x530);
    }
}

// The door state the sim keeps out of the cell (IsDoor)
static void import_door(IsDoor* d, const uint8_t* b) {
    d->slot = G(int, b, 0x530);
    d->cur_type = G(int, b, 0x534);
    d->tgt_type = G(int, b, 0x538);
    d->direction = G(int, b, 0x53c);
    d->target_index = G(int, b, 0xa2c);
    d->prev_state = G(int, b, 0xa30);
    d->prev_variant = G(int, b, 0xa34);
    d->busted = G(uint8_t, b, 0xa29);
    d->extra_visible = G(uint8_t, b, 0xa28);
}

// A door's ANM2 playback state: the base ANM2 at GridEntity_Door+0x48 and the ExtraSprite
// at +0x540. The file and the four animation names follow from the room's types, stage and
// the player's collectibles (load_animation_file), so replay it and then restore the
// imported clock; a door already closing at the trace's first 'F' otherwise never reaches
// frame 2 of "Close" and its sound (0x23) is never played.
static void import_door_anims(IsGame* g, const Rec* r) {
    for (int i = 0; i < r->n_blobs; i++) {
        const Blob* b = &r->blobs[i];
        if (b->tag != 2 || G(int, b->b, 0x8) != IS_GRID_DOOR) {
            continue;
        }
        IsGrid* e = &g->room.grid[b->addr];
        IsDoor* d = &g->room.door[e->door];
        is_door_load_anims(g, b->addr);
        import_anim(&d->sprite.base, b->b, 0x48, 0x10,
            IS_TAB(IS_ANM2)[d->sprite.file].first_anim);
        import_anim(&d->sprite.overlay, b->b, 0x48, 0x230,
            IS_TAB(IS_ANM2)[d->sprite.file].first_anim);
        d->sprite.loaded = G(uint8_t, b->b, 0x48 + 0x4dd);
        d->sprite.speed = G(float, b->b, 0x48 + 0x4d8);
        if (d->extra.loaded) {
            import_anim(&d->extra.base, b->b, 0x540, 0x10,
                IS_TAB(IS_ANM2)[d->extra.file].first_anim);
            import_anim(&d->extra.overlay, b->b, 0x540, 0x230,
                IS_TAB(IS_ANM2)[d->extra.file].first_anim);
            d->extra.loaded = G(uint8_t, b->b, 0x540 + 0x4dd);
            d->extra.speed = G(float, b->b, 0x540 + 0x4d8);
        }
        d->extra_visible = G(uint8_t, b->b, 0xa28);   // load_animation_file cleared it
    }
}

static uint64_t import_room(IsRoom* r, const Rec* rec) {
    const uint8_t* b = rec_blob(rec, 1)->b;
    memset(r, 0, sizeof(*r));
    r->type = G(int, b, 0x10);
    r->w = G(int, b, 0x14);
    r->h = G(int, b, 0x18);
    r->left = G(float, b, 0x1c);
    r->top = G(float, b, 0x20);
    r->right = G(float, b, 0x24);
    r->bottom = G(float, b, 0x28);
    r->clear_countdown = G(int, b, 0x1598);
    r->amb_sfx[0] = G(float, b, 0x3c28);
    r->amb_sfx[1] = G(float, b, 0x3c2c);
    for (int i = 0; i < 2; i++) {
        int off = 0x3c38 + i * 0x1c;
        r->shockwave_pos[i] = v2(G(float, b, off - 8), G(float, b, off - 4));
        r->shockwave_strength[i] = G(float, b, off + 4);
        r->ambient_value[i] = G(float, b, off);
        r->ambient_delta[i] = G(float, b, off + 8);
        r->ambient_frame[i] = G(int, b, off + 12);
        r->ambient_duration[i] = G(int, b, off + 16);
    }
    r->perimeter_time = G(int, b, 0x4158);
    r->perimeter_count = G(int, b, 0x415c);
    r->room_timer = G(int, b, 0x4170);
    r->shockwave_next = G(int, b, 0x3c68);
    r->greed_timer = -1;   // Room+0x41a8, -1 outside Greed mode
    for (int i = 0; i < 8; i++) {
        r->door_cell[i] = -1;
    }
    r->door_made = 0;
    for (int i = 0; i < IS_MAX_GRID_ANIM; i++) {
        r->anim[i].cell = -1;   // sim-internal sprite pool (empty)
    }
    for (int i = 0; i < r->w * r->h; i++) {
        r->grid[i].path = (int16_t)G(int, b, 0xe98 + 4 * i);
    }
    for (int i = 0; i < rec->n_blobs; i++) {
        const Blob* g = &rec->blobs[i];
        if (g->tag == 2) {
            import_grid(&r->grid[g->addr], g->b);
            if (r->grid[g->addr].type == IS_GRID_DOOR) {
                int slot = -1;
                uint64_t ptr = G(uint64_t, b, 0x30 + 8 * g->addr);
                for (int s = 0; s < 8; s++) {
                    if (G(uint64_t, b, 0xe30 + 8 * s) == ptr) {
                        slot = s;
                        break;
                    }
                }
                if ((uint32_t)slot < 8) {
                    r->grid[g->addr].door = (uint8_t)slot;
                    r->door_cell[slot] = (int16_t)g->addr;
                    r->door_made |= (uint8_t)(1u << slot);
                    import_door(&r->door[slot], g->b);
                }
            } else if (r->grid[g->addr].type == IS_GRID_PRESSURE_PLATE
                    || r->grid[g->addr].type == IS_GRID_TRAPDOOR) {
                // The plate and trapdoor animation clocks affect gameplay.
                int file = r->grid[g->addr].type == IS_GRID_TRAPDOOR
                    ? IS_ANM2_grid_door_11_trapdoor_anm2 : IS_ANM2_grid_grid_pressureplate_anm2;
                IsSprite* sp = is_grid_sprite(r, g->addr, file, 1);
                import_anim(&sp->base, g->b, 0x48, 0x10, IS_TAB(IS_ANM2)[file].first_anim);
                import_anim(&sp->overlay, g->b, 0x48, 0x230,
                    IS_TAB(IS_ANM2)[file].first_anim);
                sp->loaded = G(uint8_t, g->b, 0x48 + 0x4dd);
                sp->speed = G(float, g->b, 0x48 + 0x4d8);
            }
        } else if (g->tag == 9) {
            IsGrid* e = &r->grid[g->addr];
            assert(g->size % 24 == 0 && g->size / 24 <= 5);
            e->n_embers = g->size / 24;
            for (int j = 0; j < e->n_embers; j++) {
                e->ember_age[j] = (uint8_t)G(int, g->b, j * 24 + 16);
                e->ember_life[j] = (uint8_t)G(int, g->b, j * 24 + 20);
            }
        }
    }
    r->water = G(float, b, 0x41ac);
    r->music_id = G(int, b, 0x24b0);      // the boss room's EntityConfig music id / boss id
    r->music_id2 = G(int, b, 0x24b4);
    // shape from the room's own bounds is all collision needs outside L rooms
    r->shape = 1;
    const Blob* gb = rec_blob(rec, 6);
    if (gb->size >= 44) {
        // the current descriptor's flags (Room+8 -> RoomDescriptor+0x50) go into
        // is_desc(g, room_index): import_game sets them once room_index is known
        r->deco_seed = G(uint32_t, gb->b, 28);
        r->spawn_seed = G(uint32_t, gb->b, 32);
        r->award_seed = G(uint32_t, gb->b, 36);
    }
    return G(uint64_t, b, 0x8);
}

static void import_mt(IsMt* m, const Rec* r) {
    memcpy(m->mt, r->mt, sizeof(m->mt));
    m->mti = r->mt_index;
}

// The creeps (0x16..0x1a), the player's creeps (white 0x2c, black 0x2d, red 0x2e, green 0x35)
// and the slippery creep (0x5e). Entity_Effect::Init leaves their height and fall alone and
// their update never reads them, so a recycled effect object keeps its previous occupant's
// values there.
static int effect_creep(int variant) {
    return (uint32_t)(variant - 0x16) < 5 || variant == 0x2c || variant == 0x2d
        || variant == 0x2e || variant == 0x35 || variant == 0x5e;
}

// The whole modelled state of an 'F' record: room, MT, player and the update list
// (only the entity types the sim has are kept, in the game's order)
static int effect_modelled(int variant) {
    // the creeps, the roundy's waves (0x3d, 0x43), the ambient dust (0x15), the Duke of
    // Flies' fly (0x21), X-Ray Vision's wall hole (0x24), the gaper's blood explosion
    // (0x33), the red candle flame (0x34), the dark fire's ember (0x42), Evil Eye's eye
    // (0x54) and the player creeps Lil Spewer chains (white 0x2c, black 0x2d, green 0x35)
    return effect_creep(variant) || variant == 0x3d || variant == 0x43 || variant == 0x15
        || variant == 0x21 || variant == 0x24 || variant == 0x33 || variant == 0x34
        || variant == 0x42 || variant == 0x54 || variant == 0x2c || variant == 0x2d
        || variant == 0x35;
}

static int modelled(int type, int variant) {
    if (type == 1000) {
        return effect_modelled(variant);
    }
    return type == 1 || type == 2 || type == 3 || type == 4 || type == 5 || type == 6
        || type == 7 || type == 9 || (uint32_t)(type - 10) < 0x3de;
}

// The game's update list of the frame in order: the modelled entities' slots and the
// entities the sim does not model (effects), so their records are consumed where they are;
// list_light marks the unmodelled ones that are Room::PreRenderShadows light sources
// The NPC's EvadeTarget cell set (NPCAI_Pathfinder+0x750) is a std::set whose nodes live on
// the heap, so the entity dump the trace carries has none of it. Its entries live for 30
// game frames and decide which cells are retried (a tried cell counts -0.7 instead of +1
// towards the loop's bound), so the sim's own set has to survive the frame import: it is
// saved per entity address (which the import rebuilds) and its seed and put back after.
// The tear hit set at +0x770 and familiar contact set at +0x1100 are likewise on the
// heap, as is a familiar's ANM2 layer scale (BBF's regrowth). Preserve them by room index
// and spawn seed across frame imports.
typedef struct SeenState {
    uint64_t addr;
    uint32_t seed;
    int type;
    int index;
    int n_hit;
    int hit[IS_MAX_ENT];
    uint64_t seen[8];
    float layer_off;
    float layer_scale;
} SeenState;
static SeenState seen_state[IS_MAX_ENT];

static void save_seen(const IsGame* g) {
    for (int s = 0; s < IS_MAX_ENT; s++) {
        seen_state[s].addr = slot_addr[s];
        seen_state[s].seed = g->ent[s].init_seed;
        seen_state[s].type = g->ent[s].type;
        seen_state[s].index = g->ent[s].index;
        seen_state[s].layer_off = g->ent[s].u.eff.layer_off;
        if (g->ent[s].type == 2) {
            seen_state[s].n_hit = g->ent[s].u.tear.n_hit;
            memcpy(seen_state[s].hit, g->ent[s].u.tear.hit, sizeof(seen_state[s].hit));
        } else if (g->ent[s].type == 3) {
            seen_state[s].n_hit = g->ent[s].u.familiar.n_hit;
            memcpy(seen_state[s].hit, g->ent[s].u.familiar.hit,
                sizeof(g->ent[s].u.familiar.hit));
            seen_state[s].layer_scale = g->ent[s].u.familiar.layer_scale;
        }
        memcpy(seen_state[s].seen, g->ent[s].u.npc.pf.seen, sizeof(seen_state[s].seen));
    }
}

static void keep_seen(IsGame* g) {
    for (int s = 0; s < IS_MAX_ENT; s++) {
        if (!slot_addr[s]) {
            continue;
        }
        for (int k = 0; k < IS_MAX_ENT; k++) {
            if (g->ent[s].type == 2 && seen_state[k].type == 2
                    && seen_state[k].seed == g->ent[s].init_seed
                    && seen_state[k].index == g->ent[s].index) {
                g->ent[s].u.tear.n_hit = seen_state[k].n_hit;
                memcpy(g->ent[s].u.tear.hit, seen_state[k].hit, sizeof(seen_state[k].hit));
            }
            if (g->ent[s].type == 3 && seen_state[k].type == 3
                    && seen_state[k].seed == g->ent[s].init_seed
                    && seen_state[k].index == g->ent[s].index) {
                g->ent[s].u.familiar.n_hit = seen_state[k].n_hit;
                memcpy(g->ent[s].u.familiar.hit, seen_state[k].hit,
                    sizeof(g->ent[s].u.familiar.hit));
                g->ent[s].u.familiar.layer_scale = seen_state[k].layer_scale;
            }
            // an effect's layer offset (ANM2 LayerState, heap) drives the fly's death
            // spiral and no entity dump carries it
            if (g->ent[s].type == 1000 && seen_state[k].type == 1000
                    && seen_state[k].seed == g->ent[s].init_seed
                    && seen_state[k].index == g->ent[s].index) {
                g->ent[s].u.eff.layer_off = seen_state[k].layer_off;
            }
            if (seen_state[k].addr == slot_addr[s]
                    && seen_state[k].seed == g->ent[s].init_seed) {
                memcpy(g->ent[s].u.npc.pf.seen, seen_state[k].seen,
                    sizeof(seen_state[k].seen));
            }
        }
    }
}

static int list_slot[MAX_ENTS], list_type[MAX_ENTS], list_var[MAX_ENTS];
static uint32_t list_seed[MAX_ENTS];
static uint8_t list_light[MAX_ENTS];
static int n_list;

// the floor's generation state (blob 9), parsed below: see import_level_state
static void import_level_state(IsGame* g, const Blob* b);

// Blob 15 was taken by two recorders at once: the ItemPool's pill state (72, 80 or 84 bytes)
// and the player's per-card RNG vector (880 bytes: 55 cards), which now records as 17
static const Blob* pill_pool_blob(const Rec* r) {
    const Blob* b = rec_blob(r, 15);
    return b != NULL && (b->size == 72 || b->size == 80 || b->size == 84) ? b : NULL;
}

static const Blob* card_rng_blob(const Rec* r) {
    const Blob* b = rec_blob(r, 17);
    return b != NULL ? b : pill_pool_blob(r) == NULL ? rec_blob(r, 15) : NULL;
}

static void import_pill_pool(IsGame* g, const Rec* r) {
    const Blob* b = pill_pool_blob(r);
    if (b != NULL) {
        g->pill_rng.seed = G(uint32_t, b->b, 0);
        g->pill_rng.s0 = G(uint32_t, b->b, 4);
        g->pill_rng.s1 = G(uint32_t, b->b, 8);
        g->pill_rng.s2 = G(uint32_t, b->b, 12);
        for (int i = 0; i < 14; i++) {
            g->pill_effect[i] = G(int32_t, b->b, 16 + 4 * i);
        }
        if (b->size >= 80) {
            g->voice_mode = G(int32_t, b->b, 76);
            // Seeds::SetStartSeed's stage seeds from the run's start seed (Game+0xbc44), for
            // GetZodiacEffect (Seeds' own RNG stays the harness' business)
            IsRng sr = is_rng(G(uint32_t, b->b, 72), 0x1b);
            for (int i = 0; i < 13; i++) {
                g->seeds.stage[i] = is_rng_next(&sr);
            }
        }
    }
}

static uint64_t import_game(IsGame* g, const Rec* r) {
    save_seen(g);
    // every slot's cell-cost entry is given back: the import re-creates the NPCs (and
    // their costs) from the trace
    memset(g->pf_cost_own, 0, sizeof(g->pf_cost_own));
    memset(g->pf_cost_used, 0, sizeof(g->pf_cost_used));
    memset(g->homing, 0, sizeof(g->homing));
    memset(g->ent, 0, sizeof(g->ent));
    uint64_t desc = import_room(&g->room, r);
    import_mt(&g->mt, r);
    import_pill_pool(g, r);
    const uint8_t* rb = rec_blob(r, 1)->b;
    const uint8_t* gb = rec_blob(r, 6)->b;
    if (rec_blob(r, 10) != NULL) {
        import_level_state(g, rec_blob(r, 10));  // the doorway traces' floor dump
    }
    g->frame = r->game_frame;
    g->stage = G(int, gb, 0);
    g->stage_type = G(int, gb, 4);
    g->difficulty = G(int, gb, 8);
    g->victory_laps = G(int, gb, 12);
    g->challenge = G(int, gb, 16);
    g->debug_flags = G(uint32_t, gb, 20);
    if (rec_blob(r, 6)->size >= 44) {
        g->room_index = G(int, gb, 40);
        // Room+8 is the level's descriptor of the room it is in; its flags (clear bit,
        // spikes summoned, the first-visit rolls) are the only copy the game has
        is_desc(g, g->room_index)->flags = (uint32_t)G(int, gb, 24);
        if (g->lev.n_room > 0) {
            int data = is_desc(g, g->room_index)->data;
            if (0 <= data && data < IS_N_ROOMCFG) {
                g->room.shape = IS_TAB(IS_ROOMCFG)[data].shape;
            }
        }
        if (g->lev.n_room > 0) {
            for (int slot = 0; slot < 8; slot++) {
                if (g->room.door_cell[slot] < 0) {
                    g->room.door_cell[slot] = (int16_t)is_door_grid_index(slot, g->room.w,
                        g->room.h, g->room.shape);
                }
            }
            // a door cell outside Room's door pointers (one a grid restore brought back that
            // no make_door took up) still belongs to the slot whose wall cell it is in
            for (int k = 0; k < r->n_blobs; k++) {
                const Blob* gr = &r->blobs[k];
                if (gr->tag != 2 || g->room.grid[gr->addr].type != IS_GRID_DOOR) {
                    continue;
                }
                for (int slot = 0; slot < 8; slot++) {
                    if (g->room.door_cell[slot] == (int16_t)gr->addr
                            && !((g->room.door_made >> slot) & 1)) {
                        g->room.grid[gr->addr].door = (uint8_t)slot;
                        import_door(&g->room.door[slot], gr->b);
                    }
                }
            }
        }
    }
    // traces before the light pass inputs were recorded on the game's default options
    // (lighting on) in unlit, uncursed rooms
    g->lighting = 1;
    g->darkness = 0.0f;
    g->curses = 0;
    if (rec_blob(r, 6)->size >= 56) {
        g->lighting = G(uint8_t, gb, 44);
        g->darkness = G(float, gb, 48);
        g->curses = G(uint32_t, gb, 52);
    }
    // the recorder's runs are Game::StartDebug launches: manager mode 2 and the debug
    // unlock byte (g_Game+0x215ea5) make PersistentGameData::Unlocked answer 1 for every
    // achievement (the 'F' blob does not carry them; the 'L' blob does)
    g->lin.manager_mode = 2;
    g->lin.ea5 = 1;
    g->room_loaded = G(uint8_t, rb, 0);
    g->room_first_visit = G(uint8_t, rb, 1);
    g->room_plates = G(uint8_t, rb, 0x416d);
    g->first_enemy_dead = G(uint8_t, rb, 0x41b0);
    g->room.backdrop = G(int, rb, 0x2a08);   // Room::GetBackdropType (the alt rocks' kind)
    g->room_start = G(int, rb, 0x159c);
    g->next_index = G(int, rb, 0x15c8);
    const Blob* db = rec_blob(r, 7);
    g->shop_discount = db ? G(uint32_t, db->b, 4) : 0;
    g->n_order = 0;
    n_list = 0;
    memset(slot_addr, 0, sizeof(slot_addr));
    int slot[MAX_ENTS];
    for (int i = 0, s = 1; i < r->n_ents; i++) {
        slot[i] = r->ents[i].type == 1 ? 0 : modelled(r->ents[i].type,
            G(int, r->ents[i].b, 0x34)) ? s++ : -1;
        assert(slot[i] < IS_MAX_ENT);
        if (slot[i] >= 0) {
            slot_addr[slot[i]] = r->ents[i].addr;
            // the list in the trace's order, built before the entities are imported: a
            // spawn from the import (EvaluateItems' familiars) appends after them, and
            // the spawn's own free-slot search cannot take a slot the trace still needs
            g->order[g->n_order++] = slot[i];
        }
        list_slot[n_list] = slot[i];
        list_type[n_list] = r->ents[i].type;
        list_var[n_list] = G(int, r->ents[i].b, 0x34);
        list_seed[n_list] = G(uint32_t, r->ents[i].b, 0x720);
        list_light[n_list] = slot[i] < 0 && is_light_source(r->ents[i].type,
            G(int, r->ents[i].b, 0x34), G(uint64_t, r->ents[i].b, 0x540),
            G(float, r->ents[i].b, 0x6a4));
        n_list++;
    }
    for (int i = 0; i < r->n_ents; i++) {
        const Ent* e = &r->ents[i];
        if (slot[i] < 0) {
            continue;
        }
        import_ent(&g->ent[slot[i]], e->b);
        const IsEnt* ie = &g->ent[slot[i]];
        if (is_enemy(ie) || (ie->type == 3 && ie->variant == 0x43)) {
            // the pathfinder's cells, int32 in the game's NPCAI_Pathfinder, int16 here (the
            // Punching Bag's pathfinder is the familiar's at +0x930)
            int at = ie->type == 3 ? 0x960 : 0x778;
            int16_t* costs = is_pf_costs(g, slot[i]);
            for (int k = 0; k < IS_GRID_MAX; k++) {
                costs[k] = (int16_t)G(int32_t, e->b, at + 4 * k);
            }
        }
        import_damage(&g->ent[slot[i]], r, e->addr);
        if (e->type == 7) {
            const Blob* hb = homing_blob(r, e->addr);
            if (hb != NULL) {
                decode_homing(is_homing_alloc(g, &g->ent[slot[i]].u.laser), e->b, hb);
            }
        }
        if (e->type == 0x13 || e->type == 0x59 || e->type == 0xef || e->type == 0x3e) {
            import_trail(&g->ent[slot[i]], r, e->addr);
        }
        if (e->type == 1) {
            import_player(&g->player, e->b, g->ent[slot[i]].sprite.file);
            import_effects(&g->player, rec_blob(r, 20));
            const Blob* swallowed = rec_blob(r, 19);
            if (swallowed != NULL) {
                assert(swallowed->size <= sizeof(g->player.swallowed_trinkets));
                memcpy(g->player.swallowed_trinkets, swallowed->b, swallowed->size);
            }
            const Blob* pills = rec_blob(r, 16);
            if (pills != NULL) {
                assert(pills->size == sizeof(g->player.pill_count));
                for (int k = 0; k < 47; k++) {
                    g->player.pill_count[k] = G(int32_t, pills->b, 4 * k);
                }
            } else {
                memset(g->player.pill_count, 0, sizeof(g->player.pill_count));
            }
            uint64_t target = G(uint64_t, e->b, 0x2ea8);
            g->player.target_trapdoor = -1;
            if (target) {
                for (int k = 0; k < g->room.w * g->room.h; k++) {
                    if (G(uint64_t, rb, 0x30 + 8 * k) == target) {
                        g->player.target_trapdoor = k;
                        break;
                    }
                }
                assert(g->player.target_trapdoor >= 0);
            }
            const Blob* rng = rec_blob(r, 12);
            if (rng != NULL) {
                // the per-collectible RNG vector (blob 12): its seeds come from the spawn
                // seed, so the sim imports them like the collectible counts
                int n = (int)(rng->size / 16);
                assert(n <= IS_MAX_COLLECTIBLE);
                for (int k = 0; k < n; k++) {
                    g->player.item_rng[k].seed = G(uint32_t, rng->b, 16 * k);
                    g->player.item_rng[k].s0 = G(uint32_t, rng->b, 16 * k + 4);
                    g->player.item_rng[k].s1 = G(uint32_t, rng->b, 16 * k + 8);
                    g->player.item_rng[k].s2 = G(uint32_t, rng->b, 16 * k + 12);
                }
                // the per-trinket vector, which no blob records, follows from it at the
                // trace's first import; the sim keeps it from there
                if (g->player.trinket_rng[0].s0 == 0) {
                    is_derive_trinket_rngs(&g->player);
                }
            }
            const Blob* cards = card_rng_blob(r);
            if (cards != NULL) {
                int n = (int)(cards->size / 16);
                assert(n <= IS_N_CARDS);
                for (int k = 0; k < n; k++) {
                    g->player.card_rng[k].seed = G(uint32_t, cards->b, 16 * k);
                    g->player.card_rng[k].s0 = G(uint32_t, cards->b, 16 * k + 4);
                    g->player.card_rng[k].s1 = G(uint32_t, cards->b, 16 * k + 8);
                    g->player.card_rng[k].s2 = G(uint32_t, cards->b, 16 * k + 12);
                }
            }
        }
    }
    // the item list: AddCollectible outside the sim (a Lua call between frames, or a
    // pickup path the sim does not drive) reaches it here, and each newly added item's
    // cache flags re-run the stat blocks. It runs after every imported slot is filled:
    // EvaluateItems' check_familiar must see the room's own familiars before it spawns
    const Blob* ib = items_of(r);
    if (ib != NULL) {
        int n = (int)(ib->size / 4);
        assert(n <= IS_MAX_COLLECTIBLE);
        uint32_t d = 0;
        for (int k = 0; k < n; k++) {
            int v = G(int, ib->b, 4 * k);
            if (v != g->player.n_collectible[k]) {
                const IsItemCfg* c = is_item_config(k);
                d |= c != NULL ? c->cache : 0;
                g->player.n_collectible[k] = (int16_t)v;
            }
        }
        if (d != 0) {
            g->player.dirty |= d;
            is_evaluate_items(g);
        }
    }
    import_door_anims(g, r);   // after the player's items: the arcade door check reads them
    // the falling ambient drips (effect variant 0x29) already in the room: their landing
    // sound follows from the state the import carries (the sim schedules its own spawns),
    // played where the drip is in the list
    for (int i = 0, ord = 0; i < r->n_ents; i++) {
        const Ent* e = &r->ents[i];
        if (e->type == 1000 && G(int, e->b, 0x34) == 0x29) {
            is_drip_adopt(g, G(uint32_t, e->b, 0x720), G(float, e->b, 0x664),
                G(float, e->b, 0x688), G(float, e->b, 0x65c), ord);
        }
        ord += slot[i] >= 0;
    }
    keep_seen(g);
    g->room_enemies = G(int, rb, 0x16b8);
    g->room_enemies_new = G(int, rb, 0x16b4);
    // Game+0xbb78 the Fortunes RNG (blob 13; traces recorded before it do not reach the
    // fortune paper, so a missing blob leaves it zero)
    if (rec_blob(r, 13) != NULL) {
        const uint8_t *fb = rec_blob(r, 13)->b;
        g->fortunes_rng.seed = G(uint32_t, fb, 0);
        g->fortunes_rng.s0 = G(uint32_t, fb, 4);
        g->fortunes_rng.s1 = G(uint32_t, fb, 8);
        g->fortunes_rng.s2 = G(uint32_t, fb, 12);
    }
    // Room::Update's clear branch reads the level's descriptor indices, its state flags
    // and Manager+0x228; traces recorded before those were added leave them zero
    g->room.list_index = 0;
    g->lev.last_boss = 0;
    g->level_state = 0;
    g->manager_228 = 0;
    if (rec_blob(r, 6)->size >= 76) {
        g->room.list_index = G(int, gb, 56);
        g->lev.last_boss = G(int, gb, 60);
        g->level_state = G(uint64_t, gb, 64);
        g->manager_228 = G(int, gb, 72);
        if (rec_blob(r, 6)->size >= 80) {
            // the clear award's L-room test: the descriptor's RoomConfig Shape
            is_desc(g, g->room_index)->cfg_shape = (int8_t)G(int, gb, 76);
        }
        if (rec_blob(r, 6)->size >= 108) {
            // the devil room chance's inputs and the level's second RNG it is rolled on
            // (cmp_devil compares them at every frame first)
            g->lev.rng2.seed = G(uint32_t, gb, 80);
            g->lev.rng2.s0 = G(uint32_t, gb, 84);
            g->lev.rng2.s1 = G(uint32_t, gb, 88);
            g->lev.rng2.s2 = G(uint32_t, gb, 92);
            g->devil_disabled = (uint8_t)G(int, gb, 96);
            g->last_devil_stage = G(int, gb, 100);
            g->room.red_heart_damage = (uint8_t)G(int, gb, 104);
        }
        if (rec_blob(r, 6)->size >= 112) {
            g->lev.add_angel_chance = G(float, gb, 108);
        }
    }
    // the run's History (blob 18: 24-byte HistoryItems, the collectible at +4; cmp_devil
    // compares it first); a trace recorded before it takes the held collectibles
    const Blob* hb = rec_blob(r, 18);
    for (int id = 0; id < IS_MAX_COLLECTIBLE; id++) {
        g->history[id] = hb == NULL && g->player.n_collectible[id] > 0;
    }
    for (uint32_t k = 0; hb != NULL && k + 24 <= hb->size; k += 24) {
        int id = G(int, hb->b, k + 4);
        assert(0 <= id && id < IS_MAX_COLLECTIBLE);
        g->history[id] = 1;
    }
    is_update_zodiac(g);
    return desc;
}

// The first differences are printed (ISAAC_DIFFS of them, default 30)
typedef struct Diff {
    long checks, bad;
    int printed;
} Diff;

static int diff_cap = 30;
static int cmp_kind = -1;
static void cmp_f(Diff* d, const char* what, int frame, float sim, float game) {
    d->checks++;
    if (memcmp(&sim, &game, 4) != 0) {
        d->bad++;
        if (d->printed++ < diff_cap) {
            printf("  frame %d type %d %s: sim %a game %a\n", frame, cmp_kind, what, sim, game);
        }
    }
}

static void cmp_i(Diff* d, const char* what, int frame, long sim, long game) {
    d->checks++;
    if (sim != game) {
        d->bad++;
        if (d->printed++ < diff_cap) {
            printf("  frame %d %s: sim %ld game %ld\n", frame, what, sim, game);
        }
    }
}

static void cmp_homing_v2(Diff* d, int frame, const char* name, V2 sim, V2 game) {
    cmp_f(d, name, frame, sim.x, game.x);
    cmp_f(d, name, frame, sim.y, game.y);
}

static void cmp_homing(Diff* d, const IsGame* g, int frame, const IsEnt* e,
        const Ent* recorded, const Rec* r) {
    const Blob* bl = homing_blob(r, recorded->addr);
    if (bl == NULL) {
        return;
    }
    int index = e->u.laser.homing;
    cmp_i(d, "homing present", frame, index >= 0, 1);
    if (index < 0) {
        return;
    }
    assert(index < IS_MAX_HOMING_LASERS && g->homing[index].used);
    const IsHomingLaser* s = &g->homing[index];
    IsHomingLaser t = {0};
    decode_homing(&t, recorded->b, bl);
    cmp_homing_v2(d, frame, "homing start", s->start, t.start);
    cmp_homing_v2(d, frame, "homing end", s->end, t.end);
    cmp_f(d, "homing radius", frame, s->radius, t.radius);
    cmp_f(d, "homing length", frame, s->length, t.length);
    cmp_i(d, "homing laser type", frame, s->laser_type, t.laser_type);
    const int ns[] = {s->sample_count, s->original_count, s->previous_count, s->bezier_count};
    const int nt[] = {t.sample_count, t.original_count, t.previous_count, t.bezier_count};
    const V2* vs[] = {s->samples, s->original, s->previous};
    const V2* vt[] = {t.samples, t.original, t.previous};
    const char* names[] = {"homing samples", "homing original", "homing previous",
        "homing bezier"};
    for (int i = 0; i < 4; i++) {
        cmp_i(d, names[i], frame, ns[i], nt[i]);
        assert(ns[i] >= 0 && ns[i] <= (i == 3 ? IS_HOMING_BEZIER_POINTS : IS_HOMING_SAMPLES));
        int n = ns[i] < nt[i] ? ns[i] : nt[i];
        for (int j = 0; j < n; j++) {
            if (i < 3) {
                cmp_homing_v2(d, frame, names[i], vs[i][j], vt[i][j]);
            } else {
                cmp_homing_v2(d, frame, names[i], s->bezier[j].pos, t.bezier[j].pos);
                cmp_homing_v2(d, frame, names[i], s->bezier[j].in, t.bezier[j].in);
                cmp_homing_v2(d, frame, names[i], s->bezier[j].out, t.bezier[j].out);
            }
        }
    }
}

// The level state flags the sim keeps (Level+0x9a70 bits 0/1 a beggar killed, 2 red-heart
// damage, 5 any damage, 6 a shop fight) and, in the traces that record them, the devil room
// chance's other inputs, the level's second RNG its roll draws and the run's History
static void cmp_devil(Diff* d, const IsGame* g, const Rec* r) {
    const Blob* b = rec_blob(r, 6);
    int frame = r->isaac_frame;
    if (b->size >= 76) {
        cmp_i(d, "level_state", frame, (long)(g->level_state & 0x67),
            (long)(G(uint64_t, b->b, 64) & 0x67));
    }
    if (b->size >= 108) {
        cmp_i(d, "rng2.seed", frame, g->lev.rng2.seed, G(uint32_t, b->b, 80));
        cmp_i(d, "devil_disabled", frame, g->devil_disabled, G(int, b->b, 96));
        cmp_i(d, "last_devil_stage", frame, g->last_devil_stage, G(int, b->b, 100));
        cmp_i(d, "red_heart_damage", frame, g->room.red_heart_damage, G(int, b->b, 104));
    }
    const Blob* hb = rec_blob(r, 18);
    if (hb != NULL) {
        uint8_t game[IS_MAX_COLLECTIBLE] = {0};
        for (uint32_t k = 0; k + 24 <= hb->size; k += 24) {
            int id = G(int, hb->b, k + 4);
            assert(0 <= id && id < IS_MAX_COLLECTIBLE);
            game[id] = 1;
        }
        for (int id = 0; id < IS_MAX_COLLECTIBLE; id++) {
            if (g->history[id] || game[id]) {
                cmp_i(d, "history", frame, (long)(g->history[id] * 1000 + id),
                    (long)(game[id] * 1000 + id));
            }
        }
    }
}

#define CMP_F(field) cmp_f(d, #field, frame, s->field, g.field)
#define CMP_I(field) cmp_i(d, #field, frame, s->field, g.field)

static int slot_index[IS_MAX_ENT];   // the slot's entity Index (+0x28)

static void map_slot_addrs(const Rec* r) {
    memset(slot_addr, 0, sizeof(slot_addr));
    memset(slot_index, 0, sizeof(slot_index));
    for (int i = 0, s = 1; i < r->n_ents; i++) {
        int slot = r->ents[i].type == 1 ? 0 : modelled(r->ents[i].type,
            G(int, r->ents[i].b, 0x34)) ? s++ : -1;
        if (slot >= 0) {
            slot_addr[slot] = r->ents[i].addr;
            slot_index[slot] = G(int, r->ents[i].b, 0x28);
        }
    }
}

// The Index (+0x28, the room's spawn counter) of the entity a slot's pointer resolves to,
// or -1: the slots themselves shift between imports when the list changes, so the links
// are compared by the target's Index
static int link_index(const IsGame* g, int slot) {
    return slot >= 0 ? slot_index[slot] : -1;
}

static void cmp_ent(Diff* d, const IsGame* game, int frame, const IsEnt* s,
        const uint8_t* b, int seeded) {
    IsEnt g;
    import_ent(&g, b);
    cmp_kind = s->type;
    CMP_F(pos.x);
    CMP_F(pos.y);
    CMP_F(vel.x);
    CMP_F(vel.y);
    CMP_I(grid_hit);
    CMP_I(flip_x);
    CMP_I(dead);
    CMP_F(size);
    CMP_F(coll_damage);
    CMP_I(index);
    CMP_I(variant);
    if (s->type == 1) {
        CMP_F(grid_normal.x);
        CMP_F(grid_normal.y);
        CMP_I(grid_coll);   // the flying block's class
    }
    if (is_enemy(s)) {
        CMP_F(hp);
        CMP_I(visible);
        CMP_F(friction);
        CMP_F(target_pos.x);
        CMP_F(target_pos.y);
        CMP_I(grid_coll);
        CMP_I(ent_hit);
        CMP_I(n_damage);
        CMP_F(damage_taken);
        CMP_I(u.npc.state);
        CMP_I(u.npc.saved_state);
        CMP_I(u.npc.state_frame);
        CMP_I(u.npc.appear_frame);
        CMP_F(u.npc.v1.x);
        CMP_F(u.npc.v1.y);
        CMP_F(u.npc.v2.x);
        CMP_F(u.npc.v2.y);
        CMP_I(u.npc.i1);
        CMP_I(u.npc.i2);
        CMP_I(u.npc.ed0);
        CMP_I(u.npc.ed8);
        CMP_F(u.npc.ai_speed);
        CMP_F(u.npc.held_target.x);
        CMP_F(u.npc.held_target.y);
        CMP_F(u.npc.pf.target.x);
        CMP_F(u.npc.pf.target.y);
        CMP_F(u.npc.pf.dir.x);
        CMP_F(u.npc.pf.dir.y);
        CMP_I(u.npc.pf.axis);
        CMP_I(u.npc.pf.axis_stuck);
        CMP_I(u.npc.pf.frame);
        CMP_I(u.npc.pf.grid);
        CMP_I(u.npc.pf.repath);
        CMP_I(u.npc.pf.random);
        CMP_I(u.npc.pf.direct);
        CMP_I(u.npc.pf.found);
        CMP_F(u.npc.pf.last.x);
        CMP_F(u.npc.pf.last.y);
        CMP_I(u.npc.pf.crush);
        CMP_I(u.npc.pf.evade);
        CMP_F(u.npc.pf.penalty);
        CMP_F(u.npc.pf.fear);
        CMP_I(u.npc.champion);
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
    }
    if (s->type == 3) {
        if (!seeded) {
            // a 'U' record carries only the seeded entity, so a familiar's Parent/Child
            // pointers to the rest of the room cannot be resolved from it (a link made by
            // a spawn during the same frame points outside the record); the links are
            // compared at every 'F', where the record holds the whole list
            cmp_i(d, "parent index", frame,
                s->parent >= 0 ? game->ent[s->parent].index : -1,
                link_index(game, g.parent));
            cmp_i(d, "child index", frame, s->child >= 0 ? game->ent[s->child].index : -1,
                link_index(game, g.child));
        }
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_I(visible);
        CMP_I(flags);
        CMP_F(friction);
        CMP_I(u.familiar.fire_cooldown);
        CMP_I(u.familiar.head_frame_delay);
        CMP_I(u.familiar.move_direction);
        CMP_I(u.familiar.shoot_direction);
        CMP_I(u.familiar.last_direction);
        CMP_F(u.familiar.orbit_angle_offset);
        CMP_F(u.familiar.orbit_dist.x);
        CMP_F(u.familiar.orbit_dist.y);
        CMP_F(u.familiar.orbit_speed);
        CMP_I(u.familiar.orbit_layer);
        CMP_I(u.familiar.is_follower);
        CMP_I(u.familiar.is_delayed);
        CMP_I(u.familiar.coins);
        CMP_I(u.familiar.hearts);
        CMP_I(u.familiar.keys);
        CMP_I(u.familiar.state);
        CMP_I(u.familiar.room_clear_count);
        CMP_F(u.familiar.f_10f0.x);
        CMP_F(u.familiar.f_10f0.y);
        CMP_I(u.familiar.f_10f8);
        CMP_I(u.familiar.spawn_countdown);
        CMP_I(u.familiar.fly);
        CMP_I(u.familiar.f_1140);
        CMP_I(u.familiar.delirium);
        CMP_I(u.familiar.delayed_idx);
    }
    if (s->type == 6) {
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_I(visible);
        CMP_I(subtype);
        CMP_F(friction);
        CMP_F(mass);
        CMP_F(shadow);
        CMP_F(size_multi.x);
        CMP_F(size_multi.y);
        CMP_F(pos_offset.x);
        CMP_F(pos_offset.y);
        CMP_F(target_pos.x);
        CMP_F(target_pos.y);
        CMP_I(u.slot.state);
        CMP_I(u.slot.prize);
        CMP_I(u.slot.cup);
        CMP_I(u.slot.timer);
        CMP_I(u.slot.paid);
        CMP_I(u.slot.inserts);
        CMP_I(u.slot.jam);
        CMP_I(u.slot.jam_count);
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
    }
    if (s->type == 1000) {
        CMP_I(visible);
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_F(friction);
        if (!effect_creep(s->variant)) {
            CMP_F(u.eff.height);
            CMP_F(u.eff.falling_speed);
            CMP_F(u.eff.falling_accel);
        }
        CMP_F(u.eff.sprite_scale.x);
        CMP_F(u.eff.sprite_scale.y);
        CMP_I(u.eff.state);
        CMP_F(u.eff.min_radius);
        CMP_F(u.eff.max_radius);
        CMP_I(u.eff.timeout);
        CMP_I(u.eff.lifespan);
        CMP_I(u.eff.is_following);
        CMP_F(u.eff.follow_offset.x);
        CMP_F(u.eff.follow_offset.y);
        CMP_F(u.eff.rotation);
        CMP_F(u.eff.scale);
        if (s->spawner_type == 3 && s->spawner_variant == 0x7d) {
            CMP_F(u.eff.spew_dir.x);
            CMP_F(u.eff.spew_dir.y);
            CMP_I(u.eff.spew_left);
            CMP_F(u.eff.spew_damage);
            CMP_F(u.eff.spew_scale);
            CMP_I(u.eff.spew_timeout);
            CMP_I(u.eff.spew_state);
        }
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
    }
    if (s->type == 4) {
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_I(visible);
        CMP_F(friction);
        CMP_F(mass);
        CMP_F(shadow);
        CMP_I(u.bomb.pit_state);
        CMP_I(u.bomb.pit_timer);
        CMP_I(u.bomb.countdown);
        CMP_I(u.bomb.c744);
        CMP_F(u.bomb.explosion_damage);
        CMP_F(u.bomb.arc_vel);
        CMP_I(u.bomb.bounces);
        CMP_I(u.bomb.c754);
        CMP_I(u.bomb.flags);
        CMP_I(u.bomb.is_fetus);
        CMP_F(u.bomb.radius_mult);
        CMP_I(u.bomb.follow);
        CMP_F(pos_offset.x);
        CMP_F(pos_offset.y);
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
    }
    if (s->type == 0x19 || s->type == 27 || s->type == 225 || s->type == 240 || s->type == 241
            || s->type == 242 || s->type == 304 || s->type == 281) {
        CMP_F(sprite_rotation);
    }
    if (s->type == 5) {
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_I(u.pickup.price);
        CMP_I(u.pickup.charge);
        CMP_I(u.pickup.timeout);
        CMP_I(u.pickup.wait);
        CMP_I(u.pickup.touched);
        CMP_I(u.pickup.auto_update_price);
        CMP_I(u.pickup.shop_item_id);
        CMP_I(u.pickup.c44);
        CMP_I(u.pickup.delay);
        CMP_I(u.pickup.magnet);
        CMP_I(u.pickup.anim_state);
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
        if (s->variant == 100) {
            CMP_I(sprite.overlay.anim);
            CMP_F(sprite.overlay.position);
            CMP_I(sprite.overlay.playing);
        }
        CMP_F(friction);
        CMP_F(mass);
        CMP_F(shadow);
    }
    if (s->type == 7) {
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_I(visible);
        CMP_I(subtype);
        CMP_F(u.laser.offset.x);
        CMP_F(u.laser.offset.y);
        CMP_F(u.laser.depth);
        CMP_F(u.laser.sprite_scale);
        CMP_F(u.laser.parent_offset.x);
        CMP_F(u.laser.parent_offset.y);
        CMP_F(u.laser.start_angle);
        CMP_F(u.laser.angle);
        CMP_F(u.laser.last_angle);
        CMP_I(u.laser.tear_flags);
        CMP_I(u.laser.sample_flags);
        CMP_I(u.laser.bounce);
        CMP_I(u.laser.timeout);
        CMP_I(u.laser.first_update);
        CMP_I(u.laser.sample);
        CMP_I(u.laser.shrink);
        CMP_F(u.laser.length);
        CMP_F(u.laser.curve);
        CMP_F(u.laser.radius);
        CMP_I(u.laser.rotating);
        CMP_I(u.laser.rot_delay);
        CMP_F(u.laser.rot_degrees);
        CMP_F(u.laser.rot_speed);
        CMP_F(u.laser.max_distance);
        CMP_I(u.laser.homing_type);
        CMP_F(u.laser.end.x);
        CMP_F(u.laser.end.y);
        CMP_I(u.laser.no_follow);
        CMP_F(u.laser.black_hp_chance);
        CMP_I(u.laser.multidim);
        CMP_I(u.laser.c878);
        CMP_I(u.laser.one_hit);
        CMP_I(u.laser.grid_hit);
        CMP_I(u.laser.c87b);
        CMP_F(sprite_rotation);
        CMP_I(parent);
        CMP_F(target_pos.x);
        CMP_F(target_pos.y);
    }
    if (s->type == 9) {
        CMP_F(u.proj.height);
        CMP_F(u.proj.falling_speed);
        CMP_F(u.proj.falling_accel);
        CMP_F(u.proj.scale);
        CMP_I(u.proj.flags);
        CMP_I(u.proj.anim_key);
        CMP_I(ent_coll);
        CMP_I(grid_coll);
        CMP_F(shadow);
    }
    if (s->type == 2) {
        CMP_F(u.tear.height);
        CMP_F(u.tear.falling_speed);
        CMP_F(u.tear.homing_friction);
        CMP_I(u.tear.tear_flags);
        CMP_I(u.tear.wait_frames);
        CMP_F(u.tear.wait_vel.x);
        CMP_F(u.tear.wait_vel.y);
        CMP_I(target);
        CMP_F(u.tear.scale);
        CMP_F(u.tear.base_scale);
        CMP_I(u.tear.death_reason);
        CMP_I(u.tear.bounces);
        CMP_I(u.tear.tear_index);
        CMP_I(u.tear.multidim);
        CMP_I(u.tear.stick_target);
        CMP_I(u.tear.tz_laser);
        CMP_I(u.tear.tz_partner);
        CMP_F(u.tear.stick_diff.x);
        CMP_F(u.tear.stick_diff.y);
        // Entity_Tear::Init leaves StickTimer as it was: only a stuck tear's counts
        if (s->u.tear.stick_target >= 0) {
            CMP_I(u.tear.stick_timer);
        }
        CMP_F(u.tear.displacement.x);
        CMP_F(u.tear.displacement.y);
        CMP_F(pre_grid_vel.x);
        CMP_F(pre_grid_vel.y);
    }
}

// One grid entity: every member the sim models
static void cmp_grid(Diff* d, int frame, const IsRoom* r, int i, const uint8_t* b) {
    const IsGrid* s = &r->grid[i];
    const IsDoor* sd = s->type == IS_GRID_DOOR ? &r->door[s->door] : 0;
    IsGrid g;
    memset(&g, 0, sizeof(g));
    import_grid(&g, b);
    CMP_I(type);
    if (s->type != IS_GRID_PIT) {
        CMP_I(variant);   // a pit's Variant is the merged sprite frame (cosmetic)
    }
    CMP_I(state);
    CMP_I(coll);
    CMP_I(index);
    CMP_I(init_seed);
    CMP_I(spawn_count);
    CMP_I(vardata);
    CMP_I(initialized);
    CMP_I(created_frame);
    CMP_I(rng.seed);
    CMP_I(rng.s0);
    CMP_I(rng.s1);
    CMP_I(rng.s2);
    if (s->type == IS_GRID_TNT || s->type == IS_GRID_SPIKES
            || s->type == IS_GRID_SPIKES_ONOFF || s->type == IS_GRID_POOP) {
        CMP_I(timer);
    } else if (is_rock_type(s->type)
            && (s->type == IS_GRID_ROCK_BOMB || s->state == 3)) {
        // GridEntity_Rock+0x558 is uninitialized for the other rocks: InitSubclass writes
        // it only for the bomb rock and Update/Destroy read it only when the state is the
        // rubble's 3
        CMP_I(timer);
    }
    if (s->type == IS_GRID_FIREPLACE) {
        CMP_I(fire_cooldown);
        CMP_I(fire_frame);
    }
    if (s->type == IS_GRID_POOP) {
        CMP_I(under_player);
        CMP_I(reduced_spawn);
        CMP_I(pose);
    }
    if (s->type == IS_GRID_SPIDERWEB) {
        CMP_I(pose);
    }
    if (sd != 0) {
        IsDoor gd;
        memset(&gd, 0, sizeof(gd));
        import_door(&gd, b);
        // Room::TrySpawnDevilRoomDoor never initializes the new door's Slot field.
        if (gd.target_index != -1) {
            cmp_i(d, "slot", frame, sd->slot, gd.slot);
        }
        cmp_i(d, "cur_type", frame, sd->cur_type, gd.cur_type);
        cmp_i(d, "tgt_type", frame, sd->tgt_type, gd.tgt_type);
        cmp_i(d, "direction", frame, sd->direction, gd.direction);
        cmp_i(d, "target_index", frame, sd->target_index, gd.target_index);
        cmp_i(d, "prev_state", frame, sd->prev_state, gd.prev_state);
        cmp_i(d, "prev_variant", frame, sd->prev_variant, gd.prev_variant);
        cmp_i(d, "busted", frame, sd->busted, gd.busted);
        cmp_i(d, "extra_visible", frame, sd->extra_visible, gd.extra_visible);
    }
    if (s->type == IS_GRID_PRESSURE_PLATE) {
        // the plate's "Off"/"Switched"/"On" clock (Room's IsGridAnim pool by cell)
        IsAnimState ga;
        int file = IS_ANM2_grid_grid_pressureplate_anm2;
        import_anim(&ga, b, 0x48, 0x10, IS_TAB(IS_ANM2)[file].first_anim);
        const IsSprite* sp = 0;
        for (int k = 0; k < IS_MAX_GRID_ANIM; k++) {
            if (r->anim[k].cell == i) {
                sp = &r->anim[k].sprite;
            }
        }
        assert(sp != 0);
        cmp_i(d, "plate anim", frame, sp->base.anim, ga.anim);
        cmp_f(d, "plate position", frame, sp->base.position, ga.position);
        cmp_i(d, "plate playing", frame, sp->base.playing, ga.playing);
        cmp_i(d, "plate events_now", frame, (long)sp->base.events_now,
            (long)ga.events_now);
        cmp_i(d, "plate events_seen", frame, (long)sp->base.events_seen,
            (long)ga.events_seen);
    }
}

// The Room and its grid entities at an 'F' record
static void cmp_room(Diff* d, int frame, const IsGame* gg, const IsRoom* s, const Rec* r) {
    const uint8_t* b = rec_blob(r, 1)->b;
    IsRoom g;
    import_room(&g, r);
    CMP_I(type);
    CMP_I(w);
    CMP_I(h);
    CMP_F(left);
    CMP_F(top);
    CMP_F(right);
    CMP_F(bottom);
    CMP_F(water);
    CMP_I(clear_countdown);
    for (int i = 0; i < 2; i++) {
        cmp_f(d, "ambient_value", frame, s->ambient_value[i], g.ambient_value[i]);
        cmp_f(d, "shockwave_pos.x", frame, s->shockwave_pos[i].x, g.shockwave_pos[i].x);
        cmp_f(d, "shockwave_pos.y", frame, s->shockwave_pos[i].y, g.shockwave_pos[i].y);
        cmp_f(d, "shockwave_strength", frame, s->shockwave_strength[i], g.shockwave_strength[i]);
        cmp_f(d, "ambient_delta", frame, s->ambient_delta[i], g.ambient_delta[i]);
        cmp_i(d, "ambient_duration", frame, s->ambient_duration[i], g.ambient_duration[i]);
        cmp_i(d, "ambient_frame", frame, s->ambient_frame[i], g.ambient_frame[i]);
    }
    CMP_I(perimeter_time);
    CMP_I(room_timer);
    CMP_I(shockwave_next);
    if (rec_blob(r, 6)->size >= 44) {
        // Room+8's descriptor flags against the trace's copy
        cmp_i(d, "descriptor flags", frame,
            is_desc((IsGame*)gg, gg->room_index)->flags,
            (long)G(int, rec_blob(r, 6)->b, 24));
    }
    for (int i = 0; i < s->w * s->h; i++) {
        const Blob* gb = 0;
        for (int k = 0; k < r->n_blobs; k++) {
            if (r->blobs[k].tag == 2 && (int)r->blobs[k].addr == i) {
                gb = &r->blobs[k];
            }
        }
        int have = s->grid[i].type != IS_GRID_NULL;
        cmp_i(d, "grid entity present", frame, have, gb != 0);
        if (have && gb) {
            cmp_grid(d, frame, s, i, gb->b);
            if (s->grid[i].type == IS_GRID_FIREPLACE) {
                const IsGrid* a = &s->grid[i];
                const IsGrid* z = &g.grid[i];
                cmp_i(d, "ember count", frame, a->n_embers, z->n_embers);
                for (int j = 0; j < a->n_embers && j < z->n_embers; j++) {
                    cmp_i(d, "ember age", frame, a->ember_age[j], z->ember_age[j]);
                    cmp_i(d, "ember life", frame, a->ember_life[j], z->ember_life[j]);
                }
            }
        }
        cmp_i(d, "grid path", frame, s->grid[i].path, G(int, b, 0xe98 + 4 * i));
    }
}

static void cmp_player(Diff* d, int frame, const IsPlayer* s, const uint8_t* b,
        const Blob* items, const Blob* pills, const Blob* swallowed, const Blob* effects) {
    IsPlayer g;
    int cfg = is_config(1, G(int, b, 0x34), G(int, b, 0x38));
    import_player(&g, b, IS_TAB(IS_CONFIGS)[cfg].anm2);
    if (items != NULL) {
        int n = (int)(items->size / 4);
        assert(n <= IS_MAX_COLLECTIBLE);
        int held_sim = 0, held_game = 0;
        for (int i = 0; i < n; i++) {
            int v = G(int, items->b, 4 * i);
            cmp_i(d, "collectible count", frame, s->n_collectible[i], v);
            held_sim += s->n_collectible[i] != 0;
            held_game += v != 0;
        }
        cmp_i(d, "collectibles held", frame, held_sim, held_game);
    }
    if (pills != NULL) {
        assert(pills->size == sizeof(s->pill_count));
        for (int i = 0; i < 47; i++) {
            cmp_i(d, "pill count", frame, s->pill_count[i], G(int32_t, pills->b, 4 * i));
        }
    }
    if (swallowed != NULL) {
        assert(swallowed->size <= sizeof(s->swallowed_trinkets));
        for (uint32_t i = 0; i < swallowed->size; i++) {
            cmp_i(d, "swallowed trinket", frame, s->swallowed_trinkets[i], swallowed->b[i]);
        }
    }
    if (effects != NULL) {
        import_effects(&g, effects);
        cmp_i(d, "temporary effects", frame, s->n_effects, g.n_effects);
        for (int k = 0; k < s->n_effects && k < g.n_effects; k++) {
            cmp_i(d, "temporary effect item", frame, s->effects[k].item, g.effects[k].item);
            cmp_i(d, "temporary effect count", frame, s->effects[k].count, g.effects[k].count);
            cmp_i(d, "temporary effect cooldown", frame, s->effects[k].cooldown,
                g.effects[k].cooldown);
        }
    }
    CMP_I(effect_cache);
    CMP_I(effect_dirty);
    CMP_I(mantle_used);
    CMP_I(decoy);
    CMP_I(tractor);
    CMP_I(tech2);
    CMP_F(taurus_speed);
    CMP_I(purity);
    CMP_I(hallowed);
    CMP_I(kidney_burst);
    CMP_I(kidney_burst_len);
    CMP_I(kidney_charge);
    CMP_I(kidney_charge_len);
    CMP_I(kidney_charging);
    CMP_I(kidney_next);
    CMP_I(charge);
    CMP_I(leprosy);
    CMP_I(movement_direction);
    CMP_I(fire_direction);
    CMP_I(head_direction);
    CMP_I(fire_delay);
    // the item-derived stats are computed by EvaluateItems, not imported: compare the
    // trace's own values every frame
    cmp_i(d, "max_fire_delay", frame, s->max_fire_delay, G(int, b, 0x26e0));
    cmp_f(d, "shot_speed", frame, s->shot_speed, G(float, b, 0x26e4));
    cmp_f(d, "damage", frame, s->damage, G(float, b, 0x26f0));
    cmp_f(d, "tear_height", frame, s->tear_height, G(float, b, 0x26f4));
    cmp_f(d, "tear_falling_speed", frame, s->tear_falling_speed, G(float, b, 0x26f8));
    cmp_f(d, "tear_falling_accel", frame, s->tear_falling_accel, G(float, b, 0x26fc));
    cmp_i(d, "tear_flags", frame, (long)s->tear_flags, (long)G(uint64_t, b, 0x2700));
    cmp_f(d, "move_speed", frame, s->move_speed, G(float, b, 0x27e4));
    cmp_f(d, "luck", frame, s->luck, G(float, b, 0x27e8));
    cmp_i(d, "can_fly", frame, s->can_fly, G(uint8_t, b, 0x27ec));
    cmp_f(d, "tear_poison_damage", frame, s->tear_poison_damage, G(float, b, 0x27f8));
    cmp_i(d, "weapon_tears", frame, s->weapon_tears, G(uint8_t, b, 0x2629));
    cmp_i(d, "weapon_laser", frame, s->wflags.laser, G(int8_t, b, 0x262b));
    cmp_i(d, "tech5_timer", frame, s->tech5_timer, G(int, b, 0x26e8));
    CMP_I(head_frame_delay);
    CMP_I(item_state);
    CMP_I(item_state_timer);
    CMP_I(vampire_kills);
    CMP_I(active_item);
    CMP_I(active_charge);
    CMP_I(active_sub_charge);
    CMP_I(battery_charge);
    CMP_I(canned_item);
    CMP_I(canned_charge);
    CMP_I(canned_battery);
    CMP_I(controls_cooldown);
    CMP_I(delayed_sound);
    CMP_I(delayed_sound_timer);
    CMP_I(delayed_sound_delay);
    CMP_I(last_pill_colour);
    CMP_I(ice_frames);
    CMP_I(eye);
    CMP_I(tear_counter);
    CMP_I(shots);
    CMP_I(shoot_frames);
    CMP_I(no2_frames);
    CMP_I(tear_delay_short);
    CMP_I(epiphora_timer);
    CMP_I(epiphora_grace);
    CMP_I(epiphora_dir);
    CMP_F(last_fire_dir.x);
    CMP_F(last_fire_dir.y);
    CMP_I(hearts);
    CMP_I(extra_anim);
    CMP_I(monkey_paw);
    CMP_I(soul_hearts);
    CMP_I(damage_cooldown);
    CMP_I(total_damage_taken);
    CMP_I(extra_item);
    CMP_I(num_coins);
    CMP_I(num_blue_flies);
    CMP_I(num_blue_spiders);
    CMP_I(num_keys);
    CMP_I(num_bombs);
    CMP_I(max_hearts);
    CMP_I(eternal_hearts);
    CMP_I(black_hearts);
    CMP_I(golden_hearts);
    CMP_I(bone_hearts);
    CMP_I(held_visible);
    CMP_I(golden_slots);
    CMP_I(bone_mask);
    CMP_I(golden_key);
    CMP_I(golden_bomb);
    CMP_I(trinkets[0]);
    CMP_I(trinkets[1]);
    CMP_I(pocket_id[0]);
    CMP_I(pocket_card[0]);
    CMP_I(pocket_id[1]);
    CMP_I(pocket_card[1]);
    CMP_I(item_sprite.base.anim);
    CMP_F(item_sprite.base.position);
    CMP_I(item_sprite.base.playing);
    CMP_I(item_sprite.base.events_now);
    CMP_I(item_sprite.base.events_seen);
    CMP_I(item_sprite.loaded);
}

static void cmp_mt(Diff* d, int frame, const char* where, const IsMt* m, const Rec* r) {
    d->checks++;
    if (m->mti != (int)r->mt_index || memcmp(m->mt, r->mt, sizeof(m->mt)) != 0) {
        d->bad++;
        if (d->printed++ < diff_cap) {
            printf("  frame %d MT after %s: sim index %d game %u\n", frame, where, m->mti,
                r->mt_index);
        }
    }
}

static int find_seed(const IsGame* g, uint32_t seed, int type) {
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (e->type == type && e->init_seed == seed) {
            return g->order[k];
        }
    }
    return -1;
}

// The nth entity of that type and InitSeed in the sim's update list. The game can give
// several entities one seed (ai_larryjr's state 0 copies the head's InitSeed onto every
// segment of its type), so the seed alone does not identify an entity there
static int find_seed_nth(const IsGame* g, uint32_t seed, int type, int nth) {
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (e->type == type && e->init_seed == seed && nth-- == 0) {
            return g->order[k];
        }
    }
    return -1;
}

// The record's entity addresses per slot (the same assignment import_state makes): a
// compare of the record being read needs them to resolve its entities' pointers, since
// the state import runs after the compare and a link a spawn made during the frame points
// at an address only this record carries
// Every modelled entity of a record against the sim, matched by InitSeed and, where the
// game gave several entities one seed, by their order in the list
static void cmp_record(Diff* d, const IsGame* g, const Rec* r) {
    uint64_t old_slot_addr[IS_MAX_ENT];
    memcpy(old_slot_addr, slot_addr, sizeof(old_slot_addr));
    if (r->kind == 'F') {
        map_slot_addrs(r);
    }
    int frame = r->isaac_frame;
    if (r->kind == 'F') {
        int sim_flies = 0, game_flies = 0;
        for (int k = 0; k < g->n_order; k++) {
            const IsEnt* e = &g->ent[g->order[k]];
            sim_flies += e->type == 1000 && e->variant == 0x21;
        }
        for (int k = 0; k < r->n_ents; k++) {
            game_flies += r->ents[k].type == 1000 && G(int, r->ents[k].b, 0x34) == 0x21;
        }
        cmp_i(d, "effect fly count", frame, sim_flies, game_flies);
    }
    for (int i = 0; i < r->n_ents; i++) {
        const Ent* e = &r->ents[i];
        if (e->type == 1) {
            cmp_ent(d, g, frame, &g->ent[0], e->b, r->kind == 'U' || r->kind == 'I');
            cmp_player(d, frame, &g->player, e->b, items_of(r), rec_blob(r, 16),
                rec_blob(r, 19), rec_blob(r, 20));
        } else if (modelled(e->type, G(int, e->b, 0x34))) {
            uint32_t seed = G(uint32_t, e->b, 0x720);
            int nth = 0;
            for (int j = 0; j < i; j++) {
                nth += r->ents[j].type == e->type && G(uint32_t, r->ents[j].b, 0x720) == seed;
            }
            int s = find_seed_nth(g, seed, e->type, nth);
            cmp_i(d, e->type == 2 ? "tear present" : e->type == 9 ? "projectile present"
                : "npc present", frame, s >= 0, 1);
            if (s < 0 && d->printed <= diff_cap) {
                // the missing entity's identity, under the line cmp_i just printed
                printf("    type %d variant %d subtype %d seed %#x\n", e->type,
                    G(int, e->b, 0x34), G(int, e->b, 0x38), seed);
            }
            if (s >= 0) {
                cmp_ent(d, g, frame, &g->ent[s], e->b, r->kind == 'U' || r->kind == 'I');
                if (e->type == 7) {
                    cmp_homing(d, g, frame, &g->ent[s], e, r);
                }
            }
        }
    }
    memcpy(slot_addr, old_slot_addr, sizeof(slot_addr));
}

// 'U'/'I' records carry the sync's InitSeed and type (variant for 'I') as arguments
static uint32_t rec_seed(const Rec* r) {
    return (uint32_t)r->isaac_frame;
}

static int rec_type(const Rec* r) {
    return r->game_frame;
}

#define MAX_SOUNDS 1024

typedef struct Driver {
    Trace t;
    Rec r;
    int ok, pushed;
    long skipped;
    IsGame* g;
    Diff* d;
    // the game's sound state (blob 3 of 'F' records) and the 60 Hz frame being simulated
    int isaac_frame, n_sounds, grid_phase;
    int until[MAX_SOUNDS], samples[MAX_SOUNDS];
    // sim_frame's exit for frames the game left, and the record that ended them
    jmp_buf skip;
    const Rec* skip_r;
    int cursor;     // the list position the frame's pass has reached (list_slot)
    // Cosmetic effects spawned since the imported list, keyed by their insertion point.
    // A room transition can spawn them before another entity list pass in the same frame.
    int n_new_effect;
    struct { int ord; uint32_t seed; } new_effect[MAX_ENTS];
    // The bracketed types the trace records 'U's of at all: eval traces made with
    // isaac_play.py's sync masks before 64/128/256 have no familiar, bomb or laser updates
    uint8_t u_seen[8];
} Driver;

static Driver dr;

static void import_sounds(Driver* dr, const Rec* r) {
    const Blob* b = rec_blob(r, 3);
    dr->n_sounds = b->size / 8;
    assert(dr->n_sounds <= MAX_SOUNDS);
    memcpy(dr->until, b->b, 4 * dr->n_sounds);
    memcpy(dr->samples, b->b + 4 * dr->n_sounds, 4 * dr->n_sounds);
}

static void cmp_sounds(Diff* d, const Driver* dr, const Rec* r) {
    const Blob* b = rec_blob(r, 3);
    for (int i = 0; i < dr->n_sounds; i++) {
        cmp_i(d, "sound replay frame", r->isaac_frame, dr->until[i], G(int, b->b, 4 * i));
    }
}

static int next_rec(Driver* dr) {
    if (dr->pushed) {
        dr->pushed = 0;
        return 1;
    }
    return dr->ok && (dr->ok = trace_next(&dr->t, &dr->r));
}

// An effect Init or update the sim does not model: the MT moved on (and an Init took an
// entity Index)
static void unmodelled(IsGame* g, const Rec* r) {
    import_mt(&g->mt, r);
    g->next_index += r->kind == 'I';
}

// Next record of the expected kind, or the frame end ('F') if that comes first. Records
// of entities the sim does not model between modelled updates move the MT on. While
// expecting a player 'P', 'U' records of the tear it spawned (its synchronous first
// update, inside the player's update) carry nothing the 'P' does not; any other record
// there means the sim missed a spawn, which the MT check then reports.
// Entity types whose updates the sim runs and the trace brackets with 'U'. An effect's 'U'
// record carries only its type, so the InitSeed decides: a modelled effect is one the sim
// holds (the creeps and the wave), a cosmetic one is not
static int u_modelled(const IsGame* g, const Rec* r) {
    int type = rec_type(r);
    if (type != 1000) {
        return type == 1 || type == 2 || type == 3 || type == 4 || type == 5 || type == 7
            || type == 9;
    }
    for (int s = 0; s < IS_MAX_ENT; s++) {
        if (g->ent[s].type == 1000 && g->ent[s].init_seed == rec_seed(r)) {
            return 1;
        }
    }
    return 0;
}

static const Rec* expect(Driver* dr, char kind, IsGame* g) {
    while (next_rec(dr)) {
        const Rec* r = &dr->r;
        if ((r->kind == kind && (kind != 'U' || u_modelled(g, r))) || r->kind == 'F') {
            return r;
        }
        if (kind == 'P') {
            dr->skipped += !(r->kind == 'U' && rec_type(r) == 2);
        } else {
            unmodelled(g, r);
        }
    }
    return NULL;
}

// List updates of entities the sim does not model (effects) that come before the next
// modelled update: their MT is the state that update starts from
static void drain(Driver* dr, IsGame* g) {
    while (next_rec(dr)) {
        if (dr->r.kind != 'U' || u_modelled(g, &dr->r)) {
            dr->pushed = 1;
            return;
        }
        unmodelled(g, &dr->r);
    }
}

// The records of one list entity the sim does not model: the effect Inits it spawned and
// its own update, which end with the 'U' record carrying its type and InitSeed. An entity
// whose update leaves no record (a silent type, e.g. a bomb, or one removed early) has
// none, which the lookahead tells apart from the next entity's records.
static void gap(Driver* dr, IsGame* g, int type, uint32_t seed) {
    static Rec r;
    Trace t = dr->t;
    int own = 0;
    while (trace_next(&t, &r)) {
        if (r.kind == 'U' && rec_type(&r) == type && rec_seed(&r) == seed) {
            own = 1;
            break;
        }
        if (r.kind == 'F' || r.kind == 'B' || r.kind == 'A') {
            break;
        }
        if (r.kind == 'U' && u_modelled(g, &r)) {
            break;
        }
    }
    if (!own) {
        return;
    }
    while (next_rec(dr)) {
        unmodelled(g, &dr->r);
        if (dr->r.kind == 'U' && rec_type(&dr->r) == type && rec_seed(&dr->r) == seed) {
            return;
        }
    }
}
// A frame the game left (room transition) or the trace ends in: back to sim_frame, which
// skips to the next 'F' from the record r that ended it
static void skip_frame(const Rec* r) {
    dr.skip_r = r;
    longjmp(dr.skip, 1);
}

// The frame's sync points check the sim against the trace's record and take its MT: each
// player update ('P'), each kept tear or projectile update ('E'); before an update ('D')
// the list entities the sim does not model that precede it in the game's list update at
// their positions (gap), and before the collisions all remaining ones, then any trailing
// unmodelled updates (drain). The points the sim skips for visuals and audio: an effect's
// Init ('I') or synchronous update ('U') takes the game's MT after it from the trace (after
// any unmodelled updates that came first); a sound replays SoundEffects::Play's skip rule
// and sample draw on the game's sound state
static void hook_from_trace(IsGame* g, char kind, int arg) {
    if (kind == 'L') {
        dr.n_new_effect = 0;
        return;
    }
    if (kind == 'G') {
        // a Game::Update's grid work has begun: arg 60 Hz frames ran before it (a room
        // transition frame is a whole paused Game::Update of the walk, 0 on an active
        // frame whose odd player update the 'P' hook already counted); the +1 lands the
        // frame counter on the even manager frame the game's logic runs on
        dr.isaac_frame += arg;
        dr.grid_phase = 1;
        return;
    }
    if (kind == 'N') {
        // the nightmare scene held the game (its file and length are the process's own
        // shuffle): the clock moves to the 60 Hz frame of the transition's next player
        // update, which comes arg frames after this point
        if (next_rec(&dr)) {
            dr.pushed = 1;
            if (dr.r.kind == 'P') {
                dr.isaac_frame = dr.r.isaac_frame - arg;
            }
        }
        return;
    }
    if (kind == 'i') {
        // a modelled effect's Init: its 'I' record carries the game's MT right after it,
        // which the sim's own draws must already match (compare only, never resync)
        const IsEnt* e = &g->ent[arg];
        if (next_rec(&dr)) {
            const Rec* r = &dr.r;
            int ok = r->kind == 'I' && rec_type(r) == e->variant
                && rec_seed(r) == e->init_seed;
            cmp_i(dr.d, "effect init record", dr.isaac_frame, ok, 1);
            if (!ok) {
                dr.pushed = 1;
                return;
            }
            cmp_mt(dr.d, dr.isaac_frame, "effect init", &g->mt, r);
        }
        return;
    }
    if (kind == 'P') {
        // a player update this many 60 Hz frames after the previous one (the room
        // transition's door walk has none of its own: see is_game_update)
        const Rec* r;
        dr.isaac_frame += arg;
        dr.grid_phase = 0;
        r = expect(&dr, 'P', g);
        if (!r || r->kind != 'P' || r->isaac_frame != dr.isaac_frame) {
            skip_frame(r);
        }
        cmp_record(dr.d, g, r);
        cmp_mt(dr.d, dr.isaac_frame, "player update", &g->mt, r);
        import_mt(&g->mt, r);
        return;
    }
    if (kind == 'R') {
        // the game's light sources the sim does not model (effects, bombs) draw too; a
        // trace with MC_POST_RENDER records has the MT right after the render
        if (is_render_lights_on(g)) {
            for (int k = 0; k < n_list; k++) {
                if (list_light[k]) {
                    is_mt_u32(&g->mt);
                    is_mt_u32(&g->mt);
                }
            }
        }
        if (next_rec(&dr)) {
            if (dr.r.kind == 'R') {
                cmp_mt(dr.d, dr.isaac_frame, "render", &g->mt, &dr.r);
                import_mt(&g->mt, &dr.r);
            } else {
                dr.pushed = 1;
            }
        }
        return;
    }
    if (kind == 'D') {
        // a spawn of this frame (not in the imported list) comes after the whole list
        while (dr.cursor < n_list && (arg < 0 || list_slot[dr.cursor] != arg)) {
            if (list_slot[dr.cursor] < 0) {
                gap(&dr, g, list_type[dr.cursor], list_seed[dr.cursor]);
            }
            dr.cursor++;
        }
        dr.cursor += dr.cursor < n_list;
        // Updates of new cosmetics precede the next modelled entity at their insertion
        // point. Consuming them after that entity would overwrite its own MT draws.
        if (arg >= 0) {
            int ord = 0;
            while (ord < g->n_order && g->order[ord] != arg) {
                ord++;
            }
            for (int i = 0; i < dr.n_new_effect; i++) {
                if (dr.new_effect[i].ord <= ord) {
                    gap(&dr, g, 1000, dr.new_effect[i].seed);
                    dr.new_effect[i].ord = MAX_ENTS;
                }
            }
        }
        if (arg < 0) {
            drain(&dr, g);
        }
        return;
    }
    if (kind == 'E' || (kind == 'U' && arg < 0)) {
        // the update of a tear or projectile the update kept, or of a familiar the list
        // pass drove (its own MC_POST_FAMILIAR_UPDATE record; the hook passes -1 - slot,
        // since a cosmetic effect's 'U' argument is its variant)
        int slot = kind == 'U' ? -1 - arg : arg;
        int ut = g->ent[slot].type;
        if ((ut == 3 || ut == 4 || ut == 7) && !dr.u_seen[ut]) {
            return;
        }
        const Rec* r = expect(&dr, 'U', g);
        if (!r || r->kind != 'U') {
            cmp_i(dr.d, "update record", dr.isaac_frame, 'U', r ? r->kind : 0);
            skip_frame(r);
        }
        int f = dr.isaac_frame, type = g->ent[slot].type;
        cmp_i(dr.d, "update order", f, slot, find_seed(g, rec_seed(r), rec_type(r)));
        cmp_record(dr.d, g, r);
        cmp_mt(dr.d, f, type == 2 ? "tear update" : type == 5 ? "pickup update"
            : type == 3 ? "familiar update" : "projectile update", &g->mt, r);
        import_mt(&g->mt, r);
        return;
    }
    if (kind == 'B' || kind == 'A') {
        // the game's MC_PRE_NPC_UPDATE / MC_NPC_UPDATE around this NPC's AI
        const IsEnt* e = &g->ent[arg];
        // effect updates and spawns of unmodelled entities may come before the AI start
        while (next_rec(&dr) && kind == 'B' && (dr.r.kind == 'I'
                || (dr.r.kind == 'U' && !u_modelled(g, &dr.r)))) {
            unmodelled(g, &dr.r);
        }
        if (!dr.ok && !dr.pushed) {
            return;
        }
        const Rec* r = &dr.r;
        int ok = r->kind == kind && rec_seed(r) == e->init_seed;
        cmp_i(dr.d, kind == 'B' ? "npc ai start record" : "npc ai end record", dr.isaac_frame,
            ok, 1);
        if (!ok) {
            dr.pushed = 1;
            return;
        }
        cmp_record(dr.d, g, r);
        cmp_mt(dr.d, dr.isaac_frame, kind == 'B' ? "npc before ai" : "npc ai", &g->mt, r);
        import_mt(&g->mt, r);
        return;
    }
    if (kind == 's') {
        // a sound played inside an effect's Init: the Init's MT resync took its draw, only
        // the replay delay is recorded
        int id = arg >> 16, now = (dr.isaac_frame + dr.grid_phase) >> 1;
        assert(id < dr.n_sounds);
        if (dr.samples[id] != 0 && (dr.until[id] <= now || dr.until[id] < 0)) {
            dr.until[id] = now + (arg & 0xffff);
        }
        return;
    }
    if (kind == 'S') {
        int id = arg >> 16, now = (dr.isaac_frame + dr.grid_phase) >> 1;
        assert(id < dr.n_sounds);
        if (dr.samples[id] != 0 && (dr.until[id] <= now || dr.until[id] < 0)) {
            dr.until[id] = now + (arg & 0xffff);
            is_random_n(&g->mt, dr.samples[id]);
        }
        return;
    }
    while (next_rec(&dr)) {
        const Rec* r = &dr.r;
        if (r->kind == kind && (kind == 'I' ? rec_type(r) == arg : rec_type(r) == 1000)) {
            if (kind == 'I') {
                assert(dr.n_new_effect < MAX_ENTS);
                dr.new_effect[dr.n_new_effect].ord = g->n_order;
                dr.new_effect[dr.n_new_effect++].seed = rec_seed(r);
            }
            import_mt(&g->mt, r);
            return;
        }
        if (kind == 'I' && r->kind == 'U' && rec_type(r) == 2) {
            continue;  // first update of a tear spawned earlier in this update
        }
        if (kind == 'I' && r->kind == 'U' && u_modelled(g, r)) {
            cmp_i(dr.d, "effect init record", -1, kind, r->kind);
            dr.pushed = 1;
            return;
        }
        if (kind == 'I' && r->kind == 'U') {
            unmodelled(g, r);
            continue;
        }
        cmp_i(dr.d, kind == 'I' ? "effect init record" : "effect update record", -1, kind,
            r->kind);
        dr.pushed = 1;
        return;
    }
}

// The recorder calls Room::SpawnClearAward through Lua between frames; a 'C' record
// carries the state right after that call. Any other Lua call between frames leaves an
// 'X' record, the whole state right after it, which the next frame starts from
static void clear_awards(Driver* dr, IsGame* g, Diff* d) {
    while (next_rec(dr)) {
        if (dr->r.kind == 'X') {
            import_game(g, &dr->r);
            continue;
        }
        if (dr->r.kind != 'C') {
            dr->pushed = 1;
            return;
        }
        is_room_spawn_clear_award(g);
        cmp_record(d, g, &dr->r);
        cmp_mt(d, dr->r.isaac_frame, "clear award", &g->mt, &dr->r);
        const Blob* b = rec_blob(&dr->r, 7);
        if (b) {
            cmp_i(d, "award seed", dr->r.isaac_frame, (long)g->room.award_seed,
                (long)G(uint32_t, b->b, 0));
        }
    }
}

// One game frame (is_game_update) from the 'F' record that starts it (after any clear
// awards the recorder triggered), pairing every sync point with the trace's record in the
// hook. Returns the 'F' that ends the frame (NULL at the trace's end); *normal is cleared
// when the game left this structure (room transitions): the hook abandons the frame and
// its records are skipped.
static const Rec* sim_frame(IsGame* g, int* normal) {
    uint32_t held = dr.r.held;
    int frame = dr.r.isaac_frame;
    const Rec* r;
    *normal = 0;
    clear_awards(&dr, g, dr.d);
    dr.isaac_frame = frame;
    dr.grid_phase = 0;
    dr.cursor = 0;
    dr.n_new_effect = 0;
    if (setjmp(dr.skip) == 0) {
        is_game_update(g, held);
        *normal = 1;
        r = expect(&dr, 'F', g);
    } else {
        r = dr.skip_r;
    }

    while (r && r->kind != 'F') {
        r = expect(&dr, 'F', g);
    }
    return r;
}

// ---- level generation parity ('L' records, ocean/isaac/isaac_trace.py levels) ----
// The blob is the recorder's little-endian dump: the run's inputs, the level's own
// fields, the 13x13 grid, the player facts and all 137 RoomDescriptors (plus the
// RoomConfig weights on a run's first floor).

typedef struct LevelIn {
    uint32_t start_seed, stage_seed;
    int stage, stage_type, difficulty, victory_laps, challenge, challenge_id;
    int daily, d_c0, d_c8, d_c9;
    int manager_mode, manager_1f0, ea5, f84, f88, f8c, mgr_f0ae;
    uint64_t flags;
    uint32_t curses;
    int n_room, start_room, current_room, prev_room, last_boss, boss_grid;
    uint32_t placement_seed, has_weights;
    int grid[IS_LEVEL_CELLS];
    int hearts, soul, eternal, max_hearts, eff_max, coins, keys;
    int t52, t66, t6e, t6f, t70, c104, c226, tmult;
    uint8_t unlocked[IS_MAX_UNLOCKED];
} LevelIn;

typedef struct DescDump {
    int grid_index, safe_index, list_index;
    uint32_t pool, idx;
    uint64_t doors;
    int neighbor[8];
    uint32_t flags;
    int visited;
    uint32_t deco, spawn, award;
    int delirium;
    int ctype, cvar, csub, cshape, cdiff;
    uint32_t cdoors;
    float cweight;
} DescDump;

#define LR(T) (p += sizeof(T), *(const T*)(p - sizeof(T)))

static void parse_level(const Blob* b, LevelIn* in, DescDump* d, const uint8_t** w,
        uint32_t* nw) {
    const uint8_t* p = b->b;
    in->start_seed = LR(uint32_t);
    in->stage_seed = LR(uint32_t);
    in->stage = LR(int32_t);
    in->stage_type = LR(int32_t);
    in->difficulty = LR(int32_t);
    in->victory_laps = LR(int32_t);
    in->challenge = LR(int32_t);
    in->challenge_id = LR(int32_t);
    in->daily = LR(int32_t);
    in->d_c0 = LR(int32_t);
    in->d_c8 = LR(int32_t);
    in->d_c9 = LR(int32_t);
    in->manager_mode = LR(int32_t);
    in->manager_1f0 = LR(int32_t);
    in->ea5 = LR(int32_t);
    in->f84 = LR(int32_t);
    in->f88 = LR(int32_t);
    in->f8c = LR(int32_t);
    in->mgr_f0ae = LR(int32_t);
    in->flags = LR(uint64_t);
    in->curses = LR(uint32_t);
    in->n_room = LR(int32_t);
    in->start_room = LR(int32_t);
    in->current_room = LR(int32_t);
    in->prev_room = LR(int32_t);
    in->last_boss = LR(int32_t);
    in->boss_grid = LR(int32_t);
    in->placement_seed = LR(uint32_t);
    in->has_weights = LR(uint32_t);
    LR(uint32_t);   // pad
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        in->grid[i] = LR(int32_t);
    }
    in->hearts = LR(int32_t);
    in->soul = LR(int32_t);
    in->eternal = LR(int32_t);
    in->max_hearts = LR(int32_t);
    in->eff_max = LR(int32_t);
    in->coins = LR(int32_t);
    in->keys = LR(int32_t);
    in->t52 = LR(int32_t);
    in->t66 = LR(int32_t);
    in->t6e = LR(int32_t);
    in->t6f = LR(int32_t);
    in->t70 = LR(int32_t);
    in->c104 = LR(int32_t);
    in->c226 = LR(int32_t);
    in->tmult = LR(int32_t);
    memcpy(in->unlocked, p, IS_MAX_UNLOCKED);
    p += IS_MAX_UNLOCKED;
    for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
        DescDump* e = &d[i];
        e->grid_index = LR(int32_t);
        e->safe_index = LR(int32_t);
        e->list_index = LR(int32_t);
        e->pool = LR(uint32_t);
        e->idx = LR(uint32_t);
        e->doors = LR(uint64_t);
        for (int k = 0; k < 8; k++) {
            e->neighbor[k] = LR(int32_t);
        }
        e->flags = LR(uint32_t);
        e->visited = LR(int32_t);
        e->deco = LR(uint32_t);
        e->spawn = LR(uint32_t);
        e->award = LR(uint32_t);
        e->delirium = LR(int32_t);
        e->ctype = LR(int32_t);
        e->cvar = LR(int32_t);
        e->csub = LR(int32_t);
        e->cshape = LR(int32_t);
        e->cdiff = LR(int32_t);
        e->cdoors = LR(uint32_t);
        e->cweight = LR(float);
    }
    *nw = 0;
    *w = p;
    if (in->has_weights) {
        *w = p;
        *nw = b->size - (uint32_t)(p - b->b);
        p = b->b + b->size;
    }
    assert(p == b->b + b->size);
}

static void import_level(IsGame* g, const LevelIn* in) {
    g->stage = in->stage;
    g->stage_type = in->stage_type;
    g->difficulty = in->difficulty;
    g->victory_laps = in->victory_laps;
    g->challenge = in->challenge;
    g->lin.challenge_id = in->challenge_id;
    g->lin.daily = in->daily;
    g->lin.d_c0 = in->d_c0;
    g->lin.d_c8 = in->d_c8;
    g->lin.d_c9 = in->d_c9;
    g->lin.manager_mode = in->manager_mode;
    g->lin.manager_1f0 = in->manager_1f0;
    g->lin.manager_f0ae = in->mgr_f0ae;
    g->lin.ea5 = in->ea5;
    g->lin.f84 = in->f84;
    g->lin.f88 = in->f88;
    g->lin.f8c = in->f8c;
    g->lin.flags = in->flags;
    g->lin.daily_layout = 0;
    g->lin.ch_a9 = g->lin.ch_70 = g->lin.ch_bc = g->lin.ch_c0 = 0;
    g->lin.ch_types = 0;
    memcpy(g->lin.unlocked, in->unlocked, IS_MAX_UNLOCKED);
    g->lin.trinket_52 = (uint8_t)in->t52;
    g->lin.trinket_66 = (uint8_t)in->t66;
    g->lin.trinket_6e = (uint8_t)in->t6e;
    g->lin.trinket_6f = (uint8_t)in->t6f;
    g->lin.trinket_70 = (uint8_t)in->t70;
    g->lin.coll_104 = (uint8_t)in->c104;
    g->lin.coll_226 = (uint8_t)in->c226;
    g->lin.trinket_mult = in->tmult;
    g->lin.hearts = in->hearts;
    g->lin.soul = in->soul;
    g->lin.eternal = in->eternal;
    g->lin.max_hearts = in->max_hearts;
    g->lin.eff_max_hearts = in->eff_max;
    g->lin.coins = in->coins;
    g->lin.keys = in->keys;
}

// The RoomConfig weights a level dump carries (sparse: how many loaded Stage pools follow,
// then each pool's count and weights)
static void import_weights(IsGame* g, const uint8_t* w, uint32_t nw) {
    const uint8_t* q = w;
    uint32_t n_loaded = *(const uint32_t*)q;
    q += 4;
    for (uint32_t k = 0; k < n_loaded; k++) {
        uint32_t st = *(const uint32_t*)q, cnt = *(const uint32_t*)(q + 4);
        q += 8;
        assert(st < IS_N_ROOMCFG_STAGES);
        assert(cnt == IS_TAB(IS_ROOMCFG_RANGE)[st][1]);
        memcpy(&g->lev.weight[IS_TAB(IS_ROOMCFG_RANGE)[st][0]], q, cnt * 4);
        q += cnt * 4;
    }
    assert((uint32_t)(q - w) == nw);
}

// The floor a frames trace was recorded on (blob 9 on its first 'F'): the run facts
// Level generation reads and the 137 RoomDescriptors it placed. The sim's Room::Init
// builds the rooms the player walks into from these, exactly like the game's does; the
// fields the dump does not carry (the per-cell saved grid state, the saved entities, the
// poop/pit counts) are the sim's own bookkeeping from Room::SaveState.
static void import_level_state(IsGame* g, const Blob* b) {
    static LevelIn in;
    static DescDump dd[IS_LEVEL_ROOMS];
    const uint8_t* w;
    uint32_t nw;
    parse_level(b, &in, dd, &w, &nw);
    import_level(g, &in);
    // A new run (a trace's or a state's first floor) starts as Game::Start has it:
    // Seeds::SetStartSeed (the stage seeds a descent's Level::SetNextStage and Level::Init
    // read) and RoomConfig::Load's weights. A descent's dump is the same run: the sim keeps
    // its seeds and the weights its own Level::Init left. Then the weights the dump has:
    // all of the loaded pools' on a recorder's first dump, and below each placed room's
    // (a floor picks rooms from pools its Level::Init does not reset, e.g. its -8 room from
    // the Blue Womb's, so their decays are the game process's own history)
    assert(in.start_seed != 0);
    if (g->seeds.start != in.start_seed) {
        is_level_start(g, in.start_seed);
    }
    if (in.has_weights) {
        import_weights(g, w, nw);
    }
    // Level+8 is not in the dump: Level::Init's roll can be replayed from its own RNG
    {
        IsRng r = is_rng(in.stage_seed, 0x23);
        g->lev.is_alt = (uint8_t)is_level_alt_roll(&r, g->stage);
    }
    g->lev.curses = in.curses;
    g->lev.n_room = in.n_room;
    g->lev.start_room = in.start_room;
    g->lev.current_room = in.current_room;
    g->lev.prev_room = in.prev_room;
    g->lev.last_boss = in.last_boss;
    g->lev.boss_room_grid = in.boss_grid;
    g->lev.placement_seed = in.placement_seed;
    g->lev.grid_used = 0;
    g->lev.saved_used = 0;
    g->lev.eff_used = 0;
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        g->lev.grid[i] = (int16_t)in.grid[i];
    }
    for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
        const DescDump* e = &dd[i];
        IsDesc* d = &g->lev.desc[i];
        memset(d, 0, sizeof(*d));
        d->grid_off = -1;   // no room has been left yet: the pool starts empty
        d->saved_off = -1;  // ditto the saved-entity pool
        d->eff_off = -1;    // and the saved-effect pool
        d->grid_index = e->grid_index;
        d->safe_index = e->safe_index;
        d->list_index = e->list_index;
        d->data = e->pool == 0xffff ? -1
            : (int)IS_TAB(IS_ROOMCFG_RANGE)[e->pool][0] + (int)e->idx;
        d->alt_data = -1;       // no surprise miniboss layout rolled yet (Level::load_room)
        if (d->data >= 0) {
            g->lev.weight[d->data] = e->cweight;   // the config's RoomConfig weight now
        }
        d->doors = e->doors;
        for (int k = 0; k < 8; k++) {
            d->neighbor[k] = (int16_t)e->neighbor[k];
        }
        d->flags = e->flags;
        d->visited = e->visited;
        d->deco_seed = e->deco;
        d->spawn_seed = e->spawn;
        d->award_seed = e->award;
        d->delirium = e->delirium;
        d->shop_idx = -1;       // Level::Init / reset_room_list: the shop is unrolled
        d->shop_disc = -1;
    }
}

// The sim's floor against a level dump (an 'L' record's blob 7, or the blob 10 of a frames
// trace's first 'F' on a floor the sim built itself): the generation's facts and every
// RoomDescriptor
static void cmp_level(Diff* d, const IsGame* g, const LevelIn* in, const DescDump* dd) {
#define LCMP(what, sim, game) do { \
        d->checks++; \
        if ((long)(sim) != (long)(game)) { \
            d->bad++; \
            if (d->printed++ < diff_cap) { \
                printf("  seed %u stage %d type %d: %s sim %ld game %ld\n", \
                    in->start_seed, in->stage, in->stage_type, what, (long)(sim), \
                    (long)(game)); \
            } \
        } \
    } while (0)
#define LCD(what, sim, game) do { \
        d->checks++; \
        if ((long)(sim) != (long)(game)) { \
            d->bad++; \
            if (d->printed++ < diff_cap) { \
                printf("  seed %u stage %d type %d room %d: %s sim %ld game %ld\n", \
                    in->start_seed, in->stage, in->stage_type, i, what, (long)(sim), \
                    (long)(game)); \
            } \
        } \
    } while (0)
    LCMP("stage seed", g->seeds.stage[in->stage < 13 ? in->stage : 0], in->stage_seed);
    LCMP("curses", g->lev.curses, in->curses);
    LCMP("room count", g->lev.n_room, in->n_room);
    LCMP("start room", g->lev.start_room, in->start_room);
    LCMP("last boss", g->lev.last_boss, in->last_boss);
    LCMP("boss room grid", g->lev.boss_room_grid, in->boss_grid);
    LCMP("placement seed", g->lev.placement_seed, in->placement_seed);
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        LCMP("grid", g->lev.grid[i], in->grid[i]);
    }
    for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
        const DescDump* e = &dd[i];
        const IsDesc* s = &g->lev.desc[i];
        LCD("desc list index", s->list_index, e->list_index);
        LCD("desc grid index", s->grid_index, e->grid_index);
        LCD("desc safe index", s->safe_index, e->safe_index);
        uint32_t di = s->data < 0 ? 0xffff : (uint32_t)s->data;
        if (e->pool != 0xffff) {
            LCD("desc pool", di == 0xffff ? 0xffff
                : (uint32_t)(di - IS_TAB(IS_ROOMCFG_RANGE)[e->pool][0]), e->idx);
        } else {
            LCD("desc data", di, 0xffff);
        }
        if (e->pool == 0xffff || s->data < 0) {
            continue;
        }
        const IsRoomCfg* c = &IS_TAB(IS_ROOMCFG)[s->data];
        LCD("cfg type", c->type, e->ctype);
        LCD("cfg variant", c->variant, e->cvar);
        LCD("cfg subtype", c->subtype, e->csub);
        LCD("cfg shape", c->shape, e->cshape);
        LCD("cfg difficulty", c->diff, e->cdiff);
        LCD("cfg doors", c->doors, e->cdoors);
        d->checks++;
        if (memcmp(&g->lev.weight[s->data], &e->cweight, 4) != 0) {
            d->bad++;
            if (d->printed++ < diff_cap) {
                printf("  seed %u stage %d type %d room %d: weight sim %a game %a\n",
                    in->start_seed, in->stage, in->stage_type, i,
                    g->lev.weight[s->data], e->cweight);
            }
        }
        LCD("desc doors", s->doors, e->doors);
        for (int k = 0; k < 8; k++) {
            LCD("desc neighbor", s->neighbor[k], e->neighbor[k]);
        }
        LCD("desc flags", s->flags & ~1u, e->flags & ~1u);
        LCD("desc deco seed", s->deco_seed, e->deco);
        LCD("desc spawn seed", s->spawn_seed, e->spawn);
        LCD("desc award seed", s->award_seed, e->award);
        LCD("desc delirium", s->delirium, e->delirium);
    }
#undef LCMP
#undef LCD
}

static int test_levels(int argc, char** argv) {
    static IsGame g;
    static LevelIn in;
    static DescDump dd[IS_LEVEL_ROOMS];
    long levels = 0;
    Diff d = {0};
    uint32_t run_seed = 0;
    memset(&g, 0, sizeof(g));
    for (int a = 0; a < argc; a++) {
        Trace t = trace_open(argv[a]);
        static Rec r;
        while (trace_next(&t, &r)) {
            if (r.kind != 'L') {
                continue;
            }
            const Blob* b = rec_blob(&r, 7);
            assert(b && b->tag == 7);
            const uint8_t* w;
            uint32_t nw;
            parse_level(b, &in, dd, &w, &nw);
            if (in.start_seed != run_seed) {
                is_level_start(&g, in.start_seed);
                run_seed = in.start_seed;
            }
            if (in.has_weights) {
                import_weights(&g, w, nw);
            }
            import_level(&g, &in);
            if (getenv("IS_LG_TRACE")) {
                fprintf(stderr, "level: seed %u stage %d type %d\n", in.start_seed,
                    in.stage, in.stage_type);
            }
            long bad0 = d.bad;
            is_level_init(&g);
            levels++;
            cmp_level(&d, &g, &in, dd);
            if (getenv("IS_LG_TRACE")) {
                fprintf(stderr, "  -> %ld diffs\n", d.bad - bad0);
            }
        }
    }
    printf("levels: %ld floors, %ld checks, %ld differ\n", levels, d.checks, d.bad);
    return d.bad != 0;
}

// Every frame of the traces through sim_frame; each 'F' resyncs the sim, so a
// difference never outlives its frame
static int test_frames(int argc, char** argv) {
    static IsGame g;
    Diff d = {0};
    long frames = 0, skipped = 0;
    is_init_units();
    is_hook_fn = hook_from_trace;
    dr.g = &g;
    dr.d = &d;
    for (int a = 0; a < argc; a++) {
        g.lev.n_room = 0;
        g.hud_fortune.loaded = 0;   // a trace starts a run: its HUD is fresh
        g.seeds.start = 0;          // and its first floor dump starts the run's seeds
        // a trace starts a run: the previous trace's level is gone. A trace without a floor
        // dump (blob 10) keeps its descriptors from the import, so none may claim a pool
        // region the new run's level never allocated (the first room save allocates it)
        for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
            g.lev.desc[i].grid_off = -1;
            g.lev.desc[i].saved_off = -1;
            g.lev.desc[i].grid_cells = 0;
            g.lev.desc[i].saved_cap = 0;
            g.lev.desc[i].n_saved = 0;
        }
        g.lev.grid_used = 0;
        g.lev.saved_used = 0;
        dr.t = trace_open(argv[a]);
        dr.ok = 1;
        dr.pushed = 0;
        memset(dr.u_seen, 0, sizeof(dr.u_seen));
        {
            static Rec sr;
            Trace scan = dr.t;
            while (trace_next(&scan, &sr)) {
                int t = sr.kind == 'U' ? rec_type(&sr) : -1;
                if (t == 3 || t == 4 || t == 7) {
                    dr.u_seen[t] = 1;
                }
            }
        }
        const Rec* r = expect(&dr, 'F', &g);
        if (r) {
            import_game(&g, r);
        }
        // the sim has no player creation: evaluate the ported stat blocks once, from the
        // imported item list (empty) and player type, and the run's item pools (their
        // weights follow from the stage's itempools.xml, not from any recorded state)
        is_player_init_stats(&g);
        const Blob* pb = r ? pill_pool_blob(r) : NULL;
        if (pb && pb->size >= 80 && getenv("IS_CHECK_PILL_INIT")) {
            is_seeds_set_start(&g, G(uint32_t, pb->b, 72));
            // StartDebug skips Game::Start's Fortunes::Init seed draw.
            g.seeds.rng = is_rng(g.seeds.start, 0x1b);
            for (int i = 0; i < 13; i++) {
                (void)is_rng_next(&g.seeds.rng);
            }
            if (pb->size >= 84) {
                IsRng rr = g.seeds.rng;
                (void)is_rng_next(&rr);
                cmp_i(&d, "initial pool seed", r->isaac_frame, is_rng_next(&rr),
                    G(uint32_t, pb->b, 80));
            }
        }
        is_item_pool_init(&g);
        if (pb && pb->size >= 80 && getenv("IS_CHECK_PILL_INIT")) {
            for (int i = 0; i < 14; i++) {
                cmp_i(&d, "initial pill table", r->isaac_frame, g.pill_effect[i],
                    G(int32_t, pb->b, 16 + 4 * i));
            }
            cmp_i(&d, "initial pill RNG", r->isaac_frame, g.pill_rng.seed,
                G(uint32_t, pb->b, 0));
        }
        if (r) {
            import_pill_pool(&g, r);
        }
        while (r) {
            import_sounds(&dr, r);
            int normal, stage0 = g.stage;
            if (!(r = sim_frame(&g, &normal))) {
                break;
            }
            if (normal) {
                // the frame must end in the room the sim thinks it is in: a room
                // transition that the sim missed or walked wrong shows up here
                cmp_i(&d, "room index", r->isaac_frame, g.room_index,
                    (long)G(int, rec_blob(r, 6)->b, 40));
                cmp_record(&d, &g, r);
                cmp_i(&d, "room enemies", r->isaac_frame, g.room_enemies,
                    G(int, rec_blob(r, 1)->b, 0x16b8));
                cmp_i(&d, "room enemies new", r->isaac_frame, g.room_enemies_new,
                    G(int, rec_blob(r, 1)->b, 0x16b4));
                cmp_room(&d, r->isaac_frame, &g, &g.room, r);
                cmp_devil(&d, &g, r);
                cmp_mt(&d, r->isaac_frame, "frame", &g.mt, r);
                cmp_sounds(&d, &dr, r);
                if (g.stage != stage0) {
                    // a descent: the floor the sim generated against the dump the
                    // recorder takes on the new floor's first frame
                    static LevelIn in;
                    static DescDump dd[IS_LEVEL_ROOMS];
                    const uint8_t* w;
                    uint32_t nw;
                    const Blob* b = rec_blob(r, 10);
                    cmp_i(&d, "new floor dump", r->isaac_frame, b != NULL, 1);
                    if (b != NULL) {
                        parse_level(b, &in, dd, &w, &nw);
                        cmp_level(&d, &g, &in, dd);
                    }
                }
                frames++;
            } else {
                skipped++;
            }
            import_game(&g, r);
        }
    }
    printf("frames: %ld frames, %ld skipped (the sync stream left the frame), %ld checks, "
        "%ld differ, %ld unexpected records\n", frames, skipped, d.checks, d.bad, dr.skipped);
    return d.bad != 0;
}

// The imported state and input of every 'F' record (every ISAAC_STATES_EVERY-th one when
// set: a state is a whole IsGame), for the device-vs-host test (tests/test_isaac_gpu.cu):
// "ISST", sizeof(IsGame), count, then count x (held, IsGame)
static int test_states(int argc, char** argv) {
    static IsGame g;
    long every = getenv("ISAAC_STATES_EVERY") ? atol(getenv("ISAAC_STATES_EVERY")) : 1;
    assert(every >= 1);
    FILE* f = fopen(argv[argc - 1], "wb");
    assert(f);
    uint32_t hdr[3] = {0x54535349, sizeof(IsGame), 0};
    fwrite(hdr, 4, 3, f);
    long seen = 0;
    is_init_units();
    for (int a = 0; a < argc - 1; a++) {
        dr.t = trace_open(argv[a]);
        dr.ok = 1;
        dr.pushed = 0;
        while (next_rec(&dr)) {
            if (dr.r.kind != 'F' || seen++ % every != 0) {
                continue;
            }
            // each state is set up as test_frames sets a trace up: imported into a zeroed
            // IsGame (the sim-only state of earlier frames, e.g. adopted drips, is not
            // carried over), then the stat blocks and the run's item pools
            memset(&g, 0, sizeof(g));
            import_game(&g, &dr.r);
            is_player_init_stats(&g);
            is_item_pool_init(&g);
            import_pill_pool(&g, &dr.r);
            fwrite(&dr.r.held, 4, 1, f);
            fwrite(&g, sizeof(g), 1, f);
            hdr[2]++;
        }
    }
    fseek(f, 0, SEEK_SET);
    fwrite(hdr, 4, 3, f);
    fclose(f);
    printf("states: %u\n", hdr[2]);
    return 0;
}

static int test_pathfinder(void) {
    static IsGame g;
    g.room.w = 15;
    g.room.h = 9;
    g.ent[1].pos = is_grid_pos(&g.room, 100);
    V2 target = is_grid_pos(&g.room, 20);
    g.room.grid[100].path = 1001;
    assert(!is_pf_has_path_to_pos(&g, 1, target, 0));
    g.room.grid[100].path = 0;
    assert(is_pf_has_path_to_pos(&g, 1, target, 0));
    g.room.grid[100].path = 1000;
    assert(!is_pf_has_path_to_pos(&g, 1, target, 0));
    puts("pathfinder: passed");
    return 0;
}

// A failed check aborts through assert; its core dump (the trace and every IsGame, GBs that
// systemd-coredump compresses) is never read, and hundreds of them loaded the machine
static void no_core_dumps(void) {
    struct rlimit none = {0, 0};
    setrlimit(RLIMIT_CORE, &none);
}

// ocean/isaac/isaac_play.c (the real-game policy runner) includes this file for its trace
// import and defines ISAAC_IMPORT_ONLY to leave the tests out
#ifndef ISAAC_IMPORT_ONLY
int main(int argc, char** argv) {
    no_core_dumps();
    if (getenv("ISAAC_DIFFS")) {
        diff_cap = atoi(getenv("ISAAC_DIFFS"));
    }
    if (argc == 2 && strcmp(argv[1], "pathfinder") == 0) {
        return test_pathfinder();
    }
    if (argc < 3) {
        fprintf(stderr, "usage: %s pathfinder | mt|frames|levels TRACE... | states TRACE... OUT\n",
            argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "mt") == 0) {
        return test_mt(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "frames") == 0) {
        return test_frames(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "states") == 0) {
        return test_states(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "levels") == 0) {
        return test_levels(argc - 2, argv + 2);
    }
    fprintf(stderr, "unknown test %s\n", argv[1]);
    return 2;
}
#endif
