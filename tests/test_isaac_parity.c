// Host sim vs real-game traces (ocean/isaac/isaac_trace.py records them).
//
// clang -O2 -ffp-contract=off -Iocean/isaac -Ibuild/isaac tests/test_isaac_parity.c -lm \
//     -o build/isaac/test_isaac_parity
// build/isaac/test_isaac_parity TEST TRACE...      (TEST: mt, frames)
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <math.h>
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

static Trace trace_open(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        exit(1);
    }
    struct stat st;
    fstat(fd, &st);
    const uint8_t* m = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    assert(memcmp(m, "ISTR", 4) == 0);
    Trace t = {m + 8, m + st.st_size};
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
static void import_anim(IsAnimState* s, const uint8_t* b, int st, int first_anim) {
    uint64_t a = G(uint64_t, b, 0x48 + st + 0x8), base = G(uint64_t, b, 0x48 + 0x458);
    s->anim = a ? (int16_t)(first_anim + (a - base) / 0x140) : -1;
    s->position = G(float, b, 0x48 + st + 0x210);
    s->playing = G(uint8_t, b, 0x48 + st + 0x214);
    s->events_now = G(uint32_t, b, 0x48 + st + 0x218);
    s->events_seen = G(uint32_t, b, 0x48 + st + 0x21c);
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
    e->pre_grid_vel = G(V2, b, 0x578);
    e->grid_normal = G(V2, b, 0x580);
    e->birth_frame = G(int, b, 0x644);
    e->pos = G(V2, b, 0x660);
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
        t->tear_index = G(uint32_t, b, 0x7a0);
        t->base_damage = G(float, b, 0x7a4);
        t->knockback_mult = G(float, b, 0x7b0);
        t->death_reason = G(uint32_t, b, 0x7c0);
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
    if (e->type == 1 || is_enemy(e)) {
        int f = IS_TAB(IS_CONFIGS)[e->config].anm2;
        e->sprite.file = f;
        e->sprite.loaded = G(uint8_t, b, 0x48 + 0x4dd);
        e->sprite.speed = G(float, b, 0x48 + 0x4d8);
        import_anim(&e->sprite.base, b, 0x10, IS_TAB(IS_ANM2)[f].first_anim);
        import_anim(&e->sprite.overlay, b, 0x230, IS_TAB(IS_ANM2)[f].first_anim);
    }
    if (is_enemy(e)) {
        IsNpc* n = &e->u.npc;
        n->state_frame = G(int, b, 0x740);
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
            }
        }
    }
}

static void import_player(IsPlayer* p, const uint8_t* b) {
    p->controls_enabled = G(uint8_t, b, 0x740);
    p->controls_cooldown = G(int, b, 0x744);
    p->shooting_cooldown = G(int, b, 0x748);
    p->head_frame_delay = G(int, b, 0x25b0);
    p->damage_cooldown = G(int, b, 0x2614);
    p->player_type = G(int, b, 0x2618);
    p->last_action_triggers = G(uint32_t, b, 0x25ec);
    p->weapon_tears = G(uint8_t, b, 0x2629);
    p->fire_delay = G(int, b, 0x26dc);
    p->max_fire_delay = G(int, b, 0x26e0);
    p->shot_speed = G(float, b, 0x26e4);
    p->tear_counter = G(int, b, 0x26ec);
    p->damage = G(float, b, 0x26f0);
    p->tear_height = G(float, b, 0x26f4);
    p->tear_falling_speed = G(float, b, 0x26f8);
    p->tear_falling_accel = G(float, b, 0x26fc);
    p->tear_flags = G(uint64_t, b, 0x2700);
    p->move_speed = G(float, b, 0x27e4);
    p->luck = G(float, b, 0x27e8);
    p->can_fly = G(uint8_t, b, 0x27ec);
    p->eye = G(int8_t, b, 0x27f4);
    p->item_state = G(int, b, 0x2808);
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
    p->extra_item = G(uint8_t, b, 0x2605);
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
    for (int i = 0; i < r->w * r->h; i++) {
        r->grid[i].path = (int16_t)G(int, b, 0xe98 + 4 * i);
    }
    for (int i = 0; i < rec->n_blobs; i++) {
        const Blob* g = &rec->blobs[i];
        if (g->tag == 2) {
            r->grid[g->addr].type = (int8_t)G(int, g->b, 0x8);
            r->grid[g->addr].coll = (int8_t)G(int, g->b, 0x40);
        }
    }
    r->water = G(float, b, 0x41ac);
    // shape from the room's own bounds is all collision needs outside L rooms
    r->shape = 1;
    return G(uint64_t, b, 0x8);
}

static void import_mt(IsMt* m, const Rec* r) {
    memcpy(m->mt, r->mt, sizeof(m->mt));
    m->mti = r->mt_index;
}

// The whole modelled state of an 'F' record: room, MT, player and the update list
// (only the entity types the sim has are kept, in the game's order)
static int modelled(int type) {
    return type == 1 || type == 2 || type == 9 || (uint32_t)(type - 10) < 0x3de;
}

static uint64_t import_game(IsGame* g, const Rec* r) {
    memset(g->ent, 0, sizeof(g->ent));
    uint64_t desc = import_room(&g->room, r);
    import_mt(&g->mt, r);
    const uint8_t* rb = rec_blob(r, 1)->b;
    const uint8_t* gb = rec_blob(r, 6)->b;
    g->frame = r->game_frame;
    g->stage = G(int, gb, 0);
    g->stage_type = G(int, gb, 4);
    g->difficulty = G(int, gb, 8);
    g->victory_laps = G(int, gb, 12);
    g->challenge = G(int, gb, 16);
    g->debug_flags = G(uint32_t, gb, 20);
    g->room_loaded = G(uint8_t, rb, 0);
    g->room_first_visit = G(uint8_t, rb, 1);
    g->room_start = G(int, rb, 0x159c);
    g->next_index = G(int, rb, 0x15c8);
    g->n_order = 0;
    memset(slot_addr, 0, sizeof(slot_addr));
    int slot[MAX_ENTS];
    for (int i = 0, s = 1; i < r->n_ents; i++) {
        slot[i] = r->ents[i].type == 1 ? 0 : modelled(r->ents[i].type) ? s++ : -1;
        assert(slot[i] < IS_MAX_ENT);
        if (slot[i] >= 0) {
            slot_addr[slot[i]] = r->ents[i].addr;
        }
    }
    for (int i = 0; i < r->n_ents; i++) {
        const Ent* e = &r->ents[i];
        if (slot[i] < 0) {
            continue;
        }
        import_ent(&g->ent[slot[i]], e->b);
        import_damage(&g->ent[slot[i]], r, e->addr);
        if (e->type == 1) {
            import_player(&g->player, e->b);
        }
        g->order[g->n_order++] = slot[i];
    }
    return desc;
}

typedef struct Diff {
    long checks, bad;
    int printed;
} Diff;

static void cmp_f(Diff* d, const char* what, int frame, float sim, float game) {
    d->checks++;
    if (memcmp(&sim, &game, 4) != 0) {
        d->bad++;
        if (d->printed++ < 30) {
            printf("  frame %d %s: sim %a game %a\n", frame, what, sim, game);
        }
    }
}

static void cmp_i(Diff* d, const char* what, int frame, long sim, long game) {
    d->checks++;
    if (sim != game) {
        d->bad++;
        if (d->printed++ < 30) {
            printf("  frame %d %s: sim %ld game %ld\n", frame, what, sim, game);
        }
    }
}

#define CMP_F(field) cmp_f(d, #field, frame, s->field, g.field)
#define CMP_I(field) cmp_i(d, #field, frame, s->field, g.field)

static void cmp_ent(Diff* d, int frame, const IsEnt* s, const uint8_t* b) {
    IsEnt g;
    import_ent(&g, b);
    CMP_F(pos.x);
    CMP_F(pos.y);
    CMP_F(vel.x);
    CMP_F(vel.y);
    CMP_I(grid_hit);
    CMP_I(dead);
    CMP_F(size);
    CMP_F(coll_damage);
    CMP_I(index);
    if (s->type == 1) {
        CMP_F(grid_normal.x);
        CMP_F(grid_normal.y);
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
        CMP_I(u.npc.champion);
        CMP_I(sprite.base.anim);
        CMP_F(sprite.base.position);
        CMP_I(sprite.base.playing);
        CMP_I(sprite.base.events_now);
        CMP_I(sprite.base.events_seen);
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
        CMP_F(u.tear.scale);
        CMP_I(u.tear.death_reason);
        CMP_I(u.tear.tear_index);
        CMP_F(u.tear.displacement.x);
        CMP_F(u.tear.displacement.y);
        CMP_F(pre_grid_vel.x);
        CMP_F(pre_grid_vel.y);
    }
}

static void cmp_player(Diff* d, int frame, const IsPlayer* s, const uint8_t* b) {
    IsPlayer g;
    import_player(&g, b);
    CMP_I(movement_direction);
    CMP_I(fire_direction);
    CMP_I(head_direction);
    CMP_I(fire_delay);
    CMP_I(head_frame_delay);
    CMP_I(controls_cooldown);
    CMP_I(ice_frames);
    CMP_I(eye);
    CMP_I(tear_counter);
    CMP_I(shots);
    CMP_I(shoot_frames);
    CMP_F(last_fire_dir.x);
    CMP_F(last_fire_dir.y);
    CMP_I(hearts);
    CMP_I(extra_anim);
    CMP_I(soul_hearts);
    CMP_I(damage_cooldown);
    CMP_I(total_damage_taken);
}

static void cmp_mt(Diff* d, int frame, const char* where, const IsMt* m, const Rec* r) {
    d->checks++;
    if (m->mti != (int)r->mt_index || memcmp(m->mt, r->mt, sizeof(m->mt)) != 0) {
        d->bad++;
        if (d->printed++ < 30) {
            printf("  frame %d MT after %s: sim index %d game %u\n", frame, where, m->mti,
                r->mt_index);
        }
    }
}

static int find_seed(const IsGame* g, uint32_t seed, int type) {
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (e->exists && e->type == type && e->init_seed == seed) {
            return g->order[k];
        }
    }
    return -1;
}

// Every modelled entity of a record against the sim, matched by InitSeed
static void cmp_record(Diff* d, const IsGame* g, const Rec* r) {
    int frame = r->isaac_frame;
    for (int i = 0; i < r->n_ents; i++) {
        const Ent* e = &r->ents[i];
        if (e->type == 1) {
            cmp_ent(d, frame, &g->ent[0], e->b);
            cmp_player(d, frame, &g->player, e->b);
        } else if (modelled(e->type)) {
            int s = find_seed(g, G(uint32_t, e->b, 0x720), e->type);
            cmp_i(d, e->type == 2 ? "tear present" : e->type == 9 ? "projectile present"
                : "npc present", frame, s >= 0, 1);
            if (s >= 0) {
                cmp_ent(d, frame, &g->ent[s], e->b);
            }
        }
    }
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
    int isaac_frame, n_sounds;
    int until[MAX_SOUNDS], samples[MAX_SOUNDS];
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
// Entity types whose updates the sim runs and the trace brackets with 'U'
static int u_modelled(int type) {
    return type == 1 || type == 2 || type == 9;
}

static const Rec* expect(Driver* dr, char kind, IsGame* g) {
    while (next_rec(dr)) {
        const Rec* r = &dr->r;
        if ((r->kind == kind && (kind != 'U' || u_modelled(rec_type(r)))) || r->kind == 'F') {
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

// The points the sim skips for visuals and audio: an effect's Init ('I') or synchronous
// update ('U') takes the game's MT after it from the trace (after any unmodelled updates
// that came first); a sound replays SoundEffects::Play's skip rule and sample draw on
// the game's sound state
static void hook_from_trace(IsGame* g, char kind, int arg) {
    if (kind == 'B' || kind == 'A') {
        // the game's MC_PRE_NPC_UPDATE / MC_NPC_UPDATE around this NPC's AI
        const IsEnt* e = &g->ent[arg];
        // effect updates and spawns of unmodelled entities may come before the AI start
        while (next_rec(&dr) && kind == 'B' && (dr.r.kind == 'I'
                || (dr.r.kind == 'U' && !u_modelled(rec_type(&dr.r))))) {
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
    if (kind == 'S') {
        int id = arg >> 8, now = dr.isaac_frame >> 1;
        assert(id < dr.n_sounds);
        if (dr.samples[id] != 0 && (dr.until[id] <= now || dr.until[id] < 0)) {
            dr.until[id] = now + (arg & 0xff);
            is_random_n(&g->mt, dr.samples[id]);
        }
        return;
    }
    while (next_rec(&dr)) {
        const Rec* r = &dr.r;
        if (r->kind == kind && (kind == 'I' ? rec_type(r) == arg : rec_type(r) == 1000)) {
            import_mt(&g->mt, r);
            return;
        }
        if (kind == 'I' && r->kind == 'U' && rec_type(r) == 2) {
            continue;  // first update of a tear spawned earlier in this update
        }
        if (kind == 'I' && r->kind == 'U' && u_modelled(rec_type(r))) {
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

// List updates of entities the sim does not model (effects) that come before the next
// modelled update: their MT is the state that update starts from
static void drain(Driver* dr, IsGame* g) {
    while (next_rec(dr)) {
        if (dr->r.kind != 'U' || u_modelled(rec_type(&dr->r))) {
            dr->pushed = 1;
            return;
        }
        unmodelled(g, &dr->r);
    }
}

// One game frame from the 'F' record that starts it, pairing every sync point with the
// trace's record: odd-frame player update ('P') and its grid collision, then the even
// frame: player update ('P'), each tear's update in list order ('U', none for a tear
// that splashes; tears spawned this frame wait for the next), removal, the grid pass.
// Returns the 'F' that ends the frame (NULL at the trace's end); *normal is cleared when
// the game left this structure (room transitions), whose records are then skipped.
static const Rec* sim_frame(IsGame* g, Diff* d, int* normal) {
    uint32_t held = dr.r.held;
    int frame = dr.r.isaac_frame;
    const Rec* r;
    *normal = 0;
    dr.isaac_frame = frame + 1;
    is_player_update(g, held, 1);
    if (!(r = expect(&dr, 'P', g)) || r->kind != 'P' || r->isaac_frame != frame + 1) {
        goto skip;
    }
    cmp_record(d, g, r);
    cmp_mt(d, frame + 1, "odd player update", &g->mt, r);
    import_mt(&g->mt, r);
    is_player_collide_with_grid(g, &g->ent[0], 0);
    g->frame++;
    dr.isaac_frame = frame + 2;
    int n = g->n_order;
    is_player_update(g, held, 0);
    if (!(r = expect(&dr, 'P', g)) || r->kind != 'P' || r->isaac_frame != frame + 2) {
        goto skip;
    }
    cmp_record(d, g, r);
    cmp_mt(d, frame + 2, "player update", &g->mt, r);
    import_mt(&g->mt, r);
    for (int k = 1; k < n; k++) {
        int s = g->order[k];
        if (is_enemy(&g->ent[s])) {
            drain(&dr, g);
            is_npc_update(g, s);
            continue;
        }
        int type = g->ent[s].type;
        if (type != 2 && type != 9) {
            continue;
        }
        drain(&dr, g);
        if (type == 2) {
            is_tear_update(g, s);
        } else {
            is_proj_update(g, s);
        }
        if (!g->ent[s].exists) {
            continue;
        }
        if (!(r = expect(&dr, 'U', g)) || r->kind != 'U') {
            cmp_i(d, "update record", frame + 2, 'U', r ? r->kind : 0);
            goto skip;
        }
        cmp_i(d, "update order", frame + 2, s, find_seed(g, rec_seed(r), rec_type(r)));
        cmp_record(d, g, r);
        cmp_mt(d, frame + 2, type == 2 ? "tear update" : "projectile update", &g->mt, r);
        import_mt(&g->mt, r);
    }
    int m = 0;
    for (int k = 0; k < g->n_order; k++) {
        if (g->ent[g->order[k]].exists) {
            g->order[m++] = g->order[k];
        }
    }
    g->n_order = m;
    drain(&dr, g);
    is_collide_all(g);
    *normal = 1;
    r = expect(&dr, 'F', g);
skip:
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
    int manager_mode, manager_1f0, ea5, f84, f88, f8c;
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

static int test_levels(int argc, char** argv) {
    static IsGame g;
    static LevelIn in;
    static DescDump dd[IS_LEVEL_ROOMS];
    long levels = 0, checks = 0, bad = 0, printed = 0, skipped = 0;
    uint32_t run_seed = 0;
    memset(&g, 0, sizeof(g));
    for (int a = 0; a < argc; a++) {
        Trace t = trace_open(argv[a]);
        static Rec r;
        while (trace_next(&t, &r)) {
            if (r.kind != 'L') {
                continue;
            }
            if (r.isaac_frame == 9) {
                skipped++;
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
                // sparse: how many loaded Stage pools follow, then each pool's count
                const uint8_t* q = w;
                uint32_t n_loaded = *(const uint32_t*)q;
                q += 4;
                for (uint32_t k = 0; k < n_loaded; k++) {
                    uint32_t st = *(const uint32_t*)q, cnt = *(const uint32_t*)(q + 4);
                    q += 8;
                    assert(st < IS_N_ROOMCFG_STAGES);
                    assert(cnt == IS_ROOMCFG_RANGE[st][1]);
                    memcpy(&g.lev.weight[IS_ROOMCFG_RANGE[st][0]], q, cnt * 4);
                    q += cnt * 4;
                }
                assert((uint32_t)(q - w) == nw);
            }
            import_level(&g, &in);
            if (getenv("IS_LG_TRACE")) {
                fprintf(stderr, "level: seed %u stage %d type %d\n", in.start_seed,
                    in.stage, in.stage_type);
            }
            is_level_init(&g);
            levels++;
#define LCMP(what, sim, game) do { \
                checks++; \
                if ((long)(sim) != (long)(game)) { \
                    bad++; \
                    if (printed++ < 40) { \
                        printf("  seed %u stage %d type %d: %s sim %ld game %ld\n", \
                            in.start_seed, in.stage, in.stage_type, what, (long)(sim), \
                            (long)(game)); \
                    } \
                } \
            } while (0)
            LCMP("stage seed", g.seeds.stage[in.stage < 13 ? in.stage : 0], in.stage_seed);
            LCMP("curses", g.lev.curses, in.curses);
            LCMP("room count", g.lev.n_room, in.n_room);
            LCMP("start room", g.lev.start_room, in.start_room);
            LCMP("last boss", g.lev.last_boss, in.last_boss);
            LCMP("boss room grid", g.lev.boss_room_grid, in.boss_grid);
            LCMP("placement seed", g.lev.placement_seed, in.placement_seed);
            for (int i = 0; i < IS_LEVEL_CELLS; i++) {
                LCMP("grid", g.lev.grid[i], in.grid[i]);
            }
            for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
                const DescDump* e = &dd[i];
                const IsDesc* s = &g.lev.desc[i];
                LCMP("desc list index", s->list_index, e->list_index);
                LCMP("desc grid index", s->grid_index, e->grid_index);
                LCMP("desc safe index", s->safe_index, e->safe_index);
                uint32_t di = s->data < 0 ? 0xffff : (uint32_t)s->data;
                if (e->pool != 0xffff) {
                    LCMP("desc pool", di == 0xffff ? 0xffff
                        : (uint32_t)(di - IS_ROOMCFG_RANGE[e->pool][0]), e->idx);
                } else {
                    LCMP("desc data", di, 0xffff);
                }
                if (e->pool == 0xffff || s->data < 0) {
                    continue;
                }
                const IsRoomCfg* c = &IS_ROOMCFG[s->data];
                LCMP("cfg type", c->type, e->ctype);
                LCMP("cfg variant", c->variant, e->cvar);
                LCMP("cfg subtype", c->subtype, e->csub);
                LCMP("cfg shape", c->shape, e->cshape);
                LCMP("cfg difficulty", c->diff, e->cdiff);
                LCMP("cfg doors", c->doors, e->cdoors);
                checks++;
                if (memcmp(&g.lev.weight[s->data], &e->cweight, 4) != 0) {
                    bad++;
                    if (printed++ < 40) {
                        printf("  seed %u stage %d type %d room %d: weight sim %a game %a\n",
                            in.start_seed, in.stage, in.stage_type, i,
                            g.lev.weight[s->data], e->cweight);
                    }
                }
                LCMP("desc doors", s->doors, e->doors);
                for (int k = 0; k < 8; k++) {
                    LCMP("desc neighbor", s->neighbor[k], e->neighbor[k]);
                }
                LCMP("desc flags", s->flags & ~1u, e->flags & ~1u);
                LCMP("desc deco seed", s->deco_seed, e->deco);
                LCMP("desc spawn seed", s->spawn_seed, e->spawn);
                LCMP("desc award seed", s->award_seed, e->award);
                LCMP("desc delirium", s->delirium, e->delirium);
            }
        }
    }
    printf("levels: %ld floors, %ld checks, %ld differ (%ld stage-9 floors skipped: "
        "Level::generate_blue_womb is not ported)\n", levels, checks, bad, skipped);
    return bad != 0;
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
        dr.t = trace_open(argv[a]);
        dr.ok = 1;
        dr.pushed = 0;
        const Rec* r = expect(&dr, 'F', &g);
        uint64_t desc = r ? import_game(&g, r) : 0;
        while (r) {
            import_sounds(&dr, r);
            int normal;
            if (!(r = sim_frame(&g, &d, &normal))) {
                break;
            }
            if (normal && G(uint64_t, rec_blob(r, 1)->b, 0x8) == desc) {
                cmp_record(&d, &g, r);
                cmp_mt(&d, r->isaac_frame, "frame", &g.mt, r);
                cmp_sounds(&d, &dr, r);
                frames++;
            } else {
                skipped++;
            }
            desc = import_game(&g, r);
        }
    }
    printf("frames: %ld frames, %ld skipped (room transitions), %ld checks, %ld differ, "
        "%ld unexpected records\n", frames, skipped, d.checks, d.bad, dr.skipped);
    return d.bad != 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s mt|frames|levels TRACE...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "mt") == 0) {
        return test_mt(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "frames") == 0) {
        return test_frames(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "levels") == 0) {
        return test_levels(argc - 2, argv + 2);
    }
    fprintf(stderr, "unknown test %s\n", argv[1]);
    return 2;
}
