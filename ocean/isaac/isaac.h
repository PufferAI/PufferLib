// The Binding of Isaac: Afterbirth+ (native Linux v1.06.T1) gameplay, ported from the
// game's decompile for the CUDA env (isaac.cu), the real-game runner and the parity
// tests. Names follow the game's (Lua API names where it has them). Float code keeps the
// game's operation order and types: build with -ffp-contract=off (host) and
// -fmad=false (device) and it is bit-exact.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

// Read-only tables exist twice, a __constant__ copy for device code and a host copy;
// IS_TAB(name) picks the one of the compilation pass
#ifdef __CUDACC__
#define IS_FN __host__ __device__
#define IS_TABLE(type, name, dims, ...) __constant__ type name##_d dims = __VA_ARGS__; \
    static const type name##_h dims = __VA_ARGS__;
#else
#define IS_FN
#define IS_TABLE(type, name, dims, ...) static const type name##_h dims = __VA_ARGS__;
#endif
#ifdef __CUDA_ARCH__
#define IS_TAB(name) name##_d
#else
#define IS_TAB(name) name##_h
#endif

// KAGE::Math::Vector2
typedef struct V2 {
    float x, y;
} V2;

IS_FN V2 v2(float x, float y) {
    V2 v = {x, y};
    return v;
}

IS_FN V2 v2_add(V2 a, V2 b) {
    return v2(a.x + b.x, a.y + b.y);
}

IS_FN V2 v2_sub(V2 a, V2 b) {
    return v2(a.x - b.x, a.y - b.y);
}

IS_FN V2 v2_mul(V2 a, float s) {
    return v2(a.x * s, a.y * s);
}

IS_FN V2 v2_div(V2 a, float s) {
    return v2(a.x / s, a.y / s);
}

IS_FN int v2_is_zero(V2 a) {
    return a.x == 0.0f && a.y == 0.0f;
}

IS_FN float v2_dot(V2 a, V2 b) {
    return a.x * b.x + a.y * b.y;
}

IS_FN float v2_len_sq(V2 a) {
    return a.x * a.x + a.y * a.y;
}

IS_FN float v2_len(V2 a) {
    return sqrtf(a.x * a.x + a.y * a.y);
}

IS_FN float v2_dist_sq(V2 a, V2 b) {
    float dy = a.y - b.y, dx = a.x - b.x;
    return dx * dx + dy * dy;
}

IS_FN float v2_dist(V2 a, V2 b) {
    return v2_len(v2(a.x - b.x, a.y - b.y));
}

// Vector2::Normalize: x * (1 / len), (1 / len) * y; zero stays zero
IS_FN V2 v2_norm(V2 a) {
    float l = v2_len(a);
    if (l > 0) {
        float r = 1.0f / l;
        a.x = a.x * r;
        a.y = r * a.y;
    }
    return a;
}

// Vector2::Resize
IS_FN V2 v2_resize(V2 a, float len) {
    float l = v2_len(a);
    if (l > 0) {
        float r = len / l;
        a.x = a.x * r;
        a.y = r * a.y;
    }
    return a;
}

IS_FN float is_lerp(float a, float b, float t) {
    return (b - a) * t + a;
}

IS_FN float is_inverse_lerp(float a, float b, float x) {
    return (x - a) / (b - a);
}

// RNG class: xorshift with one of Marsaglia's 81 shift triplets
IS_TABLE(uint8_t, IS_SHIFTS, [81][3], {{1, 3, 10}, {1, 5, 16}, {1, 5, 19}, {1, 9, 29},
    {1, 11, 6}, {1, 11, 16}, {1, 19, 3}, {1, 21, 20}, {1, 27, 27}, {2, 5, 15}, {2, 5, 21},
    {2, 7, 7}, {2, 7, 9}, {2, 7, 25}, {2, 9, 15}, {2, 15, 17}, {2, 15, 25}, {2, 21, 9},
    {3, 1, 14}, {3, 3, 26}, {3, 3, 28}, {3, 3, 29}, {3, 5, 20}, {3, 5, 22}, {3, 5, 25},
    {3, 7, 29}, {3, 13, 7}, {3, 23, 25}, {3, 25, 24}, {3, 27, 11}, {4, 3, 17}, {4, 3, 27},
    {4, 5, 15}, {5, 3, 21}, {5, 7, 22}, {5, 9, 7}, {5, 9, 28}, {5, 9, 31}, {5, 13, 6},
    {5, 15, 17}, {5, 17, 13}, {5, 21, 12}, {5, 27, 8}, {5, 27, 21}, {5, 27, 25}, {5, 27, 28},
    {6, 1, 11}, {6, 3, 17}, {6, 17, 9}, {6, 21, 7}, {6, 21, 13}, {7, 1, 9}, {7, 1, 18},
    {7, 1, 25}, {7, 13, 25}, {7, 17, 21}, {7, 25, 12}, {7, 25, 20}, {8, 7, 23}, {8, 9, 23},
    {9, 5, 1}, {9, 5, 25}, {9, 11, 19}, {9, 21, 16}, {10, 9, 21}, {10, 9, 25}, {11, 7, 12},
    {11, 7, 16}, {11, 17, 13}, {11, 21, 13}, {12, 9, 23}, {13, 3, 17}, {13, 3, 27},
    {13, 5, 19}, {13, 17, 15}, {14, 1, 15}, {14, 13, 15}, {15, 1, 29}, {17, 15, 20},
    {17, 15, 23}, {17, 15, 26}})

typedef struct IsRng {
    uint32_t seed, s0, s1, s2;
} IsRng;

IS_FN IsRng is_rng(uint32_t seed, int shift) {
    const uint8_t* s = IS_TAB(IS_SHIFTS)[shift];
    IsRng r = {seed, s[0], s[1], s[2]};
    return r;
}

IS_FN uint32_t is_rng_next(IsRng* r) {
    uint32_t x = r->seed;
    x ^= x >> r->s0;
    x ^= x << r->s1;
    x ^= x >> r->s2;
    r->seed = x;
    return x;
}

IS_FN float is_rng_float(IsRng* r) {
    return (float)is_rng_next(r) * 2.3283062e-10f;
}

IS_FN uint32_t is_rng_int(IsRng* r, uint32_t n) {
    uint32_t x = is_rng_next(r);
    return n ? x % n : 0;
}

// The global MT19937 (genrand_int32) behind Random(), RandomU32(), Random(n), ...
// The game keeps 624 unsigned longs; the values fit 32 bits.
typedef struct IsMt {
    uint32_t mt[624];
    int mti;
} IsMt;

IS_FN void is_mt_seed(IsMt* m, uint32_t s) {
    m->mt[0] = s;
    for (int i = 1; i < 624; i++) {
        m->mt[i] = (m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) * 0x6c078965u + i;
    }
    m->mti = 624;
}

IS_FN uint32_t is_mt_u32(IsMt* m) {
    if (m->mti >= 624) {
        if (m->mti == 625) {
            is_mt_seed(m, 0x1571);
        }
        for (int k = 0; k < 624; k++) {
            uint32_t y = (m->mt[k] & 0x80000000u) | (m->mt[(k + 1) % 624] & 0x7fffffffu);
            m->mt[k] = m->mt[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0);
        }
        m->mti = 0;
    }
    uint32_t y = m->mt[m->mti++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

// Random(): the u32 goes through a 64-bit signed int to float
IS_FN float is_random(IsMt* m) {
    return (float)(int64_t)is_mt_u32(m) * 2.3283064e-10f;
}

IS_FN uint32_t is_random_n(IsMt* m, uint32_t n) {
    return n ? is_mt_u32(m) % n : 0;
}

// Random(a, b): a..b inclusive, b when b < a
IS_FN uint32_t is_random_range(IsMt* m, uint32_t a, uint32_t b) {
    return b < a ? b : is_random_n(m, b - a + 1) + a;
}

// libm: the host build calls the system glibc the game itself links (2.42 on this
// machine); device builds use exact ports of the same algorithms
IS_FN float is_sinf(float x) {
    return sinf(x);
}

IS_FN float is_cosf(float x) {
    return cosf(x);
}

void sincosf(float x, float* s, float* c);  // GNU libm

IS_FN void is_sincosf(float x, float* s, float* c) {
    sincosf(x, s, c);
}

// Rooms: grid cells are 40 units, cell (x, y) centred at (40 + 40x, 120 + 40y), the
// outer ring is wall. Width/height include the ring: 15x9 for a 1x1 room, 28x16 max.
#define IS_GRID_MAX 448

enum {  // GridCollisionClass of a cell
    IS_GC_NONE, IS_GC_PIT, IS_GC_OBJECT, IS_GC_SOLID, IS_GC_WALL, IS_GC_WALL_EXCEPT_PLAYER
};

enum {  // EntityGridCollisionClass of an entity
    IS_EGC_NONE, IS_EGC_WALLS_X, IS_EGC_WALLS_Y, IS_EGC_WALLS, IS_EGC_BULLET, IS_EGC_GROUND,
    IS_EGC_NOPITS
};

enum {  // GridEntityType
    IS_GRID_NULL, IS_GRID_DECORATION, IS_GRID_ROCK, IS_GRID_ROCKB, IS_GRID_ROCKT,
    IS_GRID_ROCK_BOMB, IS_GRID_ROCK_ALT, IS_GRID_PIT, IS_GRID_SPIKES, IS_GRID_SPIKES_ONOFF,
    IS_GRID_SPIDERWEB, IS_GRID_LOCK, IS_GRID_TNT, IS_GRID_FIREPLACE, IS_GRID_POOP,
    IS_GRID_WALL, IS_GRID_DOOR, IS_GRID_TRAPDOOR, IS_GRID_STAIRS, IS_GRID_GRAVITY,
    IS_GRID_PRESSURE_PLATE, IS_GRID_STATUE, IS_GRID_ROCK_SS
};

// One grid entity (GridEntity* at Room+0x30) or an empty cell. The subclasses' own
// members are folded in here (allocated per type in the game, never two at once).
typedef struct IsGrid {
    int16_t path;           // Room+0xe98 grid path weight (collision without an entity)
    int16_t pad;
    int32_t type;           // GridEntity+0x8
    int32_t variant;        // +0xc (rock: big rock frame; door: 0..8 door kind)
    int32_t state;          // +0x10
    int32_t spawn_count;    // +0x14, incremented by every Init
    uint32_t init_seed;     // +0x18
    int32_t vardata;        // +0x1c
    uint8_t initialized;    // +0x20
    uint32_t spawn_seed;    // +0x24
    int32_t index;          // +0x28
    int32_t created_frame;  // +0x2c, Game+0x1f5db4 at Init
    IsRng rng;              // +0x30
    int32_t coll;           // +0x40
    int32_t timer;          // spikes/tnt/poop +0x530, rock +0x558 rubble countdown
    int32_t slot;           // door +0x530
    int32_t cur_type;       // door +0x534
    int32_t tgt_type;       // door +0x538
    int32_t direction;      // door +0x53c
    int32_t target_index;   // door +0xa2c
    uint8_t has_ladder;     // pit +0x540
    uint8_t under_player;   // poop +0x540
    uint8_t reduced_spawn;  // poop +0x541
    uint8_t extra_visible;  // door +0xa28
    uint8_t busted;         // door +0xa29
    uint8_t pose;           // poop/web +0x51c (random facing)
} IsGrid;

typedef struct IsRoom {
    int type, shape;    // Room+0x10, RoomConfig shape
    int w, h;           // Room+0x14, +0x18
    float left, top, right, bottom;  // Room+0x1c..+0x28 position clamp
    float water;        // Room+0x41ac, Room::HasWater when > 0
    uint32_t desc_flags;    // RoomDescriptor+0x50 (bit 0 clear, bit 1 spikes summoned)
    uint32_t deco_seed;     // RoomDescriptor+0x64 DecorationSeed
    uint32_t spawn_seed;    // RoomDescriptor+0x68 SpawnSeed
    uint32_t award_seed;    // RoomDescriptor+0x6c AwardSeed
    int clear_countdown;    // Room+0x1598, 10 frames after the last enemy
    int16_t door_cell[8];   // Room+0xe30 door grid entities (-1 elsewhere)
    uint8_t destroy_pending[IS_GRID_MAX];  // Room+0x4178 queued grid destroys
    IsGrid grid[IS_GRID_MAX];
} IsRoom;

IS_FN int is_grid_index(const IsRoom* r, V2 p) {
    int x = (int)((p.x - 40.0f) / 40.0f + 0.5f);
    if (x < 0) {
        return -1;
    }
    int y = (int)((p.y - 120.0f) / 40.0f + 0.5f);
    return y < 0 || x >= r->w || y >= r->h ? -1 : x + y * r->w;
}

IS_FN V2 is_grid_pos(const IsRoom* r, int i) {
    return v2((float)(i % r->w) * 40.0f + 40.0f, (float)(i / r->w) * 40.0f + 120.0f);
}

// Room::GetGridCollision(int); callers keep i < w*h
IS_FN int is_grid_collision(const IsRoom* r, int i) {
    if (i < 0) {
        return IS_GC_WALL;
    }
    const IsGrid* g = &r->grid[i];
    if (g->type != IS_GRID_NULL) {
        return g->coll;
    }
    return g->path == 3000 ? IS_GC_PIT : g->path > 999 ? IS_GC_SOLID : IS_GC_NONE;
}

// Entity::get_special_grid_collision: poop only blocks within 18 units of its centre
IS_FN int is_special_grid_collision(const IsRoom* r, V2 p) {
    int i = is_grid_index(r, p);
    int c = is_grid_collision(r, i);
    if (c == IS_GC_SOLID && i >= 0 && r->grid[i].type == IS_GRID_POOP) {
        V2 g = is_grid_pos(r, i);
        float dx = g.x - p.x, dy = g.y - p.y;
        return dx * dx + dy * dy <= 324.0f ? IS_GC_SOLID : IS_GC_NONE;
    }
    return c;
}

// Room::GetClampedPosition with zero margins (the collision callers' form)
IS_FN V2 is_clamped_position(const IsRoom* r, V2 p) {
    p.x = p.x < r->left ? r->left : p.x > r->right ? r->right : p.x;
    p.y = p.y < r->top ? r->top : p.y > r->bottom ? r->bottom : p.y;
    if (r->shape < 9) {
        return p;
    }
    // L rooms: the missing quadrant's boundaries are x 580, y 420 (zero margins)
    float bx = 580.0f, by = 420.0f;
    int in_x = r->shape == 9 || r->shape == 11 ? p.x < bx : p.x > bx;
    int in_y = r->shape <= 10 ? p.y < by : p.y > by;
    if (in_x && in_y) {
        float dx = r->shape == 9 || r->shape == 11 ? bx - p.x : p.x - bx;
        float dy = r->shape <= 10 ? by - p.y : p.y - by;
        if (dx < dy) {
            p.x = bx;
        } else {
            p.y = by;
        }
    }
    return p;
}

// Entity::SetSize samples n perimeter points, even indices first, then odd ones.
// The unit table holds (cosf, sinf) of each sample angle for every n in use.
#define IS_MAX_POINTS 64
typedef struct IsUnit {
    float c[IS_MAX_POINTS], s[IS_MAX_POINTS];
} IsUnit;

IS_FN void is_unit_init(IsUnit* u, int n) {
    int k = 0;
    for (int parity = 0; parity < 2; parity++) {
        for (int i = parity; i < n; i += 2) {
            float angle = (float)(((double)((float)i + (float)i) * 3.141592653589793) / (double)n);
            u->s[k] = is_sinf(angle);
            u->c[k] = is_cosf(angle);
            k++;
        }
    }
}

IS_FN V2 is_point(const IsUnit* u, int k, float size, V2 multi) {
    return v2((u->c[k] * size) * multi.x, (size * multi.y) * u->s[k]);
}

// ANM2 playback state, the gameplay half (see the runtime below). One AnimationState:
typedef struct IsAnimState {
    int16_t anim;               // index into IS_ANIMS, -1 none selected
    uint8_t playing;
    float position;             // precise animation position
    uint32_t events_now;        // events triggered by the last positioning or advance
    uint32_t events_seen;       // events triggered since the last rewind or selection
} IsAnimState;

typedef struct IsSprite {
    int16_t file;               // index into IS_ANM2, -1 none loaded
    uint8_t loaded;             // ANM2+0x4dd, gates Update
    float speed;                // PlaybackSpeed
    IsAnimState base, overlay;
} IsSprite;

// Entity_Tear members (+0x740..)
typedef struct IsTear {
    float height, falling_speed, falling_accel;  // +0x740 +0x744 +0x748 (height < 0 is up)
    float homing_friction;          // +0x74c
    float scale, base_scale;        // +0x750 +0x754
    uint64_t tear_flags;            // +0x758 TearFlags
    int wait_frames;                // +0x760
    uint32_t tear_index;            // +0x7a0
    float base_damage;              // +0x7a4
    float knockback_mult;           // +0x7b0
    uint32_t death_reason;          // +0x7c0: 1 grid, 2 wall, 4 floor, 8 enemy
    uint8_t can_trigger_streak_end; // +0x16b0
    V2 displacement;                // +0x16b4 PositionDisplacement
    int n_hit;                      // +0x770 std::set<int> of hit entity Indexes
    int hit[8];
} IsTear;

// Entity_Projectile members (+0x740..)
typedef struct IsProj {
    float height, falling_speed, falling_accel;  // +0x740 +0x744 +0x748
    float damage;                   // +0x74c Damage (unused by the player hit)
    float scale;                    // +0x750 Scale
    float homing, curving, accel;   // +0x754 HomingStrength, +0x758 CurvingStrength, +0x75c
    uint64_t flags;                 // +0x760 ProjectileFlags
    int anim_key;                   // +0x768 last RegularTear sprite chosen (-1 none)
    int wiggle_offset;              // +0x76c WiggleFrameOffset
    uint64_t change_flags;          // +0x778 ChangeFlags
    float change_velocity;          // +0x780
    int change_timeout;             // +0x784
    V2 frozen_vel;                  // +0x788 velocity kept while frozen
} IsProj;

// Entity_NPC members
typedef struct IsNpc {
    int state_frame;                // +0x740 StateFrame
    uint32_t state;                 // +0xec8 State (1 appearing, 0x11/0x12 dying)
    uint32_t saved_state;           // +0xecc state restored after appearing
    int appear_frame;               // +0xed4 frames spent appearing
    int ed8;                        // +0xed8 frames targeted by a decoy familiar (3.67)
    int projectile_cooldown;        // +0xedc ProjectileCooldown
    int projectile_delay;           // +0xee0 ProjectileDelay
    int ee4;                        // +0xee4 champion timer
    float champion_friction;        // +0xee8 (1 unless a champion changes it)
    V2 v1, v2;                      // +0xeec V1, +0xef4 V2
    int i1, i2;                     // +0xefc I1, +0xf00 I2
    int entity_ref;                 // +0xf28 EntityRef (slot, -1 none)
    float scale;                    // +0xfdc Scale
    float sprite_scale;             // +0x4e4 SpriteScale.x (Scale * scale_now, per update)
    uint8_t can_shut_doors;         // +0xfe0 from the config
    uint8_t boss;                   // +0xfe1 Boss
    uint8_t stuck;                  // +0xfe2 seen without a path to the player
    float fe4;                      // +0xfe4 damage-rate window (0 off)
    uint8_t champion;               // +0x1041 Champion
    int champion_color;             // +0x1044 ChampionColorIdx (-1 none)
    int champ_timer, champ_phase;   // +0x1048, +0x104c fading champions' cycle
    float champ_alpha;              // +0x1050
    int boss_color;                 // +0x1058 BossColorIdx
    int group;                      // +0x105c GroupIdx
    int regen;                      // +0x1054 regenerating-champion frames (0 off)
} IsNpc;

// A pending Entity::DamageEntry, applied by the entity's next Entity::Update
#define IS_MAX_DAMAGE 16
typedef struct IsDamage {
    float amount;
    uint32_t flags;
} IsDamage;

// Entity (base class). Comments give the game's member offsets.
typedef struct IsEnt {
    int index;                      // +0x28 Index (room spawn counter)
    int type, variant, subtype;     // +0x30 +0x34 +0x38
    int spawner_type, spawner_variant;  // +0x3c +0x40
    IsSprite sprite;                // +0x48 ANM2
    float shadow;                   // +0x530 config shadowSize
    uint64_t flags;                 // +0x540 EntityFlags
    uint8_t visible, exists, dead;  // +0x549 +0x54a +0x54b
    uint8_t x54c;                   // +0x54c spawned as part of another (flies of a champion)
    int grid_coll, ent_coll;        // +0x568 GridCollisionClass, +0x56c EntityCollisionClass
    uint8_t ent_hit, grid_hit;      // +0x570, +0x574 collided this pass (CollidesWithGrid)
    V2 pre_grid_vel, grid_normal;   // +0x578 velocity before grid response, +0x580 inward
    // status timers, counting down in Entity::Update: +0x600 damage-flag-2 cooldown,
    // +0x604 flag-0x40 cooldown, +0x608 freeze, +0x60c poison, +0x610 slow, +0x614 charm,
    // +0x618 confusion, +0x61c midas, +0x620 fear, +0x624 burn, +0x628, +0x62c shrink
    int status[12];
    V2 stop_pos;                    // +0x630 held position while stopped; last position
    int stop_timer;                 // +0x638
    int birth_frame;                // +0x644 Game frame at Init (FrameCount = now - this)
    int config;                     // +0x650 entity config (index into IS_CONFIGS)
    V2 target_pos;                  // +0x658 TargetPosition
    V2 pos;                         // +0x660 Position (PositionOffset +0x670: render only)
    V2 vel;                         // +0x684 Velocity
    float base_friction, friction;  // +0x68c (from config, restored every update), +0x690
    float size;                     // +0x694 collision radius
    V2 size_multi;                  // +0x698
    float mass;                     // +0x6a0
    float hp, max_hp, coll_damage;  // +0x6a4 +0x6a8 +0x6ac
    uint8_t invincible;             // +0x6b4 Invincible
    float scale_now, scale_goal;    // +0x6b8 eased toward +0x6bc
    int parent, child, target;      // +0x6c0 Parent, +0x6c8 Child, +0x6d0 Target (slots)
    int spawner_ent;                // +0x6d8 SpawnerEntity
    IsRng drop_rng;                 // +0x710 (seed is DropSeed)
    uint32_t init_seed;             // +0x720 InitSeed
    int pause_timer;                // +0x724 frozen in place while > 0
    V2 pause_pos;                   // +0x728
    int n_points;                   // grid collision samples (config numGridCollisionPoints)
    float damage_taken;             // +0x20 damage queued this frame
    uint32_t damage_flags;          // +0x24 their flags
    int n_damage;                   // +0x8 pending DamageEntry vector
    IsDamage damage[IS_MAX_DAMAGE];
    union {
        IsTear tear;
        IsNpc npc;
        IsProj proj;
    } u;
} IsEnt;

// Entity_Player members on top of IsEnt
typedef struct IsPlayer {
    int max_hearts, hearts;         // +0x25b4 MaxHearts, +0x25b8 Hearts (half hearts)
    int eternal_hearts;             // +0x25bc
    int soul_hearts;                // +0x25c0
    int black_hearts;               // +0x25c4 bitmask of the soul hearts that are black
    int bone_hearts;                // +0x38f8
    int golden_hearts;              // +0x2b48
    int num_keys, num_bombs, num_coins;  // +0x25d0 +0x25d8 +0x25dc
    int total_damage_taken;         // +0x28b4
    uint32_t last_damage_flags;     // +0x28b0
    uint8_t extra_anim;             // +0x2604 an extra animation ("Hit") holds the body
    uint8_t extra_item;             // +0x2605 an item lift animation holds the body
    uint8_t controls_enabled;       // +0x740 ControlsEnabled
    int controls_cooldown;          // +0x744 ControlsCooldown
    int shooting_cooldown;          // +0x748
    int head_frame_delay;           // +0x25b0 HeadFrameDelay
    int damage_cooldown;            // +0x2614 DamageCooldown (i-frames, 60 Hz)
    int player_type;                // +0x2618 PlayerType
    uint32_t last_action_triggers;  // +0x25ec LastActionTriggers: 2 moved, 4 shot
    uint8_t weapon_tears;           // +0x2629 (weapon type flags +0x2628 + WeaponType)
    int fire_delay, max_fire_delay; // +0x26dc FireDelay (counts to -1), +0x26e0 MaxFireDelay
    float shot_speed;               // +0x26e4 ShotSpeed
    int tear_counter;               // +0x26ec
    float damage;                   // +0x26f0 Damage
    float tear_height;              // +0x26f4 TearHeight
    float tear_falling_speed, tear_falling_accel;  // +0x26f8, +0x26fc
    uint64_t tear_flags;            // +0x2700 TearFlags
    float move_speed, luck;         // +0x27e4 MoveSpeed, +0x27e8 Luck
    uint8_t can_fly;                // +0x27ec CanFly
    int8_t eye;                     // +0x27f4 alternating tear eye (+1/-1)
    int item_state;                 // +0x2808 ItemState
    uint8_t firing;                 // +0x2824 set when a shot is attempted
    int movement_direction;         // +0x282c MovementDirection: -1, 0 left, 1 up, 2 right, 3 down
    int head_direction;             // +0x2830 HeadDirection
    int fire_direction;             // +0x2834 FireDirection
    V2 shoot_input;                 // +0x2838 last shooting input
    uint8_t shoot_opposite;         // +0x2840 opposite shoot keys held
    V2 last_fire_dir;               // +0x2844 last nonzero shooting input
    V2 move_input;                  // +0x284c this update's movement input
    V2 tears_offset;                // +0x2854 TearsOffset
    V2 last_move_input;             // +0x285c last nonzero movement input
    int ice_frames;                 // +0x2864 frames of slippery movement left (0..60)
    V2 prev_vel;                    // +0x2868 velocity before control_movement
    int item_hold_cooldown;         // +0x2a84 ItemHoldCooldown
    uint8_t can_shoot;              // +0x2a25 CanShoot
    int shots;                      // +0x2aec tears fired
    int shoot_frames;               // +0x2af0 frames the shoot keys were held
} IsPlayer;

// EntityConfig::Entity, one per entities2.xml <entity> (build/isaac/isaac_data.h)
typedef struct IsConfig {
    int16_t type, variant, subtype;
    float shadow;           // +0x18 shadowSize / 100 (Entity+0x530)
    float coll_damage;      // +0x1c collisionDamage
    float size;             // +0x2c collisionRadius
    float mass;             // +0x38 collisionMass
    float friction;         // +0x40
    float base_hp, stage_hp;  // +0x44 baseHP, +0x48 stageHP
    int8_t n_points;        // +0x3c numGridCollisionPoints
    int8_t grid_coll;       // gridCollision: -1 unset, else the class it names
    uint8_t boss, champion; // +0x20, +0x28
    uint8_t shutdoors;      // +0x4c (default true)
    int16_t gib_amount;     // +0x50 <gibs amount>
    uint8_t gib_flags;      // +0x58 1 blood 2 bone 4 gut 8 eye 0x10 large 0x20 poop 0x40 worm 0x80 rock
    int16_t anm2;           // +0x80 its anm2 (index into IS_ANM2), -1 none
} IsConfig;

// ANM2 data (animations in file order; the game's lookups take the first name match)
typedef struct IsAnm2 {
    int16_t first_anim, n_anims, first_event, n_events, default_anim;
} IsAnm2;

typedef struct IsAnim {
    int16_t name, frame_num;    // IS_AN_* id, FrameNum
    uint8_t loop;
    uint16_t first_trigger;
    uint8_t n_triggers;
} IsAnim;

typedef struct IsTrigger {
    int8_t event;               // the file's EventId
    int16_t at_frame;
} IsTrigger;

#include "isaac_data.h"

// EntityConfig::GetEntity: exact (type, variant, subtype); -1 when the game has none
IS_FN int is_config(int type, int variant, int subtype) {
    int lo = 0, hi = IS_N_CONFIGS - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const IsConfig* c = &IS_TAB(IS_CONFIGS)[mid];
        int d = c->type != type ? c->type - type : c->variant != variant ? c->variant - variant
            : c->subtype - subtype;
        if (d == 0) {
            return mid;
        }
        if (d < 0) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return -1;
}

// ANM2 playback, the gameplay half: the clock, event latches and finish state an AI reads
// (no layers or rendering), per anm2.md

IS_FN void is_anim_check_triggers(IsAnimState* s) {
    const IsAnim* a = &IS_TAB(IS_ANIMS)[s->anim];
    for (int i = 0; i < a->n_triggers; i++) {
        const IsTrigger* t = &IS_TAB(IS_TRIGGERS)[a->first_trigger + i];
        if ((float)t->at_frame == s->position) {
            uint32_t bit = 1u << ((uint32_t)t->event & 31u);
            s->events_now |= bit;
            s->events_seen |= bit;
        }
    }
}

IS_FN void is_anim_rewind(IsAnimState* s) {
    s->position = 0.0f;
    s->events_now = 0;
    s->events_seen = 0;
    is_anim_check_triggers(s);
}

// AnimationState::AdvancePosition: every integer crossed fires its triggers
IS_FN void is_anim_advance(IsAnimState* s, int target) {
    s->events_now = 0;
    while (s->position < (float)target) {
        s->position = floorf(s->position) + 1.0f;
        is_anim_check_triggers(s);
    }
}

// AnimationState::Update: a loop rewinds at its end (no wrap-around remainder), a
// non-loop stops on its last frame one update after reaching it
IS_FN void is_anim_update(IsAnimState* s, float speed) {
    if (s->anim < 0 || !s->playing) {
        return;
    }
    const IsAnim* a = &IS_TAB(IS_ANIMS)[s->anim];
    float next = s->position + speed;
    int target = (int)floorf(next);
    if (target >= a->frame_num) {
        if (a->loop) {
            is_anim_rewind(s);
            return;
        }
        is_anim_advance(s, a->frame_num - 1);
        s->playing = 0;
        return;
    }
    is_anim_advance(s, target);
    s->position = next;
}

// ANM2::Update
IS_FN void is_sprite_update(IsSprite* sp) {
    if (!sp->loaded) {
        return;
    }
    is_anim_update(&sp->base, sp->speed);
    is_anim_update(&sp->overlay, sp->speed);
}

// The file's first animation with that name, -1 when it has none
IS_FN int is_sprite_find(const IsSprite* sp, int name) {
    if (sp->file < 0) {
        return -1;
    }
    const IsAnm2* f = &IS_TAB(IS_ANM2)[sp->file];
    for (int i = 0; i < f->n_anims; i++) {
        if (IS_TAB(IS_ANIMS)[f->first_anim + i].name == name) {
            return f->first_anim + i;
        }
    }
    return -1;
}

// AnimationState selection (SetAnimation): unknown names leave the state alone
IS_FN int is_anim_select(const IsSprite* sp, IsAnimState* s, int name) {
    int a = is_sprite_find(sp, name);
    if (a < 0) {
        return 0;
    }
    s->anim = a;
    s->position = -1.0f;
    s->playing = 0;
    s->events_now = 0;
    s->events_seen = 0;
    return 1;
}

// ANM2::Play(name, force): a different, missing or stopped looping animation restarts
IS_FN void is_anim_play_state(IsSprite* sp, IsAnimState* s, int name, int force) {
    if (force || s->anim < 0 || IS_TAB(IS_ANIMS)[s->anim].name != name
            || (IS_TAB(IS_ANIMS)[s->anim].loop && !s->playing)) {
        if (is_anim_select(sp, s, name)) {
            is_anim_rewind(s);
            s->playing = 1;
        }
    }
}

IS_FN void is_sprite_play(IsSprite* sp, int name, int force) {
    is_anim_play_state(sp, &sp->base, name, force);
}

IS_FN void is_sprite_play_overlay(IsSprite* sp, int name, int force) {
    is_anim_play_state(sp, &sp->overlay, name, force);
}

// AnimationState::SetPosition: clamped to FrameNum, fires only that position's triggers
IS_FN void is_anim_set_position(IsAnimState* s, float p) {
    float n = (float)IS_TAB(IS_ANIMS)[s->anim].frame_num;
    s->position = p <= n ? p : n;
    s->events_now = 0;
    is_anim_check_triggers(s);
}

// ANM2::SetFrame(n)
IS_FN void is_sprite_set_frame(IsSprite* sp, int n) {
    if (sp->base.anim >= 0) {
        is_anim_set_position(&sp->base, (float)n);
    }
}

// ANM2::SetFrame(name, n): select, position, stopped
IS_FN void is_sprite_set_frame_named(IsSprite* sp, int name, int n) {
    if (is_anim_select(sp, &sp->base, name)) {
        is_anim_set_position(&sp->base, (float)n);
        sp->base.playing = 0;
    }
}

IS_FN int is_sprite_frame(const IsSprite* sp) {
    return sp->base.anim < 0 ? -1 : (int)floorf(sp->base.position);
}

IS_FN int is_anim_is(const IsAnimState* s, int name) {
    return name < 0 || IS_TAB(IS_ANIMS)[s->anim].name == name;
}

// IsPlaying/IsFinished(name); name -1 is the empty-string wildcard
IS_FN int is_sprite_playing(const IsSprite* sp, int name) {
    return sp->base.anim >= 0 && sp->base.playing && is_anim_is(&sp->base, name);
}

IS_FN int is_sprite_finished(const IsSprite* sp, int name) {
    if (sp->base.anim < 0) {
        return name < 0;
    }
    return !sp->base.playing && is_anim_is(&sp->base, name);
}

IS_FN int is_sprite_overlay_playing(const IsSprite* sp, int name) {
    return sp->overlay.anim >= 0 && sp->overlay.playing && is_anim_is(&sp->overlay, name);
}

IS_FN int is_sprite_overlay_finished(const IsSprite* sp, int name) {
    if (sp->overlay.anim < 0) {
        return name < 0;
    }
    return !sp->overlay.playing && is_anim_is(&sp->overlay, name);
}

// The file's EventId of an event name (first match), -1 when it has none
IS_FN int is_sprite_event_id(const IsSprite* sp, int event) {
    const IsAnm2* f = &IS_TAB(IS_ANM2)[sp->file];
    for (int i = 0; i < f->n_events; i++) {
        if (IS_TAB(IS_ANM2_EVENTS)[f->first_event + i] == event) {
            return i;
        }
    }
    return -1;
}

// IsEventTriggered / WasEventTriggered: base state only, nothing consumed
IS_FN int is_sprite_event(const IsSprite* sp, int event) {
    int id = sp->base.anim < 0 ? -1 : is_sprite_event_id(sp, event);
    return id >= 0 && (sp->base.events_now & (1u << (id & 31))) != 0;
}

IS_FN int is_sprite_event_seen(const IsSprite* sp, int event) {
    int id = sp->base.anim < 0 ? -1 : is_sprite_event_id(sp, event);
    return id >= 0 && (sp->base.events_seen & (1u << (id & 31))) != 0;
}

IS_FN void is_sprite_stop(IsSprite* sp) {
    if (sp->base.anim >= 0) {
        sp->base.playing = 0;
    }
}

IS_FN void is_anim_clear(IsAnimState* s) {
    s->anim = -1;
    s->playing = 0;
    s->position = 0.0f;
    s->events_now = 0;
    s->events_seen = 0;
}

IS_FN void is_sprite_remove_overlay(IsSprite* sp) {
    is_anim_clear(&sp->overlay);
}

// ANM2::Load: both states unselected, loaded (PlaybackSpeed and the rest survive)
IS_FN void is_sprite_load(IsSprite* sp, int file) {
    sp->file = file;
    is_anim_clear(&sp->base);
    is_anim_clear(&sp->overlay);
    sp->loaded = 1;
}

// ANM2::Reset
IS_FN void is_sprite_reset(IsSprite* sp) {
    sp->file = -1;
    is_anim_clear(&sp->base);
    is_anim_clear(&sp->overlay);
    sp->loaded = 0;
    sp->speed = 1.0f;
}

// Grid collision sample tables for every numGridCollisionPoints in use, filled by
// is_init_units on the host (and copied to the device by the CUDA env)
#define IS_N_UNITS 10
IS_TABLE(int8_t, IS_UNIT_NS, [IS_N_UNITS], {0, 1, 6, 8, 12, 16, 24, 32, 40, 60})
#ifdef __CUDACC__
__constant__ IsUnit is_units_d[IS_N_UNITS];
#endif
static IsUnit is_units_h[IS_N_UNITS];

void is_init_units(void) {
    for (int i = 0; i < IS_N_UNITS; i++) {
        is_unit_init(&is_units_h[i], IS_UNIT_NS_h[i]);
    }
}

IS_FN const IsUnit* is_unit(int n) {
    for (int i = 0; i < IS_N_UNITS; i++) {
        if (IS_TAB(IS_UNIT_NS)[i] == n) {
            return &IS_TAB(is_units)[i];
        }
    }
    return &IS_TAB(is_units)[0];
}

// One environment: the current room and its entities. ent[0] is the player, whose
// Entity_Player part is `player`; order is the room's update list (EntityList +0x70).
#define IS_MAX_ENT 128
typedef struct IsGame {
    IsMt mt;                // the global MT19937 behind Random()
    int frame;              // Game+0x1f5db4 logic frame counter
    int stage;              // Game+0 (Level) stage number
    int stage_type;         // Game+4
    int difficulty;         // Game+0x296878: 0 normal, 1 hard, 2 greed, 3 greedier
    int victory_laps;       // Game+0x216210
    int challenge;          // Game+0x215ea0
    uint32_t debug_flags;   // Game+0x215e60 console "debug N" bits (4: infinite HP)
    uint8_t level_damaged;  // Level state flag 5: the player was hurt on this floor
    uint8_t level_red_damage;   // Level::SetRedHeartDamage
    uint8_t player_dead;
    int room_index;         // Game+0x99f0 Level's current room index
    IsRoom room;
    uint8_t room_loaded;    // Room+0 set once Room::Init has placed the room's entities
    uint8_t room_first_visit;   // Room+1
    int room_start;         // Room+0x159c game frame the room began (Room::GetFrameCount)
    int next_index;         // Room+0x15c8, the next spawned entity's Index
    int n_order;
    int16_t order[IS_MAX_ENT];
    IsEnt ent[IS_MAX_ENT];
    IsPlayer player;
} IsGame;

// Entity::SetSize: the samples only depend on (size, multi, n), so only those are kept
IS_FN void is_set_size(IsEnt* e, float size, V2 multi, int n) {
    if (size == e->size && multi.x == e->size_multi.x && multi.y == e->size_multi.y) {
        return;
    }
    e->size = size;
    e->size_multi = multi;
    e->n_points = n;
}

IS_FN int is_enemy(const IsEnt* e) {
    return (uint32_t)(e->type - 10) < 0x3de;
}

// Entity::Init with load_entity_config (base entity members, in the game's order); the
// NPC part of load_entity_config follows in is_npc_init
IS_FN void is_entity_init(IsGame* g, IsEnt* e, int type, int variant, int subtype,
        uint32_t seed) {
    e->subtype = subtype;
    e->init_seed = seed;
    e->type = type;
    e->variant = variant;
    e->drop_rng = is_rng(seed, 30);
    e->config = is_config(type, variant, subtype);
    if (e->config < 0) {
        e->size = 1;
        e->size_multi = v2(1, 1);
        e->coll_damage = 0;
        e->max_hp = 0;
        e->n_points = 0;
        e->mass = 0;
        e->grid_coll = IS_EGC_WALLS;
        e->base_friction = 1;
        e->shadow = 1.0f * 0.015625f;
    } else {
        const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
        e->shadow = c->shadow;
        e->coll_damage = c->coll_damage;
        e->mass = c->mass;
        if (c->stage_hp <= 0.001f) {
            e->max_hp = c->base_hp;
        } else {
            float stage = (float)(uint32_t)g->stage;
            stage = stage < 10.0f ? stage : 10.0f;
            e->max_hp = ((stage * (g->stage < 5 ? 1.0f : 0.8f)) * c->stage_hp) + c->base_hp;
        }
        e->size = 0;
        e->size_multi = v2(0, 0);
        is_set_size(e, c->size, v2(1, 1), c->n_points);
        e->base_friction = c->friction;
        e->grid_coll = c->grid_coll >= 0 ? c->grid_coll : c->n_points == 0 ? IS_EGC_WALLS
            : IS_EGC_GROUND;
    }
    e->sprite.file = -1;
    e->sprite.loaded = 0;
    e->sprite.speed = 1.0f;
    is_anim_clear(&e->sprite.base);
    is_anim_clear(&e->sprite.overlay);
    e->stop_timer = 0;
    e->index = 0;
    e->friction = e->base_friction;
    e->birth_frame = g->frame;
    e->hp = e->max_hp;
    e->vel = v2(0, 0);
    e->target_pos = v2(0, 0);
    e->pos = v2(0, 0);
    e->exists = 1;
    e->visible = 1;
    e->dead = 0;
    e->x54c = 0;
    e->ent_coll = 4;
    e->ent_hit = 0;
    e->grid_hit = 0;
    e->grid_normal = v2(0, 0);
    e->pre_grid_vel = v2(0, 0);
    for (int i = 0; i < 12; i++) {
        e->status[i] = 0;
    }
    e->flags = 0;
    e->spawner_type = 0;
    e->spawner_variant = 0;
    e->n_damage = 0;
    e->damage_taken = 0;
    e->damage_flags = 0;
    e->invincible = 0;
    e->pause_timer = 0;
    e->scale_now = 1.0f;
    e->scale_goal = 1.0f;
    e->parent = -1;
    e->child = -1;
    e->target = -1;
    e->spawner_ent = -1;
    e->stop_pos = v2(0, 0);
}

// Entity_Tear::reset_sprite_scale's gameplay part: collision radius from the scale
IS_FN void is_tear_reset_scale(IsEnt* e) {
    const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
    is_set_size(e, c->size * e->u.tear.scale, e->size_multi, c->n_points);
}

IS_FN void is_tear_set_scale(IsEnt* e, float s) {
    s = s > 0.01f ? s : 0.01f;
    e->u.tear.base_scale = s;
    e->u.tear.scale = s;
    is_tear_reset_scale(e);
}

// Entity_Tear::Init
IS_FN void is_tear_init(IsGame* g, IsEnt* e) {
    IsTear* t = &e->u.tear;
    e->grid_coll = IS_EGC_BULLET;
    e->coll_damage = 3.5f;
    t->base_damage = 3.5f;
    float u = is_random(&g->mt);
    t->falling_accel = 0.0f;
    t->falling_speed = (u - 0.5f) * 0.2f;
    t->height = -23.0f;
    t->homing_friction = 0.85f;
    t->scale = 1.0f;
    t->base_scale = 1.0f;
    t->knockback_mult = 1.7f;
    e->max_hp = 0.0f;
    t->tear_flags = 0;
    t->wait_frames = 0;
    t->displacement = v2(0, 0);
    t->can_trigger_streak_end = 1;
    t->death_reason = 0;
}

IS_FN void is_npc_init(IsGame* g, IsEnt* e);
IS_FN void is_proj_init(IsGame* g, IsEnt* e);

// Game::Spawn: a free slot, Init, then position/velocity, spawner, Room::AddEntity
// (appended to the update list, so this frame's update pass does not reach it)
IS_FN int is_spawn(IsGame* g, int type, int variant, int subtype, V2 pos, V2 vel, int spawner,
        uint32_t seed) {
    int s = 1;
    while (s < IS_MAX_ENT && g->ent[s].exists) {
        s++;
    }
    if (s == IS_MAX_ENT) {
        return -1;
    }
    IsEnt* e = &g->ent[s];
    is_entity_init(g, e, type, variant, subtype, seed);
    if (type == 2) {
        is_tear_init(g, e);
    } else if (type == 9) {
        is_proj_init(g, e);
    } else if (is_enemy(e)) {
        is_npc_init(g, e);
    }
    e->pos = pos;
    e->vel = vel;
    if (spawner >= 0) {
        e->spawner_type = g->ent[spawner].type;
        e->spawner_variant = g->ent[spawner].variant;
    }
    e->index = g->next_index++;
    g->order[g->n_order++] = s;
    return s;
}

// Room::FindFreeTilePosition: the nearest free cell centre to p (by squared distance from
// p), returned at once when within r; the current cell's centre when nothing is free
IS_FN V2 is_find_free_tile(const IsRoom* r, V2 p, float radius) {
    int cur = is_grid_index(r, p);
    if (is_grid_collision(r, cur) == IS_GC_NONE) {
        return p;
    }
    V2 best = is_grid_pos(r, cur);
    float best_d = 1e6f;
    for (int i = 0; i < r->w * r->h; i++) {
        if (i == cur || is_grid_collision(r, i) != IS_GC_NONE) {
            continue;
        }
        V2 q = is_grid_pos(r, i);
        float d = v2_dist_sq(q, p);
        if (d < best_d) {
            best = q;
            best_d = d;
            if (d < radius * radius) {
                return best;
            }
        }
    }
    return best;
}

// Entity::CollideWithGrid (collision.md). Bullets only mark the hit for their own
// update; the moving classes push back along the summed blocked samples' normal.
IS_FN int is_egc_blocked(const IsRoom* r, int mode, V2 p, int sampling) {
    int c = is_grid_collision(r, is_grid_index(r, p));
    if (mode == IS_EGC_GROUND) {
        return c != IS_GC_NONE;
    }
    if (mode == IS_EGC_NOPITS) {
        int i = is_grid_index(r, p);
        return (uint32_t)c > 1 && (!sampling || i < 0 || r->grid[i].type != IS_GRID_PIT);
    }
    return (uint32_t)(c - 4) < 2;
}

IS_FN void is_collide_with_grid(IsGame* g, IsEnt* e, int probe) {
    const IsRoom* r = &g->room;
    if (!probe) {
        e->grid_hit = 0;
    }
    if (e->grid_coll == IS_EGC_NONE) {
        return;
    }
    V2 clamped = is_clamped_position(r, e->pos);
    if (e->grid_coll == IS_EGC_WALLS_X || e->grid_coll == IS_EGC_WALLS_Y) {
        int x = e->grid_coll == IS_EGC_WALLS_X;
        if (!probe) {
            e->grid_hit = x ? clamped.x != e->pos.x : clamped.y != e->pos.y;
        }
        if (x) {
            e->pos.x = clamped.x;
        } else {
            e->pos.y = clamped.y;
        }
        return;
    }
    if (e->grid_coll == IS_EGC_BULLET) {
        if (probe) {
            return;
        }
        int i = is_grid_index(r, e->pos);
        int c = is_grid_collision(r, i);
        if (!(c == IS_GC_SOLID || c == IS_GC_WALL || c == IS_GC_WALL_EXCEPT_PLAYER
                || (c == IS_GC_OBJECT && e->type == 2))) {
            return;
        }
        if (i < 0 || r->grid[i].type == IS_GRID_NULL || r->grid[i].type == IS_GRID_PIT) {
            return;
        }
        e->grid_hit = 1;
        e->pre_grid_vel = e->vel;
        return;
    }
    if (!probe) {
        e->grid_hit = clamped.x != e->pos.x || clamped.y != e->pos.y;
    }
    e->pos = clamped;
    if (e->n_points == 0) {
        return;
    }
    const IsUnit* u = is_unit(e->n_points);
    V2 sum = v2(0, 0);
    for (int k = 0; k < e->n_points; k++) {
        V2 pt = is_point(u, k, e->size, e->size_multi);
        if (is_egc_blocked(r, e->grid_coll, v2_add(e->pos, pt), 1)) {
            sum = v2_add(sum, pt);
        }
    }
    if (sum.x == 0.0f && sum.y == 0.0f) {
        if (!probe) {
            e->grid_normal = v2(0, 0);
        }
        return;
    }
    if (e->type == 2 && v2_len_sq(sum) < 0.001f) {
        V2 off = v2_sub(e->pos, is_grid_pos(r, is_grid_index(r, e->pos)));
        float hx = e->size * e->size_multi.x, hy = e->size * e->size_multi.y;
        if (fabsf(off.x) + hx < 20.0f || fabsf(off.y) + hy < 20.0f) {
            if (fabsf(e->size_multi.x * off.x) <= fabsf(off.y * e->size_multi.y)) {
                sum = v2(0, off.y > 0 ? -hy : hy);
            } else {
                sum = v2(off.x > 0 ? -hx : hx, 0);
            }
        }
    }
    if (is_enemy(e) && e->grid_coll == IS_EGC_GROUND && v2_len_sq(sum) < 0.001f) {
        V2 free = is_find_free_tile(r, e->pos, 40.0f);
        V2 delta = v2_sub(free, e->pos);
        float mx = 20.0f - e->size_multi.x * e->size;
        free.x = delta.x <= 0 ? free.x + mx : free.x - mx;
        float my = 20.0f - e->size * e->size_multi.y;
        free.y = delta.y <= 0 ? free.y + my : free.y - my;
        e->pos = free;
        return;
    }
    V2 n = v2_norm(sum);
    if (!probe) {
        e->grid_normal = n;
    }
    float d = (-n.x) * e->vel.x - n.y * e->vel.y;
    if (d >= 0) {
        return;
    }
    if (!probe) {
        e->grid_hit = 1;
        e->pre_grid_vel = e->vel;
        float s = (d * 1.8f) - 0.1f;
        if (e->type == 99) {
            s = s * 1.4f;
        } else if (e->type == 220 || e->type == 217) {
            s = s * 1.2f;
        }
        e->vel = v2_add(e->vel, v2_mul(e->grid_normal, s));
    }
    float speed = v2_len(e->vel);
    if (speed > 0) {
        float radius = v2_len(v2(n.x * e->size_multi.x, n.y * e->size_multi.y)) * e->size;
        float lo = radius - (speed > 2.0f ? speed : 2.0f), hi = radius;
        int iters = e->grid_coll == IS_EGC_GROUND ? 12 : 6;
        for (int it = 0; it < iters; it++) {
            float mid = ((hi - lo) * 0.5f) + lo;
            if (is_egc_blocked(r, e->grid_coll, v2_add(e->pos, v2_mul(n, mid)), 0)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        e->pos = v2_add(e->pos, v2_mul(n, lo - radius));
    }
    if (!probe) {
        e->vel = v2_mul(e->vel, ((d / speed) * 0.5f) + 1.0f);
    }
}

// Buttons as the mod injects them (ButtonAction bits)
enum {
    IS_BTN_LEFT = 1, IS_BTN_RIGHT = 2, IS_BTN_UP = 4, IS_BTN_DOWN = 8, IS_BTN_SHOOTLEFT = 16,
    IS_BTN_SHOOTRIGHT = 32, IS_BTN_SHOOTUP = 64, IS_BTN_SHOOTDOWN = 128, IS_BTN_BOMB = 256,
    IS_BTN_ITEM = 512, IS_BTN_PILLCARD = 1024, IS_BTN_DROP = 2048
};

IS_FN float is_btn(uint32_t held, uint32_t bit) {
    return held & bit ? 1.0f : 0.0f;
}

// Entity::Update, the part every entity runs (sprite, statuses and damage queue elsewhere)
IS_FN void is_entity_integrate(IsEnt* e) {
    e->vel.x = e->vel.x * e->friction;
    e->vel.y = e->vel.y * e->friction;
    e->pos.x = e->pos.x + e->vel.x;
    e->pos.y = e->pos.y + e->vel.y;
    e->friction = e->base_friction;
}

// Entity_Player::get_movement_input: (0 - left) + right, (0 - up) + down
IS_FN V2 is_player_movement_input(uint32_t held) {
    return v2((0.0f - is_btn(held, IS_BTN_LEFT)) + is_btn(held, IS_BTN_RIGHT),
        (0.0f - is_btn(held, IS_BTN_UP)) + is_btn(held, IS_BTN_DOWN));
}

// Entity_Player::control_movement (no items; ice from ice_frames, flag 0x80 cancels it)
IS_FN void is_player_control_movement(IsEnt* e, IsPlayer* p, uint32_t held) {
    p->prev_vel = e->vel;
    V2 in = v2(0, 0);
    if (p->controls_enabled && p->controls_cooldown < 1) {
        in = is_player_movement_input(held);
        if ((e->flags & 0x8000) && !p->can_fly) {
            in.y = 0;
        }
        if (v2_len(in) > 1.0f) {
            in = v2_norm(in);
        }
    }
    p->move_input = in;
    if (in.x != 0 || in.y != 0) {
        p->last_move_input = in;
    }
    p->movement_direction = -1;
    float k = p->move_speed * 0.25f + 0.75f;
    in.x = in.x * k;
    in.y = k * in.y;
    if (fabsf(in.x) <= fabsf(in.y)) {
        if (in.y < 0) {
            p->movement_direction = 1;
        } else if (in.y > 0) {
            p->movement_direction = 3;
        }
    } else {
        p->movement_direction = (0.0f <= in.x) * 2;
    }
    float ice = is_inverse_lerp(0.0f, 60.0f, (float)p->ice_frames);
    int no_ice = (e->flags & 0x80) != 0;
    float t = no_ice ? 0.0f : ice;
    if ((in.x != 0 || in.y != 0) && (!(e->flags & 0x8000) || p->can_fly)) {
        float along = v2_dot(in, e->vel);
        V2 par = v2_mul(in, along);
        V2 perp = v2_sub(e->vel, par);
        perp = v2_mul(perp, sqrtf(is_lerp(0.8f, 1.0f, t)));
        e->vel = v2_add(par, perp);
    }
    float d = v2_dot(in, e->vel);
    float push = d * is_lerp(-0.2f, 0.5f, t);
    if (push <= 0) {
        push = 0;
    }
    float accel = (push / p->move_speed + 3.0f) * 0.4f;
    float fric = sqrtf(is_lerp(0.775f, 0.96f, t));
    accel = is_lerp(accel, accel * 0.25f, t);
    V2 old = e->vel;
    float vx = in.x * 0.5f * accel + e->vel.x;
    float vy = in.y * 0.5f * accel + e->vel.y;
    e->vel = v2(vx, vy);
    if (!no_ice && 0 < ice) {
        float cap = p->move_speed * 4.41f;
        if (cap * cap < v2_len_sq(e->vel)) {
            e->vel = v2_resize(e->vel, v2_len(old));
            vx = e->vel.x;
            vy = e->vel.y;
        }
    }
    e->vel.x = vx * fric;
    e->vel.y = (e->flags & 0x8000) && !p->can_fly ? vy + 0.225f : fric * vy;
}

// Entity::PlayerCollideWithGrid: perimeter samples in blocking cells sum to an inward
// normal; inward velocity is cancelled and the position bisected out along it
IS_FN void is_player_collide_with_grid(IsGame* g, IsEnt* e, int probe) {
    const IsRoom* r = &g->room;
    const IsUnit* u = is_unit(e->n_points);
    if (!probe) {
        e->grid_hit = 0;
    }
    if (e->grid_coll == IS_EGC_NONE || e->n_points == 0) {
        return;
    }
    V2 clamped = is_clamped_position(r, e->pos);
    int ci = is_grid_index(r, e->pos);
    if (ci < 0 || is_grid_collision(r, ci) == IS_GC_WALL) {
        if (!probe) {
            e->grid_hit = clamped.x != e->pos.x || clamped.y != e->pos.y;
        }
        if (r->type != 16) {
            e->pos = clamped;
        }
    }
    V2 sum = v2(0, 0);
    for (int k = 0; k < e->n_points; k++) {
        V2 pt = is_point(u, k, e->size, e->size_multi);
        V2 at = v2_add(e->pos, pt);
        int i = is_grid_index(r, at);
        if (i < 0) {
            continue;
        }
        int c = is_special_grid_collision(r, at);
        int add = e->grid_coll == IS_EGC_WALLS ? c == IS_GC_WALL
            || (c == IS_GC_SOLID && r->grid[i].type == IS_GRID_DOOR)
            : e->grid_coll == IS_EGC_GROUND && c != IS_GC_NONE && c != IS_GC_WALL_EXCEPT_PLAYER;
        if (add) {
            sum = v2_add(sum, pt);
        }
    }
    if (v2_len_sq(sum) < 0.001f) {
        if (!probe) {
            e->grid_normal = v2(0, 0);
        }
        return;
    }
    V2 n = v2_norm(sum);
    if (!probe) {
        e->grid_normal = n;
    }
    float d = (-n.x) * e->vel.x - n.y * e->vel.y;
    if (d < 0 && !probe) {
        e->grid_hit = 1;
        e->pre_grid_vel = e->vel;
        float s = (d * 0.9f) - 0.1f;
        e->vel = v2_add(e->vel, v2_mul(e->grid_normal, s));
    }
    float speed = v2_len(e->vel);
    float radius = v2_len(v2(n.x * e->size_multi.x, n.y * e->size_multi.y)) * e->size;
    float lo = radius - (speed > 2.0f ? speed : 2.0f), hi = radius;
    int ground = e->grid_coll == IS_EGC_GROUND;
    for (int it = 0; it < (ground ? 12 : 6); it++) {
        float mid = ((hi - lo) * 0.5f) + lo;
        int c = is_special_grid_collision(r, v2_add(e->pos, v2_mul(n, mid)));
        if (ground ? c != IS_GC_NONE && c != IS_GC_WALL_EXCEPT_PLAYER : c == IS_GC_WALL) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    e->pos = v2_add(e->pos, v2_mul(n, lo - radius));
}

// Visual and audio side effects are not simulated, but gameplay code triggers them and
// they draw from the global MT: a cosmetic effect's Init and any update its spawner runs
// at once, and SoundEffects::Play's sample pick. Host builds route these points, and the
// game's own Lua callback points around an NPC's AI, through a hook (the surrounding draws
// stay here) so the parity tests can replay the game's draws and check state from the
// trace. kind: 'I' effect Init and 'U' synchronous update of the effect just spawned (arg:
// variant), 'S' a sound (arg: id << 8 | replay delay), 'B'/'A' before/after an NPC's AI
// (arg: its slot).
typedef void (*IsHook)(IsGame* g, char kind, int arg);
#ifndef __CUDA_ARCH__
static IsHook is_hook_fn;
#endif

IS_FN void is_hook(IsGame* g, char kind, int arg) {
#ifndef __CUDA_ARCH__
    if (is_hook_fn) {
        is_hook_fn(g, kind, arg);
    }
#endif
}

// Manager::PlaySound
IS_FN void is_sound(IsGame* g, int id, int delay) {
    is_hook(g, 'S', id << 8 | delay);
}

// Game::Spawn of a cosmetic effect, after the spawner's seed draw: Room::AddEntity still
// gives it the next entity Index
IS_FN void is_cosmetic_effect(IsGame* g, int variant) {
    g->next_index++;
    is_hook(g, 'I', variant);
}

// Entity_Tear::Update for a plain tear (no TearFlags): death on the floor or by a grid
// hit marked by the previous frame's grid pass (splash and removal on the next update),
// collision size from the scale, movement, then the damped fall
IS_FN void is_tear_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsTear* t = &e->u.tear;
    if (g->frame - e->birth_frame == 1) {
        is_sound(g, 0x99, 2);
    }
    if (e->dead) {
        // impact sound, the splash (cosmetic): seed, Init, and at full size the sprite
        // rotation
        int v = t->scale < 0.4f ? 80 : t->scale < 0.8f ? 79 : t->height <= -5.0f ? 12 : 13;
        is_sound(g, v == 12 ? 0x96 : 0x102, 2);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, v);
        if (v == 12 || v == 13) {
            is_random_n(&g->mt, 4);
        }
        // then up to four droplets around it, each updated at once
        if (e->variant == 0) {
            int k = is_random_n(&g->mt, 5);
            for (int i = 0; i < k; i++) {
                is_mt_u32(&g->mt);
                is_random(&g->mt);
                is_random(&g->mt);
                is_cosmetic_effect(g, 7);
                is_hook(g, 'U', 7);
            }
        }
        e->exists = 0;
        return;
    }
    const IsRoom* r = &g->room;
    float h = t->height;
    if (h <= -5.0f) {
        int i = is_grid_index(r, e->pos);
        int c = is_grid_collision(r, i);
        int wall = c == IS_GC_WALL || c == IS_GC_WALL_EXCEPT_PLAYER;
        int pit_path = c == IS_GC_WALL_EXCEPT_PLAYER && i >= 0 && r->grid[i].path == 3000;
        if (e->grid_hit && (-60.0f < h || c == IS_GC_WALL || (wall && !pit_path))) {
            t->death_reason |= 1;
            e->dead = 1;
            if (wall) {
                t->death_reason |= 2;
            }
        }
    } else {
        t->death_reason |= 4;
        e->dead = 1;
    }
    float sc = 1.0f * t->base_scale;
    t->scale = 0.01f < sc ? sc : 0.01f;
    is_tear_reset_scale(e);
    V2 saved = e->pos;
    is_entity_integrate(e);
    t->displacement = v2_sub(e->pos, saved);
    if (t->wait_frames < 1 && !e->dead) {
        float f = t->falling_speed * 0.9f + 0.1f;
        t->falling_speed = f;
        f = f + t->falling_accel;
        t->falling_speed = f;
        t->height = t->height + f;
    }
}

IS_FN V2 v2_rotated(V2 v, float deg) {
    float s, c;
    is_sincosf(deg * 0.017453292f, &s, &c);
    return v2(v.x * c - v.y * s, s * v.x + c * v.y);
}

IS_FN V2 is_axis_unit(V2 v) {
    if (fabsf(v.x) <= fabsf(v.y)) {
        return v2(0.0f, 0.0f <= v.y ? 1.0f : -1.0f);
    }
    return v2(v.x < 0.0f ? -1.0f : 1.0f, 0.0f);
}

// Entity::get_movement_direction(Vector2): 0 left, 1 up, 2 right, 3 down
IS_FN int is_direction(V2 v) {
    if (fabsf(v.y) < fabsf(v.x)) {
        return (0.0f <= v.x) * 2;
    }
    return (0.0f <= v.y) * 2 + 1;
}

// Entity_Player::get_tear_movement_inheritance
IS_FN V2 is_tear_inheritance(const IsPlayer* p, V2 dir) {
    V2 a = v2_mul(v2_mul(p->prev_vel, 0.6f), 2.0f);
    V2 n = v2_norm(dir);
    V2 proj = v2_mul(v2_norm(dir), v2_dot(n, a));
    if (v2_dot(proj, dir) < 0.0f) {
        a = v2_sub(a, proj);
    }
    return a;
}

// Entity_Player::FireTearEx for a plain shot: GetTearHitParams' damage/scale/height,
// spawned one velocity ahead, updated once, then stepped back
IS_FN int is_player_fire_tear(IsGame* g, V2 pos, V2 vel) {
    IsPlayer* p = &g->player;
    V2 at = v2_add(pos, p->tears_offset);
    float dmg = p->damage;
    float scale = (float)((double)(dmg * 0.04f * 1.0f + 0.6f)
        + sqrt((double)(1.0f * dmg)) * 0.15000000596046448);
    uint32_t seed = is_mt_u32(&g->mt);
    int s = is_spawn(g, 2, 0, 0, v2_add(at, vel), vel, 0, seed);
    IsEnt* e = &g->ent[s];
    e->u.tear.height = p->tear_height;
    if (!(p->tear_flags & 0x100000000000000ull)) {
        e->u.tear.falling_speed = is_random(&g->mt) * 0.2f - p->tear_falling_speed;
    } else {
        e->u.tear.falling_speed = p->tear_falling_speed;
    }
    e->coll_damage = dmg;
    e->u.tear.base_damage = dmg;
    e->u.tear.tear_flags = p->tear_flags;
    is_tear_set_scale(e, scale);
    e->u.tear.falling_accel = p->tear_falling_accel;
    e->parent = 0;
    e->u.tear.tear_index = p->tear_counter++;
    is_tear_update(g, s);
    e->pos = v2_sub(e->pos, e->vel);
    p->shots++;
    return s;
}

// Entity_Player::fire, tears weapon, no items: a shot whenever FireDelay is below zero
IS_FN void is_player_fire(IsGame* g, V2 shoot, int any) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    int fire_delay = p->fire_delay;
    if (p->weapon_tears && any) {
        V2 dir = is_axis_unit(shoot);
        p->firing = 1;
        if (p->fire_delay < 0) {
            fire_delay = p->max_fire_delay;
            p->eye = -p->eye;
            if (p->player_type == 2) {
                p->eye = 1;
            }
            int hfd = (int)((float)p->max_fire_delay * 0.45f) + 7;
            p->head_frame_delay = 10 < hfd ? hfd : 11;
            V2 v = v2_add(v2_mul(dir, 10.0f), is_tear_inheritance(p, dir));
            float f = is_random(&g->mt);
            f = f * 0.2f + 0.3f;
            V2 at;
            at.y = (float)p->eye * v.x * f + e->pos.y;
            at.x = e->pos.x - v.y * (float)p->eye * f;
            is_player_fire_tear(g, at, v2_mul(v2_rotated(v, 0.0f), p->shot_speed));
        }
    }
    p->fire_delay = fire_delay;
}

// Entity_Player::control_shooting, no items
IS_FN void is_player_control_shooting(IsGame* g, uint32_t held, int interp) {
    IsPlayer* p = &g->player;
    V2 shoot = v2(0, 0);
    int any = 0, opposite = 0;
    // the item-lift sprite (+0x750) is not modelled: no items, so it is always reset and
    // its IsFinished("LiftItem") false while an extra animation plays
    assert(!p->extra_item);
    if (p->controls_enabled && p->controls_cooldown < 1 && !p->extra_anim) {
        int l = (held & IS_BTN_SHOOTLEFT) != 0, r = (held & IS_BTN_SHOOTRIGHT) != 0;
        int u = (held & IS_BTN_SHOOTUP) != 0, d = (held & IS_BTN_SHOOTDOWN) != 0;
        any = l || r || u || d;
        opposite = (l && r) || (u && d);
        shoot = v2((0.0f - is_btn(held, IS_BTN_SHOOTLEFT)) + is_btn(held, IS_BTN_SHOOTRIGHT),
            (0.0f - is_btn(held, IS_BTN_SHOOTUP)) + is_btn(held, IS_BTN_SHOOTDOWN));
    }
    if (p->shooting_cooldown > 0) {
        any = 0;
        shoot = v2(0, 0);
    }
    int remember = 1;
    if (shoot.x == 0.0f && shoot.y == 0.0f) {
        if (any) {
            shoot = v2_mul(p->last_fire_dir, -1.0f);
        }
        remember = 0;
    }
    int can = p->can_shoot;
    if (p->controls_enabled && p->controls_cooldown < 1 && p->shooting_cooldown < 1) {
        p->shoot_frames = any ? p->shoot_frames + 1 : 0;
    }
    if (p->shooting_cooldown > 0) {
        can = 0;
    }
    if (shoot.x != 0.0f || shoot.y != 0.0f) {
        if (fabsf(shoot.x) <= fabsf(shoot.y)) {
            p->head_direction = 0.0f <= shoot.y ? 3 : 1;
        } else {
            p->head_direction = 0.0f <= shoot.x ? 2 : 0;
        }
    }
    if (p->shooting_cooldown < 1) {
        p->fire_direction = -1;
        if (0.01f < fabsf(shoot.x) + fabsf(shoot.y)) {
            p->fire_direction = is_direction(shoot);
        }
    }
    if (-1 < p->fire_delay && !interp) {
        p->fire_delay--;
    }
    if (p->head_frame_delay > -1 && !interp) {
        p->head_frame_delay--;
    }
    if (1.0f < v2_len_sq(shoot)) {
        shoot = v2_norm(shoot);
    }
    if (can && p->controls_enabled && p->controls_cooldown < 1) {
        is_player_fire(g, shoot, any);
    }
    if (!any && p->head_frame_delay < 0) {
        int m = p->movement_direction;
        p->head_direction = m == 1 || m == 2 || m == 0 ? m : 3;
    }
    if (p->shooting_cooldown < 1) {
        p->shoot_input = shoot;
        p->shoot_opposite = opposite;
        if (remember) {
            p->last_fire_dir = shoot;
        }
    }
}

// Entity_Player::Update (Isaac, no items): movement and shooting
IS_FN void is_player_update(IsGame* g, uint32_t held, int interp) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    if (!interp) {
        is_sprite_update(&e->sprite);
    }
    is_entity_integrate(e);
    if (p->extra_anim && is_sprite_finished(&e->sprite, -1)) {
        p->extra_anim = 0;
    }
    p->ice_frames = (e->flags & 0x8000000) ? 60 : p->ice_frames - 1 < 0 ? 0 : p->ice_frames - 1;
    p->last_action_triggers = 0;
    if (!e->dead) {
        is_player_control_movement(e, p, held);
        is_player_control_shooting(g, held, interp);
        if (p->movement_direction != -1) {
            p->last_action_triggers |= 2;
        }
        if (p->fire_direction != -1) {
            p->last_action_triggers |= 4;
        }
        p->damage_cooldown -= p->damage_cooldown > 0;
        p->controls_cooldown -= p->controls_cooldown > 0;
        p->shooting_cooldown -= p->shooting_cooldown > 0;
        p->item_hold_cooldown -= p->item_hold_cooldown > 0;
    }
    // Entity_Player::UpdateFootEffects: every 6th frame (IsFrame skips flagged updates)
    // a moving player leaves a footprint, and splashes in rooms with water (cosmetic)
    if (!interp && e->variant == 0 && (g->frame % 6) == 0 && !p->can_fly
            && 0.16000001f < v2_len_sq(e->vel)) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 7);
        is_hook(g, 'U', 7);
    }
}

// ---- Player damage ----

// Entity_Player::AddHearts (Isaac): red hearts, clamped to the containers plus bone hearts
IS_FN void is_player_add_hearts(IsPlayer* p, int n) {
    int h = n + p->hearts;
    int cap = p->max_hearts + p->bone_hearts * 2;
    h = h <= cap ? h : cap;
    p->hearts = h > -1 ? h : 0;
}

// Entity_Player::TakeDamage for Isaac without items: whole half-hearts (at least a full
// heart from the Womb on), soul hearts before red, invincibility frames per half heart
IS_FN int is_player_take_damage(IsGame* g, float amount, uint32_t flags) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    uint32_t d = (uint32_t)(int)(amount + 0.5f);
    uint32_t n = d;
    if ((6 < g->stage || 0 < g->victory_laps) && g->stage_type != 3) {
        n = 1 < (int)d ? d : 2;
    }
    if (flags & 0x200000) {
        n = 0;
    }
    if ((0 < p->damage_cooldown || amount <= 0.0f) && !(flags & 0x200000)) {
        return 0;
    }
    p->last_damage_flags = flags;
    uint32_t keep = flags & 0x20;
    if (!keep && !(flags & 0x10000)) {
        p->total_damage_taken += n;
    }
    is_sound(g, 0x37, 2);
    if (!keep) {
        g->level_damaged = 1;
    }
    if (g->debug_flags & 4) {
        n = 0;
    }
    if (0 < (int)n) {
        assert(p->bone_hearts == 0 && p->eternal_hearts == 0 && p->black_hearts == 0);
        if (p->soul_hearts < 1) {
            is_player_add_hearts(p, -(int)n);
            if (!keep && n != 0 && p->hearts < p->max_hearts) {
                g->level_red_damage = 1;
            }
        } else {
            int s = p->soul_hearts < (int)n ? p->soul_hearts : (int)n;
            p->soul_hearts -= s;
        }
    }
    if (p->hearts < 1 && p->soul_hearts < 1 && p->bone_hearts < 1) {
        if (flags & 1) {
            int cap = p->max_hearts + p->bone_hearts * 2;
            p->hearts = cap < 1 ? cap : 1;
        } else {
            g->player_dead = 1;
            e->dead = 1;
        }
    }
    p->damage_cooldown = d * 60;
    e->flags &= ~0x1000000000ull;
    // Entity_Player::PlayExtraAnimation("Hit") (unless challenge 3)
    if (g->challenge != 3) {
        p->extra_item = 0;
        e->sprite.speed = 1.0f;
        is_sprite_remove_overlay(&e->sprite);
        is_sprite_play(&e->sprite, IS_AN_Hit, 1);
        p->extra_anim = 1;
        p->extra_item = 0;
    }
    return 1;
}

// ---- NPCs ----

IS_FN int is_vulnerable_enemy(const IsEnt* e) {
    return is_enemy(e) && e->ent_coll != 1 && e->ent_coll != 0 && !e->invincible && !e->dead
        && !(e->flags & 0x10);
}

IS_FN int is_active_enemy(const IsEnt* e) {
    int t = e->type;
    return is_enemy(e) && t != 0x21 && t != 0x11 && t != 0x124 && t != 0xf5 && !e->dead;
}

IS_FN int is_flying(const IsEnt* e) {
    int c = e->grid_coll;
    return c == 3 || c == 0 || c == 1 || c == 2;
}

// Entity_NPC::IsBoss (Entity::IsBoss is false for everything else)
IS_FN int is_boss(const IsEnt* e) {
    return is_enemy(e) && e->u.npc.boss;
}

// Entity::IsFrame (never on the flagged interpolation updates)
IS_FN int is_frame(const IsGame* g, const IsEnt* e, int n, int off) {
    return !(e->flags & 0x4000) && (off + g->frame) % n == 0;
}

IS_FN int is_frame_count(const IsGame* g, const IsEnt* e) {
    return g->frame - e->birth_frame;
}

// RandomUnitVector: one Random() turned into an angle (in double: r * pi, doubled)
IS_FN V2 is_random_unit_vector(IsGame* g) {
    double a = (double)is_random(&g->mt) * 3.141592653589793;
    float s, c;
    is_sincosf((float)(a + a), &s, &c);
    return v2(c, s);
}

// Entity::TakeDamage (and Entity_NPC::TakeDamage around it): the damage is queued for the
// entity's next Entity::Update. Returns whether it was taken.
IS_FN int is_take_damage(IsGame* g, IsEnt* e, float amount, uint32_t flags, int countdown) {
    if (flags & 2) {
        if (e->status[0] > 0) {
            return 0;
        }
        e->status[0] = 10;
    }
    if (flags & 0x40) {
        if (e->status[1] > 0) {
            return 0;
        }
        e->status[1] = countdown;
    }
    if (amount <= 0.0f || e->max_hp <= 0.0f) {
        return 0;
    }
    assert(e->n_damage < IS_MAX_DAMAGE);
    e->damage[e->n_damage].amount = amount;
    e->damage[e->n_damage].flags = flags;
    e->n_damage++;
    e->damage_flags |= flags;
    e->damage_taken = amount + e->damage_taken;
    return 1;
}

// Entity::HasMortalDamage
IS_FN int is_mortal_damage(const IsEnt* e) {
    return e->hp <= e->damage_taken && e->damage_taken != e->hp;
}

// Entity::BloodExplode: sound, gibs by the config's <gibs> and a blood splat, all cosmetic
// (each gib is updated as soon as it spawns); only the draws are kept
IS_FN void is_blood_explode(IsGame* g, IsEnt* e) {
    const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
    if (e->status[2] < 1 && !(c->gib_flags & 0x80)) {
        int t = e->type;
        if (t == 0x3b || t == 0x26 || t == 0x4d) {
            is_sound(g, 0xcf, 2);
        } else if (!(c->gib_flags & 0x10)) {
            is_sound(g, 0x1e, 2);
        } else if (!e->dead || !c->boss || (uint32_t)(t - 0x2e) < 7) {
            is_sound(g, 0x1c, 2);
        } else {
            is_sound(g, 0x8d, 2);
        }
    } else {
        is_sound(g, 0x89, 2);
    }
    int amount = c->gib_amount;
    if (amount > 0) {
        uint32_t f = c->gib_flags;
        int r2 = is_random_n(&g->mt, 2);
        int kinds = ((f & 2) != 0) + (f & 1) + ((f & 4) != 0) + ((f & 0x20) != 0)
            + ((f & 0x80) != 0);
        int n = (r2 + amount) / kinds + 1;
        int count[8] = {0};
        if (f & 1) {
            int a = is_random_n(&g->mt, n);
            count[0] = a + is_random_n(&g->mt, n);
        }
        if (f & 2) {
            count[1] = n / 2 + is_random_n(&g->mt, n / 2);
        }
        if (f & 4) {
            count[2] = is_random_n(&g->mt, n);
        }
        if (f & 8) {
            count[3] = is_random_n(&g->mt, n < 3 ? n : 3);
        }
        if (f & 0x20) {
            count[5] = is_random_n(&g->mt, n);
        }
        if (f & 0x40) {
            count[6] = is_random_n(&g->mt, n);
        }
        if (f & 0x80) {
            n = n / 2;
            int k = is_random_n(&g->mt, n);
            count[7] = k + n;
            if (0 < k + n) {
                k = is_random_n(&g->mt, n);
                for (int i = 0; i < n + k; i++) {
                    // rock dust: speed and offset, seed, then its own draws once spawned
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_mt_u32(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_cosmetic_effect(g, 0x3b);
                    is_random(&g->mt);
                    is_random_n(&g->mt, 0xf);
                    is_random(&g->mt);
                    is_hook(g, 'U', 0x3b);
                }
            }
        }
        for (int kind = 0; kind < 8; kind++) {
            for (int i = 0; i < count[kind]; i++) {
                is_random(&g->mt);
                if (kind == 5) {
                    is_mt_u32(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_cosmetic_effect(g, 0x3a);
                    is_hook(g, 'U', 0x3a);
                } else if (kind == 6) {
                    is_mt_u32(&g->mt);
                    is_random_n(&g->mt, 2);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_cosmetic_effect(g, 0x3f);
                    is_random(&g->mt);
                    is_hook(g, 'U', 0x3f);
                } else if (kind == 7) {
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_mt_u32(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_cosmetic_effect(g, 4);
                    // a rock particle starts on a random frame of "rubble_alt"
                    int rc = is_config(1000, 4, 0);
                    IsSprite rock = {IS_TAB(IS_CONFIGS)[rc].anm2, 1, 1.0f};
                    int a = is_sprite_find(&rock, IS_AN_rubble_alt);
                    if (a >= 0) {
                        is_random_n(&g->mt, IS_TAB(IS_ANIMS)[a].frame_num);
                    }
                    is_hook(g, 'U', 4);
                } else {
                    is_mt_u32(&g->mt);
                    is_random(&g->mt);
                    is_random(&g->mt);
                    is_cosmetic_effect(g, 5);
                    is_hook(g, 'U', 5);
                }
            }
        }
    }
    if (1 < (uint32_t)(e->type - 4) && !(e->flags & 0x10000)) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 7);
        is_hook(g, 'U', 7);
    }
}

// Entity_NPC::Kill then Entity::Kill (item drops on kill are not modelled: no items)
IS_FN void is_kill(IsGame* g, IsEnt* e) {
    if (e->dead) {
        return;
    }
    e->dead = 1;
    if (!is_boss(e) && e->type != 3) {
        is_blood_explode(g, e);
    }
}

// Entity::Remove
IS_FN void is_remove(IsEnt* e) {
    e->exists = 0;
    e->dead = 1;
}

// Entity::Update: animation step, movement, status timers, then the queued damage
IS_FN void is_entity_update(IsGame* g, IsEnt* e) {
    uint64_t f = e->flags;
    if (!(f & 0x4000) && (((!(f & 0x20) && e->pause_timer < 1) || e->dead)
            && !(f & 0x100000000ull))) {
        is_sprite_update(&e->sprite);
    }
    e->vel.x = e->vel.x * e->friction;
    e->vel.y = e->vel.y * e->friction;
    e->pos.x = e->pos.x + e->vel.x;
    e->pos.y = e->pos.y + e->vel.y;
    e->friction = e->base_friction;
    if (!(e->flags & 0x4000)) {
        static const uint64_t clears[12] = {0, 0, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800,
            0x1000, 0, 0};
        for (int i = 0; i < 12; i++) {
            if (e->status[i] > 0 && --e->status[i] == 0) {
                e->flags &= ~clears[i];
                if (i == 5) {
                    e->target = -1;
                }
            }
        }
        assert(e->status[11] == 0);  // shrinking (ShrinkEnd) comes only from items
        e->scale_now = (e->scale_goal - e->scale_now) * 5.0f * 0.033333335f + e->scale_now;
        if (e->pause_timer > 0) {
            e->pause_timer--;
        }
    }
    if (!e->invincible) {
        for (int i = 0; i < e->n_damage; i++) {
            float a = e->damage[i].amount;
            if (0.0f < a) {
                float hp = e->hp - a;
                e->hp = hp;
                if (hp < 0.0f) {
                    if (!(e->damage[i].flags & 1)) {
                        is_kill(g, e);
                    } else {
                        e->hp = 0.0f;
                    }
                }
            }
        }
    }
    e->n_damage = 0;
    e->damage_taken = 0;
    e->damage_flags = 0;
}

// Entity_NPC::load_entity_config's own part (after the base): the sprite stopped on the
// default animation's first frame, then the champion roll on an RNG from InitSeed; and
// Entity_NPC::Init
IS_FN void is_npc_init(IsGame* g, IsEnt* e) {
    IsNpc* n = &e->u.npc;
    const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
    IsRng rng = is_rng(e->init_seed, 1);
    n->champion = 0;
    n->champion_color = -1;
    n->champ_timer = 0;
    n->champ_phase = 0;
    n->champ_alpha = 1.0f;
    n->champion_friction = 1.0f;
    n->boss_color = -1;
    n->scale = 1.0f;
    n->sprite_scale = 1.0f;
    n->fe4 = 0;
    n->regen = 0;
    n->stuck = 0;
    is_sprite_load(&e->sprite, c->anm2);
    const IsAnm2* f = &IS_TAB(IS_ANM2)[c->anm2];
    if (f->default_anim >= 0) {
        is_sprite_set_frame_named(&e->sprite, IS_TAB(IS_ANIMS)[f->first_anim + f->default_anim].name,
            0);
    }
    float chance = 0.05f;
    if (g->difficulty == 1 || g->difficulty == 3) {
        chance = chance + 0.15f;
    }
    if (g->stage == 12) {
        chance = 0.75f;
    }
    if (g->room_loaded) {
        chance = chance * 0.2f;
    }
    n->can_shut_doors = c->shutdoors;
    n->boss = c->boss;
    if (!n->boss && c->champion && !n->champion && !g->room_loaded
            && g->room_first_visit && is_rng_float(&rng) < chance) {
        n->champion = 1;
    }
    if (n->champion) {
        e->max_hp = e->max_hp + e->max_hp;
        if (0.0f < e->coll_damage) {
            e->coll_damage = 2.0f;
        }
        float r = is_rng_float(&rng);
        int col;
        if (!(0.01f <= r) && !(g->stage < 5)) {
            col = 6;
        } else if (!(0.05f <= r) && !(g->stage < 5)) {
            static const int8_t k[3] = {8, 9, 11};
            col = k[is_rng_int(&rng, 3)];
        } else if (r < 0.15f) {
            static const int8_t k[3] = {3, 4, 12};
            col = k[is_rng_int(&rng, 3)];
        } else if (r < 0.3f) {
            col = 14 + is_rng_int(&rng, 6);
        } else if (0.35f <= r || g->stage < 5) {
            static const int8_t k[7] = {0, 1, 2, 5, 7, 10, 13};
            col = k[is_rng_int(&rng, 7)];
        } else {
            col = 20 + is_rng_int(&rng, 4);
        }
        if (col == 12 && (e->type == 0xf2 || e->type == 0xf0 || e->type == 0xf1
                || e->type == 0x130)) {
            col = 0;
        }
        n->champion_color = col;
        if (col == 0x12) {
            is_set_size(e, e->size * 0.5f, e->size_multi, c->n_points);
            n->scale = 0.5f;
        } else {
            n->scale = col == 0x13 ? 1.5f : 1.15f;
        }
        n->sprite_scale = n->scale * e->scale_now;
        switch (col) {
        case 0:
            e->max_hp = e->max_hp * 1.333f;
            break;
        case 1:
            n->champion_friction = 1.333f;
            break;
        case 7:
            e->max_hp = e->max_hp * 0.333f;
            n->champion_friction = 0.8f;
            break;
        case 4:
            n->champion_friction = 0.8f;
            break;
        case 8:
            e->grid_coll = IS_EGC_WALLS;
            break;
        case 9:
            n->champ_timer = is_random_n(&g->mt, 0x1e) + 0x3c;
            break;
        case 10:
            n->ee4 = is_random_n(&g->mt, 0x14) + 0x28;
            break;
        case 11:
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x39);
            break;
        case 0x12:
            e->max_hp = e->max_hp * 0.333f;
            n->champion_friction = n->champion_friction * 1.333f;
            break;
        case 0x13:
            e->coll_damage = 4.0f;
            e->max_hp = e->max_hp * 1.5f;
            n->champion_friction = n->champion_friction * 0.9f;
            break;
        case 0x16:
            e->max_hp = e->max_hp * 3.0f;
            break;
        case 0x17:
            e->coll_damage = 4.0f;
            break;
        }
    }
    // Entity::Init's remaining members already reset; Entity_NPC::Init:
    e->hp = e->max_hp;
    e->flags |= 4;
    n->state = 1;
    n->saved_state = 0;
    n->state_frame = 0;
    n->appear_frame = 0;
    n->ed8 = 0;
    n->group = -1;
    e->target_pos = v2(0, 0);
    n->v1 = v2(0, 0);
    n->v2 = v2(0, 0);
    n->i1 = 0;
    n->i2 = 0;
    n->entity_ref = -1;
    n->projectile_cooldown = 0;
    n->projectile_delay = -1;
    n->ee4 = 0;
}

// Entity_NPC::GetPlayerTarget for one player and an uncharmed NPC
IS_FN int is_player_target(const IsGame* g, const IsEnt* e) {
    return 0;
}

// Entity_NPC::CalcTargetPosition (unconfused, unafraid): the target player's position
IS_FN V2 is_calc_target_position(const IsGame* g, const IsEnt* e) {
    assert(!(e->flags & 0x1000a00));
    return g->ent[is_player_target(g, e)].pos;
}

// ---- Projectiles ----

// Entity_Projectile::Init
IS_FN void is_proj_init(IsGame* g, IsEnt* e) {
    IsProj* p = &e->u.proj;
    e->grid_coll = IS_EGC_BULLET;
    if (e->config >= 0) {
        is_sprite_load(&e->sprite, IS_TAB(IS_CONFIGS)[e->config].anm2);
    }
    p->height = -23.0f;
    float u = is_random(&g->mt);
    p->falling_accel = 0.0f;
    p->scale = 1.0f;
    p->flags = 0;
    p->homing = 1.0f;
    p->curving = 0.015f;
    p->accel = 1.01f;
    p->anim_key = -1;
    p->change_flags = 0;
    p->change_velocity = 0.0f;
    p->change_timeout = 0x1e;
    e->max_hp = 0.0f;
    p->falling_speed = (u - 0.5f) * 0.2f;
    p->frozen_vel = v2(0, 0);
    p->damage = 0.0f;
    p->wiggle_offset = 0;
}

// Entity_Projectile::Update for a plain shot (no ProjectileFlags): its sprite by size,
// base movement (Entity::Update, velocity restored after), then the fall; a shot marked
// dead (floor, wall) splashes on the next update
IS_FN void is_proj_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsProj* p = &e->u.proj;
    assert(!(e->flags & 0x20) && p->flags == 0);
    int v = e->variant;
    assert(v == 0 || v == 3 || v == 4 || v == 6);
    int k = (int)(p->scale * 3.0f + 3.0f);
    if (0xc < k) {
        k = 0xd;
    }
    if (p->anim_key != k) {
        p->anim_key = k;  // ANM2::Play("RegularTear%d"): cosmetic
    }
    e->shadow = p->scale * IS_TAB(IS_CONFIGS)[e->config].shadow;
    V2 saved = e->vel;
    is_entity_update(g, e);
    e->vel = saved;
    if (e->dead) {
        // the splash: seed, effect Init, its rotation, the sound
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, v == 4 ? 0xd : v == 6 ? 0x66 : 0xb);
        is_random_n(&g->mt, 4);
        is_sound(g, -5.0f < p->height ? 0x102 : 0x96, 2);
        is_remove(e);
        return;
    }
    p->falling_speed = p->falling_speed * 0.9f + 0.1f + p->falling_accel;
    p->height = p->height + p->falling_speed;
    if (-50.0f <= p->height) {
        e->ent_coll = 4;
        e->grid_coll = (p->flags & 0x40003810) == 0 ? IS_EGC_BULLET : IS_EGC_NONE;
    } else if (!(p->flags & 0x20000)) {
        e->ent_coll = 0;
    }
    if (-5.0f < p->height || (e->grid_hit && -50.0f <= p->height)) {
        e->dead = 1;
    }
}

// Entity_NPC::ProjectileParams (its constructor draws the circle angle)
typedef struct IsParams {
    float height_mod, falling_speed_mod, falling_accel_mod;
    float velocity_multi, scale, circle_angle, homing, curving, accel, spread;
    uint64_t flags;
    V2 offset, target, dir_limit;
    float dot_limit;
    int wiggle_offset;
    uint64_t change_flags;
    float change_velocity;
    int change_timeout;
    int variant;
} IsParams;

IS_FN IsParams is_params(IsGame* g) {
    IsParams q;
    q.height_mod = 0.0f;
    q.falling_speed_mod = 0.0f;
    q.falling_accel_mod = 0.0f;
    q.velocity_multi = 1.0f;
    q.scale = 1.0f;
    q.circle_angle = (float)((double)is_random(&g->mt) * 3.141592653589793);
    q.homing = 1.0f;
    q.curving = 0.005f;
    q.accel = 1.01f;
    q.spread = 1.0f;
    q.flags = 0;
    q.offset = v2(0, 0);
    q.target = v2(0, 0);
    q.dir_limit = v2(0, 0);
    q.dot_limit = -1000.0f;
    q.wiggle_offset = 0;
    q.change_flags = 0;
    q.change_velocity = 0.0f;
    q.change_timeout = 0x1e;
    q.variant = 0;
    return q;
}

// Entity_NPC::fire_projectiles: the mode's shots (seed, then Init), then each one tuned by
// the params; returns how many were fired into out
#define IS_MAX_SHOTS 16
IS_FN int is_fire_projectiles(IsGame* g, int npc, V2 at, V2 v, int mode, const IsParams* q,
        int16_t* out) {
    V2 vs[IS_MAX_SHOTS];
    int n = 0;
    float x = v.x, y = v.y, sp = q->spread;
#define IS_PLUS(c, s_) vs[n++] = v2(x * (c) - y * (s_) * sp, x * (s_) * sp + y * (c))
#define IS_MINUS(c, s_) vs[n++] = v2(x * (c) + y * (s_) * sp, y * (c) - x * (s_) * sp)
#define IS_PLUS9(c, s_) vs[n++] = v2(x * (c) * 0.9f - y * (s_) * 0.9f * sp, \
    x * (s_) * 0.9f * sp + y * (c) * 0.9f)
#define IS_MINUS9(c, s_) vs[n++] = v2(x * (c) * 0.9f + y * (s_) * 0.9f * sp, \
    y * (c) * 0.9f - x * (s_) * 0.9f * sp)
    switch (mode) {
    case 0:
        vs[n++] = v;
        break;
    case 1:
        IS_PLUS(0.961f, 0.276f);
        IS_MINUS(0.961f, 0.276f);
        break;
    case 2:
        vs[n++] = v;
        IS_PLUS9(0.961f, 0.276f);
        IS_MINUS9(0.961f, 0.276f);
        break;
    case 3:
        vs[n++] = v;
        IS_PLUS(0.914f, 0.407f);
        IS_MINUS(0.914f, 0.407f);
        break;
    case 4:
        IS_PLUS(0.99f, 0.139f);
        IS_MINUS(0.99f, 0.139f);
        IS_PLUS9(0.914f, 0.407f);
        IS_MINUS9(0.914f, 0.407f);
        break;
    case 5:
        vs[n++] = v;
        IS_PLUS(0.978f, 0.208f);
        IS_MINUS(0.978f, 0.208f);
        IS_PLUS(0.914f, 0.407f);
        IS_MINUS(0.914f, 0.407f);
        break;
    case 6:
    case 8:
        vs[n++] = v2(x, 0);
        vs[n++] = v2(-x, 0);
        vs[n++] = v2(0, x);
        vs[n++] = v2(0, -x);
        if (mode == 6) {
            break;
        }
        // fallthrough: mode 8 adds the diagonals
    case 7: {
        float a = x * 0.70710677f;
        vs[n++] = v2(a, a);
        vs[n++] = v2(-a, a);
        vs[n++] = v2(a, -a);
        vs[n++] = v2(-a, -a);
        break;
    }
    case 9: {
        int count = (int)(y + 0.5f);
        float angle = q->circle_angle;
        for (int i = 0; i < count; i++) {
            angle = angle + (float)(6.283185307179586 / (double)count);
            float sn, cs;
            is_sincosf(angle, &sn, &cs);
            V2 w = v2(x * cs, x * sn);
            if (v2_is_zero(q->dir_limit) || q->dot_limit < v2_dot(v2_norm(w), q->dir_limit)) {
                assert(n < IS_MAX_SHOTS);
                vs[n++] = w;
            }
        }
        break;
    }
    }
#undef IS_PLUS
#undef IS_MINUS
#undef IS_PLUS9
#undef IS_MINUS9
    int m = 0;
    for (int i = 0; i < n; i++) {
        uint32_t seed = is_mt_u32(&g->mt);
        out[m++] = is_spawn(g, 9, q->variant, 0, v2_add(at, q->offset), vs[i], npc, seed);
    }
    const IsEnt* ne = &g->ent[npc];
    for (int i = 0; i < m; i++) {
        IsEnt* e = &g->ent[out[i]];
        IsProj* p = &e->u.proj;
        if (mode < 6) {
            p->falling_speed = -3.0f;
            p->falling_accel = 0.1f;
        }
        if (mode == 2 || mode == 4 || mode == 5) {
            p->falling_speed = p->falling_speed - 1.0f;
            e->vel = v2_add(v2_mul(e->vel, 1.2f), v2_mul(ne->vel, 0.4f));
        }
        p->height = p->height + q->height_mod;
        p->falling_speed = p->falling_speed + q->falling_speed_mod;
        p->falling_accel = p->falling_accel + q->falling_accel_mod;
        p->scale = q->scale;
        e->vel = v2_mul(e->vel, q->velocity_multi);
        p->flags |= q->flags;
        e->target_pos = q->target;
        p->homing = q->homing;
        p->curving = q->curving;
        p->accel = q->accel;
        p->wiggle_offset = q->wiggle_offset;
        p->change_flags |= q->change_flags;
        p->change_velocity = q->change_velocity;
        p->change_timeout = q->change_timeout;
        assert(!(ne->flags & 0x20000180) && !ne->u.npc.champion);  // slowed, charmed, friendly
    }
    return m;
}

// Room::CheckLine: 10-unit steps from a towards b; mode 3 (shots) and 0 sample a 10x10
// box, pits do not block shots; up to 8 steps over path-blocked cells pass
IS_FN int is_check_line(const IsRoom* r, V2 a, V2 b, int mode, int path_limit) {
    V2 d = v2_sub(a, b);
    float len = v2_len(d);
    if (!(0.0f < len)) {
        return 1;
    }
    d = v2_mul(v2_div(d, len), 10.0f);
    V2 p = a;
    int start = is_grid_index(r, a);
    float walked = 0.0f;
    int blocked = 0;
    static const float box[4][2] = {{-5.0f, -5.0f}, {-5.0f, 5.0f}, {5.0f, 5.0f}, {5.0f, -5.0f}};
    for (;;) {
        p = v2_sub(p, d);
        if (mode == 3 || mode == 0) {
            for (int k = 0; k < 4; k++) {
                V2 q = v2_add(p, v2(box[k][0], box[k][1]));
                int c = is_grid_collision(r, is_grid_index(r, q));
                if (c == IS_GC_PIT && mode == 3) {
                    continue;
                }
                if (c != IS_GC_NONE) {
                    return 0;
                }
                int i = is_grid_index(r, q);
                if (i == start) {
                    continue;
                }
                int w = (uint32_t)i < 0x1c0 ? r->grid[i].path : 0;
                if (path_limit < w) {
                    blocked++;
                }
            }
        } else {
            assert(0);  // walking lines
        }
        walked = walked + 10.0f;
        if (len <= walked) {
            return blocked < 9;
        }
    }
}

// Entity_NPC::try_shoot_player: every 7th frame (by Index) a ready NPC with the target in
// range and in sight starts the delay; the shot (7 units/frame) fires when it runs out
IS_FN int is_try_shoot(IsGame* g, int s, float range, int cooldown, int delay, int lead,
        int mode, const IsParams* q) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->flags & 0x1000a00) {
        return 0;
    }
    const IsEnt* t = &g->ent[is_player_target(g, e)];
    V2 d = lead ? v2_sub(v2_add(t->pos, v2_mul(t->vel, 5.0f)), e->pos) : v2_sub(t->pos, e->pos);
    int shot = 0;
    int next = n->projectile_delay;
    if (is_frame(g, e, 7, e->index)) {
        if (n->projectile_cooldown < 1) {
            if (v2_len_sq(d) < range * range && (is_check_line(&g->room, e->pos, t->pos, 3, 0)
                    || n->champion_color == 8)) {
                n->projectile_cooldown = cooldown;
                n->projectile_delay = delay;
                shot = 1;
                next = delay;
            }
        } else {
            n->projectile_cooldown--;
        }
    }
    if (next < 1) {
        if (next == 0) {
            n->projectile_delay = -1;
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2_mul(v2_norm(d), 7.0f), mode, q, out);
        }
    } else {
        n->projectile_delay = next - 1;
    }
    return shot;
}

// ---- Pathfinder (NPCAI_Pathfinder) ----

// ---- Grid entities ----

// The cell's grid entity, or NULL for an empty cell (Room::GetGridEntity)
IS_FN IsGrid* is_grid_entity(IsRoom* r, int i) {
    return (uint32_t)i < (uint32_t)(r->w * r->h) && r->grid[i].type != IS_GRID_NULL
        ? &r->grid[i] : 0;
}

// Entity::IsFlying for a plain player with no items
IS_FN int is_player_flying(const IsPlayer* p) {
    return p->can_fly;
}

// Room::GetGridEntity(int, int)
IS_FN IsGrid* is_grid_entity_xy(IsRoom* r, int x, int y) {
    if (x < 0 || y < 0 || x >= r->w || y >= r->h) {
        return 0;
    }
    return is_grid_entity(r, x + y * r->w);
}

// GridEntity::hurt_surroundings walks the room's update list: entities with a collision
// class within (radius + their size) of the grid entity's centre take the damage; the
// larger radius is for players (type 1)
IS_FN void is_grid_hurt_surroundings(IsGame* g, int i, float r1, float r2, float damage,
        int dmg, uint32_t flags, int ignore_flying);
IS_FN void is_grid_hurt_func(IsGame* g, int i, IsEnt* e, float damage, int dmg,
        uint32_t flags, int ignore_flying);
IS_FN void is_grid_hurt_surroundings_rect(IsGame* g, int i, float w, float h, float damage,
        int dmg, uint32_t flags, int ignore_flying);

// GridEntity::GetPosition / Room::GetGridPosition
IS_FN V2 is_grid_entity_pos(const IsRoom* r, int i) {
    return is_grid_pos(r, i);
}

// SetBigRockFrame: a big (tinted) rock's Variant is 1000 + frame; -1 rolls "normal"'s
IS_FN int is_rock_frames(int type) {
    switch (type) {
    case IS_GRID_ROCK: return 3;        // "normal"
    case IS_GRID_ROCKB: return 15;      // "black"
    case IS_GRID_ROCKT: return 15;      // "tinted"
    case IS_GRID_ROCK_BOMB: return 15;  // "bombrock"
    case IS_GRID_ROCK_ALT: return 3;    // "alt"
    case IS_GRID_ROCK_SS: return 15;    // "superspecial"
    }
    return 8;                            // "big"
}

// The local RNG GridEntity InitSubclasses seed from (room DecorationSeed + cell index)
IS_FN IsRng is_grid_seed_rng(const IsRoom* r, int i, int or1) {
    return is_rng((r->deco_seed + (uint32_t)i) | (uint32_t)or1, 35);
}

// CreateGridEntity + GridEntity::GridEntity: InitSeed and SpawnSeed draws and the default
// RNG (0xaa17414f, shifts 5/9/7). The cell's path weight belongs to the Room and stays.
IS_FN IsGrid* is_grid_create(IsGame* g, int i, int type) {
    IsGrid* e = &g->room.grid[i];
    int16_t path = e->path;
    memset(e, 0, sizeof(*e));
    e->path = path;
    e->type = type;
    e->index = i;
    e->init_seed = is_mt_u32(&g->mt);
    e->spawn_seed = is_mt_u32(&g->mt);
    e->rng = is_rng(0xaa17414fu, 35);
    return e;
}

IS_FN void is_grid_init_subclass(IsGame* g, int i);

// GridEntity::Init(unsigned int)
IS_FN void is_grid_init(IsGame* g, int i, uint32_t seed) {
    IsGrid* e = &g->room.grid[i];
    e->coll = 0;
    e->init_seed = seed;
    is_grid_init_subclass(g, i);
    e->spawn_count++;
    e->initialized = 1;
    e->created_frame = g->frame;
}

// Room::SpawnGridEntity(int, GridEntityType, variant, vardata, seed). Trapdoors, stairs
// and plates need a free cell; everything else refuses a path weight above 900.
IS_FN int is_grid_spawn(IsGame* g, int i, int type, int variant, uint32_t seed, int vardata) {
    IsRoom* r = &g->room;
    assert((uint32_t)i < IS_GRID_MAX);
    assert(IS_GRID_DECORATION <= type && type <= IS_GRID_ROCK_SS);
    if (type == IS_GRID_TRAPDOOR || type == IS_GRID_STAIRS || type == IS_GRID_PRESSURE_PLATE) {
        if (0 < is_grid_collision(r, i)) {
            return 0;
        }
    } else if (900 < r->grid[i].path) {
        return 0;
    }
    is_grid_create(g, i, type);
    r->grid[i].variant = variant;
    r->grid[i].vardata = vardata;
    is_grid_init(g, i, seed);
    return 1;
}

// Room::RemoveGridEntity: set the cell's path weight and queue the entity's removal
IS_FN void is_grid_remove(IsGame* g, int i, int path, int keep_decoration) {
    IsRoom* r = &g->room;
    if ((uint32_t)i >= IS_GRID_MAX || r->grid[i].type == IS_GRID_NULL) {
        return;
    }
    if (r->grid[i].type == IS_GRID_DECORATION && keep_decoration) {
        return;
    }
    r->grid[i].path = (int16_t)path;
    r->destroy_pending[i] = 1;
}

// GridEntity::Hurt / Destroy virtuals; Room::DamageGrid and Room::DestroyGrid
IS_FN int is_grid_hurt(IsGame* g, int i, int dmg);
IS_FN int is_grid_destroy(IsGame* g, int i, int bomb);

IS_FN int is_room_damage_grid(IsGame* g, int i, int dmg) {
    if (is_grid_entity(&g->room, i) == 0) {
        return 0;
    }
    return is_grid_hurt(g, i, dmg);
}

IS_FN int is_room_destroy_grid(IsGame* g, int i, int bomb) {
    if ((uint32_t)i >= IS_GRID_MAX || is_grid_entity(&g->room, i) == 0) {
        return 0;
    }
    return is_grid_destroy(g, i, bomb);
}

// Room::GetGridCollision + Entity::get_special_grid_collision
IS_FN int is_grid_entity_collision(const IsRoom* r, int i) {
    return is_grid_collision(r, i);
}

// -- decoration --

// GridEntity_Decoration::InitSubclass only picks a random sprite out of a local RNG
IS_FN void is_decoration_init(IsGame* g, int i) {
    (void)g;
    (void)i;
}

// -- rock --

// GridEntity_Rock::InitSubclass: the state turns from 0 to 1 with a Variant rolled from
// the room's DecorationSeed and the cell's index; the path weight follows the state
IS_FN void is_rock_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0) {
        e->state = 1;
        IsRng rng = is_grid_seed_rng(&g->room, i, 1);
        e->variant = (int)(is_rng_next(&rng) % (uint32_t)is_rock_frames(e->type));
    }
    e->path = e->state == 1 ? 1000 : 0;
}

// SetBigRockFrame(frame): frame < 0 rolls "normal" again, else Variant = 1000 + frame
IS_FN void is_rock_set_big_frame(IsGame* g, int i, int frame) {
    IsGrid* e = &g->room.grid[i];
    if (e->type != IS_GRID_ROCK) {
        return;
    }
    if (frame < 0) {
        IsRng rng = is_grid_seed_rng(&g->room, i, 1);
        e->variant = (int)(is_rng_next(&rng) % 3u);
    } else {
        e->variant = frame + 1000;
    }
}

// GridEntity_Rock::PostInit: a 2x2 cluster of plain rocks turns into the big (tinted) rock
// frames; only the first rock of a fresh room (state 1, SpawnCount 1) rolls for it
IS_FN void is_rock_post_init(IsGame* g, int i) {
    IsRoom* r = &g->room;
    IsGrid* e = &r->grid[i];
    IsRng rng = is_rng(e->init_seed, 35);
    if (e->type != IS_GRID_ROCK || e->state != 1 || e->spawn_count != 1
            || 1000 <= e->variant) {
        return;
    }
    if (is_rng_int(&rng, 4) == 0) {
        return;
    }
    int x = i % r->w, y = i / r->w;
    int n[3] = {is_grid_index(r, v2((float)(x + 1) * 40.0f + 40.0f,
        (float)y * 40.0f + 120.0f)),
        is_grid_index(r, v2((float)x * 40.0f + 40.0f, (float)(y + 1) * 40.0f + 120.0f)),
        is_grid_index(r, v2((float)(x + 1) * 40.0f + 40.0f,
        (float)(y + 1) * 40.0f + 120.0f))};
    int found[3] = {-1, -1, -1};
    unsigned mask = 0;
    for (int k = 0; k < 3; k++) {
        IsGrid* o = is_grid_entity(r, n[k]);
        if (o && o->type == IS_GRID_ROCK && o->variant < 1000) {
            found[k] = n[k];
            mask |= 1u << k;
        }
    }
    if (mask == 7) {
        if (is_rng_int(&rng, 4) != 0) {
            mask = 7 - is_rng_int(&rng, 7);
        }
    }
    if (mask < 8) {
        if ((mask & 0x4c) != 0) {
            is_rock_set_big_frame(g, i, 2);
            if (found[1] >= 0) {
                is_rock_set_big_frame(g, found[1], 3);
            }
        } else if ((mask & 0x22) != 0) {
            is_rock_set_big_frame(g, i, 0);
            if (found[0] >= 0) {
                is_rock_set_big_frame(g, found[0], 1);
            }
        } else if ((mask & 0x80) != 0) {
            is_rock_set_big_frame(g, i, 4);
            if (found[0] >= 0) {
                is_rock_set_big_frame(g, found[0], 5);
            }
            if (found[1] >= 0) {
                is_rock_set_big_frame(g, found[1], 6);
            }
            if (found[2] >= 0) {
                is_rock_set_big_frame(g, found[2], 7);
            }
        }
    }
}

// GridEntity_Rock::Update: nothing but the collision class and the rubble countdown (the
// colour tinting of the dungeon rock is cosmetic)
IS_FN void is_rock_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    int state = e->state;
    if (state == 4 || state == 1) {
        e->coll = IS_GC_OBJECT;
    } else if (state == 2) {
        e->coll = IS_GC_NONE;
    } else if (state == 3) {
        e->coll = IS_GC_OBJECT;
        int old = e->timer;
        e->timer = old - 1;
        if (old < 1) {
            is_grid_destroy(g, i, 0);
        }
    }
}

// -- pit --

// GridEntity_Pit::InitSubclass (the sprite work is cosmetic; pits with water pits in the
// room roll their highlight frame from the global MT)
IS_FN void is_pit_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0) {
        e->coll = IS_GC_PIT;
        e->path = 3000;
    } else if (e->state == 1) {
        e->coll = IS_GC_NONE;
        e->path = 0;
    }
    if (g->room.desc_flags & 0x20) {
        assert(0);  // water pits: highlights frame from grid_pit_water.anm2
    }
}

// GridEntity_Pit::PostInit: an isolated pit rolls Random(2) for its (cosmetic) merged
// frame; the cell's Variant is that frame
IS_FN void is_pit_post_init(IsGame* g, int i) {
    IsRoom* r = &g->room;
    int x = i % r->w, y = i / r->w;
    unsigned mask = 0;
    IsGrid* o = is_grid_entity_xy(r, x - 1, y);
    mask |= o && o->type == IS_GRID_PIT ? 1 : 0;
    o = is_grid_entity_xy(r, x, y - 1);
    mask |= o && o->type == IS_GRID_PIT ? 2 : 0;
    o = is_grid_entity_xy(r, x + 1, y);
    mask |= o && o->type == IS_GRID_PIT ? 4 : 0;
    o = is_grid_entity_xy(r, x, y + 1);
    if (o && o->type == IS_GRID_PIT) {
        mask |= 8;
    } else if (mask == 0) {
        mask = (unsigned)is_random_n(&g->mt, 2) << 4;
    }
    // the variant is the merged-pit sprite frame (grid_pit.anm2 "pit"); cosmetic
    r->grid[i].variant = (int)mask;
}

// GridEntity_Pit::update_collision
IS_FN void is_pit_update_collision(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 1) {
        e->path = 0;
        e->coll = IS_GC_NONE;
        return;
    }
    if (e->has_ladder) {
        e->path = 3000;
        e->coll = IS_GC_WALL_EXCEPT_PLAYER;
        return;
    }
    e->path = 3000;
    e->coll = IS_GC_PIT;
}

// GridEntity_Pit::MakeBridge
IS_FN void is_pit_make_bridge(IsGame* g, int i) {
    g->room.grid[i].state = 1;
    is_pit_update_collision(g, i);
}

// GridEntity_Pit::Update: the bridge timer
IS_FN void is_pit_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (0 < e->vardata) {
        e->vardata--;
    }
}

// -- spikes --

// GridEntity_Spikes::InitSubclass: state 0 says extended, the variant rolls from the
// InitSeed and a fresh entity reseeds its own RNG from it; rooms with the flag keep them
// retracted
IS_FN void is_spikes_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->coll = IS_GC_NONE;
    e->path = 999;
    if (e->variant == 0) {
        IsRng rng = is_rng(e->init_seed, 35);
        e->variant = (int)is_rng_int(&rng, 4) + 1;
        if (!e->initialized) {
            e->spawn_seed = is_rng_next(&rng);
        }
    }
    e->rng = is_rng(e->spawn_seed, 35);
    e->timer = 0x1e;
    e->state = 0;
    if (g->room.desc_flags & 2) {
        e->state = 1;
    }
}

// GridEntity_Spikes::Update
IS_FN void is_spikes_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0) {
        is_grid_hurt_surroundings(g, i, 11.0f, 11.0f, 8.0f, 2, 0x80,
            g->room.type == 0xd);
        e->path = 999;
    } else {
        e->path = 600;
    }
    if (!(g->room.desc_flags & 2)) {
        if (e->type == IS_GRID_SPIKES_ONOFF) {
            int t = e->timer - 1;
            e->timer = t;
            if (t < 1) {
                e->timer = 0x3c;
                e->state = e->state == 0;
            }
        }
    } else if (e->state == 0) {
        e->state = 1;
    }
}

// -- web --

// GridEntity_Web::InitSubclass: three global draws for the sprite frame, the facing and
// the rotation
IS_FN void is_web_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->coll = IS_GC_NONE;
    if (e->state != 0) {
        return;
    }
    (void)is_random_n(&g->mt, 4);   // "Swaying" frames
    e->pose = (uint8_t)(is_random_n(&g->mt, 2) == 0);
    (void)is_random_n(&g->mt, 4);   // rotation quarters
}

// GridEntity_Web::Update
IS_FN void is_web_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0 && (g->frame & 3) == 0) {
        if (!is_player_flying(&g->player)) {
            V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
            if (v2_len_sq(d) < 441.0f) {
                // Entity::AddSlowing(slow 4, speed factor 0.75): 12 frames of slow
                g->ent[0].status[4] += 4;
                g->ent[0].flags |= 0x80;
            }
        }
    }
}

// GridEntity_Web::Destroy
IS_FN int is_web_destroy(IsGrid* e) {
    int r = e->state == 0;
    if (r) {
        e->state = 1;
    }
    return r;
}

// -- lock --

// GridEntity_Lock::InitSubclass
IS_FN void is_lock_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state != 0) {
        e->coll = IS_GC_NONE;
        return;
    }
    e->coll = IS_GC_SOLID;
    e->path = 4000;
}

// GridEntity_Lock::TryUnlock: a player next to the lock spends a key; the reward drop
// (trinket roll) is unported
IS_FN void is_lock_try_unlock(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state != 0) {
        return;
    }
    if (g->player.num_keys < 1) {
        return;
    }
    g->player.num_keys--;
    is_sound(g, 0x9c, 2);
    is_sound(g, 0xe5, 2);
    e->state = 1;
    IsRng rng = is_rng(e->init_seed, 1);
    if (is_rng_float(&rng) < 0.1f) {
        assert(0);  // the reward pickup (trinket roll) is unported
    }
}

// GridEntity_Lock::Update
IS_FN void is_lock_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0) {
        V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
        if (v2_len_sq(d) < 961.0f) {
            is_lock_try_unlock(g, i);
        }
    }
}

// -- tnt --

// GridEntity_TNT::InitSubclass
IS_FN void is_tnt_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->path = 0x514;
    e->timer = (e->state < 4) * 4 - 1;
}

// GridEntity_TNT::Hurt: Random(3) may add one point; the state climbs to 4 (the fuse)
IS_FN int is_tnt_hurt(IsGame* g, IsGrid* e, int dmg) {
    int p = dmg;
    if (is_random_n(&g->mt, 3) == 0 && 3 < ++p) {
        p = 4;
    } else if (p < 1) {
        return 0;
    }
    if (e->state < 4) {
        int s = p + e->state;
        e->state = 3 < s ? 4 : s;
        return 1;
    }
    return 0;
}

// GridEntity_Poop::Hurt's particle burst (LAB_0070380d): Random(state) + 1 particles; the
// rainbow variant spawns effect 0x3a for each one and updates it at once
IS_FN void is_poop_particles(IsGame* g, IsGrid* e, int state) {
    int n = is_random_n(&g->mt, (uint32_t)state) + 1;
    if (e->variant == 4) {
        for (int k = 0; k < n; k++) {
            (void)is_random_n(&g->mt, 5);   // colour
            (void)is_mt_u32(&g->mt);        // the effect's InitSeed
            float v = is_random(&g->mt) + 2.0f;
            V2 d = is_random_unit_vector(g);
            (void)v;
            (void)d;
            is_cosmetic_effect(g, 0x3a);
            is_hook(g, 'U', 0x3a);
        }
        return;
    }
    (void)is_random(&g->mt);   // particle speed
}

// GridEntity_Poop::Hurt
IS_FN int is_poop_hurt(IsGame* g, IsGrid* e, int dmg) {
    if (3 < e->state) {
        return 0;
    }
    int v = e->variant, p = dmg, d;
    if (is_random_n(&g->mt, 3) == 0) {
        p++;
        if (3 < p) {
            p = 4;
        }
    }
    if (v == 3) {
        if (is_random_n(&g->mt, 3) != 0) {
            return 0;
        }
        d = 1;
        if (0 < p - 2) {
            d = p - 2;
        }
    } else if (v == 0) {
        if (is_random_n(&g->mt, 3) == 0 && 3 < ++p) {
            d = 4;
        } else {
            d = p;
            if (p < 1) {
                return 0;
            }
        }
    } else {
        d = p;
        if (p < 1) {
            return 0;
        }
    }
    int s = d + e->state;
    if (s < 4) {
        e->state = s;
        if (is_random_n(&g->mt, 2) == 0) {
            is_poop_particles(g, e, s);
        }
    } else {
        e->state = 4;
        is_poop_particles(g, e, 4);
        assert(0);  // poop destruction: the drop rolls are unported
    }
    return 1;
}

// GridEntity::Hurt virtual
IS_FN int is_grid_hurt(IsGame* g, int i, int dmg) {
    IsGrid* e = &g->room.grid[i];
    switch (e->type) {
    case IS_GRID_TNT:
        return is_tnt_hurt(g, e, dmg);
    case IS_GRID_POOP:
        return is_poop_hurt(g, e, dmg);
    case IS_GRID_FIREPLACE:
        assert(0);  // GridEntity_Fire::Hurt (dousing by tears)
    default:
        return 0;
    }
}

// GridEntity::Destroy virtual
IS_FN int is_grid_destroy(IsGame* g, int i, int bomb) {
    IsGrid* e = &g->room.grid[i];
    switch (e->type) {
    case IS_GRID_SPIDERWEB:
        return is_web_destroy(e);
    case IS_GRID_TNT: {
        if (!bomb) {
            return is_grid_hurt(g, i, 4);
        }
        if (3 < e->state) {
            return 0;
        }
        e->coll = IS_GC_NONE;
        (void)is_random(&g->mt);            // particle speed
        (void)is_random_n(&g->mt, 3);       // particle count
        e->path = 900;
        e->state = 4;
        e->timer = -1;
        return 1;
    }
    case IS_GRID_STATUE:
    case IS_GRID_DOOR:
    case IS_GRID_ROCK:
    case IS_GRID_ROCKB:
    case IS_GRID_ROCKT:
    case IS_GRID_ROCK_BOMB:
    case IS_GRID_ROCK_ALT:
    case IS_GRID_ROCK_SS:
        assert(0);  // their Destroy (drops, blow-open) is unported
    default:
        return is_grid_hurt(g, i, 4);   // GridEntity::Destroy -> Hurt(4)
    }
}

// GridEntity::hurt_func: the damage that a grid entity deals to an entity of the room's
// update list (spikes, red poop); flags are the damage flags
IS_FN void is_grid_hurt_func(IsGame* g, int i, IsEnt* e, float damage, int dmg,
        uint32_t flags, int ignore_flying) {
    if (!ignore_flying && is_flying(e)) {
        return;
    }
    if ((flags & 0x80) && (e->flags & 0x80000)) {
        return;
    }
    if (flags & 2) {
        if (e->type == 0x36) {
            return;
        }
        if (e->type == 0x1c) {
            if (e->variant == 2) {
                return;
            }
        } else if (e->type == 1) {
            assert(0);  // TemporaryEffects::HasEffect(0x53) (item-granted immunity)
        }
    }
    if ((flags & 0x200) && e->type == 0x1c && e->variant == 2) {
        return;
    }
    if (!(flags & 0x80)) {
        if (e->type == 1) {
            damage = (float)dmg;
        }
    } else if (e->type == 1) {
        damage = (float)dmg;
    } else if (e->type == 3 && (e->variant == 0x3e || e->variant == 0x43)) {
        damage = (float)dmg;
    }
    if (e->invincible) {
        return;
    }
    int taken = e->type == 1 ? is_player_take_damage(g, damage, flags)
        : is_take_damage(g, e, damage, flags, 0x1e);
    if (!taken) {
        return;
    }
    if (flags & 2) {
        is_sound(g, 0x2b, 2);
    }
    V2 n = v2_norm(v2_sub(e->pos, is_grid_pos(&g->room, i)));
    e->vel = v2_add(e->vel, v2_mul(n, 4.0f));
    if (g->room.grid[i].type != IS_GRID_SPIKES) {
        return;
    }
    if (e->type == 1 || e->type == 3) {
        if ((flags & 0x80) && g->room.type == 0xd && !(g->room.desc_flags & 4)) {
            assert(0);  // the sacrifice room's spike rewards
        }
    }
}

// GridEntity::hurt_surroundings: the room's update list, players with the larger radius
IS_FN void is_grid_hurt_surroundings(IsGame* g, int i, float r1, float r2, float damage,
        int dmg, uint32_t flags, int ignore_flying) {
    V2 gp = is_grid_pos(&g->room, i);
    for (int k = 0; k < g->n_order; k++) {
        IsEnt* e = &g->ent[g->order[k]];
        float r = e->type == 1 ? r2 : r1;
        if (v2_len(v2_sub(e->pos, gp)) < r + e->size && e->ent_coll != 0) {
            is_grid_hurt_func(g, i, e, damage, dmg, flags, ignore_flying);
        }
    }
}

// GridEntity::hurt_surroundings_rect
IS_FN void is_grid_hurt_surroundings_rect(IsGame* g, int i, float w, float h, float damage,
        int dmg, uint32_t flags, int ignore_flying) {
    V2 gp = is_grid_pos(&g->room, i);
    for (int k = 0; k < g->n_order; k++) {
        IsEnt* e = &g->ent[g->order[k]];
        float dx = e->pos.x - gp.x, dy = e->pos.y - gp.y;
        if (fabsf(dx) < w * 0.5f + e->size && fabsf(dy) < h * 0.5f + e->size) {
            is_grid_hurt_func(g, i, e, damage, dmg, flags, ignore_flying);
        }
    }
}

// GridEntity_Poop::InitSubclass for the variants that spawn nothing
IS_FN void is_poop_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->reduced_spawn = 0;
    e->under_player = 0;
    V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
    if (is_player_flying(&g->player) || 400.0f <= v2_len_sq(d)) {
        e->coll = e->under_player ? IS_GC_NONE : IS_GC_SOLID;
    } else {
        e->under_player = 1;
        e->coll = IS_GC_NONE;
    }
    int v = e->variant;
    if (v == 2 && 3 < e->state) {
        e->timer = 0;
        e->path = 0;
        return;
    }
    if (v == 1) {
        if (3 < e->state) {
            e->state = 0;
        }
        e->timer = 0;
    } else {
        e->timer = 0;
        if (3 < e->state) {
            e->path = 0;
            return;
        }
    }
    e->path = 0x5dc;
    if (v == 2) {
        assert(0);  // corn poop spawns an NPC (type 0x60)
    }
    IsRng rng = is_rng(e->init_seed, 35);
    if (v == 0 || v == 1 || v == 6) {
        (void)is_rng_int(&rng, 3);   // spritesheet
    }
    e->pose = (uint8_t)(is_rng_int(&rng, 2) == 0);
    if (v == 6) {
        (void)is_mt_u32(&g->mt);     // effect 0x70's InitSeed
        is_cosmetic_effect(g, 0x70);
    }
}

// GridEntity_Poop::Update
IS_FN void is_poop_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->variant == 1 && (g->room.desc_flags & 2)) {
        uint8_t pose = e->pose;
        e->timer = 0;
        e->variant = 0;
        is_grid_init_subclass(g, i);
        e->pose = pose;
        (void)is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0xf);
    }
    int skip = 0;
    if (e->timer < 1 || (e->timer--, e->timer != 0)) {
        if (3 < e->state) {
            e->coll = IS_GC_NONE;
            skip = 1;
        }
    } else {
        e->state = 0;
        e->path = 0x5dc;
    }
    if (!skip) {
        e->coll = IS_GC_SOLID;
        if (e->variant == 1) {
            is_grid_hurt_surroundings(g, i, 22.0f, 18.0f, 16.0f, 1, 0x200, 1);
        }
    }
    {
        V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
        float dist = v2_len(d);
        if (dist < 21.0f && e->variant == 4) {
            (void)is_random_n(&g->mt, 6);   // footprint colour
        }
    }
    if (e->under_player) {
        if (!is_player_flying(&g->player)) {
            V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
            if (20.0f <= v2_len(d)) {
                e->under_player = 0;
            } else {
                e->coll = IS_GC_NONE;
            }
        }
    }
    if (e->variant == 6 && e->state < 4) {
        assert(0);  // white poop's hallowed-ground countdown
    }
}

// GridEntity_TNT::Update
IS_FN void is_tnt_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->coll = e->state < 4 ? IS_GC_OBJECT : IS_GC_NONE;
    if (e->state == 4) {
        int old = e->timer;
        e->timer = old - 1;
        if (old - 1 < 1) {
            assert(0);  // the explosion (BombDamage, trinket drops) is unported
        }
    }
}

// GridEntity_Door::InitSubclass
IS_FN void is_door_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 0 || e->state == 2) {
        e->state = 1;
    }
    e->path = 1000;
    e->tgt_type = 0;
    e->cur_type = 0;
    e->target_index = -1;
    e->busted = 0;
    e->extra_visible = 0;
}

// GridEntity_Door::SetRoomTypes for the plain doors of a normal room
IS_FN void is_door_set_room_types(IsGame* g, int i, int cur, int tgt) {
    IsGrid* e = &g->room.grid[i];
    int greed = g->difficulty == 2 || g->difficulty == 3;
    e->cur_type = cur;
    e->tgt_type = tgt;
    if (e->variant != 0) {
        return;
    }
    assert(!greed);                 // should_bar_greed_door / greed door kinds
    assert(cur != 7 && cur != 8 && cur != 10);
    assert(tgt != 9 && tgt != 0xc);
    assert(!(tgt == 4 && g->stage == 1));
    assert(tgt != 2 || !greed);
    assert(tgt != 5 || g->stage != 9);
    assert(g->challenge != 0x18);
    assert(!(g->room.desc_flags & 0x10));   // off-grid rooms
    assert(cur != 6);
    assert(!(g->room.desc_flags & 1) && tgt != 7 && tgt != 8);
    if (e->target_index == -7) {
        e->variant = 5;
    } else if (cur == 7 || tgt == 7 || cur == 8 || tgt == 8) {
        e->variant = 7;
    } else {
        e->variant = 8;
    }
}

// GridEntity_Door::Open
IS_FN void is_door_open(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 2 || e->variant == 7) {
        return;
    }
    assert(e->tgt_type != 0xb && e->cur_type != 0xb);  // challenge/ambush rooms
    if (e->cur_type == 0 || e->tgt_type == 0) {
        return;
    }
    if (e->variant != 4) {
        assert(e->variant != 6);   // greed bar
        assert(e->variant != 1);   // target room already visited
        if (e->variant != 8) {
            return;
        }
    }
    e->variant = 8;
    e->state = 2;
}

// GridEntity_Door::Close
IS_FN void is_door_close(IsGame* g, int i, int force) {
    IsGrid* e = &g->room.grid[i];
    if (e->state != 1 || force) {
        e->state = 1;
    }
}

// GridEntity_Door::Update: only the collision class matters here (the animations and the
// 1-frame "Closed" sound never reach frame 2)
IS_FN void is_door_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state == 2) {
        if (g->player.item_state != 0x82 && e->target_index != -7 && g->room_index != -7
                && (e->tgt_type != 5 || g->stage != 9)) {
            e->coll = IS_GC_WALL_EXCEPT_PLAYER;
        }
    } else {
        e->coll = IS_GC_WALL;
    }
    assert(e->tgt_type != 0xb);   // challenge room door closing
}

// A cell's Update (vtable+0x18)
IS_FN void is_grid_update(IsGame* g, int i) {
    switch (g->room.grid[i].type) {
    case IS_GRID_DECORATION:
    case IS_GRID_WALL:
        break;
    case IS_GRID_ROCK:
    case IS_GRID_ROCKB:
    case IS_GRID_ROCKT:
    case IS_GRID_ROCK_BOMB:
    case IS_GRID_ROCK_ALT:
    case IS_GRID_ROCK_SS:
        is_rock_update(g, i);
        break;
    case IS_GRID_PIT:
        is_pit_update(g, i);
        break;
    case IS_GRID_SPIKES:
    case IS_GRID_SPIKES_ONOFF:
        is_spikes_update(g, i);
        break;
    case IS_GRID_SPIDERWEB:
        is_web_update(g, i);
        break;
    case IS_GRID_LOCK:
        is_lock_update(g, i);
        break;
    case IS_GRID_TNT:
        is_tnt_update(g, i);
        break;
    case IS_GRID_POOP:
        is_poop_update(g, i);
        break;
    case IS_GRID_DOOR:
        is_door_update(g, i);
        break;
    default:
        assert(0);  // fireplace, trapdoor, stairs, gravity, plate, statue
    }
}

// A cell's InitSubclass (vtable+0x48)
IS_FN void is_grid_init_subclass(IsGame* g, int i) {
    switch (g->room.grid[i].type) {
    case IS_GRID_DECORATION:
        is_decoration_init(g, i);
        break;
    case IS_GRID_ROCK:
    case IS_GRID_ROCKB:
    case IS_GRID_ROCKT:
    case IS_GRID_ROCK_BOMB:
    case IS_GRID_ROCK_ALT:
    case IS_GRID_ROCK_SS:
        is_rock_init(g, i);
        break;
    case IS_GRID_PIT:
        is_pit_init(g, i);
        break;
    case IS_GRID_SPIKES:
    case IS_GRID_SPIKES_ONOFF:
        is_spikes_init(g, i);
        break;
    case IS_GRID_SPIDERWEB:
        is_web_init(g, i);
        break;
    case IS_GRID_LOCK:
        is_lock_init(g, i);
        break;
    case IS_GRID_TNT:
        is_tnt_init(g, i);
        break;
    case IS_GRID_POOP:
        is_poop_init(g, i);
        break;
    case IS_GRID_WALL:
        g->room.grid[i].coll = IS_GC_WALL;
        g->room.grid[i].path = 1000;
        break;
    case IS_GRID_DOOR:
        is_door_init(g, i);
        break;
    default:
        assert(0);  // fireplace, trapdoor, stairs, gravity, plate, statue
    }
}

// A cell's PostInit (vtable+0x10)
IS_FN void is_grid_post_init(IsGame* g, int i) {
    switch (g->room.grid[i].type) {
    case IS_GRID_ROCK:
        is_rock_post_init(g, i);
        break;
    case IS_GRID_PIT:
        is_pit_post_init(g, i);
        break;
    case IS_GRID_WALL:
        assert(g->room.type != 0x10);   // sacrifice room: brick frames from the MT
        break;
    case IS_GRID_GRAVITY:
        assert(0);
    default:
        break;
    }
}

// Room::Update's grid part: the queued destroys (a set, so ascending) then every cell's
// Update. The walkers port owns the path decay that follows it in the game.
IS_FN void is_room_update_grids(IsGame* g) {
    IsRoom* r = &g->room;
    for (int i = 0; i < r->w * r->h; i++) {
        if (r->destroy_pending[i]) {
            r->destroy_pending[i] = 0;
            memset(&r->grid[i], 0, sizeof(IsGrid));   // the destructor; Path is the Room's
        }
    }
    for (int i = 0; i < r->w * r->h; i++) {
        if (r->grid[i].type != IS_GRID_NULL) {
            is_grid_update(g, i);
        }
    }
}

// Room::Update's path decay, every third game frame: weights 1..900 drop by 100
IS_FN void is_room_path_decay(IsGame* g) {
    IsRoom* r = &g->room;
    if (g->frame % 3 != 0) {
        return;
    }
    for (int i = 0; i < r->w * r->h; i++) {
        int p = r->grid[i].path;
        if ((uint32_t)(p - 1) < 900) {
            p -= 100;
            if (p < 0) {
                p = 0;
            }
            r->grid[i].path = (int16_t)p;
        }
    }
}

// Room::GetAliveEnemiesCount + GetAliveBossesCount. EntityList::Update recounts the
// update list with IsActiveEnemy(true): an entity that died this frame still counts until
// its next update removes it.
IS_FN int is_room_alive_enemies(const IsGame* g) {
    int n = 0;
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        int t = e->type;
        if (is_enemy(e) && e->exists && t != 0x21 && t != 0x11 && t != 0x124 && t != 0xf5) {
            n++;
        }
    }
    return n;
}

// Room::Update's room-clear countdown (Room+0x1598) and the doors it opens. The clear
// award, the devil/boss-rush doors and the score are not ported.
IS_FN void is_room_update_clear(IsGame* g) {
    IsRoom* r = &g->room;
    if (is_room_alive_enemies(g) < 1) {
        if (r->clear_countdown < 1) {
            for (int s = 0; s < 8; s++) {
                if (r->door_cell[s] >= 0) {
                    is_door_open(g, r->door_cell[s]);
                }
            }
            if (!(r->desc_flags & 1)) {
                r->desc_flags |= 1;
                assert(0);  // SpawnClearAward and the room-clear events
            }
        } else {
            r->clear_countdown--;
        }
    } else {
        r->clear_countdown = 10;
    }
}
// ---- Pickups ----

// ---- Bombs and explosions ----

// ---- NPC AI ----

// Entity_NPC::ai_fly for the black fly (13), the pooter (14) and the attack fly (18),
// without Skatole or Beelzebub and not a ??? fly
IS_FN void is_ai_fly(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        e->grid_coll = IS_EGC_WALLS;
        n->v2 = v2(0, 0);
        n->state = 3;
    }
    if (e->type != 14 || n->state < 5) {
        is_sprite_play(&e->sprite, IS_AN_Fly, 0);
    } else if (n->state == 8 && is_sprite_finished(&e->sprite, -1)) {
        n->state = 4;
    }
    if (e->type == 13 && is_random_n(&g->mt, 1000) == 0) {
        // a fly over poop turns into a pooter
        int i = is_grid_index(&g->room, e->pos);
        assert(i < 0 || g->room.grid[i].type != IS_GRID_POOP);
    }
    if (e->type == 14) {
        // the pooter shoots at the player in range: the attack animation, the shot when
        // its delay runs out, and it slows while reloading
        if (n->projectile_delay == 0) {
            is_sound(g, 0xb2, 2);
        }
        assert(e->variant == 0 || e->variant == 1);
        IsParams q = is_params(g);
        if (is_try_shoot(g, s, 200.0f, 4, 7, 0, e->variant, &q)) {
            is_sprite_play(&e->sprite, IS_AN_Attack, 0);
            n->state = 8;
        }
        if (0 < n->projectile_cooldown) {
            e->friction = e->friction * 0.8f;
            n->v1 = v2_mul(n->v1, 0.7f);
        }
    }
    if (is_frame(g, e, 3, 0)) {
        if (e->type == 18) {
            assert(e->parent < 0);  // orbiting a parent
            e->target_pos = is_calc_target_position(g, e);
        } else {
            float a = is_random(&g->mt), b = is_random(&g->mt);
            float r = b * a * 240.0f;
            V2 q = v2_add(e->pos, v2_mul(is_random_unit_vector(g), r));
            int i = is_grid_index(&g->room, q);
            if (i >= 0 && i < 0x1c0 && g->room.grid[i].type == IS_GRID_POOP) {
                e->target_pos = is_grid_pos(&g->room, i);
            }
            if (is_random_n(&g->mt, 100) == 0) {
                // or a random fireplace
                int fires = 0;
                for (int k = 0; k < g->n_order; k++) {
                    fires += g->ent[g->order[k]].type == 0x21;
                }
                if (fires) {
                    uint32_t pick = is_random_n(&g->mt, fires);
                    for (int k = 0; k < g->n_order; k++) {
                        const IsEnt* f = &g->ent[g->order[k]];
                        if (f->type == 0x21 && pick-- == 0) {
                            e->target_pos = f->pos;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (e->type == 13 || e->type == 14) {
        e->target_pos = v2(0, 0);
    }
    assert(!(e->flags & 0x1000800));  // fleeing
    if (!v2_is_zero(e->target_pos) && (g->frame & 1) == 0) {
        float stop = n->sprite_scale <= 1.1f ? 25.0f : 15.0f;
        V2 d = v2_sub(e->target_pos, e->pos);
        d.y = d.y * 0.5f;
        float len = v2_len(d);
        if (0.0f < len) {
            d = v2_div(d, len);
        }
        if (e->x54c) {
            e->friction = e->friction * 0.9f;
        }
        if (stop < len) {
            float k = (len - stop) * 0.08f;
            if (1.2f <= k) {
                k = 1.2f;
            }
            e->vel = v2_add(e->vel, v2_div(v2_mul(d, k), e->friction));
        }
    }
    if (v2_is_zero(e->target_pos) && is_random_n(&g->mt, 5) == 0) {
        V2 to = v2_norm(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos));
        e->vel = v2_add(e->vel, v2_mul(to, 0.7f));
    }
    if (g->frame % 4 == 1) {
        n->v1 = v2_add(n->v1, v2_mul(is_random_unit_vector(g), 0.6f));
        n->v1 = v2_mul(n->v1, 0.4f);
    }
    if (g->frame % 3 == 2) {
        if (e->spawner_type != 0x43) {
            if (e->pos.y < 230.0f) {
                n->v1.y = n->v1.y + 0.06f;
            } else if (420.0f < e->pos.y) {
                n->v1.y = n->v1.y - 0.06f;
            }
            if (e->pos.x <= 540.0f) {
                if (e->pos.x < 80.0f) {
                    n->v1.x = n->v1.x + 0.06f;
                }
            } else {
                n->v1.x = n->v1.x - 0.06f;
            }
        }
        e->vel = v2_add(e->vel, v2_div(v2_mul(n->v1, 2.0f), e->friction));
        e->friction = e->friction * 0.6f;
    }
}

// ---- NPC AI: walking enemies ----

// ---- NPC AI: flying, stationary and other enemies ----

// Entity_NPC::update_ai, between Lua's MC_PRE_NPC_UPDATE and MC_NPC_UPDATE
IS_FN void is_npc_ai(IsGame* g, int s) {
    is_hook(g, 'B', s);
    switch (g->ent[s].type) {
    case 13:
    case 14:
    case 18:
        is_ai_fly(g, s);
        break;
    default:
        assert(0);
    }
    is_hook(g, 'A', s);
}

// Entity_NPC::trigger_death_remove for a plain enemy: removed (no item effects)
IS_FN void is_npc_death_remove(IsGame* g, IsEnt* e) {
    assert(!e->u.npc.boss && !e->u.npc.champion);
    is_remove(e);
}

// Entity_NPC::Update for a plain (non-boss, non-champion) enemy: appearing, the AI, the
// death of a killed enemy, then Entity::Update
IS_FN void is_npc_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(!n->boss && !n->champion);
    uint64_t f0 = e->flags;
    if (e->stop_timer != 0) {
        if (v2_is_zero(e->stop_pos)) {
            e->stop_pos = e->pos;
        }
        if (0 < e->stop_timer) {
            e->stop_timer--;
        }
        e->pos = e->stop_pos;
        e->vel = v2_mul(e->vel, 0.6f);
        uint8_t was_dead = e->dead;
        e->flags = f0 | 0x100000000ull;
        is_entity_update(g, e);
        e->flags = f0;
        if (e->dead == was_dead) {
            return;
        }
    }
    if (!(f0 & 4) || n->state != 1) {
        if (!(f0 & 4) && n->state == 1) {
            n->state = n->saved_state;
        } else {
            assert(n->state - 0x11 >= 2);  // death animations: bosses
        }
    } else {
        // appearing: the AI's first update, then invisible until the appear animation
        e->friction = e->friction * 0.01f;
        int k = n->appear_frame;
        if (k == 0) {
            n->state = 0;
            is_npc_ai(g, s);
            if (e->flags & 4) {
                n->saved_state = n->state;
                e->visible = 0;
                n->state = 1;
            }
        } else if (k == 1) {
            // the appear poof (cosmetic)
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0xf);
        } else if (k == 4) {
            e->visible = 1;
            if (is_sprite_find(&e->sprite, IS_AN_Appear) >= 0) {
                is_sprite_remove_overlay(&e->sprite);
                is_sprite_play(&e->sprite, IS_AN_Appear, 1);
            }
        } else if (0x13 < k) {
            int playing = !is_sprite_finished(&e->sprite, IS_AN_Appear)
                && is_sprite_find(&e->sprite, IS_AN_Appear) >= 0
                && e->sprite.base.anim >= 0
                && IS_TAB(IS_ANIMS)[e->sprite.base.anim].name == IS_AN_Appear;
            if (!playing) {
                n->state = n->saved_state;
                e->friction = e->base_friction;
            }
        }
        n->appear_frame++;
    }
    assert(!(0.0f < n->fe4));
    uint64_t f = e->flags;
    if (n->state - 0x11 < 2 || ((f & 0x20 || n->state == 1 || 0 < e->pause_timer) && !e->dead)) {
        if (!(f & 0x20)) {
            if (0 < e->pause_timer) {
                e->friction = e->friction * 0.01f;
                e->pos = e->pause_pos;
            }
        } else {
            e->friction = e->friction * 0.01f;
            if (0 < e->pause_timer) {
                e->pos = e->pause_pos;
            }
        }
    } else {
        if (!(f & 0x100)) {
            if (n->ed8 < 0xb5) {
                if (n->ed8 < -0xb4) {
                    n->ed8 = 0;
                }
            } else {
                n->ed8 = -1;
            }
            if (n->ed8 != 0) {
                n->ed8--;
            }
        }
        if (e->dead && n->state == 1) {
            e->visible = 1;
            e->friction = e->base_friction;
            n->state = n->saved_state;
        }
        if (n->regen == 0) {
            is_npc_ai(g, s);
        }
        assert(n->champion_color < 0 && n->regen == 0);
        // stuck check: every 60 room frames after 30 s, a ground enemy in a normal room
        // that cannot reach the player is marked
        if (!e->dead) {
            assert(is_flying(e) || g->room.type != 0x10);  // crawlspace ladders
        }
        int rf = g->room_loaded ? g->frame - g->room_start : -1;
        if ((uint32_t)(e->index + rf) % 60 == 0 && !(rf < 0x385) && !e->dead) {
            assert(is_flying(e) || g->room.type != 1);  // HasPathToPos: with walking enemies
        }
        if (e->dead && e->exists) {
            // killed: the blood burst (cosmetic), then removal
            int t = e->type;
            if (t == 0x5e || t == 0x55 || t == 0xd7 || t == 0xfa) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0x26);
            } else if (t == 0x12 || t == 0xd || t == 0xe || t == 0xd6 || t == 0xf9 || t == 0xde
                    || t == 0x128) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 3);
            } else if (!(IS_TAB(IS_CONFIGS)[e->config].gib_flags & 0x20)) {
                if (!(e->flags & 0x10000)) {
                    is_mt_u32(&g->mt);
                    is_cosmetic_effect(g, 2);
                }
            } else {
                is_sound(g, 0xed, 2);
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0x2b);
            }
            assert(!(e->flags & 0x400));  // midas: coins
            is_npc_death_remove(g, e);
        }
    }
    if (e->flags & 0x80) {
        e->friction = e->friction * 0.7f;
    }
    if (is_sprite_event(&e->sprite, IS_EV_poof02)) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x10);
    }
    is_entity_update(g, e);
    n->sprite_scale = n->scale * e->scale_now;
    if (!is_flying(e) && e->visible && is_active_enemy(e)) {
        assert(!(0.0f < g->room.water));  // splashes
    }
    e->stop_pos = e->pos;
}

// ---- Entity collision (EntityList::collide, collision.md) ----

// Entity::WillPlayerCollideWithGrid
IS_FN int is_will_collide_with_grid(const IsGame* g, const IsEnt* e, V2 disp) {
    if (e->grid_coll == IS_EGC_NONE || e->n_points == 0) {
        return 0;
    }
    const IsRoom* r = &g->room;
    const IsUnit* u = is_unit(e->n_points);
    V2 sum = v2(0, 0);
    for (int k = 0; k < e->n_points; k++) {
        V2 pt = is_point(u, k, e->size, e->size_multi);
        int i = is_grid_index(r, v2_add(v2_add(e->pos, disp), pt));
        if (i < 0) {
            continue;
        }
        int c = is_grid_collision(r, i);
        if (e->grid_coll == IS_EGC_WALLS) {
            if (c == IS_GC_WALL || (c == IS_GC_SOLID && r->grid[i].type == IS_GRID_DOOR)) {
                sum = v2_add(sum, pt);
            }
        } else if (e->grid_coll == IS_EGC_GROUND) {
            if (c != IS_GC_NONE && c != IS_GC_WALL_EXCEPT_PLAYER) {
                sum = v2_add(sum, pt);
            }
        }
    }
    return !v2_is_zero(sum);
}

// Entity_Tear::handle_collision's body (FUN_006cf790) for a plain tear and enemy: the hit
// once per enemy, damage through TakeDamage, the tear dies (returns 0: bodies still push)
IS_FN int is_tear_hit(IsGame* g, IsEnt* t, IsEnt* o) {
    IsTear* tr = &t->u.tear;
    assert(t->variant == 0 && tr->tear_flags == 0);
    int ot = o->type;
    if (ot == 4) {
        assert(0);  // bombs
    }
    if (ot == 0x197 || ot == 0x123 || ot == 0x19b || ot == 9) {
        assert(0);
    }
    for (int i = 0; i < tr->n_hit; i++) {
        if (tr->hit[i] == o->index) {
            goto hit;  // piercing tears skip enemies they hit; plain ones hit again
        }
    }
    assert(tr->n_hit < 8);
    tr->hit[tr->n_hit++] = o->index;
hit:
    if (is_enemy(o)) {
        assert(ot != 0x61 && ot != 0x29 && ot != 0xfe && ot != 0x11b);  // armoured
    }
    if (is_enemy(o)) {
        is_take_damage(g, o, 1.0f * t->coll_damage, 0, 0x1e);
        tr->can_trigger_streak_end = 0;
    }
    if (ot == 0xe || ot == 0x12) {
        o->vel = v2_add(o->vel, v2_mul(t->vel, 0.5f));
    }
    t->pos = v2_add(t->pos, v2_mul(o->vel, 0.8f));
    tr->death_reason |= 8;
    t->dead = 1;
    return 0;
}

// Entity_NPC::handle_collision's body (FUN_005aeec0) for plain enemies: contact damage to
// the player when second in type order
IS_FN int is_npc_contact(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    assert(e->type == 13 || e->type == 14 || e->type == 18);
    assert(!(e->flags & 0x21000100) && !(o->flags & 0x100));
    if (!first && o->type == 9) {
        return 1;
    }
    if ((g->room.type == 0xb || g->room.type == 0x11) && e->u.npc.state == 1) {
        return 1;
    }
    if (!first && o->type == 1) {
        if (0.0f < e->coll_damage) {
            is_player_take_damage(g, e->coll_damage, 0);
        }
        if (e->x54c) {
            is_kill(g, e);
        }
    }
    return 0;
}

// Entity_Projectile::handle_collision's body (FUN_006b9d70) for a plain enemy shot: it dies
// on the player and hurts by a half heart (a full one when large)
IS_FN int is_proj_hit(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    IsProj* p = &e->u.proj;
    assert(!(p->flags & 0x80000082));  // can't-hit-player, explosive, hit-enemies
    if (first || o->type != 1) {
        assert(o->type == 1 || (o->type != 3));
        return 0;
    }
    e->dead = 1;
    uint32_t flags = (uint32_t)((((int)p->flags << 16) >> 31) & 2);
    is_player_take_damage(g, p->scale <= 1.15f ? 1.0f : 2.0f, flags);
    return 0;
}

// Entity::handle_collision dispatch (virtual +0x88)
IS_FN int is_handle_collision(IsGame* g, IsEnt* a, IsEnt* b, int first) {
    if (a->type == 1) {
        return 0;  // Entity_Player::handle_collision: only item effects on enemies
    }
    if (a->type == 9) {
        return is_proj_hit(g, a, b, first);
    }
    if (a->type == 2) {
        if (!first || a->dead) {
            return 0;
        }
        if (is_enemy(b) && (b->flags & 0x20000000)) {
            return 1;
        }
        return is_tear_hit(g, a, b);
    }
    if (is_enemy(a)) {
        return is_npc_contact(g, a, b, first);
    }
    assert(0);
    return 1;
}

// Entity::handle_collisions: the collision-class filter, then both handlers
IS_FN int is_handle_collisions(IsGame* g, IsEnt* a, IsEnt* b) {
    int reject = a->ent_coll == 0 || b->ent_coll == 0 || a->ent_coll == 1 || a->ent_coll == 2;
    if (b->ent_coll == 1 && a->type != 1) {
        reject = 1;
    }
    if (b->ent_coll == 2) {
        int forbidden;
        if ((uint32_t)(a->type - 1) < 3 || a->type == 8) {
            forbidden = 0;
        } else if (is_enemy(a)) {
            forbidden = (a->flags & 0x100) == 0;
        } else {
            assert(a->type != 9);  // projectile flag 0x80
            forbidden = 1;
        }
        reject |= forbidden;
    }
    if (a->ent_coll == 3 && !is_enemy(b)) {
        reject = 1;
    }
    if (b->ent_coll == 3 && !is_enemy(a)) {
        reject = 1;
    }
    if (a->dead || b->dead || reject) {
        return 1;
    }
    int ra = is_handle_collision(g, a, b, 1);
    int rb = is_handle_collision(g, b, a, 0);
    return ra | rb;
}

// Entity::collide_circles: type-ordered pair, overlap, handlers, then the mass push
IS_FN void is_collide_circles(IsGame* g, IsEnt* a, IsEnt* b) {
    if (b->type < a->type) {
        IsEnt* t = a;
        a = b;
        b = t;
    }
    V2 d = v2_sub(b->pos, a->pos);
    float r = a->size + b->size;
    if (fabsf(d.x) > r || fabsf(d.y) > r) {
        return;
    }
    float l = v2_len(d);
    if (!(l < r)) {
        return;
    }
    if (is_handle_collisions(g, a, b) != 0) {
        return;
    }
    a->ent_hit = b->type != 2;
    b->ent_hit = a->type != 2;
    if (l < 0.0001f) {
        return;
    }
    V2 rel = v2_sub(a->vel, b->vel);
    if (r * 0.5f < v2_len(rel) && v2_dot(rel, d) < 0.0f) {
        float c = v2_dot(v2_norm(rel), v2_norm(d));
        d = v2_add(d, v2_mul(v2_mul(d, c), 2.0f));
        l = v2_len(d);
    }
    float q = (r - l) / l;
    float wb = a->mass / (b->mass + a->mass);
    float wa = 1.0f - wb;
    if (a->type == 1 || (a->type == 3 && a->variant == 67)) {
        V2 proposed = v2_mul(v2_mul(v2(-d.x, -d.y), wa), q);
        if (is_will_collide_with_grid(g, a, proposed)) {
            wa = 0.0f;
            wb = 1.0f;
        }
    }
    if (a->type == 1) {
        wa = wa * 0.5f;
    }
    float speed = v2_len(v2_sub(b->vel, a->vel));
    V2 impulse = v2_mul(v2_div(d, l), speed);
    if (!(a->flags & 0x40000000)) {
        a->pos = v2_sub(a->pos, v2_mul(v2_mul(d, wa), q));
        a->vel = v2_sub(a->vel, v2_mul(impulse, wa));
    }
    if (!(b->flags & 0x40000000)) {
        b->pos = v2_add(b->pos, v2_mul(v2_mul(d, wb), q));
        b->vel = v2_add(b->vel, v2_mul(impulse, wb));
    }
}

// Entity::Collide
IS_FN void is_collide(IsGame* g, IsEnt* a, IsEnt* b) {
    assert(a->size_multi.x == 1.0f && a->size_multi.y == 1.0f && b->size_multi.x == 1.0f
        && b->size_multi.y == 1.0f);  // capsules
    is_collide_circles(g, a, b);
}

// CellSpace: 80-unit cells, 15 x 9, at most 40 entities each, filled in update-list order
// with each entity's AABB cells as they were when the pass began
typedef struct IsSpace {
    int n;
    int16_t ent[IS_MAX_ENT];
    int8_t x0[IS_MAX_ENT], x1[IS_MAX_ENT], y0[IS_MAX_ENT], y1[IS_MAX_ENT];
} IsSpace;

IS_FN void is_cells(const IsEnt* e, int* x0, int* x1, int* y0, int* y1) {
    V2 h = v2(e->size_multi.x * e->size, e->size_multi.y * e->size);
    *x0 = (int)((e->pos.x - h.x) / 80.0f);
    *x1 = (int)((e->pos.x + h.x) / 80.0f);
    *y0 = (int)((e->pos.y - h.y) / 80.0f);
    *y1 = (int)((e->pos.y + h.y) / 80.0f);
}

IS_FN void is_space_add(IsSpace* sp, const IsEnt* e, int slot) {
    int x0, x1, y0, y1;
    is_cells(e, &x0, &x1, &y0, &y1);
    int k = sp->n++;
    sp->ent[k] = slot;
    sp->x0[k] = x0;
    sp->x1[k] = x1;
    sp->y0[k] = y0;
    sp->y1[k] = y1;
}

IS_FN int is_space_covers(const IsSpace* sp, int k, int cell) {
    for (int y = sp->y0[k]; y <= sp->y1[k]; y++) {
        int x = cell - 15 * y;
        if (sp->x0[k] <= x && x <= sp->x1[k]) {
            return 1;
        }
    }
    return 0;
}

// The entries of one cell, in insertion order, up to its 40
IS_FN int is_space_cell(const IsSpace* sp, int cell, int16_t* out) {
    int m = 0;
    for (int k = 0; k < sp->n && m < 40; k++) {
        if (is_space_covers(sp, k, cell)) {
            out[m++] = sp->ent[k];
        }
    }
    return m;
}

typedef struct IsPairs {
    int n_ord;
    int16_t ord[IS_MAX_ENT];
    uint32_t tested[IS_MAX_ENT * IS_MAX_ENT / 32];
} IsPairs;

// The pair's first test this pass?
IS_FN int is_pair_new(IsPairs* pr, int a, int b, int mark) {
    int oa = pr->ord[a], ob = pr->ord[b];
    int bit = (oa > ob ? oa : ob) * pr->n_ord + (oa > ob ? ob : oa);
    int seen = (pr->tested[bit >> 5] >> (bit & 31)) & 1;
    if (mark) {
        pr->tested[bit >> 5] |= 1u << (bit & 31);
    }
    return !seen;
}

IS_FN void is_pair_mark(IsPairs* pr, int a, int b) {
    is_pair_new(pr, a, b, 1);
}

// CellSpace::collide(other): cells ascending, this space's entries then the other's
IS_FN void is_space_collide(IsGame* g, IsPairs* pr, const IsSpace* sa, const IsSpace* sb) {
    int16_t ca[40], cb[40];
    for (int cell = 0; cell < 135; cell++) {
        int na = is_space_cell(sa, cell, ca);
        if (na == 0) {
            continue;
        }
        int nb = is_space_cell(sb, cell, cb);
        for (int i = 0; i < na; i++) {
            for (int j = 0; j < nb; j++) {
                if (ca[i] != cb[j] && is_pair_new(pr, ca[i], cb[j], 1)) {
                    is_collide(g, &g->ent[ca[i]], &g->ent[cb[j]]);
                }
            }
        }
    }
}

IS_FN void is_space_collide_self(IsGame* g, IsPairs* pr, const IsSpace* sp) {
    int16_t c[40];
    for (int cell = 0; cell < 135; cell++) {
        int n = is_space_cell(sp, cell, c);
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (c[i] != c[j] && is_pair_new(pr, c[i], c[j], 1)) {
                    is_collide(g, &g->ent[c[i]], &g->ent[c[j]]);
                }
            }
        }
    }
}

// CellSpace::collide(entity): the entity's AABB cells (y then x), the cell's entries in
// order, each pair marked after its test
IS_FN void is_space_collide_ent(IsGame* g, IsPairs* pr, const IsSpace* sp, int slot) {
    const IsEnt* e = &g->ent[slot];
    int x0, x1, y0, y1;
    is_cells(e, &x0, &x1, &y0, &y1);
    int16_t c[40];
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            int cell = x + 15 * y;
            if (cell < 0 || 135 <= cell) {
                continue;
            }
            int n = is_space_cell(sp, cell, c);
            for (int i = 0; i < n; i++) {
                if (c[i] != slot && is_pair_new(pr, c[i], slot, 0)) {
                    is_collide(g, &g->ent[c[i]], &g->ent[slot]);
                    is_pair_mark(pr, c[i], slot);
                }
            }
        }
    }
}

// EntityList::collide: the spaces and ordinals over the update list, the fixed sequence
// of passes, then every entity's grid collision in list order
IS_FN void is_collide_all(IsGame* g) {
    IsSpace sf, st, sn, sp, sk;
    IsPairs pr;
    sf.n = st.n = sn.n = sp.n = sk.n = 0;
    pr.n_ord = 0;
    for (int k = 0; k < g->n_order; k++) {
        int s = g->order[k];
        IsEnt* e = &g->ent[s];
        e->ent_hit = 0;
        if (e->ent_coll == 0) {
            continue;
        }
        int t = e->type;
        if (t == 3) {
            is_space_add(&sf, e, s);
        } else if (t == 2 || t == 8) {
            is_space_add(&st, e, s);
        } else if (is_enemy(e) || t == 4) {
            assert(t != 406);
            is_space_add(&sn, e, s);
        } else if (t == 9) {
            is_space_add(&sp, e, s);
        } else if (t == 5 || t == 6) {
            is_space_add(&sk, e, s);
        } else if (t != 1) {
            continue;
        }
        pr.ord[s] = pr.n_ord++;
    }
    for (int i = 0; i < (pr.n_ord * pr.n_ord + 31) / 32; i++) {
        pr.tested[i] = 0;
    }
    assert(sf.n == 0 && sk.n == 0);
    is_space_collide(g, &pr, &sf, &sp);
    is_space_collide(g, &pr, &sf, &sn);
    is_space_collide_ent(g, &pr, &sf, 0);
    is_space_collide(g, &pr, &st, &sn);
    is_space_collide_self(g, &pr, &sn);
    is_space_collide_ent(g, &pr, &sn, 0);
    is_space_collide_ent(g, &pr, &sp, 0);
    is_space_collide_ent(g, &pr, &sk, 0);
    is_space_collide_self(g, &pr, &sk);
    for (int k = 0; k < g->n_order; k++) {
        int s = g->order[k];
        IsEnt* e = &g->ent[s];
        if (e->type == 7) {
            continue;
        }
        if (e->type == 1) {
            is_player_collide_with_grid(g, e, 0);
        } else {
            is_collide_with_grid(g, e, 0);
        }
    }
}

// ---- Room (Room::Init, Room::Update, doors, clear awards) ----

// ---- Level generation ----
