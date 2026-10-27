// The Binding of Isaac: Afterbirth+ (native Linux v1.06.T1) gameplay, ported from the
// game's decompile for the CUDA env (isaac.cu), the real-game runner and the parity
// tests. Names follow the game's (Lua API names where it has them). Float code keeps the
// game's operation order and types: build with -ffp-contract=off (host) and
// -fmad=false (device) and it is bit-exact.
#pragma once
// the CUDA env (ocean/isaac/isaac.cu) defines its own assert: a failed one ends that env's
// episode, not the training run
#ifndef IS_OWN_ASSERT
#include <assert.h>
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

// Read-only tables exist twice, a __device__ copy for device code (global memory: they
// exceed the 64 KB of __constant__, and per-env lookups diverge) and a host copy;
// IS_TAB(name) picks the one of the compilation pass
#ifdef __CUDACC__
#define IS_FN __host__ __device__
#define IS_TABLE(type, name, dims, ...) __device__ const type name##_d dims = __VA_ARGS__; \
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

// The large routines (AIs, room and level setup, update passes) are compiled once each on
// the device instead of being inlined into every kernel: fully inlined, the device test's
// kernels made ptxas need more than 20 GB of memory. Host builds are unchanged
#ifdef __CUDACC__
#define IS_NOINLINE __noinline__
#else
#define IS_NOINLINE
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

// KAGE::Math::Clamp(lo, hi, x)
IS_FN float is_clamp(float lo, float hi, float x) {
    return x < lo ? lo : hi < x ? hi : x;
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

IS_FN IS_NOINLINE void is_mt_seed(IsMt* m, uint32_t s) {
    m->mt[0] = s;
    for (int i = 1; i < 624; i++) {
        m->mt[i] = (m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) * 0x6c078965u + i;
    }
    m->mti = 624;
}

// genrand_int32's refill of the 624 words (seeded with the default 5489 = 0x1571 first
// when never seeded): a call of its own, so the 155 inlined draws stay small on the device
IS_FN IS_NOINLINE void is_mt_twist(IsMt* m) {
    if (m->mti == 625) {
        is_mt_seed(m, 0x1571);
    }
    for (int k = 0; k < 624; k++) {
        uint32_t y = (m->mt[k] & 0x80000000u) | (m->mt[(k + 1) % 624] & 0x7fffffffu);
        m->mt[k] = m->mt[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0);
    }
    m->mti = 0;
}

IS_FN uint32_t is_mt_u32(IsMt* m) {
    if (m->mti >= 624) {
        is_mt_twist(m);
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
// machine); the device build calls ports of the same glibc sources with its FMA
// contractions written out (isaac_libm.h, generated from vendor/glibc by
// gen_libm.py), so both round identically. sqrt is exact per IEEE and unwrapped.
// nvcc's host pass sees the port too: its module stub registers the device tables
// and needs their declarations. The wrappers still call glibc on the host.
#ifdef __CUDACC__
#include "isaac_libm.h"
#endif

IS_FN float is_sinf(float x) {
#ifdef __CUDA_ARCH__
    return is_ff_sinf(x);
#else
    return sinf(x);
#endif
}

IS_FN float is_cosf(float x) {
#ifdef __CUDA_ARCH__
    return is_ff_cosf(x);
#else
    return cosf(x);
#endif
}

void sincosf(float x, float* s, float* c);  // GNU libm

IS_FN void is_sincosf(float x, float* s, float* c) {
#ifdef __CUDA_ARCH__
    is_ff_sincosf(x, s, c);
#else
    sincosf(x, s, c);
#endif
}

// KAGE::Math::DegreesToRadians: the angle is scaled in double (mulsd, then cvtpd2ps)
IS_FN float is_degrees_to_radians(float deg) {
    return (float)((double)deg * 0.017453292519943295);
}

IS_FN float is_atan2f(float y, float x) {
#ifdef __CUDA_ARCH__
    return is_ff_atan2f(y, x);
#else
    return atan2f(y, x);
#endif
}

IS_FN float is_fmodf(float x, float y) {
#ifdef __CUDA_ARCH__
    return is_ff_fmodf(x, y);
#else
    return fmodf(x, y);
#endif
}

// NormalizeAngle: into (-180, 180], wrapping by fmod only past a full turn
IS_FN float is_normalize_angle(float a) {
    if (360.0f < fabsf(a)) {
        a = is_fmodf(a, 360.0f);
    }
    if (180.0f < a) {
        return a - 360.0f;
    }
    if (a < -180.0f) {
        return a + 360.0f;
    }
    return a;
}

// floor and trunc are exact per IEEE; the device port works on the bits, like the
// host's roundsd path.
IS_FN float is_floorf(float x) {
#ifdef __CUDA_ARCH__
    return is_ff_floorf(x);
#else
    return floorf(x);
#endif
}

IS_FN float is_truncf(float x) {
#ifdef __CUDA_ARCH__
    return is_ff_truncf(x);
#else
    return truncf(x);
#endif
}

IS_FN double is_sin(double x) {
#ifdef __CUDA_ARCH__
    return is_ff_sin(x);
#else
    return sin(x);
#endif
}

IS_FN double is_cos(double x) {
#ifdef __CUDA_ARCH__
    return is_ff_cos(x);
#else
    return cos(x);
#endif
}

// fmod on doubles: the ring fly's orbit angle. ai_ring_of_flies does
// cvtsi2ssl/mulss/cvtss2sd/mulsd/addsd then calls libm fmod (not fmodl), so both operands
// are doubles and the remainder of two doubles is exactly representable, i.e. fmod is
// exact on the host and on the device alike
IS_FN double is_fmod_l(double x, double y) {
    return fmod(x, y);
}

IS_FN double is_atan2(double y, double x) {
#ifdef __CUDA_ARCH__
    return is_ff_atan2(y, x);
#else
    return atan2(y, x);
#endif
}

// Rooms: grid cells are 40 units, cell (x, y) centred at (40 + 40x, 120 + 40y), the
// outer ring is wall. Width/height include the ring: 15x9 for a 1x1 room, 28x16 max.
#define IS_GRID_MAX 448
// Entity slots of one room (the update list and everything indexing it)
#define IS_MAX_ENT 128
// NPCAI_Pathfinder's cell costs are one grid per NPC that runs FindGridPath (the game has
// them in the pathfinder, so they survive between searches): the sim keeps a pool of them
// in IsGame instead of a grid in every entity slot
#define IS_MAX_PF_COSTS 32

enum {  // GridCollisionClass of a cell
    IS_GC_NONE, IS_GC_PIT, IS_GC_OBJECT, IS_GC_SOLID, IS_GC_WALL, IS_GC_WALL_EXCEPT_PLAYER
};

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
// members are folded in here (allocated per type in the game, never two at once); the
// door's are the exception: its two ANM2s would make every cell of the room big, so they
// live in the room's IsDoor array (the game's Room+0xe30 door array).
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
    uint8_t has_ladder;     // pit +0x540
    uint8_t under_player;   // poop +0x540
    uint8_t reduced_spawn;  // poop +0x541
    uint8_t pose;           // poop/web +0x51c (random facing)
    uint8_t door;           // the room door slot of a door cell (0..7)
    uint8_t blown;          // tnt: "Blown" was played (its frozen animation gates the fuse)
    int32_t fire_cooldown;  // fireplace +0xa18
    uint8_t fire_frame;     // fireplace +0xa1c
    uint8_t n_embers;
    uint8_t ember_age[5], ember_life[5];
} IsGrid;

// GridEntity_Door's own state (Room+0xe30 slot): its slot, room types, target and the two
// ANM2s whose frames drive the closing sound and the collision class
typedef struct IsDoor {
    int32_t slot;           // +0x530
    int32_t cur_type;       // +0x534
    int32_t tgt_type;       // +0x538
    int32_t direction;      // +0x53c
    int32_t target_index;   // +0xa2c
    int32_t prev_state;     // +0xa30 PreviousState
    int32_t prev_variant;   // +0xa34 PreviousVariant
    int16_t open_anim;      // +0xa38 OpenAnimation (an IS_AN_* name, -1 empty)
    int16_t close_anim;     // +0xa40 CloseAnimation
    int16_t locked_anim;    // +0xa48 LockedAnimation
    int16_t open_locked_anim;   // +0xa50 OpenLockedAnimation
    IsSprite sprite;        // +0x48 the base ANM2
    IsSprite extra;         // +0x540 ExtraSprite (a locked door's chains, a bar door)
    uint8_t extra_visible;  // +0xa28
    uint8_t busted;         // +0xa29
} IsDoor;

// The grid entities whose animation clock is logic (the lock's "Breaking", the plate's
// "Switched") keep their sprite here, keyed by cell: a per-cell sprite would double IsGrid
#define IS_MAX_GRID_ANIM 16
typedef struct IsGridAnim {
    int16_t cell;   // -1 empty
    IsSprite sprite;
} IsGridAnim;

typedef struct IsRoom {
    int type, shape;    // Room+0x10, RoomConfig shape
    int w, h;           // Room+0x14, +0x18
    float left, top, right, bottom;  // Room+0x1c..+0x28 position clamp
    float water;        // Room+0x41ac, Room::HasWater when > 0
    int backdrop;       // Room+0x2a08 Room::GetBackdropType (the stage's backdrop)
    int random_tile;    // Room+0xe90 GetRandomTileIndex(SpawnRNG.Next()), -1 none
    int dungeon_rock;   // Room+0xe94 GetDungeonRockIdx (the crawlspace rock), -1 none
    int music_id;       // Room+0x24b0 the boss room's EntityConfig music id (0 elsewhere)
    int music_id2;      // Room+0x24b4 a second, differing music id of the boss room
    uint32_t deco_seed;     // RoomDescriptor+0x64 DecorationSeed
    uint32_t spawn_seed;    // RoomDescriptor+0x68 SpawnSeed
    uint32_t award_seed;    // RoomDescriptor+0x6c AwardSeed
    int clear_countdown;    // Room+0x1598, 10 frames after the last enemy
    int greed_timer;        // Room+0x41a8 Greed mode's wave timer, -1 outside Greed mode
    float amb_sfx[2];       // Room+0x3c28, +0x3c2c the last ambient sound volumes (0x10d, 4)
    V2 shockwave_pos[2];                      // Room+0x3c30/4c
    float shockwave_strength[2];              // Room+0x3c3c/58
    float ambient_value[2], ambient_delta[2];  // Room+0x3c38/40 and +0x3c54/5c
    int ambient_frame[2], ambient_duration[2]; // Room+0x3c44/48 and +0x3c60/64
    int shockwave_next;                       // Room+0x3c68
    int perimeter_time, perimeter_count;      // Room+0x4158/5c
    int room_timer;                           // Room+0x4170
    int shop_level;         // Room+0x3b80 Room::GetShopLevel (the shop's item count)
    int list_index;         // the current RoomDescriptor's +0x08 ListIndex
    int16_t door_cell[8];   // Room+0xe30 door grid entities (-1 elsewhere)
    IsDoor door[8];         // the doors' own state (see IsDoor)
    IsGridAnim anim[IS_MAX_GRID_ANIM];  // the grid sprites whose clock is gameplay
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

// Room::GetClampedPosition(pos, mx, my): the simple (non-L) room clamp with margins.
// L rooms need the descriptor's shape, which the sim's rooms do not carry (always 1)
IS_FN V2 is_clamped_margin(const IsRoom* r, V2 p, float mx, float my) {
    assert(r->shape < 9);
    p.x = p.x < r->left + mx ? r->left + mx : p.x > r->right - mx ? r->right - mx : p.x;
    p.y = p.y < r->top + my ? r->top + my : p.y > r->bottom - my ? r->bottom - my : p.y;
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
    int hit[IS_MAX_ENT];            // (a dead tear still hits what it overlaps that pass)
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

// NPCAI_Pathfinder (Entity_NPC+0x748). The A* cost grid the searches run over is a local
// of FindGridPath, as in the game, and the search list too.
typedef struct IsPf {
    V2 target;                      // +0x08 MoveRandomly's destination
    V2 dir;                         // +0x10 MoveRandomlyBoss's drift
    int axis;                       // +0x18 MoveRandomlyAxisAligned's last axis
    int axis_stuck;                 // +0x1c
    int frame;                      // +0x20 game frame of the last axis-aligned move
    int grid;                       // +0x24 the NPC's own cell
    int repath;                     // +0x28 frames until the cell is re-read
    int random;                     // +0x2c frames until the next random search
    // +0x30 the last search's cell costs (negative = visited) live in IsGame's pool, see
    // is_pf_costs: one entry per searching NPC, not one per entity slot
    uint8_t direct;                 // +0x730 DirectPath (targat in plain sight)
    uint8_t found;                  // +0x731 the last search reached the NPC
    V2 last;                        // +0x734 the last target worth walking to
    uint8_t crush;                  // +0x73c CanCrushRocks
    int evade;                      // +0x740 EvadeMovementCountdown
    float penalty;                  // +0x744 accumulated evade rejection
    float fear;                     // +0x748 how frightened the NPC is
    // +0x758 std::set<int> of the evade cells tried this 30 frames, as one bit per grid
    // index (bit 0 is the off-the-grid -1): only membership is ever asked of it
    uint64_t seen[8];
} IsPf;

// The length of the trails ai_larryjr's segments follow (NPC+0xf30, +0xf80)
#define IS_TRAIL 8

// Entity_NPC members
typedef struct IsNpc {
    int state_frame;                // +0x740 StateFrame
    uint32_t state;                 // +0xec8 State (1 appearing, 0x11/0x12 dying)
    uint32_t saved_state;           // +0xecc state restored after appearing
    int ed0;                        // +0xed0 (clotty's hop countdown)
    int appear_frame;               // +0xed4 frames spent appearing
    int ed8;                        // +0xed8 frames targeted by a decoy familiar (3.67)
    int projectile_cooldown;        // +0xedc ProjectileCooldown
    int projectile_delay;           // +0xee0 ProjectileDelay
    int ee4;                        // +0xee4 champion timer
    float champion_friction;        // +0xee8 (1 unless a champion changes it)
    V2 v1, v2;                      // +0xeec V1, +0xef4 V2
    int i1, i2;                     // +0xefc I1, +0xf00 I2
    int entity_ref;                 // +0xf28 EntityRef (slot, -1 none)
    float ai_speed;                 // +0xfd8 the walk speed an AI hands to FindGridPath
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
    V2 trail_pos[IS_TRAIL], trail_vel[IS_TRAIL];    // +0xf30, +0xf80 ai_larryjr's trails
    int n_trail;                    // their deques' size (the game's only grows)
    IsPf pf;                        // +0x748 NPCAI_Pathfinder
} IsNpc;

// Entity_Pickup members (+0xc28..); the price display is a second ANM2 at +0x740 that
// only draws, so it is not kept
typedef struct IsPickup {
    int charge;                     // +0xc28 Charge
    uint8_t touched;                // +0xc2c Touched
    uint8_t options;                // +0xc2d TheresOptionsPickup
    uint8_t c2e;                    // +0xc2e
    uint8_t auto_update_price;      // +0xc34 AutoUpdatePrice
    int price;                      // +0xc30 Price
    int shop_item_id;               // +0xc38 ShopItemId
    int timeout;                    // +0xc3c Timeout
    int wait;                       // +0xc40 Wait
    int c44;                        // +0xc44 closed chest re-close countdown
    int delay;                      // +0xc48 touched-pickup delay
    int magnet;                     // +0xc4c 1 grid pull, 2 retarget
    int anim_state;                 // +0xc7c item/bed pickup animation step
} IsPickup;

// Entity_Bomb members (+0x740..)
typedef struct IsBomb {
    int countdown;                  // +0x740 ExplosionCountdown
    int c744;                       // +0x744 (the toddler bombs' second fuse)
    float explosion_damage;         // +0x748 ExplosionDamage
    float arc_vel;                  // +0x74c the fall's vertical speed
    int bounces;                    // +0x750 bounces left
    int c754;                       // +0x754 landing countdown
    uint64_t flags;                 // +0x758 TearFlags
    uint8_t is_fetus;               // +0x760
    float radius_mult;              // +0x764 RadiusMultiplier
    int follow;                     // +0x768 the entity a carried bomb tracks
    int c770;                       // +0x770 the player's bomb counter entry
    uint8_t c774, c775;             // +0x774, +0x775
} IsBomb;

// Entity_Effect members (+0x740..). The creeps (variants 0x16..0x1a) and the roundy's
// wave (0x3d) are gameplay effects: the rest spawn through is_cosmetic_effect.
typedef struct IsEffect {
    float height, falling_speed, falling_accel;  // +0x740 m_Height, +0x744, +0x748
    V2 sprite_scale;                // +0x4e4 SpriteScale (an Entity member: effects size
                                    // their sprite with it, the NPC keeps a float)
    int state;                      // +0x788 State
    float min_radius, max_radius;   // +0x78c, +0x790
    int timeout, lifespan;          // +0x794 Timeout, +0x798 LifeSpan
    uint8_t is_following;           // +0x79c IsFollowing
    V2 follow_offset;               // +0x7a0 Position - Parent->Position
    float rotation, scale;          // +0x7ac Rotation, +0x7b0 Scale
    // the mutable layer 0's Y offset (ANM2+0x468 LayerState +0x34, Reset to 0): the fly
    // effect's death spiral reads it as its animation clock
    float layer_off;
} IsEffect;

// A pending Entity::DamageEntry, applied by the entity's next Entity::Update
#define IS_MAX_DAMAGE 16
// ItemConfig's collectible ids (checked against IS_N_ITEMCFG after isaac_data.h)
#define IS_MAX_COLLECTIBLE 576
// ItemPool's eItemPoolType count
#define IS_N_POOLS 26
typedef struct IsDamage {
    float amount;
    uint32_t flags;
    int src_type, src_spawner;      // +0x8 +0x10 the source EntityRef's Type, SpawnerType
} IsDamage;

// Entity_Laser members (+0x38, +0x670, +0x740..): its own PositionOffset and DepthOffset
// (the base entity's, which only beams use) and the beam's geometry and state
typedef struct IsLaser {
    V2 offset;                      // +0x670 PositionOffset: the beam's anchor shift
    float depth;                    // +0x67c DepthOffset (render order only)
    float sprite_scale;             // +0x4e4 SpriteScale.X: the shrink animation
    V2 parent_offset;               // +0x740 ParentOffset: Position - the parent's at spawn
    float start_angle;              // +0x748 StartAngleDegrees
    float angle;                    // +0x74c AngleDegrees
    float last_angle;               // +0x750 LastAngleDegrees
    uint64_t tear_flags;            // +0x758 TearFlags
    int timeout;                    // +0x760 Timeout: counts to 0, then the beam removes
    uint8_t first_update;           // +0x764 FirstUpdate
    uint8_t sample;                 // +0x765 SampleLaser: a HomingLaser beam (player-only)
    uint8_t shrink;                 // +0x766 Shrink: the beam fades instead of dying
    float length;                   // +0x768 LaserLength
    float curve;                    // +0x7f8 CurveStrength
    float radius;                   // +0x7fc Radius (damage_light_ring)
    uint8_t rotating;               // +0x800 IsActiveRotating
    int rot_delay;                  // +0x804 RotationDelay
    float rot_degrees;              // +0x808 RotationDegrees
    float rot_speed;                // +0x80c RotationSpd
    float max_distance;             // +0x810 MaxDistance
    int homing_type;                // +0x814 HomingType
    V2 end;                         // +0x818 EndPoint
    uint8_t no_follow;              // +0x820 DisableFollowParent
    float black_hp_chance;          // +0x83c BlackHpDropChance
    uint8_t multidim;               // +0x850 MultidimensionalTouched
    uint8_t c878;                   // +0x878
    uint8_t one_hit;                // +0x879 OneHit: the damage clears after the first hit
    uint8_t grid_hit;               // +0x87a the beam's own grid hit flag (sampled beams)
    uint8_t c87b;                   // +0x87b play_sound's played flag
} IsLaser;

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
    uint8_t flip_x, flip_y;         // +0x51c, +0x51d (some AIs read the facing back)
    float sprite_rotation;          // +0x4ec SpriteRotation (kiln/wall creeps steer by it)
    V2 pre_grid_vel, grid_normal;   // +0x578 velocity before grid response, +0x580 inward
    // status timers, counting down in Entity::Update: +0x600 damage-flag-2 cooldown,
    // +0x604 flag-0x40 cooldown, +0x608 freeze, +0x60c poison, +0x610 slow, +0x614 charm,
    // +0x618 confusion, +0x61c midas, +0x620 fear, +0x624 burn, +0x628, +0x62c shrink
    int status[12];
    float slow_speed;               // +0x6b0 the slow effect's speed factor (0.9 default)
    V2 stop_pos;                    // +0x630 held position while stopped; last position
    int stop_timer;                 // +0x638
    int birth_frame;                // +0x644 Game frame at Init (FrameCount = now - this)
    int spawn_grid;                 // +0x648 SpawnGridIndex: the room cell the spawner came
                                    // from, -1 when spawned by other means
    int config;                     // +0x650 entity config (index into IS_CONFIGS)
    V2 target_pos;                  // +0x658 TargetPosition
    V2 pos;                         // +0x660 Position
    V2 pos_offset;                  // +0x670 PositionOffset (a bomb's arc, a thrown NPC's
                                    // fall height: logic, not render)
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
        IsPickup pickup;
        IsBomb bomb;
        IsEffect eff;
        IsLaser laser;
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
    int bomb_cooldown;              // +0x281c BombCooldown (30 after a drop)
    uint8_t can_shoot;              // +0x2a25 CanShoot
    int shots;                      // +0x2aec tears fired
    int shoot_frames;               // +0x2af0 frames the shoot keys were held
    // pickups and pocket items (the item animation's own ANM2 is at +0x750)
    IsSprite item_sprite;           // +0x750 item/pickup animation copy
    int pocket_id[2];               // +0x29b8, +0x29c0 pocket item ids
    uint8_t pocket_card[2];         // +0x29bc, +0x29c4 1 card, 0 pill
    int trinkets[2];                // +0x28b8 Trinket1, +0x28bc Trinket2
    int queue_kind;                 // ItemQueueEmpty: 1/3/4 collectible, 2 trinket
    int queue_id;                   // +0x29d4 the queued item id
    int queue_charge;               // +0x29d8
    uint8_t queue_touched;          // +0x29dc
    uint8_t held_visible;           // +0x29e0 IsHeldItemVisible from the last update
    int golden_slots;               // +0x2b4c health slots golden hearts track
    int bone_mask;                  // +0x38fc bone heart bitmask
    uint8_t golden_key;             // +0x25d4
    uint8_t golden_bomb;            // +0x25d5
    // the weapon-type flags of the +0x2628 block and the item counters EvaluateItems
    // reads; only the tears weapon (0x2629) is imported, the rest stay 0 because the items
    // that set them are asserted
    struct {
        int8_t triple;              // +0x262a
        int8_t quad;                // +0x262d
        int8_t extra;               // +0x262f
        int8_t ludovico;            // +0x2631
        int8_t charger;             // +0x2632
        int8_t ipecac;              // +0x2630 Ipecac's lobbed tears
    } wflags;
    int tears_up;                   // +0x27ac the pill/card tears modifier
    int conjoined;                  // +0x2a00 the familiar-items transformation counter
    int bookworm_count;             // +0x2a0c the book-items transformation counter
    int tear_delay_frames;          // +0x2ac4
    int16_t tear_delay_short;       // +0x2a90
    int8_t ludovico_hold;           // +0x3900
    int delay_frames;               // +0x2af8 / +0x2afc
    uint32_t dirty;                 // +0x27f0 EvaluateItems dirty flags
    int16_t n_collectible[IS_MAX_COLLECTIBLE];  // +0x28d8 the held count of each collectible
    int donate_luck;                // +0x27c0 luck added by DonateLuck
    int trinket_timer[2];           // +0x2adc, +0x2ae0 trinkets 0x18/0x13 timers
    // EvaluateItems' stat inputs other than the collectible list: pills, cards and the
    // level-up counters. Nothing in the sim sets them, so they keep Entity_Player::Init's
    // values (0, and 1.0 for the multipliers).
    int speed_up;                   // +0x27a8 int speed added
    int damage_up;                  // +0x27b0 int damage added
    int tear_range_modifier;        // +0x27b4 TearRangeModifier
    int shotspeed_up;               // +0x27b8 int shotspeed added
    int luck_up;                    // +0x27bc int luck added
    float damage_add;               // +0x27c4
    float speed_add;                // +0x27e0
    float luck_add;                 // +0x27dc
    float type_damage;              // +0x27d0 player type 9's damage
    float type_range;               // +0x27d4 player type 9's tear height
    float type_shotspeed;           // +0x27d8 player type 9's shot speed
    float tear_poison_damage;       // +0x27f8 TearPoisonDamage (Init 3.5)
    int bloody_lust;                // +0x25f0 Bloody Lust's damage counter
    int damage_up_3;                // +0x29f8 damage transformation counter
    float damage_mult;              // +0x2b38 Init 1.0
    float speed_mult;               // +0x2b3c Init 1.0
    float tear_height_mult;         // +0x2b40 Init 1.0
    float tear_delay_mult;          // +0x2b44 Init 1.0
    int speed_up_2;                 // +0x2ac8
    int speed_up_3;                 // +0x2a1c
    int fly_e4, fly_e8, fly_f0, fly_04;  // +0x29e4 +0x29e8 +0x29f0 +0x2a04 flying counters
    int damage_up_2;                // +0x2ac0
    int shotspeed_up_2;             // +0x2acc
    int luck_up_2;                  // +0x2ad0
    int bloody_lust_2;              // +0x2ab0
} IsPlayer;

// Entity_Player::GetMultiShotParams' output: the volley's shot counts and spread angles
typedef struct IsMultiShot {
    int count;      // +0x00 TotalCount (clamped to 16, then rounded up to whole rows)
    int per_row;    // +0x04 the shots of one row
    float ang_a;    // +0x08 the volley's spread angle in degrees
    float ang_b;    // +0x0c
    float ang_a2;   // +0x10 ang_a * 2.4 (the other weapons' spread)
    float ang_b2;   // +0x14 ang_b * 2.14
    int rows;       // +0x18
    float lateral;  // +0x1c the rows' lateral angle
    int last;       // +0x20 the volley's last two shots turn aside by 45 degrees
} IsMultiShot;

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
    int16_t boss_id;        // +0x24 bossID (entities2.xml): the boss room's music id
} IsConfig;

// EntityConfig::BossColor (a <color> of bosscolors.xml) and the per-config list of them
typedef struct IsColor {
    int8_t idx;                 // BossColorIdx
    float scale, hp;            // SpriteScale/Scale, MaxHitPoints multiplier
} IsColor;

typedef struct IsBossColor {
    int16_t n, first;           // entries in IS_COLORS
} IsBossColor;

// ANM2 data (animations in file order; the game's lookups take the first name match)
typedef struct IsAnm2 {
    int16_t first_anim, n_anims, first_event, n_events;
    int16_t first_null, n_nulls, default_anim;  // the file's <Nulls> (IS_NU_* ids)
} IsAnm2;

typedef struct IsAnim {
    int16_t name, frame_num;    // IS_AN_* id, FrameNum
    uint8_t loop;
    uint16_t first_trigger;
    uint8_t n_triggers;
    uint8_t null_mask;          // the file's null i has frames here (ANM2::GetNullFrame)
} IsAnim;

typedef struct IsTrigger {
    int8_t event;               // the file's EventId
    int16_t at_frame;
} IsTrigger;

// An effect sprite's frame geometry for ANM2::GetTexel, the contact test of the creeps
// (Entity_Effect::Update): one entry per animation of the five creep sprites (their frame
// keys share their geometry; only the tints animate, and the alpha tint is 255 on every
// key). The texels' alpha is IS_EFFECT_ALPHA, one bit per texel of the shared sheet.
typedef struct IsEffectFrame {
    int16_t crop_x, crop_y;     // Frame XCrop/YCrop (+0x00/+0x04): the cell in the sheet
    int16_t w, h;               // Frame Width/Height (+0x08/+0x0c)
    float xpos, ypos;           // +0x10 XPosition/YPosition
    float xpiv, ypiv;           // +0x20 XPivot/YPivot
} IsEffectFrame;

// RoomConfig::Room, the fields level generation reads (build/isaac/isaac_data.h)
typedef struct IsRoomCfg {
    uint16_t variant, subtype;  // +0x08, +0x0c
    uint8_t type;               // +0x04 eRoomType
    uint8_t shape;              // +0x3c eRoomShape
    uint8_t diff;               // +0x18 eDifficulty
    uint8_t doors;              // +0x28 AllowedDoors (DoorSlot bits)
    float weight;               // +0x1c base weight; +0x20 is the generator's mutable copy
} IsRoomCfg;

// ItemConfig::Item (items.xml), the fields the pickup and item paths read; type 0 is an id
// without an entry (the game's null vector slot)
typedef struct IsItemCfg {
    uint8_t type;               // +0x00 1 passive, 2 trinket, 3 active, 4 familiar
    uint8_t special;            // +0x4c
    uint8_t discharged;         // +0x78 starts without charge
    int8_t maxhearts;           // +0x28 the health and consumable grants
    int8_t hearts;              // +0x2c
    int8_t soulhearts;          // +0x30
    int8_t blackhearts;         // +0x34
    int8_t bombs;               // +0x38
    int8_t keys;                // +0x3c
    int8_t coins;               // +0x40
    int16_t achievement;        // +0x20 the unlock that gates it, -1 none
    int16_t maxcharges;         // +0x44
    int16_t cooldown;           // +0x48
    uint32_t cache;             // +0x24 EvaluateItems cache flags
    uint8_t devilprice;         // +0x50 DevilPrice (items.xml, 1 when unset)
} IsItemCfg;

// ItemPool::PoolItem (itempools.xml): the selection weight and its mutable copy both
// start at Weight; DecreaseBy and RemoveOn drive the pool's depletion
typedef struct IsPoolItem {
    int16_t id;
    float weight;
    float decrease;
    float remove_on;
} IsPoolItem;

// ItemConfig::Card (pocketitems.xml): the unlock that gates it and its greed-mode flag
typedef struct IsCardCfg {
    int16_t achievement;
    uint8_t greedmode;
} IsCardCfg;

// One ItemPool::Pool: the running total of its items' selection weights, the shared
// table's item range, and the Bible-upgrade chance AddBibleUpgrade raises
typedef struct IsPool {
    float total;
    int first, n;
    int bible;                  // +0x40
} IsPool;
// RoomConfig::Room's layout: inner size and its spawn stacks (build/isaac/isaac_data.h)
typedef struct IsRoomLayout {
    uint8_t w, h;               // +0x3a, +0x3b the grid size without the wall ring (2 less)
    uint16_t n_spawn;           // +0x38 the spawn stack count (up to 290)
    uint32_t first_spawn;       // index into IS_ROOMCFG_STACK
} IsRoomLayout;

// RoomConfig::Spawn: one layout cell and its weighted entity entries
typedef struct IsRoomStack {
    int16_t x, y;               // the layout cell (tile = (x + 1) + (y + 1) * width)
    uint8_t n_entries;
    uint32_t first_entry;       // index into IS_ROOMCFG_ENTRY
    float total;                // +0x14 the entries' weights, summed in file order
} IsRoomStack;

// RoomConfig::Entry: type, variant, subtype, weight
typedef struct IsRoomEntry {
    int32_t type;
    uint16_t variant, subtype;
    float weight;
} IsRoomEntry;

#include "isaac_data.h"

#ifdef __cplusplus
static_assert(IS_N_ITEMCFG <= IS_MAX_COLLECTIBLE, "IS_MAX_COLLECTIBLE");
#else
_Static_assert(IS_N_ITEMCFG <= IS_MAX_COLLECTIBLE, "IS_MAX_COLLECTIBLE");
#endif

// EntityConfig::GetEntity's tree lookup for one exact key
IS_FN int is_config_exact(int type, int variant, int subtype) {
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

// EntityConfig::GetEntity: the exact key, then subtype 0, then variant 0
IS_FN int is_config(int type, int variant, int subtype) {
    int c = is_config_exact(type, variant, subtype);
    if (c < 0 && subtype != 0) {
        c = is_config_exact(type, variant, 0);
    }
    if (c < 0 && variant != 0) {
        c = is_config_exact(type, 0, 0);
    }
    return c;
}

// ANM2 playback, the gameplay half: the clock, event latches and finish state an AI reads
// (no layers or rendering), per anm2.md

IS_FN IS_NOINLINE void is_anim_check_triggers(IsAnimState* s) {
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
        s->position = is_floorf(s->position) + 1.0f;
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
    int target = (int)is_floorf(next);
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
    return sp->base.anim < 0 ? -1 : (int)is_floorf(sp->base.position);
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

// ANM2::SetOverlayFrame(name, n) / GetOverlayFrame(): the overlay selected, stopped on
// frame n / its frame number (-1 without an overlay)
IS_FN void is_sprite_set_overlay_frame(IsSprite* sp, int name, int n) {
    if (is_anim_select(sp, &sp->overlay, name)) {
        is_anim_set_position(&sp->overlay, (float)n);
    }
}

IS_FN int is_sprite_overlay_frame(const IsSprite* sp) {
    return sp->overlay.anim < 0 ? -1 : (int)sp->overlay.position;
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

// the overlay state's IsEventTriggered / WasEventTriggered (the mobile host's shell reads
// its own events: Destructible, Invincible, Poof)
IS_FN int is_sprite_overlay_event(const IsSprite* sp, int event) {
    int id = sp->overlay.anim < 0 ? -1 : is_sprite_event_id(sp, event);
    return id >= 0 && (sp->overlay.events_now & (1u << (id & 31))) != 0;
}

IS_FN int is_sprite_overlay_event_seen(const IsSprite* sp, int event) {
    int id = sp->overlay.anim < 0 ? -1 : is_sprite_event_id(sp, event);
    return id >= 0 && (sp->overlay.events_seen & (1u << (id & 31))) != 0;
}

// ANM2::GetNullFrame != NULL: the animation has frames for a null of that name
IS_FN int is_sprite_null(const IsSprite* sp, int name) {
    if (sp->file < 0 || sp->base.anim < 0) {
        return 0;
    }
    const IsAnm2* f = &IS_TAB(IS_ANM2)[sp->file];
    for (int i = 0; i < f->n_nulls; i++) {
        if (IS_TAB(IS_ANM2_NULLS)[f->first_null + i] == name) {
            return (IS_TAB(IS_ANIMS)[sp->base.anim].null_mask >> i) & 1;
        }
    }
    return 0;
}

// ANM2::SetLastFrame: AnimationState::SetEndPosition advances to the last frame
IS_FN void is_sprite_set_last_frame(IsSprite* sp) {
    if (sp->base.anim >= 0) {
        is_anim_advance(&sp->base, IS_TAB(IS_ANIMS)[sp->base.anim].frame_num - 1);
    }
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

// ANM2::Reset: no data, both states unselected and stopped at position -1
IS_FN void is_sprite_reset(IsSprite* sp) {
    sp->file = -1;
    sp->loaded = 0;
    sp->speed = 1.0f;
    sp->base.anim = -1;
    sp->overlay.anim = -1;
    sp->base.position = -1.0f;
    sp->overlay.position = -1.0f;
    sp->base.playing = 0;
    sp->overlay.playing = 0;
    sp->base.events_now = 0;
    sp->base.events_seen = 0;
    sp->overlay.events_now = 0;
    sp->overlay.events_seen = 0;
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

// CellSpace: 80-unit cells, 15 x 9, at most 40 entities each, filled in update-list order
// with each entity's AABB cells as they were when the pass began. Bit k of cell[c] is set
// when entry k covers cell c, so a cell's entries in insertion order are its ascending bits;
// bit c of used is set when cell c has an entry
typedef struct IsSpace {
    int n;
    int16_t ent[IS_MAX_ENT];
    int32_t idx[IS_MAX_ENT];   // the entry's Entity::Index: the slot is renumbered by the
                               // next frame's import, the identity is what QueryRadius sees
    uint32_t cell[135][IS_MAX_ENT / 32];
    uint32_t used[5];
} IsSpace;

// The lowest set bit of a nonzero word
IS_FN int is_ctz(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}

typedef struct IsPairs {
    int n_ord;
    int16_t ord[IS_MAX_ENT];
    uint32_t tested[IS_MAX_ENT * IS_MAX_ENT / 32];
} IsPairs;

// The A* open list (AstarIndex {Index, Cost}) with libstdc++'s push_heap / pop_heap: a
// min-heap on cost, ties keeping the insertion order they ended up with
typedef struct IsAstar {
    int32_t idx;
    int32_t cost;
} IsAstar;
// ---- Level generation state ----
// Level generation (Level::Init, the LevelGenerator, RoomConfig) is host code: it runs
// once per floor, reads the generated room tables and keeps the floor's RoomDescriptors.
enum {
    IS_LEVEL_ROOMS = 0x89,          // RoomDescriptor slots: 0..127 placed, 128..136 special
    IS_LEVEL_CELLS = 169,           // the 13x13 grid
    IS_LEVEL_MAX_PLACED = 0x80,     // Level::place_room's room limit
    IS_LEVEL_MAX_GEN = 0x80,        // LevelGenerator::Room slots
    IS_LEVEL_MAX_CAND = 0xc0,       // neighbour candidate slots
    IS_MAX_UNLOCKED = 0x200         // PersistentGameData unlock bytes (+0x20)
};

// eLevelStage 1..12 and eStageType 0..3 are indexed by the game's values
enum {  // eStage (RoomConfig), the .stb files 00..25
    IS_CFG_SPECIAL = 0, IS_CFG_BASEMENT = 1, IS_CFG_SHEOL = 14, IS_CFG_CATHEDRAL = 15,
    IS_CFG_DARK_ROOM = 16, IS_CFG_CHEST = 17, IS_CFG_VOID = 0x1a
};

enum {  // eRoomType
    IS_RT_NULL, IS_RT_DEFAULT, IS_RT_SHOP, IS_RT_ERROR, IS_RT_TREASURE, IS_RT_BOSS,
    IS_RT_MINIBOSS, IS_RT_SECRET, IS_RT_SUPERSECRET, IS_RT_ARCADE, IS_RT_CURSE,
    IS_RT_CHALLENGE, IS_RT_LIBRARY, IS_RT_SACRIFICE, IS_RT_DEVIL, IS_RT_ANGEL, IS_RT_DUNGEON,
    IS_RT_BOSSRUSH, IS_RT_ISAACS, IS_RT_BARREN, IS_RT_CHEST, IS_RT_DICE, IS_RT_BLACK_MARKET,
    IS_RT_GREED_EXIT, IS_N_ROOM_TYPES
};

enum {  // eRoomShape
    IS_SHAPE_1x1 = 1, IS_SHAPE_IH, IS_SHAPE_IV, IS_SHAPE_1x2, IS_SHAPE_IIV, IS_SHAPE_2x1,
    IS_SHAPE_IIH, IS_SHAPE_2x2, IS_SHAPE_LTL, IS_SHAPE_LTR, IS_SHAPE_LBL, IS_SHAPE_LBR
};

// One entity Room::SaveState keeps for the next visit (EntitySaveState, +0x58)
typedef struct IsSavedEnt {
    int type, variant, subtype;     // +0x00 +0x04 +0x08
    float f0c;                      // +0x0c the variant-100 pickup's overlay frame
    int charge;                     // +0x10 pickup Charge
    int price;                      // +0x14 pickup Price
    int shop_item;                  // +0x18 pickup ShopItemId (a slot's pickup id)
    uint8_t touched;                // +0x1c pickup Touched
    int timeout;                    // +0x20 pickup Timeout
    float px, py;                   // +0x24 +0x28 Position
    uint8_t options;                // +0x2c pickup TheresOptionsPickup
    uint32_t init_seed;             // +0x30
    uint32_t drop_seed;             // +0x34 the Drop RNG's seed
    int spawner_type;               // +0x40
    int spawner_variant;            // +0x44
    uint8_t f54;                    // +0x54
} IsSavedEnt;

// RoomDescriptor (+0x118 stride, the fields level generation writes)
typedef struct IsDesc {
    int grid_index;             // +0x00 GridIndex
    int safe_index;             // +0x04 SafeGridIndex
    int list_index;             // +0x08 ListIndex
    int data;                   // +0x10 RoomConfig::Room*, as an IS_ROOMCFG index (-1 null)
    uint64_t doors;             // +0x20 AllowedDoors
    int16_t neighbor[8];        // +0x28 the neighbour cell of each door slot, -1 none
    int visited;                // +0x4c VisitedCount
    uint32_t flags;             // +0x50 Clear bit0, SacrificeDone 2, AmbushDone 4, ... 0x80
    int clear_count;            // +0x54
    int poop_count, pits_count; // +0x5c, +0x60
    uint32_t deco_seed;         // +0x64 DecorationSeed
    uint32_t spawn_seed;        // +0x68 SpawnSeed
    uint32_t award_seed;        // +0x6c AwardSeed
    int shop_idx, shop_disc;    // +0x108 the next shop slot, +0x10c the discount slot
    int shop_slot[8];           // +0xe8..+0x104 the shuffled shop item kinds
    int delirium;               // +0x110 DeliriumDistance
    // +0x70 the per-cell GridEntity::Desc Room::SaveState keeps (type, variant, state,
    // spawn count, InitSeed, VarData, initialized, SpawnSeed): the game allocates all 448
    // cells per descriptor (137 x 14 KB); the cells a room reads back are its own w*h, so
    // they live in the level's pool at this offset (-1: the room was never left), and
    // +0x88 holds its saved entities
    int grid_off, grid_cells;
    uint8_t saved_tile[IS_GRID_MAX];    // +0xa0 the tiles a saved spawn already took
    int n_saved;
    IsSavedEnt saved[16];
} IsDesc;


// The game state level generation reads besides the level itself (stage, difficulty, ...):
// imported from a trace, or kept in step by the simulator
typedef struct IsLevelIn {
    uint64_t flags;             // Level+0x215e68 Game::SetStateFlag's bitset
    int f84, f88, f8c;          // Level+0x215e84/0x215e88/0x215e8c
    int challenge_id;           // Level+0x2160cc
    int daily;                  // Level+0x2160b0
    int d_c0, d_c8, d_c9;       // Level+0x2160c0/0x2160c8/0x2160c9
    int daily_layout;           // challenge params +0xb0
    int ch_a9, ch_70;           // challenge params +0xa9, +0x70
    uint32_t ch_bc, ch_c0;      // challenge params +0xbc, +0xc0
    uint32_t ch_types;          // Level+0x2160d0 set<eRoomType>, one bit per type
    int manager_1f0;            // Manager+0x1f0
    int manager_f0ae;           // Manager+0xf0ae (Room::Init's 0x20 flag)
    int manager_mode;           // *g_Manager
    int ea5;                    // Level+0x215ea5: StartDebug grants every unlock
    uint8_t trinket_52, trinket_66, trinket_6e, trinket_6f, trinket_70;  // HasTrinket
    uint8_t coll_104, coll_226; // HasCollectible
    int trinket_mult;           // Entity_Player::GetTrinketMultiplier
    int hearts, soul, eternal, max_hearts, eff_max_hearts, coins, keys;  // the player's
    uint8_t unlocked[IS_MAX_UNLOCKED];  // PersistentGameData +0x20
} IsLevelIn;

// LevelGenerator::Room (+0x78 stride)
typedef struct IsRoomGen {
    int index;                  // +0x04 the room's slot in the generator's array
    int x, y;                   // +0x08 position on the 13x13 grid
    int w, h;                   // +0x10 size in cells
    int shape;                  // +0x18
    uint64_t doors;             // +0x20 required doors (DoorSlot bits)
    int dir;                    // +0x28 the direction it grew from its parent
    int slot;                   // +0x2c the parent's door slot
    int cx, cy;                 // +0x30 the cell next to the parent
    uint8_t dead_end;           // +0x6c
    int depth;                  // +0x70
    uint8_t flag74;             // +0x74 set on secret rooms; try_resize's neighbour count
    int req[8];                 // +0x38 required neighbour room indices (std::set)
    int n_req;                  // +0x68
} IsRoomGen;

// LevelGenerator
typedef struct IsLevelGen {
    IsRng rng;
    uint16_t shapes;            // +0x10 bitset<13> of the shapes the pool offers
    int16_t map[IS_LEVEL_CELLS];    // +0x18 room index per cell, -1 empty
    IsRoomGen room[IS_LEVEL_MAX_GEN];
    int n_room;                 // vector size
    int dead[IS_LEVEL_MAX_GEN];     // +0x2d8 dead-end room indices
    int n_dead;
    int rest[IS_LEVEL_MAX_GEN];     // +0x2f0 the others
    int n_rest;
    int boss;                   // +0x308 the dead end chosen for the boss room
    int boss_count;             // +0x30c
    uint8_t is_xl;              // +0x310 Labyrinth (or challenge 0x15)
    uint8_t is_stage11;         // +0x311 the Dark Room/Chest
    uint8_t is_void;            // +0x312 The Void
    // the neighbour candidates of the room being placed (make_rooms, make_new_dead_end and
    // get_new_boss_room each fill it for one placement and never nest)
    IsRoomGen cand[IS_LEVEL_MAX_CAND];
} IsLevelGen;

// Seeds: the run's start seed, its per-stage seeds and the player init seed
typedef struct IsSeeds {
    uint32_t start;         // Seeds+0x04
    IsRng rng;              // Seeds+0x08 RNG(shift 27); Fortunes and the item pools draw
    uint32_t stage[13];     // Seeds+0x18, one per eLevelStage
    uint32_t player_init;   // Seeds+0x4c
} IsSeeds;

// Level (Level::Init's state)
typedef struct IsLevel {
    uint32_t curses;            // +0x0c
    uint8_t is_alt;             // +0x08
    uint8_t heart_picked;       // +0x10
    IsRng rng;                  // +0x99b4, seeded shift 0x23
    IsRng rng2;                 // +0x99c4, seeded shift 2
    IsDesc desc[IS_LEVEL_ROOMS];
    int16_t grid[IS_LEVEL_CELLS];   // +0x9708 descriptor index per cell, -1 none
    int n_room;                 // +0x99ac
    int start_room;             // +0x99b0
    int current_room, prev_room;    // +0x99f0, +0x99f4
    int last_boss;              // +0x99f8
    uint32_t placement_seed;    // +0x9a10
    int boss_room_grid;         // +0x9a14
    int enter_slot;             // +0x9a00 the door slot the new room is entered by
    float weight[IS_N_ROOMCFG]; // RoomConfig::Room +0x20, the generator's mutable weights
    // Room::SaveState's per-cell grid state of the rooms left on this floor, in the order
    // they were left: a room takes its own w*h cells once (see IsDesc.grid_off). A floor's
    // rooms could in principle cover all 169 grid cells (135 cells each), but the generated
    // floors take far less: 11,910 cells at most over 3,089 recorded floors (a Void floor
    // of 61 rooms; 8,128 over stages 1-6), and the nine special descriptors behind the
    // negative room indices take at most the biggest room's 448 cells each (4,032). The
    // pool's overflow asserts (is_room_save_state)
    uint8_t grid_state[16384][0x20];
    int grid_used;
} IsLevel;

// One environment: the current room and its entities. ent[0] is the player, whose
// Entity_Player part is `player`; order is the room's update list (EntityList +0x70).
typedef struct IsGame {
    IsMt mt;                // the global MT19937 behind Random()
    int frame;              // Game+0x1f5db4 logic frame counter
    int stage;              // Game+0 (Level) stage number
    int stage_type;         // Game+4
    int difficulty;         // Game+0x296878: 0 normal, 1 hard, 2 greed, 3 greedier
    int victory_laps;       // Game+0x216210
    int challenge;          // Game+0x215ea0
    uint32_t debug_flags;   // Game+0x215e60 console "debug N" bits (4: infinite HP)
    uint32_t curses;        // Game+0xc Level curses (no special-seed curses in normal runs)
    float darkness;         // Game+0x1f5dd4, the room's darkening (light pass gate)
    uint8_t lighting;       // Manager+0xf0a8, the lighting option (light pass gate)
    uint8_t level_damaged;  // Level state flag 5: the player was hurt on this floor
    uint8_t level_red_damage;   // Level::SetRedHeartDamage
    uint8_t player_dead;
    int room_index;         // Game+0x99f0 Level's current room index
    uint64_t level_state;   // Level+0x9a70 (bit 0x10000: the Broken Shovel quest began)
    int manager_228;        // Manager+0x228, read by Room::TryTriggerShovelQuest
    uint8_t ambush_active;  // Game+0x216090 (Ambush::IsActive)
    IsRoom room;
    uint8_t room_loaded;    // Room+0 set once Room::Init has placed the room's entities
    uint8_t room_first_visit;   // Room+1
    uint8_t room_plates;    // Room+0x416d HasTriggerPressurePlates
    int room_start;         // Room+0x159c game frame the room began (Room::GetFrameCount)
    uint32_t shop_discount; // RoomDescriptor+0x10c ShopItemDiscountIdx
    int next_index;         // Room+0x15c8, the next spawned entity's Index
    // ItemOverlay (Game+0xbe08): 'state' 2 while a delay-less overlay is shown, which
    // pauses Game::Update (only the overlay advances), and the frames it has played since
    int overlay_state, overlay_frame;
    // SoundEffects::IsPlaying for the two ambient loops of Room::update_ambient_sounds
    // (the SoundActors are Manager state and outlive a room change, unlike the eased
    // volumes Room::reset zeroes): 0 the fire loop (0x10d), 1 the insect swarm (4)
    uint8_t amb_playing[2];
    // Entity_Effect::Update: an effect spawned by the previous frame appends to the update
    // list and is first updated in this frame, at its append point (the frame's `ord`th
    // list entity); the explosion (variant 1) plays its blast sound there and a falling
    // drip (variant 0x29) its splash on the frame its target height is reached. Effects
    // are not entities here, so only those with something to do are kept
    int n_effect;
    struct {
        int frame, ord, sound;
        uint32_t seed;      // the drip's InitSeed, to adopt it once from an import
    } effect[32];
    int room_enemies;       // Room+0x16b8 EntityList's alive enemies
    int room_enemies_new;   // Room+0x16b4 enemies added since the last EntityList::Update
    uint32_t held;          // the button mask of this game frame
    uint32_t pressed;       // the mask's rising edges: Manager::IsActionTriggered
    int room_bosses;        // Room+0x4168 bosses left (Room::Update recomputes it)
    int room_bosses_new;    // EntityList+0xec bosses added since the last EntityList::Update
    int treasure_visits;    // Game+0x215e78 treasure rooms visited this run
    int el_bosses;          // EntityList+0xf0 the last recount's alive bosses
    int boss_hp_max;        // EntityList+0xf4 the boss health bar's total MaxHitPoints
    int n_order;
    int16_t order[IS_MAX_ENT];
    // NPCAI_Pathfinder's cell costs: the pool entries the NPCs hold, and the entry each
    // entity slot owns. The values are path weights (0, 1, 100, 800, 900, 1000, 3000) and
    // the A* marks (-step with step below half the room's cell count, <= 224), so int16_t
    // holds them; the game's int32 array is read as ints.
    int16_t pf_costs[IS_MAX_PF_COSTS][IS_GRID_MAX];
    int16_t pf_cost_at[IS_MAX_ENT];
    uint8_t pf_cost_own[IS_MAX_ENT];
    uint8_t pf_cost_used[IS_MAX_PF_COSTS];
    IsEnt ent[IS_MAX_ENT];
    IsPlayer player;
    IsLevel lev;            // the floor's room descriptors (Level::Init)
    IsLevelIn lin;          // the run state level generation reads
    IsSeeds seeds;          // the run's seeds
    // ItemPool at g_Game+0xa0f0 (ItemPool::Init + itempools.xml) and the item pool RNGs
    IsPool pool[IS_N_POOLS];
    float pool_weight[IS_N_POOLITEM];   // each PoolItem's mutable weight copy
    uint64_t pool_removed[(IS_MAX_COLLECTIBLE + 63) / 64];    // +0x780 decreased away
    uint64_t pool_collected[(IS_MAX_COLLECTIBLE + 63) / 64];  // +0x7a8 handed out
    int last_pool;          // +0x758 the pool GetCollectible last used
    float pool_mult;        // +0x77c the special-item multiplier pick_collectible decays
    IsRng trinket_rng;      // +0x76c the trinket pool's RNG
    int trinket_n;          // +0x8a8 trinkets left in the pool
    uint8_t trinket_state[IS_N_TRINKETCFG];  // 0 no entry, 1 gated/used, 2 in the pool
    // RoomTransition (Game+0xa9e8): the door walk in progress, and the room whose door
    // the player entered (Room+0x99fc)
    int trans_state;        // +0x0 0 inactive, 1 starting, 2 fading, 3 walking
    int trans_timer;        // +0x4
    int trans_dur;          // +0x8
    float trans_fade;       // +0xc
    int trans_dir;          // +0x10 eDirection (-1: none)
    int trans_target;       // +0x14 the room index entered
    int trans_anim;         // +0x18 RoomTransition::eAnimation
    int enter_slot;         // Game+0x99fc the door slot the player entered
    int paused;             // Game::IsPaused: a transition or an overlay runs (IsFrame's gate)
    // working memory of the functions with large locals (off the CUDA stack, where every
    // thread would reserve it), dead between calls: EntityList::collide's cell spaces, the
    // pathfinder's A* grid (apart, since collision handlers reach far), Level::Init's
    // LevelGenerator
    struct {
        struct {
            IsSpace f, t, n, p, k;
            IsPairs pr;
        } collide;
        struct {
            int costs[IS_GRID_MAX];
            IsAstar open[IS_GRID_MAX];
        } path;
        IsLevelGen gen;
    } scratch;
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

// Entity::CanShutDoors (vtable+0x78): only NPCs, by their config's shutdoors, unless
// friendly. EntityList counts these as the room's alive enemies (Room+0x16b4/+0x16b8).
IS_FN int is_can_shut_doors(const IsEnt* e) {
    return is_enemy(e) && e->u.npc.can_shut_doors && !(e->flags & 0x20000000);
}

// Entity_NPC::IsBoss, defined with the NPCs below (EntityList::Add counts bosses)
IS_FN int is_boss(const IsEnt* e);

// Entity::load_entity_config's config lookup: the members the config owns. Entity::Init
// and every reload after a Morph go through it.
IS_FN void is_entity_load_config(IsGame* g, IsEnt* e) {
    e->config = is_config(e->type, e->variant, e->subtype);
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
        return;
    }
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

// Entity::Init with load_entity_config (base entity members, in the game's order); the
// NPC part of load_entity_config follows in is_npc_init
IS_FN void is_entity_init(IsGame* g, IsEnt* e, int type, int variant, int subtype,
        uint32_t seed) {
    e->subtype = subtype;
    e->init_seed = seed;
    e->type = type;
    e->variant = variant;
    e->drop_rng = is_rng(seed, 30);
    is_entity_load_config(g, e);
    e->sprite.file = -1;
    e->sprite.loaded = 0;
    e->sprite.speed = 1.0f;
    is_anim_clear(&e->sprite.base);
    is_anim_clear(&e->sprite.overlay);
    e->stop_timer = 0;
    e->index = 0;
    e->friction = e->base_friction;
    e->birth_frame = g->frame;
    e->spawn_grid = -1;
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
    e->slow_speed = 0.9f;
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
IS_FN void is_laser_init(IsGame* g, IsEnt* e);
IS_FN void is_pickup_init(IsGame* g, IsEnt* e);
IS_FN const IsItemCfg* is_item_config(int id);
IS_FN const IsItemCfg* is_trinket_config(int id);
IS_FN void is_evaluate_items(IsGame* g);
IS_FN void is_add_collectible(IsGame* g, int id, int charge, int touched);
IS_FN int is_item_pool_get_trinket(IsGame* g);
IS_FN int is_item_pool_get_card(IsGame* g, uint32_t seed, int playing, int runes,
    int only_runes);
IS_FN uint32_t is_room_get_seeded_collectible(IsGame* g, uint32_t seed);
IS_FN uint32_t is_item_pool_get_collectible(IsGame* g, int pool, int decrease, uint32_t seed);
IS_FN void is_item_pool_remove_collectible(IsGame* g, int id);
IS_FN void is_bomb_init(IsGame* g, IsEnt* e);
IS_FN void is_effect_init(IsGame* g, IsEnt* e);
IS_FN void is_bomb_damage(IsGame* g, V2 pos, float strength, float radius, int line_check,
    int source, uint64_t tear_flags, uint32_t dmg_flags, int friendly);

// A slot is free once its entity is gone and EntityList::Update's removal pass has also
// dropped it from the update list (until then the removed entity still holds the slot)
IS_FN int is_slot_free(const IsGame* g, int s) {
    if (g->ent[s].exists) {
        return 0;
    }
    for (int k = 0; k < g->n_order; k++) {
        if (g->order[k] == s) {
            return 0;
        }
    }
    return 1;
}

// the entity slot's NPCAI_Pathfinder cell-cost pool entry, defined with the pathfinder
IS_FN void is_pf_free_costs(IsGame* g, int s);

// Game::Spawn: a free slot holding a freshly constructed entity (EntityFactory::Create:
// every member at its default, zero), Init, then position/velocity, spawner,
// Room::AddEntity (appended to the update list, so this frame's update pass does not
// reach it)
IS_FN int is_spawn(IsGame* g, int type, int variant, int subtype, V2 pos, V2 vel, int spawner,
        uint32_t seed) {
    int s = 1;
    while (s < IS_MAX_ENT && !is_slot_free(g, s)) {
        s++;
    }
    if (s == IS_MAX_ENT) {
        return -1;
    }
    IsEnt* e = &g->ent[s];
    is_pf_free_costs(g, s);   // the slot's old NPC hands its cell costs back
    memset(e, 0, sizeof(*e));
    is_entity_init(g, e, type, variant, subtype, seed);
    if (type == 2) {
        is_tear_init(g, e);
    } else if (type == 9) {
        is_proj_init(g, e);
    } else if (type == 5) {
        is_pickup_init(g, e);
    } else if (type == 4) {
        is_bomb_init(g, e);
    } else if (type == 1000) {
        is_effect_init(g, e);
    } else if (type == 7) {
        is_laser_init(g, e);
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
    // EntityList::Add -> CountEntity
    g->room_enemies_new += is_can_shut_doors(e);
    g->room_bosses_new += is_boss(e);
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

IS_FN void is_sound(IsGame* g, int id, int delay);

IS_FN IS_NOINLINE void is_collide_with_grid(IsGame* g, IsEnt* e, int probe) {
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
            // Gurdy Jr. hits the wall audibly (volume from the impact, Entity::CollideWithGrid)
            is_sound(g, 0x1c, 2);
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

IS_FN void is_sound(IsGame* g, int id, int delay);
IS_FN int is_has_collectible(const IsPlayer* p, int id);
IS_FN int is_has_effect(const IsPlayer* p, int id);
IS_FN int is_num_held(const IsPlayer* p, int id);

// Entity_Player::control_bombs: a triggered bomb button drops a bomb of the player's
// variant with GetBombFlags (both item-based, so 0 and 0) and starts the 30-frame cooldown
IS_FN void is_player_control_bombs(IsGame* g, uint32_t pressed, int interp) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    if (0 < p->bomb_cooldown && !(e->flags & 0x4000)) {
        p->bomb_cooldown--;
        return;
    }
    if (!p->controls_enabled || 0 < p->controls_cooldown || !(pressed & IS_BTN_BOMB)) {
        return;
    }
    (void)interp;
    p->last_action_triggers |= 1;
    if (!(0 < p->num_bombs || p->golden_bomb) || 0 < p->bomb_cooldown) {
        return;
    }
    p->bomb_cooldown = 0x1e;
    assert(!is_has_collectible(p, 0x205));   // the fast bomb
    uint32_t seed = is_mt_u32(&g->mt);
    int s = is_spawn(g, 4, 0, 0, e->pos, v2_mul(e->vel, 0.1f), 0, seed);
    assert(g->ent[s].u.bomb.flags == 0);
    if (!p->golden_bomb) {
        p->num_bombs--;
    }
    is_sound(g, 0x28, 4);
}

// Entity_Player::control_movement (no items; ice from ice_frames, flag 0x80 cancels it)
IS_FN IS_NOINLINE void is_player_control_movement(IsEnt* e, IsPlayer* p, uint32_t held) {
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
IS_FN IS_NOINLINE void is_player_collide_with_grid(IsGame* g, IsEnt* e, int probe) {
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
// (arg: its slot); the frame's sync points (is_game_update): 'P' after a player update
// (arg: 1 on the odd frame), 'D' before an update-list entity's update (arg: slot; -1
// before the collisions), 'E' after a tear's, projectile's or pickup's update (arg:
// slot), 'R' after a render's draws.
typedef void (*IsHook)(IsGame* g, char kind, int arg);
// Declared for both passes: the device pass parses the host-side drivers that set it
// (the parity test), while is_hook's own use of it stays host-only
static IsHook is_hook_fn;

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

// Manager::PlaySound from inside an effect's Init: the replay draw belongs to the Init,
// whose MT the 'I' hook takes, so only the sound's replay delay is recorded ('s')
IS_FN void is_sound_in_init(IsGame* g, int id, int delay) {
    is_hook(g, 's', id << 8 | delay);
}

// ItemOverlay::Show: an overlay shown with no delay sets state 2, which pauses the game
// (Game::IsPaused) until its animation ends; the ones reached so far play GiantBook.anm2's
// "Appear" (34 frames: the layer's delays 9+15+9+1). ItemOverlay::Update runs each paused
// Game::Update and shows the next frame
IS_FN void is_item_overlay_show(IsGame* g, int id, int delay) {
    assert(id == 0x1d && delay == 0);   // the other overlays' animations are unported
    g->overlay_state = delay == 0 ? 2 : 1;
    g->overlay_frame = 0;
}

// Game::Spawn of a cosmetic effect, after the spawner's seed draw: Room::AddEntity still
// gives it the next entity Index
IS_FN void is_cosmetic_effect(IsGame* g, int variant) {
    g->next_index++;
    if (variant == 0x22) {
        // Entity_Effect::Init of the fart plays its sound (its replay draw is part of the
        // Init, whose MT the 'I' hook takes)
        is_sound_in_init(g, 0x25, 0x14);
    }
    if (variant == 1) {
        // the explosion's first update (next game frame) plays its blast sound
        assert(g->n_effect < 32);
        g->effect[g->n_effect].frame = g->frame + 1;
        g->effect[g->n_effect].ord = g->n_order;
        g->effect[g->n_effect].sound = 0xb6;
        g->effect[g->n_effect].seed = 0;
        g->n_effect++;
    }
    is_hook(g, 'I', variant);
}

IS_FN int is_room_damage_grid(IsGame* g, int i, int dmg);
IS_FN int is_vulnerable_enemy(const IsEnt* e);
IS_FN int is_frame(const IsGame* g, const IsEnt* e, int n, int off);
IS_FN V2 is_clamped_position_margins(const IsRoom* r, V2 p, float l, float t, float rr,
    float b);
IS_FN int is_check_line(const IsRoom* r, V2 a, V2 b, int mode, int path_limit, int walk_walls,
    int crush);
IS_FN void is_tear_update(IsGame* g, int s);

// Entity_Tear::trigger_collision: The Parasite's tear (0x40) splits into two that fly
// perpendicular to it, offset one velocity step back and updated at once. A tear dying by
// its own splash (0x800000000000000) splits only while it still falls. The other split
// flags are not ported: 0x2000000000000 spawns two tears in random directions,
// 0x20000000000000 fires three lasers.
IS_FN void is_tear_trigger_collision(IsGame* g, IsEnt* e) {
    IsTear* t = &e->u.tear;
    int splash = e->dead && (t->tear_flags & 0x800000000000000)
        && !(0.0f < t->falling_speed || t->falling_speed == 0.0f);
    if ((t->tear_flags & 0x40) && 1.0f < e->coll_damage
            && (t->height < -5.0f || splash)) {
        V2 perp = v2(e->vel.y, -e->vel.x);
        for (int i = 0; i < 2; i++) {
            uint32_t seed = is_mt_u32(&g->mt);
            int s = is_spawn(g, 2, 0, 0, v2_sub(e->pos, e->vel), perp, e->parent, seed);
            IsEnt* c = &g->ent[s];
            uint64_t flags;
            if (splash) {
                c->u.tear.height = -5.1f;
                c->u.tear.falling_accel = 2.0f;
                c->u.tear.falling_speed = t->falling_speed;
                c->coll_damage = e->coll_damage * 0.25f;
                c->u.tear.base_damage = c->coll_damage;
                is_tear_set_scale(c, t->scale * 0.5f);
                flags = t->tear_flags & 0xe5ffffffffffefffull;
            } else {
                c->u.tear.height = t->height / 1.5f;
                c->u.tear.falling_speed = t->falling_speed;
                c->coll_damage = e->coll_damage * 0.5f;
                c->u.tear.base_damage = c->coll_damage;
                is_tear_set_scale(c, t->scale * 0.5f);
                flags = t->tear_flags & 0xe5ffffffffffffffull;
            }
            c->u.tear.tear_flags = flags;
            c->parent = e->parent;
            is_tear_update(g, s);
            is_hook(g, 'E', s);   // the child's own update, inside the parent's
            perp = v2(-perp.x, -perp.y);
        }
    }
    assert(!(t->tear_flags & 0x2000000000000));    // paired split tears
    assert(!(t->tear_flags & 0x20000000000000));   // split lasers
}

// Entity_Tear::Update for a plain tear (no TearFlags): death on the floor or by a grid
// hit marked by the previous frame's grid pass (splash and removal on the next update),
// collision size from the scale, movement, then the damped fall
IS_FN IS_NOINLINE void is_tear_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsTear* t = &e->u.tear;
    if (g->frame - e->birth_frame == 1) {
        is_sound(g, 0x99, 2);
    }
    if (e->dead) {
        // the death splash: the switch on Variant picks the impact sound and the effect
        // variant (0x50/0x4f for a small tear, 0xc on the floor), then RandomU32 seeds the
        // spawn and a full-size splash gets its sprite rotation from Random(4)
        int snd, v;
        switch (e->variant) {
        case 0: case 3: case 5: case 6: case 7: case 10: case 0xb: case 0xe: case 0x10:
        case 0x13: case 0x15: case 0x18: case 0x1a: case 0x1b: case 0x1f: case 0x20:
        case 0x24:
            if (t->scale < 0.4f) {
                snd = 0x102;
                v = 0x50;
            } else if (t->scale < 0.8f) {
                snd = 0x102;
                v = 0x4f;
            } else if (t->height <= -5.0f) {
                snd = 0x96;
                v = 0xc;
            } else {
                snd = 0x102;
                v = 0xd;
            }
            break;
        case 1: case 0xc: case 0xf: case 0x11: case 0x19: case 0x21: case 0x22: case 0x23:
        case 0x25: case 0x26:
            snd = 0x96;
            v = 0xb;
            break;
        default:
            // variants 2, 4, 8, 0xd, 0x12, 0x14, 0x17, 0x1c, 0x1d and 0x1e splash with
            // Game::SpawnParticles bursts instead of an effect entity
            assert(0);
            snd = 0;
            v = 0;
        }
        if (snd != 0) {
            is_sound(g, snd, 2);
        }
        if (v != 0) {
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, v);
            if (v != 0x4f && v != 1 && v != 0x50) {
                is_random_n(&g->mt, 4);
            }
        }
        // then up to four droplets around it, each updated at once
        if (e->variant == 0x18 || e->variant == 0 || e->variant == 0x10 || e->variant == 0x1b
                || (0x21 <= e->variant && e->variant <= 0x26)) {
            int k = is_random_n(&g->mt, 5);
            if (e->variant == 0x1b && k < 3) {
                k = 3;
            }
            for (int i = 0; i < k; i++) {
                is_mt_u32(&g->mt);
                is_random(&g->mt);
                is_random(&g->mt);
                is_cosmetic_effect(g, 7);
                // the Evil Eye's (0x136) droplet tint draws a Random() of its own
                assert(!is_has_collectible(&g->player, 0x136));
                is_hook(g, 'U', 7);
            }
        }
        e->exists = 0;
        return;
    }
    if (t->tear_flags & 4) {
        if (e->target < 0) {
            for (int j = 0; j < g->n_order; j++) {
                int k = g->order[j];
                IsEnt* o = &g->ent[k];
                if (!is_vulnerable_enemy(o) || (o->flags & 0x20000000)) {
                    continue;
                }
                V2 d = v2_sub(v2_add(e->pos, v2_mul(e->vel, 5.0f)), o->pos);
                if (is_random_n(&g->mt, 2) != 0 && is_frame(g, e, 5, e->index)
                        && is_check_line(&g->room, e->pos, o->pos, 3, 0, 0, 0)
                        && v2_len_sq(d) < 10000.0f) {
                    int hit = 0;
                    for (int i = 0; i < t->n_hit; i++) {
                        hit |= t->hit[i] == o->index;
                    }
                    if (!hit) {
                        e->target = k;
                    }
                }
            }
        } else if (is_random_n(&g->mt, 2) == 0) {
            V2 d = v2_norm(v2_sub(e->pos, g->ent[e->target].pos));
            e->vel = v2_mul(v2_sub(e->vel, v2_mul(d, 2.0f)), t->homing_friction);
        }
    }
    assert(!(t->tear_flags & 0x80) || !(t->tear_flags & 0x1000000000000000ull));
    if ((t->tear_flags & 0x80) && t->wait_frames < 1) {
        e->coll_damage = v2_len(t->displacement) * 0.014f + e->coll_damage;
        t->base_scale = t->base_scale + 0.01f;
    }
    if (t->tear_flags & 1) {
        e->grid_coll = IS_EGC_NONE;
        if (is_random_n(&g->mt, 4) == 0) {
            int i = is_grid_index(&g->room, e->pos);
            if (i >= 0) {
                is_room_damage_grid(g, i, 1);
                assert(g->room.grid[i].type != 3);  // spectral tear grid trigger (grid slice)
            }
        }
    }
    // My Reflection (0x100): the tear is pulled back toward the player, and its fall
    // acceleration turns negative so it floats home
    if ((t->tear_flags & 0x100) && e->parent >= 0
            && !(t->tear_flags & 0x1000000000000000ull)) {
        assert(g->challenge == 0);   // a challenge's params +0xb8 variant pulls weaker
        V2 target = v2_add(g->ent[e->parent].pos, v2(0.0f, 2.0f));
        V2 d = v2_sub(e->pos, target);
        if (e->target_pos.x != 0.0f || e->target_pos.y != 0.0f) {
            d = v2_sub(e->pos, v2_sub(e->target_pos, v2(0.0f, 2.0f)));
        }
        e->vel = v2_mul(v2_sub(e->vel, v2_mul(v2_norm(d), 0.6f)), 0.98f);
        if (!(t->tear_flags & 0x800000000000000ull)) {
            t->falling_accel = (t->tear_flags & 0x1000) ? 0.15f : -0.045f;
        } else if (g->frame - e->birth_frame == 0) {
            t->falling_speed = t->falling_speed * 1.5f;
        }
    }
    const IsRoom* r = &g->room;
    float h = t->height;
    if (h <= -5.0f) {
        int i = is_grid_index(r, e->pos);
        int c = is_grid_collision(r, i);
        int wall = c == IS_GC_WALL || c == IS_GC_WALL_EXCEPT_PLAYER;
        int pit_path = c == IS_GC_WALL_EXCEPT_PLAYER && i >= 0 && r->grid[i].path == 3000;
        if (e->grid_hit && ((-60.0f < h && !(t->tear_flags & 1))
                || c == IS_GC_WALL || (wall && !pit_path))) {
            t->death_reason |= 1;
            e->dead = 1;
            if (wall) {
                t->death_reason |= 2;
            }
            is_tear_trigger_collision(g, e);
            // Entity_Tear::Update samples the centre and four neighbouring points in order.
            const V2 offsets[5] = {{0, 0}, {10, 0}, {0, 10}, {-10, 0}, {0, -10}};
            for (int j = 0; j < 5; j++) {
                int cell = is_grid_index(r, v2_add(e->pos, offsets[j]));
                if (cell >= 0 && is_room_damage_grid(g, cell, 1 + (e->coll_damage > 10.0f))) {
                    break;
                }
            }
        }
    } else {
        t->death_reason |= 4;
        e->dead = 1;
        is_tear_trigger_collision(g, e);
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

// KAGE::Math::Vector2::Rotated
IS_FN V2 v2_rotated(V2 v, float deg) {
    float s, c;
    is_sincosf(is_degrees_to_radians(deg), &s, &c);
    return v2(v.x * c - v.y * s, s * v.x + c * v.y);
}

IS_FN V2 is_axis_unit(V2 v) {
    if (fabsf(v.x) <= fabsf(v.y)) {
        return v2(0.0f, 0.0f <= v.y ? 1.0f : -1.0f);
    }
    return v2(v.x < 0.0f ? -1.0f : 1.0f, 0.0f);
}

// GetAxisAlignedUnitVector(eDirection): the four axes, zero for -1
IS_FN V2 is_axis_dir(int d) {
    static const float axes[4][2] = {{-1.0f, 0.0f}, {0.0f, -1.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
    if (d < 0) {
        return v2(0, 0);
    }
    return v2(axes[d][0], axes[d][1]);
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
    uint64_t flags = p->tear_flags;
    // GetTearHitParams: The Common Cold rolls separately for each tear.
    if (is_has_collectible(p, 0x67)) {
        int n = 4 - (int)(p->luck * 0.25f);
        if (is_random_n(&g->mt, n > 0 ? n : 1) == 0) {
            flags |= 0x10;
        }
    }
    uint32_t seed = is_mt_u32(&g->mt);
    int s = is_spawn(g, 2, 0, 0, v2_add(at, vel), vel, 0, seed);
    IsEnt* e = &g->ent[s];
    e->u.tear.height = p->tear_height;
    if (!(flags & 0x100000000000000ull)) {
        e->u.tear.falling_speed = is_random(&g->mt) * 0.2f - p->tear_falling_speed;
    } else {
        e->u.tear.falling_speed = p->tear_falling_speed;
    }
    e->coll_damage = dmg;
    e->u.tear.base_damage = dmg;
    e->u.tear.tear_flags = flags;
    is_tear_set_scale(e, scale);
    e->u.tear.falling_accel = p->tear_falling_accel;
    e->parent = 0;
    e->u.tear.tear_index = p->tear_counter++;
    is_tear_update(g, s);
    e->pos = v2_sub(e->pos, e->vel);
    p->shots++;
    return s;
}

IS_FN V2 is_from_angle(float deg);

// KAGE::Math::MapToRange: InverseLerp then an optional clamp, all float; an equal input
// pair logs and yields 0
IS_FN float is_map_to_range(float in, float in_min, float in_max, float out_min, float out_max,
        int clamp) {
    float t = in_min == in_max ? 0.0f : (in - in_min) / (in_max - in_min);
    if (clamp) {
        t = 0.0f <= t ? (t <= 1.0f ? t : 1.0f) : 0.0f;
    }
    return (out_max - out_min) * t + out_min;
}

// KAGE::Math::Vector2::GetAngleDegrees
IS_FN float is_angle_degrees(V2 v) {
    return is_atan2f(v.y, v.x) * 57.29578f;
}

// Entity_Player::GetMultiShotParams: the volley's shot counts and spread angles from the
// multishot collectibles, their temporary effects and ???'s player type (0xe)
IS_FN IS_NOINLINE void is_get_multishot_params(IsGame* g, IsMultiShot* o) {
    IsPlayer* p = &g->player;
    o->count = 0;
    o->per_row = 0;
    o->ang_a = 0.0f;
    o->ang_b = 0.0f;
    o->ang_a2 = 0.0f;
    o->ang_b2 = 0.0f;
    o->rows = 1;
    o->lateral = 0.0f;
    o->last = 0;
    // the seven one-shot items (Mutant Spider 0x99 and 0x76's kin) share one counter
    static const int16_t one[] = {0x76, 0x44, 0x72, 0x34, 0xa8, 0x149, 0x18b};
    int t = 0;
    for (int i = 0; i < 7; i++) {
        int n = is_num_held(p, one[i]) - 1;
        t += n < 0 ? 0 : n;
    }
    if (t != 0) {
        o->count = t + 1;
        o->ang_a = (float)t * 2.167f;
        o->ang_b = (float)t * 2.333f;
    }
    int i = is_num_held(p, 0xe5) - 1;
    if (0 <= i && i != 0) {
        o->count += i * 5;
        o->ang_a = (float)i * 2.4f + o->ang_a;
        o->ang_b = (float)i * 2.7f + o->ang_b;
    }
    int j = is_num_held(p, 0x99);
    if (j != 0) {
        o->count += j * 4;
        o->ang_a = (float)j * 6.5f + o->ang_a;
        o->ang_b = (float)j * 7.0f + o->ang_b;
    }
    // The Inner Eye (2) is the tears weapon's own multishot
    int k = is_num_held(p, 2) + is_has_effect(p, 2) + (p->player_type == 0xe);
    if (k != 0) {
        o->count += k * 3;
        o->ang_a = (float)k * 6.5f + o->ang_a;
        o->ang_b = (float)k * 7.0f + o->ang_b;
    }
    int l = is_num_held(p, 0xf5) + is_has_effect(p, 0xf5);
    if (2 < p->bookworm_count) {
        l += is_random_n(&g->mt, 4) == 0;
    }
    if (l != 0) {
        o->count += l * 2;
        o->ang_a = o->ang_a * 0.4f;
        o->ang_b = (float)l + (float)l + o->ang_b;
    }
    int m = is_num_held(p, 0x166) + is_has_effect(p, 0x166);
    i = o->count;
    if (m != 0) {
        o->rows = m * 2;
        o->ang_b = (float)m * 3.0f + o->ang_b;
        int rows = o->rows < 8 ? o->rows : 8;
        o->rows = rows;
        int count = m * 2 + o->count;
        if (count % rows != 0) {
            count += rows - count % rows;
        }
        o->count = count;
        float f = (float)m * 45.0f;
        o->lateral = 55.0f < f ? 55.0f : f;
        i = count;
    }

    if (i <= 0) {
        return;   // no multishot: the single shot path fires
    }
    if (p->conjoined < 3) {
        o->last = 0;
    } else {
        i = i + 2;
        o->count = i;
        o->last = m == 0;
    }
    if (0x10 < i) {
        i = 0x10;
    }
    o->per_row = i / o->rows;
    o->ang_a2 = o->ang_a * 2.4f;
    o->ang_b2 = o->ang_b * 2.14f;
    o->count = o->per_row * o->rows;
    if (90.0f < o->ang_a) {
        o->ang_a = 90.0f;
    }
    if (90.0f < o->ang_b) {
        o->ang_b = 90.0f;
    }
    if (90.0f < o->ang_a2) {
        o->ang_a2 = 90.0f;
    }
}

// Entity_Player::GetMultiShotPositionVelocity: one shot of the volley: its position offset
// from the muzzle and its velocity (the rows' lateral spread and the per-row angle)
IS_FN void is_multishot_shot(V2 dir, float speed, int i, int weapon, const IsMultiShot* m,
        V2* off, V2* vel) {
    float spread = m->ang_a;
    if ((unsigned)(weapon - 2) < 2) {
        spread = m->ang_b;
    } else if (weapon == 9) {
        spread = m->ang_a2;
    } else if (weapon == 4) {
        spread = m->ang_b2;
    } else if (weapon == 10) {
        spread = m->ang_b2 * 3.0f;
    }
    *off = v2(0, 0);
    if (!m->last || i < m->count - 2) {
        float a = 0.0f;
        if (1 < m->rows) {
            a = is_map_to_range((float)(i % m->rows), 0.0f, (float)m->rows - 1.0f, -m->lateral,
                m->lateral, 1);
        }
        V2 d = v2_rotated(dir, a);
        *vel = v2_mul(d, speed);
        if (1 < m->per_row) {
            if (weapon == 9 || weapon == 1 || weapon == 5) {
                float ang = is_map_to_range((float)(i / m->rows), 0.0f, (float)m->per_row - 1.0f,
                    -90.0f, 90.0f, 1);
                float len = v2_len(d);
                V2 o = is_from_angle(ang);
                o = v2(o.x * 1.15f, o.y * 0.8f);
                o = v2_mul(o, len);
                *off = v2_rotated(o, is_angle_degrees(d));
            }
            float a2 = is_map_to_range((float)(i / m->rows), 0.0f, (float)m->per_row - 1.0f,
                -spread, spread, 1);
            *vel = v2_rotated(*vel, a2);
        }
    } else if (i == m->count - 1) {
        *vel = v2_mul(v2_rotated(dir, 45.0f), speed);
    } else {
        *vel = v2_mul(v2_rotated(dir, -45.0f), speed);
    }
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
            if (is_has_collectible(p, 0xa9) || is_has_collectible(p, 0x95)) {
                at = e->pos;
            }
            if (is_has_collectible(p, 6) || is_has_effect(p, 6)
                    || is_has_collectible(p, 0x1b8)) {
                at = e->pos;
                if (p->head_frame_delay < 16) {
                    p->head_frame_delay = 16;
                }
            }
            IsMultiShot ms;
            is_get_multishot_params(g, &ms);
            if (0 < ms.per_row) {
                for (int i = 0; i < ms.per_row; i++) {
                    V2 off, vel;
                    is_multishot_shot(v, p->shot_speed, i, 1, &ms, &off, &vel);
                    is_player_fire_tear(g, v2_add(at, off), vel);
                }
            } else {
                is_player_fire_tear(g, at, v2_mul(v2_rotated(v, 0.0f), p->shot_speed));
            }
        }
    }
    p->fire_delay = fire_delay;
}

// Entity_Player::control_shooting, no items
IS_FN IS_NOINLINE void is_player_control_shooting(IsGame* g, uint32_t held, int interp) {
    IsPlayer* p = &g->player;
    V2 shoot = v2(0, 0);
    int any = 0, opposite = 0;
    // an item/hit animation blocks the shooting input unless the item animation finished
    // its "LiftItem"
    int read = !((p->extra_anim || p->extra_item)
        && !is_sprite_finished(&p->item_sprite, IS_AN_LiftItem));
    if (p->controls_enabled && p->controls_cooldown < 1 && read) {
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
    if (can && p->controls_enabled && p->controls_cooldown < 1 && !p->extra_anim
            && !p->extra_item) {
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

IS_FN void is_flush_queue_item(IsGame* g);
IS_FN void is_update_golden_hearts(IsGame* g);
IS_FN int is_holding_item(const IsPlayer* p);
IS_FN int is_item_visible(const IsPlayer* p);
IS_FN int is_has_collectible(const IsPlayer* p, int id);

// Entity_Player::Update (Isaac, no items): movement and shooting
IS_FN IS_NOINLINE void is_player_update(IsGame* g, uint32_t held, int interp) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    if (!interp) {
        is_sprite_update(&e->sprite);
        is_sprite_update(&p->item_sprite);
    }
    is_entity_integrate(e);
    if (e->flags & 0x80) {
        // Entity_Player::Update: the slow effect scales the next frame's friction by the
        // root of its speed factor (Entity::AddSlowing's, 0.9 by default)
        e->friction = e->friction * sqrtf(e->slow_speed);
    }
    if (p->extra_anim && is_sprite_finished(&e->sprite, -1)) {
        p->extra_anim = 0;
    }
    if (p->extra_item && is_sprite_finished(&p->item_sprite, -1)
            && !is_sprite_finished(&p->item_sprite, IS_AN_LiftItem)) {
        p->extra_item = 0;
        is_sprite_reset(&p->item_sprite);
    }
    p->ice_frames = (e->flags & 0x8000000) ? 60 : p->ice_frames - 1 < 0 ? 0 : p->ice_frames - 1;
    p->last_action_triggers = 0;
    if (!e->dead) {
        is_player_control_movement(e, p, held);
        is_player_control_bombs(g, interp ? g->pressed : 0, interp);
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
    if (!interp) {
        is_update_golden_hearts(g);  // Entity_Player::update_effects
    }
    // the item queue flushes when the item animation finishes or when the held item's
    // null frame stops being visible (the game flushes at the 36->37 "Pickup" step)
    int vis = is_item_visible(p);
    if (!interp && ((!p->extra_anim && !p->extra_item) || is_holding_item(p))) {
        if ((vis == 0 && p->held_visible) || (!p->extra_anim && !p->extra_item)) {
            is_flush_queue_item(g);
        }
    }
    p->held_visible = vis;
    // Entity_Player::UpdateFootEffects: every 6th frame (IsFrame skips flagged updates)
    // a moving player leaves a footprint, and splashes in rooms with water (cosmetic)
    if (!interp && e->variant == 0 && is_frame(g, e, 6, 0) && !p->can_fly
            && 0.16000001f < v2_len_sq(e->vel)) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 7);
        is_hook(g, 'U', 7);
        if (g->room.water > 0.0f && 1.0f < v2_len_sq(e->vel)) {
            is_mt_u32(&g->mt);
            is_sound_in_init(g, 0x18e, 2);
            is_cosmetic_effect(g, 99);
            is_hook(g, 'U', 99);
            int n = is_random_n(&g->mt, 5) + 3;
            for (int i = 0; i < n; i++) {
                is_mt_u32(&g->mt);
                (void)is_random(&g->mt);  // RandomUnitVector
                (void)is_random(&g->mt);  // velocity scale
                is_cosmetic_effect(g, 99);
                is_hook(g, 'U', 99);
            }
        }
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
IS_FN IS_NOINLINE int is_player_take_damage(IsGame* g, float amount, uint32_t flags) {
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
        is_sprite_reset(&p->item_sprite);   // PlayExtraAnimation resets the item ANM2
        e->sprite.speed = 1.0f;
        is_sprite_remove_overlay(&e->sprite);
        is_sprite_play(&e->sprite, IS_AN_Hit, 1);
        p->extra_anim = 1;
    }
    return 1;
}

// ---- NPCs ----

// NPCAI_Pathfinder::Reset, defined in the pathfinder section below (Entity_NPC::Init)
IS_FN void is_pf_reset(IsNpc* n);

// PersistentGameData::Unlocked, defined with the pickups below (the boss color roll)
IS_FN int is_unlocked(const IsGame* g, int id);

// Entity_NPC::Update's boss paths and the boss AIs, defined in the boss section below
IS_FN void is_npc_death_anim(IsGame* g, int s);
IS_FN void is_boss_death_remove(IsGame* g, int s);
IS_FN void is_ai_gurdy_jr(IsGame* g, int s);
IS_FN void is_ai_gurdy(IsGame* g, int s);
IS_FN void is_ai_widow(IsGame* g, int s);
IS_FN void is_ai_monstro(IsGame* g, int s);
IS_FN void is_ai_fistula(IsGame* g, int s);
IS_FN void is_ai_famine(IsGame* g, int s);
IS_FN void is_ai_gemini(IsGame* g, int s);
IS_FN void is_ai_larryjr(IsGame* g, int s);
IS_FN void is_ai_dingle(IsGame* g, int s);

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
    return !g->paused && !(e->flags & 0x4000) && (off + g->frame) % n == 0;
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
// entity's next Entity::Update. `src` is the slot of the entity whose EntityRef is stored
// with the entry (-1: a null ref). Returns whether it was taken.
IS_FN int is_take_damage(IsGame* g, IsEnt* e, float amount, uint32_t flags, int countdown,
        int src) {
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
    IsDamage* d = &e->damage[e->n_damage];
    d->amount = amount;
    d->flags = flags;
    d->src_type = src >= 0 ? g->ent[src].type : 0;
    d->src_spawner = src >= 0 ? g->ent[src].spawner_type : 0;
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
IS_FN IS_NOINLINE void is_blood_explode(IsGame* g, IsEnt* e) {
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
    if (!(e->flags & 0x4000) && (e->flags & 0x40) && e->status[3] % 20 == 1) {
        // The two-frame poison tint is cosmetic; TakeDamage queues the next update's damage.
        is_take_damage(g, e, g->player.tear_poison_damage, 0x8000, 30, -1);
    }
}

// Entity_NPC::load_entity_config's own part (after the base): the sprite stopped on the
// default animation's first frame, then the champion roll on an RNG from InitSeed
IS_FN IS_NOINLINE void is_npc_load_config(IsGame* g, IsEnt* e) {
    IsNpc* n = &e->u.npc;
    const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
    IsRng rng = is_rng(e->init_seed, 1);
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
    n->boss = 0;
    n->boss = c->boss;
    if (!n->boss && c->champion && !n->champion && !g->room_loaded
            && g->room_first_visit && is_rng_float(&rng) < chance) {
        n->champion = 1;
    }
    if (n->boss) {
        // a boss of a config with boss colors takes its SubType's entry, or rolls one when
        // spawned with subtype 0 (the "new boss color" costume roll on the room's spawn
        // seed; the trinket that doubles the chance is asserted away)
        const IsBossColor* bc = &IS_TAB(IS_BOSSCOLORS)[e->config];
        if (bc->n > 0) {
            if (e->subtype == 0 && is_unlocked(g, 3)) {
                float boss_chance = is_unlocked(g, 0x21) ? 0.3f : 0.1f;
                if (g->difficulty == 3) {
                    boss_chance = 0.6f;
                }
                assert(g->player.trinkets[0] != 5 && g->player.trinkets[1] != 5);
                IsRng brng = is_rng(g->room.spawn_seed, 5);
                if (is_rng_float(&brng) < boss_chance) {
                    e->subtype = is_rng_int(&brng, bc->n) + 1;
                }
                if (e->type == 0x2d && e->subtype == 2 && g->challenge == 0x1e) {
                    e->subtype = 0;
                }
            }
            if (0 < e->subtype && e->subtype <= bc->n) {
                const IsColor* col = &IS_TAB(IS_COLORS)[bc->first + e->subtype - 1];
                n->boss_color = col->idx < 0 || 0x16 < col->idx ? -1 : col->idx;
                n->scale = col->scale;
                e->max_hp = e->max_hp * col->hp;
                n->sprite_scale = n->scale * e->scale_now;
            }
        }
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
}

// Entity_NPC::Morph: change into another enemy, re-reading its config (only the champion
// path is left out: the sim has no champion enemies)
IS_FN void is_npc_morph(IsGame* g, int s, int type, int variant, int subtype, int color) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(color < 0 && !n->champion);
    if (e->type == type && e->variant == variant && e->subtype == subtype) {
        return;
    }
    e->type = type;
    e->variant = variant;
    e->subtype = subtype;
    n->champ_timer = 0;
    n->champ_phase = 0;
    n->champ_alpha = 1.0f;
    n->champion_friction = 1.0f;
    n->ee4 = 0;
    n->regen = 0;
    is_entity_load_config(g, e);
    is_npc_load_config(g, e);
    n->scale = 1.0f;
    n->sprite_scale = n->scale * e->scale_now;
    e->hp = e->max_hp < e->hp ? e->max_hp : e->hp;
    is_pf_reset(n);
}

// Entity_NPC::Init
IS_FN void is_npc_init(IsGame* g, IsEnt* e) {
    IsNpc* n = &e->u.npc;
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
    is_npc_load_config(g, e);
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
    n->ed0 = 0;
    n->ai_speed = 1.0f;
    is_pf_reset(n);
    if (n->boss) {
        g->room_bosses++;   // Room::TriggerBossSpawn
    }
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

// Game::SpawnParticles: each particle takes a seed and a unit direction, spawns its effect
// (whose Init draws are its own) and is updated at once; all cosmetic, only the draws stay
IS_FN void is_spawn_particles(IsGame* g, V2 p, int variant, int count) {
    for (int i = 0; i < count; i++) {
        is_mt_u32(&g->mt);
        is_random_unit_vector(g);
        is_cosmetic_effect(g, variant);
        is_hook(g, 'U', variant);
    }
}

// Entity_NPC::make_splat: a blood splat effect of the given size, updated at once (all
// cosmetic, only the seed draw and the effect's own Init draws stay)
IS_FN void is_make_splat(IsGame* g, V2 p, float size) {
    is_mt_u32(&g->mt);
    is_cosmetic_effect(g, 7);
    is_hook(g, 'U', 7);
}

// Entity_Projectile::Update: its sprite by variant and size, base movement (Entity::Update,
// velocity restored after), the death splash or explosion, the flag motion, then the fall;
// a shot marked dead (floor, wall) splashes on the next update
IS_FN IS_NOINLINE void is_proj_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsProj* p = &e->u.proj;
    assert(!(e->flags & 0x20));   // frozen
    // MIGAN (0x800) and CHARM (0x2000) only act where a tear damages an enemy, which an
    // enemy shot never does (its collision target is the player); the shot keeps them.
    // The eternal fire's shot (0x8000) only clears the grid collision class below
    assert(!(p->flags & ~0xa803ull));
    int v = e->variant;
    assert(v == 0 || v == 1 || v == 3 || v == 4 || v == 6);
    if (v == 1) {
        if (p->anim_key != 100) {
            p->anim_key = 100;  // ANM2::Play("Move"): cosmetic
        }
    } else {
        int k = (int)(p->scale * 3.0f + 3.0f);
        if (0xc < k) {
            k = 0xd;
        }
        if (p->anim_key != k) {
            p->anim_key = k;  // ANM2::Play("RegularTear%d"): cosmetic
        }
    }
    e->shadow = p->scale * IS_TAB(IS_CONFIGS)[e->config].shadow;
    V2 saved = e->vel;
    is_entity_update(g, e);
    e->vel = saved;
    if (e->dead) {
        if (p->flags & 2) {
            // EXPLOSIVE: an effect at once, then the blast (BombDamage) and the flag cleared
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
            is_bomb_damage(g, e->pos, 50.0f, 60.0f, 1, 0 <= e->parent ? e->parent : s, 0, 4, 0);
            p->flags &= ~2ull;
        } else if (v == 1) {
            // the psychic horf's shot bursts into eight shards
            is_random(&g->mt);  // the shard speed factor
            is_spawn_particles(g, e->pos, 0x23, 8);
        } else {
            // the splash: seed, effect Init, its rotation, the sound
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, v == 4 ? 0xd : v == 6 ? 0x66 : 0xb);
            is_random_n(&g->mt, 4);
            is_sound(g, -5.0f < p->height ? 0x102 : 0x96, 2);
        }
        is_remove(e);
        return;
    }
    if (p->flags & 1) {
        // SMART: home in on the first player, slower the stronger the homing
        const IsEnt* t = &g->ent[0];
        V2 to = v2_sub(v2_add(t->pos, v2_mul(t->vel, 0.5f)), e->pos);
        if (v2_len(to) < 100.0f) {
            V2 d = v2_norm(v2_sub(t->pos, e->pos));
            e->vel = v2_add(e->vel, v2_mul(v2_mul(d, 1.4f), p->homing));
            e->vel = v2_mul(e->vel, is_lerp(1.0f, 0.92f, p->homing));
        }
    }
    if (p->flags & 0x1800) {
        // ORBIT_CW/CCW: the shot circles its target at the speed it already has (both
        // flags lean counter-clockwise)
        V2 r = v2_sub(e->pos, e->target_pos);
        V2 t = v2(-r.y, r.x);
        if (p->flags & 0x1000) {
            t = v2(-t.x, -t.y);
        }
        float speed = v2_len(e->vel);
        e->vel = v2_mul(v2_norm(v2_add(v2_mul(r, 0.5f), t)), speed);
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
IS_FN IS_NOINLINE int is_fire_projectiles(IsGame* g, int npc, V2 at, V2 v, int mode,
        const IsParams* q, int16_t* out) {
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

// Room grid helpers of the pathfinder section below (CheckLine needs them there)
IS_FN int is_room_grid_path(const IsRoom* r, int i);
IS_FN int is_grid_crushable(const IsRoom* r, int i);

// Room::CheckLine: 10-unit steps from a towards b. Modes 0 (a wide line) and 3 (shots)
// sample a 10x10 box and pits do not block shots; mode 1 samples the point and mode 2 the
// cell's grid entity; up to 8 steps over path-blocked cells pass. Crushable grid entities
// do not block when crush is set (mode 2 also lets walls through with walk_walls)
IS_FN IS_NOINLINE int is_check_line(const IsRoom* r, V2 a, V2 b, int mode, int path_limit,
        int walk_walls, int crush) {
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
                if (is_room_grid_path(r, i) <= path_limit) {
                    continue;
                }
                if (!crush || (uint32_t)i >= 0x1c0 || r->grid[i].type == IS_GRID_NULL
                        || is_grid_crushable(r, i)) {
                    blocked++;
                }
            }
        } else if (mode == 1) {
            int i = is_grid_index(r, p);
            if (is_grid_collision(r, i) != IS_GC_NONE) {
                return 0;
            }
            if (i != start) {
                blocked += path_limit < is_room_grid_path(r, i);
            }
        } else {
            assert(mode == 2);
            int i = is_grid_index(r, p);
            int c = is_grid_collision(r, i);
            int t = (uint32_t)i < 0x1c0 ? r->grid[i].type : IS_GRID_NULL;
            int pass = c == IS_GC_NONE || c == IS_GC_PIT || c == IS_GC_OBJECT || c == IS_GC_SOLID;
            if (t == IS_GRID_NULL) {
                if (!pass) {
                    return 0;
                }
            } else if (t == IS_GRID_ROCKB) {
                return 0;
            } else if (t != IS_GRID_DOOR && (t != IS_GRID_WALL || !walk_walls)) {
                if (!pass) {
                    return 0;
                }
            } else if (is_grid_crushable(r, i) && crush) {
                return 0;
            }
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
            if (v2_len_sq(d) < range * range && (is_check_line(&g->room, e->pos, t->pos, 3, 0, 0, 0)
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

// ---- Lasers (Entity_Laser) ----

// Room::GetClampedPosition's margins form (the flying enemies' section) and
// Vector2::FromAngle (the pickups' section)
IS_FN V2 is_clamped_position_margins(const IsRoom* r, V2 p, float l, float t, float rr, float b);
IS_FN V2 is_from_angle(float deg);

// Entity_Laser::IsPlayerLaser: a beam of the player's team, by its parent or its spawner
IS_FN int is_laser_is_player(const IsGame* g, const IsEnt* e) {
    if (0 <= e->parent) {
        const IsEnt* p = &g->ent[e->parent];
        if (p->type == 2) {
            if (p->spawner_type == 1) {
                return 1;
            }
        } else if (p->type == 3 || p->type == 1) {
            return 1;
        }
    }
    return e->spawner_type == 1 || e->spawner_type == 3;
}

// Entity_Laser::CanDamageEntity: an enemy beam hits the player and vulnerable enemies, a
// player beam the enemies (and 0x21/0xf5/0x124 on contact), and a charmed spawner's beam
// reaches across teams; a familiar of variant 0x3e/0x43 is always hit
IS_FN int is_laser_can_damage(const IsGame* g, const IsEnt* e, int os) {
    const IsEnt* o = &g->ent[os];
    int own = 0, cross = 0;
    if (0 <= e->parent) {
        own = g->ent[e->parent].type;
        cross = (g->ent[e->parent].flags & 0x100) != 0;   // a charmed spawner: no team check
    }
    int t = o->type;
    int special = 0;
    if (t == 3) {
        special = 1;
        if (o->variant != 0x3e) {
            special = o->variant == 0x43;
        }
    }
    int hit = 0;
    if ((e->parent != os && !o->dead && o->ent_coll != 0 && 0.0f < o->max_hp) || special) {
        if (own != t || cross) {
            if (!is_laser_is_player(g, e)) {
                hit = t == 1 || is_vulnerable_enemy(o);
            } else {
                int v = is_vulnerable_enemy(o);
                if (!v || (o->flags & 0x20000000)) {
                    v = 0;
                    if (o->ent_coll != 0) {
                        v = 1;
                        if (t != 0x21 && t != 0x124) {
                            v = t == 0xf5;
                        }
                    }
                }
                hit = v;
            }
        }
    }
    return hit;
}

// Entity_Laser::play_sound: the beam's start sound by variant and parent (a beam of a beam
// is silent, as is an invisible one)
IS_FN void is_laser_play_sound(IsGame* g, const IsEnt* e) {
    const IsLaser* l = &e->u.laser;
    if (l->c87b != 0 || e->visible == 0) {
        return;
    }
    int pt = -1;
    if (0 <= e->parent) {
        pt = g->ent[e->parent].type;
        if (pt == 7) {
            return;
        }
    }
    int v = e->variant;
    if (v == 1 || v == 8 || v == 9) {
        if (0 <= e->parent) {
            if (pt == 0x31 || pt == 0x2b) {
                is_sound(g, 7, 2);
                return;
            }
            if (pt == 1) {
                if (e->subtype != 0) {
                    return;
                }
                is_sound(g, 7, 2);
                return;
            }
            if (pt == 0x54) {
                is_sound(g, 0xd3, 2);
                return;
            }
            if (pt == 0x3c) {
                is_sound(g, 0x85, 2);
                return;
            }
        }
        is_sound(g, 5, 2);   // the fall-through of the case block into variant 3's
    } else if (v == 3) {
        is_sound(g, 5, 2);
    } else if (v == 2) {
        if (0 <= e->parent) {
            if (pt == 1) {
                if (e->subtype != 0) {
                    return;
                }
                is_sound(g, 0x85, 2);
                return;
            }
            if (pt == 0xc9) {
                is_sound(g, 0x85, 0x1e);
                return;
            }
        }
        is_sound(g, 0x85, 2);
    } else if (v == 5) {
        is_sound(g, 0x85, 2);
    } else if (v == 6) {
        is_sound(g, 0xef, 2);
    }
}

// Entity_Laser::spawn_impact: the beam's head effect (1000.0x32), parented to the beam and
// updated at once; variant 2 draws its facing and rotation. All cosmetic beyond the draws
IS_FN void is_laser_spawn_impact(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    int v = e->variant;
    if (v == 4) {
        return;
    }
    if (v == 2 && e->subtype != 4) {
        (void)is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x32);
        is_hook(g, 'U', 0x32);
        (void)is_random_n(&g->mt, 2);   // FlipX
        (void)is_random_n(&g->mt, 4);   // sprite rotation, 90 degrees a step
        return;
    }
    if ((v == 3 || v == 1 || v == 9 || (v == 6 && (e->spawner_type == 0x19a
            || e->spawner_type == 1))) && e->subtype == 0) {
        // the effect's subtype (2 for variant 3, 4 for a fading variant 6, 3 for the
        // Cage's visor) only picks its sprite
        (void)is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x32);
        is_hook(g, 'U', 0x32);
    }
}

// Entity_Laser::CalculateEndPoint: the beam's far end. The start is clamped a unit inside
// the room grown by the margin; the 1200-unit ray from it is then cut along its own line at
// the first boundary of that box it crosses (so an angled beam ends where it leaves the box,
// not at the corner its clamped coordinates would give), and the result is clamped
IS_FN V2 is_laser_end_point(const IsGame* g, V2 start, V2 dir, V2 off, float margin) {
    const IsRoom* r = &g->room;
    assert((uint32_t)(r->shape - 9) > 3);   // an L-shaped room cuts its notches as well
    // the players' clip is challenge 30's (Pitch Black)
    assert(g->challenge != 0x1e);
    float minx = (r->left - off.x) - margin;
    float miny = (r->top - off.y) - margin;
    float maxx = margin + (r->right - off.x);
    float maxy = margin + (r->bottom - off.y);
    V2 p;
    p.x = maxx - 1.0f <= start.x ? maxx - 1.0f : start.x;
    p.y = maxy - 1.0f <= start.y ? maxy - 1.0f : start.y;
    if (minx + 1.0f >= p.x) {
        p.x = minx + 1.0f;
    }
    if (miny + 1.0f >= p.y) {
        p.y = miny + 1.0f;
    }
    V2 a = v2_add(p, v2_mul(dir, 1200.0f));
    float ay;
    if (minx <= a.x) {
        ay = a.y;
        if (maxx < a.x) {
            ay = (a.y - p.y) * (maxx - p.x) / (a.x - p.x) + p.y;
            a.y = ay;
            a.x = maxx;
        }
    } else {
        a.y = (a.y - p.y) * (minx - p.x) / (a.x - p.x) + p.y;
        a.x = minx;
        ay = a.y;
    }
    if (miny <= ay) {
        if (maxy < ay) {
            a.y = maxy;
            a.x = (a.x - p.x) * (maxy - p.y) / (ay - p.y) + p.x;
        }
    } else {
        a.y = miny;
        a.x = (a.x - p.x) * (miny - p.y) / (ay - p.y) + p.x;
    }
    a.x = maxx <= a.x ? maxx : a.x;
    a.x = a.x <= minx ? minx : a.x;
    a.y = maxy <= a.y ? maxy : a.y;
    a.y = a.y <= miny ? miny : a.y;
    return a;
}

// Entity_Laser::do_damage: the player always takes a point of damage per hit (flags 8, 30
// frames), everything else the beam's CollisionDamage; OneHit clears it after the hit
IS_FN void is_laser_do_damage(IsGame* g, int s, int os, float dmg, int full) {
    IsEnt* e = &g->ent[s];
    IsEnt* o = &g->ent[os];
    assert(e->subtype == 0);   // a circle laser (SubType 1..3) is the player's
    if (o->type == 1) {
        is_player_take_damage(g, 1.0f, 8);
    } else {
        assert(o->type != 3);   // a familiar's damage goes through its own child entity
        is_take_damage(g, o, dmg, full ? 0x4008 : 8, 0x1e, s);
    }
    // the rider flags of a player laser's hits (slow, poison, freeze, ...) are the items'
    assert(e->spawner_type != 1);
}

// Entity_Laser::damage_grid: only a player beam damages the grid entities it crosses
IS_FN void is_laser_damage_grid(IsGame* g, int s, int dmg, V2 off) {
    IsEnt* e = &g->ent[s];
    assert(!e->u.laser.sample);   // sampled beams sweep their samples instead
    if (!is_laser_is_player(g, e)) {
        return;
    }
    V2 dir = is_from_angle(e->u.laser.angle);
    const IsRoom* r = &g->room;
    int n = r->w * r->h;
    for (int i = 0; i < n; i++) {
        if (0x1c0 <= i || r->grid[i].type == IS_GRID_NULL) {
            continue;
        }
        V2 d = v2_add(v2_sub(is_grid_pos(r, i), e->pos), off);
        if (fabsf(dir.y * d.x + dir.x * d.y) < e->size + 15.0f
                && 0.0f < d.x * dir.x + d.y * dir.y) {
            is_room_damage_grid(g, i, dmg);
        }
    }
}

// Entity_Laser::damage_entities: the straight beam's collision, an oriented box check
// along the beam (in double: LaserLength + |PositionOffset.Y| against the along distance)
IS_FN void is_laser_damage_entities(IsGame* g, int s, float dmg) {
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    assert(!l->sample);   // a sampled beam tests its samples (HomingLaser)
    assert(e->spawner_type != 1);   // a player beam's damage modifiers are the items'
    V2 dir = is_from_angle(l->angle);
    int n = g->n_order;
    for (int k = 0; k < n; k++) {
        int os = g->order[k];
        if (!is_laser_can_damage(g, e, os)) {
            continue;
        }
        IsEnt* o = &g->ent[os];
        V2 d = v2_sub(o->pos, e->pos);
        float size = e->variant == 4 ? v2_len(d) * 0.1f : o->size + e->size;
        float perp = fabsf(d.x * dir.y - dir.x * d.y);
        float dot = d.x * dir.x + d.y * dir.y;
        if (size <= perp || dot <= 0.0f
                || (double)l->length + (double)fabsf(l->offset.y) <= (double)dot) {
            continue;
        }
        is_laser_do_damage(g, s, os, dmg, 0);
    }
}

// Entity_Laser::damage: the grid along the beam, then the entities; OneHit empties the
// CollisionDamage so only the frame's first hit counts
IS_FN void is_laser_damage(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    assert(e->subtype == 0);
    assert(!(l->tear_flags & 0x200080));   // the distance-scaled beams are circle lasers
    V2 off = v2_mul(l->offset, 0.8f);
    is_laser_damage_grid(g, s, 1, off);
    is_laser_damage_entities(g, s, e->coll_damage);
    if (l->one_hit) {
        e->coll_damage = 0.0f;
    }
}

// Entity_Laser::update_laser for a straight beam: the parent follow, variant 2's angle
// jitter, the endpoint along the room's clamp, the max distance and the beam length, the
// parent's death, the shrink, then the damage, the timeout and the active rotation. The
// sampled beams (HomingLaser) are player-only and stay asserted.
IS_FN IS_NOINLINE void is_laser_update_laser(IsGame* g, int s, int interpolated) {
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    assert(!l->sample);
    assert(e->subtype == 0);
    if (0 <= e->parent && !l->no_follow) {
        if (!v2_is_zero(e->target_pos)) {
            e->pos = e->target_pos;
        } else {
            const IsEnt* p = &g->ent[e->parent];
            if (p->type == 1) {
                // the player's own beam rides the shooting animation's offset too
                e->pos = v2_add(v2_add(p->pos, l->parent_offset), g->player.tears_offset);
            } else if (e->spawner_type == 1) {
                e->pos = p->pos;
            } else {
                e->pos = v2_add(p->pos, l->parent_offset);
            }
        }
    }
    if (e->variant == 2) {
        l->angle = (is_random(&g->mt) - is_random(&g->mt)) * 3.0f + l->start_angle;
    }
    int v = e->variant;
    if ((uint32_t)(v - 1) < 3 || v == 5 || v == 7 || v == 8 || v == 9) {
        V2 start = v2_add(e->pos, l->offset);
        V2 dir = is_from_angle(l->angle);
        if (e->grid_coll == 6) {
            assert(0);   // Room::GetLaserTarget (the Vis sisters' beams)
        } else if (e->grid_coll == IS_EGC_WALLS) {
            l->end = is_laser_end_point(g, start, dir, v2(0.0f, 0.0f), 20.0f);
        } else {
            l->end = v2_add(start, v2_mul(dir, 1000.0f));
        }
        if (0.0f < l->max_distance) {
            float d2 = v2_dist_sq(l->end, start);
            float m = l->max_distance;
            if (m * m < d2) {
                l->end = v2_add(start, v2_resize(v2_sub(l->end, start), m));
            }
        }
        l->length = v2_len(v2_sub(l->end, start));
        // the head effect tracks the beam's far end (cosmetic)
    }
    if (0 <= e->parent) {
        const IsEnt* p = &g->ent[e->parent];
        if (p->dead) {
            e->dead = 1;
            if (p->type == e->type && !p->exists) {
                is_remove(e);
            }
        }
    }
    // a dead or expiring beam: variants 4 and 2 vanish at once, the others fade out
    if (e->dead || l->shrink) {
        if (e->variant == 4 || e->variant == 2) {
            is_remove(e);
        } else {
            l->sprite_scale = l->sprite_scale * 0.895f;
            if (l->sprite_scale < 0.08f) {
                is_remove(e);
            }
        }
    }
    if (!interpolated && e->variant != 7 && !e->dead
            && is_frame(g, e, 2, 0) && 0 < is_frame_count(g, e)) {
        is_laser_damage(g, s);
    }
    if (!interpolated && 0 < l->timeout && l->timeout-- == 1) {
        if (v == 9 || v == 1 || v == 3 || (v == 6 && e->spawner_type == 1)) {
            l->shrink = 1;
        } else {
            e->dead = 1;
        }
    }
    if (l->rotating) {
        if (l->rot_delay == 0) {
            float rd = l->rot_degrees;
            int left = 0;
            if (rd > 0.0f || rd < 0.0f) {
                float half = l->rot_speed * 0.5f;
                float ang = half + l->angle;
                l->rot_degrees = rd - half;
                l->angle = ang;
                e->sprite_rotation = is_normalize_angle(ang - 90.0f);
                left = l->rot_degrees > 0.0f || l->rot_degrees < 0.0f;
            }
            if (!left) {
                l->rotating = 0;
            }
        } else {
            l->rot_delay--;
        }
    }
    l->last_angle = l->angle;
}

// Entity_Laser::Init: the config's animation (visual) and the beam's defaults. The
// SpriteScale the shrink fades is not touched by any Init in the game, so it keeps what
// the pool slot had (a fresh slot's 0); is_spawn's clear stands in for it here.
IS_FN void is_laser_init(IsGame* g, IsEnt* e) {
    IsLaser* l = &e->u.laser;
    if (e->config >= 0) {
        is_sprite_load(&e->sprite, IS_TAB(IS_CONFIGS)[e->config].anm2);
        // ANM2::Play of the file's default animation: the beam's clock steers nothing
    }
    l->c87b = 0;
    l->parent_offset = v2(0, 0);
    l->angle = 0.0f;
    l->start_angle = 0.0f;
    l->last_angle = 0.0f;
    l->depth = 0.0f;
    l->tear_flags = 0;
    l->timeout = 0;
    l->first_update = 1;
    e->grid_coll = IS_EGC_WALLS;
    l->sample = 0;
    l->length = 0.0f;
    l->curve = 0.0f;
    l->shrink = 0;
    l->rotating = 0;
    l->homing_type = 0;
    l->max_distance = 0.0f;
    l->radius = 80.0f;
    l->no_follow = 0;
    l->multidim = 0;
    l->c878 = 0;
    l->rot_delay = 0;
    l->end = v2(0, 0);
    l->one_hit = 0;
    l->black_hp_chance = 0.0f;
    l->grid_hit = 0;
    l->sprite_scale = 1.0f;   // Entity::Init's SetScale(1): a fresh beam's SpriteScale
    (void)g;
}

// Entity_Laser::init_laser: the start sound, the offset and impact effect, then the beam's
// end and length; an actively rotating beam of a player team takes the sampled path
IS_FN IS_NOINLINE void is_laser_init_laser(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    is_laser_play_sound(g, e);
    float angle = l->angle;
    if (e->variant == 4) {
        // the prism's beam keeps its angle and a fixed length
        e->sprite_rotation = angle;
        l->length = 300.0f;
        l->end = v2_add(v2_add(e->pos, l->offset), v2_mul(is_from_angle(angle), l->length));
        return;
    }
    V2 dir;
    is_sincosf(is_degrees_to_radians(angle), &dir.y, &dir.x);
    if (fabsf(dir.x) < 0.0001f) {
        dir.x = 0.0f;
    }
    if (fabsf(dir.y) < 0.0001f) {
        dir.y = 0.0f;
    }
    is_laser_spawn_impact(g, s);
    if (0 <= e->parent && e->variant != 7) {
        // the sampled (HomingLaser) path belongs to player beams and to the enemies whose
        // beam is inner or actively rotating; the others take the plain end point below
        const IsEnt* p = &g->ent[e->parent];
        int pt = p->type;
        int other = pt != 1 && e->spawner_type != 1 && pt != 0x3e && pt != 0x107
            && pt != 0x10c && pt != 0x19a;
        int sampled;
        if (!other) {
            sampled = 1;
        } else if (pt == 0x104) {
            sampled = p->subtype == 2 ? 1 : l->rotating;
        } else if (pt == 3 && (p->variant == 0x78 || (l->tear_flags & 4) != 0)) {
            sampled = 1;
        } else {
            sampled = l->rotating;
        }
        assert(!sampled);   // the sampled HomingLaser beams are unported
    }
    V2 start = v2_add(e->pos, l->offset);
    if (e->grid_coll == 6) {
        assert(0);   // Room::GetLaserTarget (the Vis sisters' beams)
    } else if (e->grid_coll == IS_EGC_WALLS) {
        // init_laser passes the offset and re-adds it to the end; an update passes Zero
        l->end = v2_add(is_laser_end_point(g, start, dir, l->offset, 20.0f), l->offset);
    } else {
        l->end = v2_add(start, v2_mul(dir, 1000.0f));
    }
    if (0.0f < l->max_distance) {
        float d2 = v2_dist_sq(l->end, start);
        float m = l->max_distance;
        if (m * m < d2) {
            l->end = v2_add(start, v2_resize(v2_sub(l->end, start), m));
        }
    }
    float len = v2_len(v2_sub(l->end, start));
    l->length = len;
    if (e->variant == 6) {
        if (e->spawner_type == 0x19a) {
            float m = 88.0f;
            l->length = m <= len ? len : m;
        } else {
            l->length = len + 100.0f;
        }
    }
    e->sprite_rotation = l->angle - 90.0f;
    is_laser_update_laser(g, s, 0);
}

// Entity_Laser::ShootAngle: a beam of the variant at the position, angled and timed; a
// parent makes the beam ride it (TargetPosition freezes the spawn position)
IS_FN int is_laser_shoot_angle(IsGame* g, int variant, V2 pos, float angle, int timeout,
        V2 offset, int parent) {
    uint32_t seed = is_mt_u32(&g->mt);
    int s = is_spawn(g, 7, variant, 0, pos, v2(0, 0), parent, seed);
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    l->angle = angle;
    l->timeout = timeout;
    l->start_angle = angle;
    l->offset = offset;
    if (0 <= parent) {
        e->spawner_ent = parent;
        e->parent = parent;
        l->parent_offset = v2_sub(e->pos, g->ent[parent].pos);
    }
    return s;
}

// Entity::ClearReferences' effect on the beams: the refs registered by SetParent and
// friends become NULL when the entity they name is removed (the game walks the removed
// entity's incoming-reference set in the same frame's sweep)
IS_FN void is_clear_laser_refs(IsGame* g, int dead) {
    for (int s = 0; s < IS_MAX_ENT; s++) {
        IsEnt* e = &g->ent[s];
        if (!e->exists || e->type != 7) {
            continue;
        }
        if (e->parent == dead) {
            e->parent = -1;
        }
        if (e->spawner_ent == dead) {
            e->spawner_ent = -1;
        }
        if (e->target == dead) {
            e->target = -1;
        }
    }
}

// Entity_Laser::Update (LuaEngine::PostLaserUpdate runs at the end of it, so every call
// leaves a 'U' record, also the ones an AI makes right after ShootAngle)
IS_FN void is_laser_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsLaser* l = &e->u.laser;
    l->grid_hit = 0;
    if (l->first_update) {
        // the Cage's visor beam loads another sheet (visual only)
        assert(!(e->spawner_type == 0x27 && 0 <= e->parent
            && g->ent[e->parent].spawner_type == 0x109));
        is_laser_init_laser(g, s);
        l->first_update = 0;
    } else {
        is_laser_update_laser(g, s, 0);
        is_entity_update(g, e);
    }
    is_hook(g, 'E', s);
}

// ---- Pathfinder (NPCAI_Pathfinder) ----

// The room's path weights (Room+0xe98, 448 ints). Room::GetGridPath / SetGridPath
IS_FN int is_room_grid_path(const IsRoom* r, int i) {
    return (uint32_t)i < 0x1c0 ? r->grid[i].path : 0;
}

IS_FN void is_room_set_grid_path(IsRoom* r, int i, int w) {
    if ((uint32_t)i < 0x1c0) {
        r->grid[i].path = (int16_t)w;
    }
}

// Room::GetGridPath(Vector2): 0 off the grid
IS_FN int is_room_grid_path_at(const IsRoom* r, V2 p) {
    int i = is_grid_index(r, p);
    return i < 0 ? 0 : r->grid[i].path;
}

// Room::GetGridCollision(Vector2)
IS_FN int is_grid_collision_at(const IsRoom* r, V2 p) {
    return is_grid_collision(r, is_grid_index(r, p));
}

// Room::GetGridIndex(int x, int y)
IS_FN int is_grid_xy(const IsRoom* r, int x, int y) {
    if (x < 0 || y < 0 || r->w <= x || r->h <= y) {
        return -1;
    }
    return x + y * r->w;
}

// Room::Update: every third game frame each weight in 1..900 drops by 100, so the paths
// NPCs leave behind fade
IS_FN void is_room_path_decay(IsGame* g) {
    if (g->frame % 3 != 0) {
        return;
    }
    for (int i = 0; i < g->room.w * g->room.h; i++) {
        int w = g->room.grid[i].path;
        if ((uint32_t)(w - 1) < 900) {
            w -= 100;
            g->room.grid[i].path = (int16_t)(w < 0 ? 0 : w);
        }
    }
}

// GridEntity::IsEasyCrushableOrWalkable: rocks, rock rubble and poop can be walked over
// by an NPC with CanCrushRocks (golden poop cannot)
IS_FN int is_grid_easy_crushable(const IsRoom* r, int i) {
    if ((uint32_t)i >= 0x1c0 || r->grid[i].path < 1) {
        return 1;
    }
    int t = r->grid[i].type;
    if (t == IS_GRID_ROCK || t == IS_GRID_ROCK_ALT || t == IS_GRID_ROCKT
            || t == IS_GRID_ROCK_SS) {
        return 1;
    }
    if (t == IS_GRID_POOP) {
        return r->grid[i].variant != 1;
    }
    return 0;
}

// GridEntity::IsDangerousCrushableOrWalkable: TNT and spikes (and golden poop) are
// walkable at a heavy path cost
IS_FN int is_grid_dangerous_crushable(const IsRoom* r, int i) {
    if ((uint32_t)i >= 0x1c0 || r->grid[i].path <= 999) {
        return 1;
    }
    int t = r->grid[i].type;
    if (t == IS_GRID_ROCK_BOMB || t == IS_GRID_TNT || t == IS_GRID_SPIKES
            || t == IS_GRID_SPIKES_ONOFF) {
        return 1;
    }
    if (t == IS_GRID_POOP) {
        return r->grid[i].variant == 1;
    }
    return 0;
}

IS_FN int is_grid_crushable(const IsRoom* r, int i) {
    return is_grid_easy_crushable(r, i) || is_grid_dangerous_crushable(r, i);
}

// Room::FindFreePickupSpawnPosition(pos, radius, check_enemies): growing rings around
// pos until a cell with weight < 600 whose centre is clear of entities is found; gives up
// after 100 tries with the position clamped 20 units inside the room
IS_FN V2 is_find_free_spawn(const IsGame* g, V2 pos, float radius, int enemies) {
    const IsRoom* r = &g->room;
    IsRng rng = is_rng(0x441c1dfd, 3);
    V2 at = v2(0, 0);
    int idx = -1;
    for (int tries = 100;;) {
        V2 cur = at;
        int c = is_grid_collision_at(r, cur);
        int retry = c != IS_GC_NONE;
        if (!retry) {
            int i = is_grid_index(r, cur);
            retry = i < 0 || (r->grid[i].type == IS_GRID_TRAPDOOR
                || r->grid[i].type == IS_GRID_STAIRS
                || r->grid[i].type == IS_GRID_PRESSURE_PLATE);
        }
        retry = retry || idx < 0 || 599 < r->grid[idx].path;
        if (!retry) {
            return cur;
        }
        if (--tries == -1) {
            break;
        }
        radius = radius <= 500.0f ? radius + 5.0f : radius;
        float deg = is_rng_float(&rng) * 360.0f;
        float sn, cs;
        is_sincosf(is_degrees_to_radians(deg), &sn, &cs);
        V2 cand = v2_add(pos, v2_mul(v2(cs, sn), radius));
        at = cand;
        V2 cl = is_clamped_margin(r, at, 0.0f, 0.0f);
        if (cl.x != at.x || cl.y != at.y) {
            continue;
        }
        idx = is_grid_index(r, at);
        if (idx < 0 || 600 <= r->grid[idx].path) {
            continue;
        }
        at = is_grid_pos(r, idx);
        for (int k = 0; k < g->n_order; k++) {
            const IsEnt* e = &g->ent[g->order[k]];
            int t = e->type;
            if (t == 5 || t == 4 || t == 6 || (enemies && (is_enemy(e) || t == 1))) {
                if (v2_dist(e->pos, at) < 20.0f) {
                    idx = -1;
                }
            }
        }
    }
    V2 cl = is_clamped_margin(r, pos, 20.0f, 20.0f);
    return is_grid_pos(r, is_grid_index(r, cl));
}

// NPCAI_Pathfinder::Reset (the evasion set is not touched)
// The EvadeTarget cell set (NPCAI_Pathfinder+0x750, a std::set<int> in the game): the
// off-the-grid -1 shifted to 0, then the cell index
IS_FN int is_pf_seen_has(const IsNpc* n, int i) {
    int b = i + 1;
    return (int)((n->pf.seen[b >> 6] >> (b & 63)) & 1);
}

IS_FN void is_pf_seen_add(IsNpc* n, int i) {
    int b = i + 1;
    n->pf.seen[b >> 6] |= 1ull << (b & 63);
}

// The NPC's cell costs, reserving a pool entry on first use (FindGridPath's search grid;
// the neighbour step reads it back on later frames, so it outlives the call)
IS_FN int16_t* is_pf_costs(IsGame* g, int s) {
    if (!g->pf_cost_own[s]) {
        int k = 0;
        while (k < IS_MAX_PF_COSTS && g->pf_cost_used[k]) {
            k++;
        }
        assert(k < IS_MAX_PF_COSTS);   // more NPCs searching at once than the pool holds
        g->pf_cost_used[k] = 1;
        g->pf_cost_at[s] = (int16_t)k;
        g->pf_cost_own[s] = 1;
    }
    return g->pf_costs[g->pf_cost_at[s]];
}

// the entity slot's entry back (Entity::Remove, or Game::Spawn reusing the slot)
IS_FN void is_pf_free_costs(IsGame* g, int s) {
    if (g->pf_cost_own[s]) {
        g->pf_cost_used[g->pf_cost_at[s]] = 0;
        g->pf_cost_own[s] = 0;
    }
}

IS_FN void is_pf_reset(IsNpc* n) {
    n->pf.grid = -1;
    n->pf.repath = 0;
    n->pf.random = 0;
    n->pf.direct = 0;
    n->pf.found = 0;
    n->pf.last = v2(0, 0);
    n->pf.evade = 0;
    n->pf.penalty = 0.0f;
    n->pf.fear = 0.0f;
    n->pf.axis = -1;
    n->pf.axis_stuck = 0;
    n->pf.frame = -1;
    n->pf.crush = 0;
    n->pf.target = v2(0, 0);
    n->pf.dir = v2(0, 0);
}

// NPCAI_Pathfinder::UpdateGridIndex
IS_FN void is_pf_update_grid_index(const IsGame* g, const IsEnt* e) {
    ((IsNpc*)&e->u.npc)->pf.grid = is_grid_index(&g->room, e->pos);
}

// NPCAI_Pathfinder::ResetMovementTarget
IS_FN void is_pf_reset_movement_target(IsNpc* n) {
    n->pf.target = v2(0, 0);
    n->pf.dir = v2(0, 0);
}

// std::__push_heap: v sifts up from hole (the heap keeps the smallest cost on top)
IS_FN void is_astar_push_v(IsAstar* h, int hole, IsAstar v) {
    while (hole > 0) {
        int parent = (hole - 1) / 2;
        if (h[parent].cost <= v.cost) {
            break;
        }
        h[hole] = h[parent];
        hole = parent;
    }
    h[hole] = v;
}

IS_FN void is_astar_push(IsAstar* h, int hole) {
    is_astar_push_v(h, hole, h[hole]);
}

// std::__adjust_heap: the hole is filled with the smaller child until the bottom row,
// then the saved value sifts up
IS_FN void is_astar_adjust(IsAstar* h, int hole, int len, IsAstar v) {
    int child = hole;
    while (child < (len - 1) / 2) {
        child = 2 * (child + 1);
        if (h[child].cost > h[child - 1].cost) {
            child--;
        }
        h[hole] = h[child];
        hole = child;
    }
    if ((len & 1) == 0 && child == (len - 2) / 2) {
        child = 2 * (child + 1);
        h[hole] = h[child - 1];
        hole = child - 1;
    }
    is_astar_push_v(h, hole, v);
}

IS_FN void is_astar_pop(IsAstar* h, int* n) {
    int len = *n - 1;
    IsAstar v = h[len];
    h[len] = h[0];
    is_astar_adjust(h, 0, len, v);
    *n = len;
}

IS_FN IS_NOINLINE int is_pf_move_randomly(IsGame* g, int s, int ignore);  // the confusion branch

// FindGridPath keeps the search grid right after two timers, so a -1 cell index (off the
// grid) reads the second one
#define IS_COST(costs_, n_, i_) \
    ((uint32_t)(i_) < IS_GRID_MAX ? (costs_)[i_] : (n_)->pf.random)

// NPCAI_Pathfinder::FindGridPath: walk straight at targets in plain sight (or big NPCs'
// neighbours), otherwise A* over the room's path weights from the target's cell back to
// the NPC's own: free cells cost 1, weighted ones 7, and the search gives up at half the
// room's cell count
IS_FN void is_pf_find_grid_path(IsGame* g, int s, V2 target, float speed, int marker,
        int use_direct) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    IsRoom* r = &g->room;
    if ((e->flags & 0x200) && !(e->flags & 0x100)) {
        // confused: a random move, then the chosen direction at speed
        is_pf_move_randomly(g, s, 1);
        V2 d = v2_mul(v2_norm(e->vel), speed);
        e->vel = v2(0, 0);
        if (e->friction != 0.0f) {
            e->vel = v2_add(e->vel, v2_div(d, e->friction));
        }
    }
    // the collision box's overhang past the cell its position is in
    V2 dbl = v2_mul(v2_mul(e->size_multi, e->size), 2.0f);
    V2 frac = v2(fmodf(dbl.x, 80.0f), fmodf(dbl.y, 80.0f));
    V2 offset = v2(0, 0);
    if (40.0f < frac.x) {
        offset.x = offset.x + 19.960001f;
    }
    if (40.0f < frac.y) {
        offset.y = offset.y + 19.960001f;
    }
    V2 pos = e->pos;
    V2 base = v2_sub(pos, offset);
    int tgrid = is_grid_index(r, target);
    int tent = (uint32_t)tgrid < 0x1c0 && r->grid[tgrid].type != IS_GRID_NULL;
    if (!n->pf.crush) {
        if (tgrid >= 0 && (tgrid > 0x1bf || r->grid[tgrid].path < 1000)) {
            n->pf.last = target;
        } else if (!v2_is_zero(n->pf.last)) {
            tgrid = is_grid_index(r, n->pf.last);
        }
    } else if (tent && !is_grid_crushable(r, tgrid)) {
        n->pf.last = target;
    } else if (!v2_is_zero(n->pf.last)) {
        tgrid = is_grid_index(r, n->pf.last);
    }
    int cur = is_grid_index(r, base);
    V2 curpos = is_grid_pos(r, cur);
    if (cur != n->pf.grid) {
        n->pf.repath -= 10;
        if (n->pf.repath < 0) {
            n->pf.grid = cur;
            n->pf.repath = 0.2f < speed ? (int)(20.0f / speed) : 100;
        }
    }
    // a slower step into cells an NPC recently walked through
    float step = 1.0f;
    if (is_frame(g, e, 3, 1)) {
        V2 ahead = v2_add(base, v2_mul(v2_norm(e->vel), 40.0f));
        int ai = is_grid_index(r, ahead);
        if ((uint32_t)ai < 0x1c0 && (uint32_t)(r->grid[ai].path - 1) < 0x3b5) {
            step = 0.7f;
        }
    }
    if ((uint32_t)n->pf.grid < 0x1c0 && r->grid[n->pf.grid].path < 0x3b6) {
        r->grid[n->pf.grid].path = (int16_t)marker;
    }
    int direct;
    if (!is_frame(g, e, 10, e->index)) {
        direct = n->pf.direct;
    } else if (is_check_line(r, curpos, is_grid_pos(r, is_grid_index(r, target)), 0,
            (e->flags & 0x100) ? 900 : 0, n->pf.crush, 0)) {
        direct = 1;
        n->pf.direct = 1;
    } else {
        direct = e->grid_coll == IS_EGC_WALLS;
        n->pf.direct = (uint8_t)direct;
    }
    V2 move = v2(0, 0);
    int big = 40.0f < dbl.x || 40.0f < dbl.y;
    float threshold;
    if (big) {
        float a = e->size * e->size_multi.y, b = e->size * e->size_multi.x;
        threshold = (a <= b ? b : a) + 70.0f;
    } else {
        threshold = use_direct ? 750.0f : 70.0f;
    }
    int astar = !direct || threshold <= v2_len(v2_sub(target, pos));
    // the straight walk is the direct path, and also the answer when the NPC already
    // stands on the target's cell
    if (!astar || n->pf.grid == tgrid) {
        move = v2_sub(target, offset);
        n->pf.random -= 10;
        n->pf.repath -= 0x32;
        goto done;
    }
    {
        int16_t* costs = is_pf_costs(g, s);
        if ((uint32_t)n->pf.grid < 0x1c0 && r->grid[n->pf.grid].path == 1000) {
            n->pf.random--;
        } else if (0 < n->pf.random) {
            n->pf.random--;
        } else {
            n->pf.random = (int)is_random_n(&g->mt, 10) + 10;
            if (big) {
                // sample the NPC's collision perimeter around every cell
                V2 pts[IS_MAX_POINTS + 1];
                int np = 0;
                const IsUnit* u = is_unit(e->n_points);
                pts[np++] = offset;
                for (int k = 0; k < e->n_points; k++) {
                    pts[np++] = v2_add(is_point(u, k, e->size, e->size_multi), offset);
                }
                memset(costs, 0, IS_GRID_MAX * sizeof(costs[0]));
                for (int i = 0; i < r->w * r->h; i++) {
                    V2 gp = is_grid_pos(r, i);
                    for (int k = 0; k < np / 2; k++) {
                        V2 q = v2_add(gp, pts[k]);
                        int w = is_room_grid_path_at(r, q);
                        int c = w;
                        if (n->pf.crush) {
                            int qi = is_grid_index(r, q);
                            if (qi >= 0 && r->grid[qi].type != IS_GRID_NULL) {
                                c = is_grid_easy_crushable(r, qi) ? 1 : w;
                                if (is_grid_dangerous_crushable(r, qi)) {
                                    c = 800;
                                }
                                if (w < c) {
                                    c = w;
                                }
                            }
                        }
                        if (k == 0 || (900 < w && costs[i] < w)) {
                            costs[i] = c;
                        }
                    }
                }
                int c0 = IS_COST(costs, n, tgrid);
                if (900 < c0 && ((uint32_t)tgrid > 0x1bf || r->grid[tgrid].path < 0x385)) {
                    V2 tp = is_grid_pos(r, is_grid_index(r, target));
                    for (int k = 0; k < e->n_points / 2; k++) {
                        const IsUnit* uu = is_unit(e->n_points);
                        int qi = is_grid_index(r, v2_sub(tp,
                            is_point(uu, k, e->size, e->size_multi)));
                        if (IS_COST(costs, n, qi) < c0) {
                            c0 = IS_COST(costs, n, qi);
                            tgrid = qi;
                        }
                    }
                }
            } else {
                for (int i = 0; i < 0x1c0; i++) {
                    costs[i] = r->grid[i].path;
                }
            }
            IsAstar* open = g->scratch.path.open;
            int nopen = 0;
            open[nopen].idx = tgrid;
            open[nopen].cost = 0;
            nopen++;
            is_astar_push(open, nopen - 1);
            n->pf.found = 0;
            while (nopen > 0 && !n->pf.found) {
                int cost = open[0].cost, idx = open[0].idx;
                if (!(cost < (r->w * r->h) / 2)) {
                    break;
                }
                is_astar_pop(open, &nopen);
                int y = idx / r->w, x = idx % r->w;
                int nb[4] = {is_grid_xy(r, x - 1, y), is_grid_xy(r, x, y - 1),
                    is_grid_xy(r, x + 1, y), is_grid_xy(r, x, y + 1)};
                for (int k = 0; k < 4; k++) {
                    int j = nb[k];
                    if (j < 0) {
                        continue;
                    }
                    int c = costs[j];
                    if (c < 0 || 0x3b6 <= c) {
                        continue;
                    }
                    int stepc = (c == 0 || (e->flags & 0x100)) ? cost + 1 : cost + 7;
                    costs[j] = -stepc;
                    open[nopen].idx = j;
                    open[nopen].cost = stepc;
                    nopen++;
                    is_astar_push(open, nopen - 1);
                    if (j == n->pf.grid) {
                        n->pf.found = 1;
                    }
                }
            }
        }
        // the neighbour step follows the costs of the last search even on the frames that
        // only count the random timer down (the game keeps them in the pathfinder)
        if (n->pf.found) {
            // step from the NPC's cell to the neighbour nearest the target's cell
            int gy = n->pf.grid / r->w, gx = n->pf.grid % r->w;
            int nb[4] = {is_grid_xy(r, gx - 1, gy), is_grid_xy(r, gx, gy - 1),
                is_grid_xy(r, gx + 1, gy), is_grid_xy(r, gx, gy + 1)};
            int best = n->pf.grid, bestc = -1000;
            for (int k = 0; k < 4; k++) {
                int j = nb[k];
                if (j < 0) {
                    continue;
                }
                if (r->type == 0x10 && k == 1 && (uint32_t)j < 0x1c0
                        && r->grid[j].type == IS_GRID_GRAVITY) {
                    continue;  // crawlspace ladders
                }
                int c = costs[j];
                if (c < 0 && bestc < c) {
                    best = j;
                    bestc = c;
                }
            }
            move = is_grid_pos(r, best);
        }
    }
done:;
    if (v2_is_zero(move)) {
        e->friction = e->friction * 0.85f;
        return;
    }
    V2 d = v2_sub(move, base);
    float len = v2_len(d);
    if (len <= 1.0f) {
        e->friction = e->friction * 0.5f;
        return;
    }
    float k = len * 0.1f;
    if (2.0f <= k) {
        k = 2.0f;
    }
    k = step * speed * k;
    e->friction = e->friction * 0.7f;
    if (e->friction != 0.0f) {
        d = v2_div(d, len);
        e->vel = v2_add(e->vel, v2_div(v2_mul(d, k), e->friction));
    }
}
#undef IS_COST

IS_FN void is_pf_evade_target(IsGame* g, int s, V2 threat);  // MoveRandomly's flee

// NPCAI_Pathfinder::MoveRandomly: walk to CalcTargetPosition (or away from the player
// when afraid); otherwise wander to a random free point, returning 1 when the wander is
// over
IS_FN int is_pf_move_randomly(IsGame* g, int s, int ignore) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (!ignore) {
        if (e->flags & 0x100) {
            is_pf_find_grid_path(g, s, is_calc_target_position(g, e), 0.5f, 0, 1);
            return 1;
        }
        if (e->flags & 0x1000800) {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            return 1;
        }
    }
    if (v2_is_zero(n->pf.target)) {
        V2 cand = v2_add(e->pos, v2_mul(is_random_unit_vector(g), 40.0f));
        if (is_grid_collision_at(&g->room, cand) == IS_GC_NONE) {
            n->pf.target = cand;
        }
    }
    if (v2_is_zero(n->pf.target)) {
        return 0;
    }
    V2 d = v2_sub(n->pf.target, e->pos);
    float len = v2_len(d);
    if (3.0f <= len && !e->grid_hit) {
        if (0.1f <= v2_len_sq(e->vel) || is_random_n(&g->mt, 10) != 0) {
            if (0.0f < len && e->friction != 0.0f) {
                d = v2_div(d, len);
                e->vel = v2_add(e->vel, v2_div(v2_mul(d, 0.5f), e->friction));
            }
            return 0;
        }
    }
    n->pf.target = v2(0, 0);
    return 1;
}

// NPCAI_Pathfinder::MoveRandomlyBoss: drift in one random direction, turning whenever
// the way ahead is blocked
IS_FN void is_pf_move_randomly_boss(IsGame* g, int s, int ignore) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    const IsRoom* r = &g->room;
    if (!ignore) {
        if (e->flags & 0x100) {
            is_pf_find_grid_path(g, s, is_calc_target_position(g, e), 0.5f, 0, 1);
            return;
        }
        if (e->flags & 0x1000800) {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            return;
        }
    }
    if (v2_is_zero(n->pf.dir)) {
        n->pf.dir = is_random_unit_vector(g);
    }
    if (e->friction != 0.0f) {
        e->vel = v2_add(e->vel, v2_div(v2_mul(n->pf.dir, 0.5f), e->friction));
    }
    if (is_grid_collision_at(r, e->pos) == IS_GC_NONE) {
        if (is_random_n(&g->mt, 0x1e) == 0) {
            n->pf.dir = v2_add(n->pf.dir, is_random_unit_vector(g));
            n->pf.dir = v2_norm(n->pf.dir);
        }
        if (e->grid_hit && is_frame(g, e, 5, 0)) {
            n->pf.dir = v2(-n->pf.dir.x, -n->pf.dir.y);
        }
        for (int i = 6;;) {
            int c = is_grid_collision_at(r, v2_add(e->pos, v2_mul(n->pf.dir, 10.0f)));
            if (c == IS_GC_NONE || --i == 0) {
                break;
            }
            n->pf.dir = v2_norm(v2_add(v2(-n->pf.dir.x, -n->pf.dir.y),
                is_random_unit_vector(g)));
            e->vel = v2(0, 0);
        }
    } else if (is_random_n(&g->mt, 0x1e) == 0) {
        V2 free = is_find_free_spawn(g, e->pos, 0.0f, 0);
        n->pf.dir = v2_norm(v2_sub(free, e->pos));
    }
}


// NPCAI_Pathfinder::MoveRandomlyAxisAligned: pick one of the four axes (aiming at the
// player when fleeing), walk along it, then follow the chosen cell; a charmed or fleeing
// NPC with the player in sight just paths straight
IS_FN IS_NOINLINE void is_pf_move_randomly_axis_aligned(IsGame* g, int s, float speed, int ignore) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    const IsRoom* r = &g->room;
    if (!ignore && (e->flags & 0x100)) {
        V2 p = is_calc_target_position(g, e);
        if ((e->flags & 0x200000) && g->ent[is_player_target(g, e)].type == 1) {
            if (v2_dist_sq(p, e->pos) < 1600.0f) {
                e->friction = e->friction * 0.8f;
                return;
            }
        }
        is_pf_find_grid_path(g, s, is_calc_target_position(g, e), speed, 0, 1);
        float len = v2_len(e->vel);
        e->vel = v2_mul(is_axis_unit(e->vel), len);
        return;
    }
    int left = 10;
    int now = g->frame, prev = n->pf.frame;
    n->pf.frame = now;
    for (; v2_is_zero(n->pf.target) && left != 0;) {
        left--;
        int counts[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            int steps = (int)is_random_n(&g->mt, 0xc);
            if (e->flags & 0x1000800) {
                steps = (int)is_random_n(&g->mt, 4) + 1;
            }
            V2 ax = is_axis_dir(i);
            int dist = steps * 0x28;
            V2 cand = v2_add(e->pos, v2_mul(ax, (float)dist));
            if (cand.x < r->left || r->right < cand.x || cand.y < r->top
                    || r->bottom < cand.y) {
                cand = v2(0, 0);
            }
            if (v2_is_zero(cand)) {
                continue;
            }
            int cnt = steps;
            if (1 < steps) {
                int step = 0x28;
                cnt = 1;
                for (;;) {
                    V2 q = v2_add(e->pos, v2_mul(ax, (float)step));
                    int gi = is_grid_index(r, q);
                    if ((uint32_t)gi < 0x1c0) {
                        int w = r->grid[gi].path;
                        if (300 < w && (999 < w || 0 < left)
                                && (!(e->flags & 0x1000800) || 800 < w)) {
                            cnt = cnt - 1;
                            dist = cnt * 0x28;
                            break;
                        }
                    }
                    cnt++;
                    step += 0x28;
                    if (cnt == steps) {
                        break;
                    }
                }
            }
            V2 at = v2_add(e->pos, v2_mul(ax, (float)dist));
            // Native signed (i - 1) % 4 indexes before the vector array for i == 0:
            // that stack slot contains the previous frame bits and the speed argument.
            union { int i; float f; } prev_bits;
            prev_bits.i = prev;
            V2 side = i == 0 ? v2(prev_bits.f, speed) : is_axis_dir(i - 1);
            int side1 = is_grid_index(r, v2_add(at, v2_mul(side, 40.0f)));
            int open1 = (uint32_t)side1 >= 0x1c0 || r->grid[side1].path < 200;
            int side2 = is_grid_index(r, v2_add(at, v2_mul(is_axis_dir((i + 1) & 3), 40.0f)));
            int blocked2 = (uint32_t)side2 >= 0x1c0 || r->grid[side2].path < 200;
            if (blocked2 || open1 || is_random_n(&g->mt, 10) == 0) {
                counts[i] = cnt;
            }
        }
        int first = (int)is_random_n(&g->mt, 4);
        int dir = -1, best = 0;
        if (!(e->flags & 0x1000800)) {
            for (int k = 0; k <= 3; k++) {
                int a = (first + k) % 4;
                if (best < counts[a]) {
                    dir = a;
                    best = counts[a];
                }
            }
        } else {
            V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
            for (int k = 0; k <= 3; k++) {
                int a = (first + k) % 4;
                if (v2_dot(is_axis_dir(a), d) <= 0.0f && best < counts[a]) {
                    dir = a;
                    best = counts[a];
                }
            }
            if (best == 0) {
                if (fabsf(d.x) < fabsf(d.y)) {
                    best = counts[0] < 1 ? 0 : counts[0];
                    dir = best ? 0 : -1;
                    if (best < counts[2]) {
                        dir = 2;
                        best = counts[2];
                    }
                } else {
                    best = counts[1] < 1 ? 0 : counts[1];
                    dir = best ? 1 : -1;
                    if (best < counts[3]) {
                        dir = 3;
                        best = counts[3];
                    }
                }
                if (best == 0) {
                    for (int k = 0; k <= 3; k++) {
                        int a = (first + k) % 4;
                        if (best < counts[a]) {
                            dir = a;
                            best = counts[a];
                        }
                    }
                }
            }
        }
        if (best < 2 && is_random_n(&g->mt, 10) != 0 && !(e->flags & 0x1000800)) {
            dir = -1;
        }
        int gap = n->pf.axis - dir;
        if ((gap < 0 ? -gap : gap) == 2 && is_random_n(&g->mt, 5) != 0
                && !(e->flags & 0x1000800)) {
            n->pf.axis_stuck = 0;
        } else if (dir < 0) {
            n->pf.axis_stuck = 0;
        } else if ((e->flags & 0x1000800)
                && v2_dot(is_axis_dir(dir),
                     v2_norm(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos))) > 0.95f) {
            n->pf.axis_stuck = 0;
        } else {
            n->pf.axis = dir;
            V2 target = v2_add(e->pos, v2_mul(is_axis_dir(dir), (float)(best * 0x28)));
            target = is_grid_pos(r, is_grid_index(r, target));
            int c = is_grid_collision_at(r, target);
            if (c != IS_GC_NONE
                    && (e->grid_coll != IS_EGC_WALLS || c == IS_GC_WALL)) {
                n->pf.axis_stuck = 0;
            } else {
                n->pf.target = target;
                if (fabsf(is_axis_dir(dir).y) < fabsf(is_axis_dir(dir).x)) {
                    e->vel = v2(e->vel.x, 0.0f);
                } else {
                    e->vel = v2(0.0f, e->vel.y);
                }
                n->pf.axis_stuck = 0;
            }
        }
    }
    if (v2_is_zero(n->pf.target)) {
        return;
    }
    if (1 < now - prev) {
        n->pf.target = v2(0, 0);
        return;
    }
    n->pf.target = is_clamped_position(r, n->pf.target);
    V2 rel = v2_sub(v2_add(e->pos, e->vel), n->pf.target);
    float len = v2_len(rel);
    if (len < 5.0f) {
        n->pf.target = v2(0, 0);
    } else if (v2_len(e->vel) < 0.6f && ++n->pf.axis_stuck > 10) {
        n->pf.target = v2(0, 0);
    }
    rel = v2_norm(rel);
    if (e->friction != 0.0f) {
        e->vel = v2_sub(e->vel, v2_div(v2_mul(rel, speed), e->friction));
    }
    int ahead = is_grid_index(r, v2_add(e->pos, v2_mul(v2_norm(e->vel), 40.0f)));
    if ((uint32_t)ahead >= 0x1c0 || r->grid[ahead].path < 0x2bd) {
        return;
    }
    if (v2_len(e->vel) <= 3.0f) {
        return;
    }
    n->pf.axis_stuck++;
    if (n->pf.axis_stuck < 3) {
        return;
    }
    n->pf.target = v2(0, 0);
}

// NPCAI_Pathfinder::EvadeTarget: away from the threat, trying axes aligned with its
// offset first, up to 7 random cells a frame (cells already tried are skipped)
IS_FN IS_NOINLINE void is_pf_evade_target(IsGame* g, int s, V2 threat) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    const IsRoom* r = &g->room;
    if (e->flags & 0x100) {
        is_pf_find_grid_path(g, s, g->ent[is_player_target(g, e)].pos, 1.079f, 0, 1);
        return;
    }
    V2 to = v2_sub(threat, e->pos);
    float dist = v2_len(to);
    int lim = (e->flags & 0x100) ? 900 : 0;
    if (20.0f < n->pf.fear) {
        n->pf.fear = 20.0f;  // fear is capped at 20, not floored
    }
    if (is_frame(g, e, 0xe, e->index)) {
        int clear = is_check_line(r, e->pos, threat, 1, lim, 0, 0);
        if ((clear ? 250.0f : 170.0f) <= dist) {
            n->pf.evade--;
        } else {
            if (n->pf.evade < 1) {
                n->pf.target = v2(0, 0);
            }
            n->pf.evade = 3;
        }
    }
    if (is_frame(g, e, 0x1e, e->index)) {
        memset(n->pf.seen, 0, sizeof(n->pf.seen));
    }
    if (n->pf.evade < 1) {
        n->pf.penalty = 0.0f;
        n->pf.fear = n->pf.fear * 0.9f;
        is_pf_move_randomly(g, s, 1);
        e->friction = e->friction * 0.9f;
        return;
    }
    if (!v2_is_zero(n->pf.target) && !(20.0f < n->pf.fear)) {
        goto check_target;
    }
    {
        V2 away = v2(0, 0);
        if (0.0f < dist) {
            away = v2_div(to, -dist);
        }
        if (fabsf(fabsf(away.x) - fabsf(away.y)) < 0.25f) {
            if (is_random_n(&g->mt, 2) == 0) {
                away.x = away.x * 0.5f;
            } else {
                away.y = away.y * 0.5f;
            }
        }
        if (e->friction != 0.0f) {
            e->vel = v2_add(e->vel, v2_div(v2_mul(away, 1.5f), e->friction));
        }
        V2 anchor = v2_add(e->pos, v2_mul(away, 30.0f));
        float tried = 0.0f;
        if (0.0f < 7.0f - n->pf.fear * 0.3f) {
            for (;;) {
                float rnd = is_random(&g->mt);
                float rad = rnd * 450.0f + 30.0f;
                V2 dir = is_random_unit_vector(g);
                dir.y = dir.y * 0.5f;
                V2 cand = v2_add(anchor, v2_mul(dir, rad));
                int ci = is_grid_index(r, cand);
                int seen = is_pf_seen_has(n, ci);
                if (!seen) {
                    is_pf_seen_add(n, ci);
                    cand = is_grid_pos(r, ci);
                    if (is_grid_collision_at(r, cand) == IS_GC_NONE
                            && is_check_line(r, e->pos, cand, 1, lim, n->pf.crush, 0)) {
                        if (is_check_line(r, threat, e->pos, 1, lim, n->pf.crush, 0)
                                && n->pf.fear < 20.0f) {
                            n->pf.fear = n->pf.fear + 0.35f;
                        } else {
                            float d2 = v2_len(v2_sub(threat, cand));
                            if ((dist + 100.0f + rad / 3.0f + n->pf.fear) - n->pf.penalty <= d2) {
                                n->pf.target = cand;
                                if (n->pf.fear < 20.0f) {
                                    n->pf.fear = n->pf.fear * 0.5f;
                                }
                                goto check_target;
                            }
                            n->pf.penalty = n->pf.penalty + 10.0f;
                        }
                    }
                } else {
                    tried = tried - 0.7f;
                }
                tried = tried + 1.0f;
                if (7.0f - n->pf.fear * 0.3f <= tried) {
                    break;
                }
            }
        }
    }
check_target:
    if (v2_is_zero(n->pf.target)) {
        return;
    }
    if (is_frame(g, e, 10, e->index)) {
        int clear = is_check_line(r, threat, n->pf.target, 1, lim, n->pf.crush, 0);
        if (clear && !(20.0f <= n->pf.fear)) {
            n->pf.target = v2(0, 0);
        } else {
            V2 d = v2_sub(threat, n->pf.target);
            if (!(40000.0f <= v2_len_sq(d) && 20.0f <= fabsf(d.x) && 20.0f <= fabsf(d.y))) {
                n->pf.target = v2(0, 0);
            }
        }
    }
    if (!v2_is_zero(n->pf.target)) {
        is_pf_find_grid_path(g, s, n->pf.target, 1.079f, 0, 1);
    }
}

// NPCAI_Pathfinder::HasPathToPos: a breadth-first search from the position back to the
// NPC's cell over a copy of the room's weights; pits (1500) only when ignore_pits
IS_FN int is_pf_has_path_to_pos(IsGame* g, int s, V2 target, int ignore_pits) {
    const IsEnt* e = &g->ent[s];
    const IsRoom* r = &g->room;
    // a cell that is already 1000 (an NPC stands there) needs no search; every other
    // cell, off the grid included, does
    int start = is_grid_index(r, e->pos);
    if ((uint32_t)start < 0x1c0 && r->grid[start].path == 1000) {
        return 0;
    }
    int* costs = g->scratch.path.costs;
    for (int i = 0; i < 0x1c0; i++) {
        costs[i] = r->grid[i].path;
    }
    IsAstar* open = g->scratch.path.open;
    int nopen = 0;
    open[nopen].idx = is_grid_index(r, target);
    open[nopen].cost = 0;
    nopen++;
    is_astar_push(open, nopen - 1);
    int found = 0;
    while (nopen > 0 && !found) {
        int cost = open[0].cost, idx = open[0].idx;
        if (!(cost < (r->w * r->h) / 2)) {
            break;
        }
        is_astar_pop(open, &nopen);
        int y = idx / r->w, x = idx % r->w;
        int nb[4] = {is_grid_xy(r, x - 1, y), is_grid_xy(r, x, y - 1),
            is_grid_xy(r, x + 1, y), is_grid_xy(r, x, y + 1)};
        for (int k = 0; k < 4; k++) {
            int j = nb[k];
            if (j < 0) {
                continue;
            }
            int c = costs[j];
            if (!((uint32_t)c < 0x3b6 || (ignore_pits && c == 0x5dc))) {
                continue;
            }
            costs[j] = -(cost + 1);
            if (j == start) {
                found = 1;
                break;
            }
            open[nopen].idx = j;
            open[nopen].cost = cost + 1;
            nopen++;
            is_astar_push(open, nopen - 1);
        }
    }
    return found;
}


// ---- Grid entities ----

// Level::GetRoomByIdx (the level generation section): grid entities read the room's own
// descriptor flags (Room+8 -> RoomDescriptor+0x50)
IS_FN IsDesc* is_desc(IsGame* g, int idx);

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

// Defined in the player/pickup sections: the heart and trinket state a grid entity's
// drops read
IS_FN int is_get_effective_max_hearts(const IsGame* g);
IS_FN void is_update_red_hearts(IsPlayer* p);
IS_FN void is_update_golden_hearts(IsGame* g);
IS_FN void is_update_bone_hearts(IsGame* g);
IS_FN void is_add_hearts(IsGame* g, int n);
IS_FN int is_has_trinket(const IsGame* g, const IsPlayer* p, int id);
IS_FN int is_try_use_key(IsGame* g);
IS_FN void is_pickup_update(IsGame* g, int s);
IS_FN V2 is_random_unit_vector_seed(uint32_t seed);
IS_FN void is_add_coins(IsGame* g, int n);
IS_FN int is_door_try_blow_open(IsGame* g, int i, int from_explosion);

// Defined in the bombs section: a grid entity's blast
IS_FN void is_bomb_damage(IsGame* g, V2 pos, float strength, float radius, int line_check,
        int source, uint64_t tear_flags, uint32_t dmg_flags, int friendly);

// GridEntity::GetPosition / Room::GetGridPosition
IS_FN V2 is_grid_entity_pos(const IsRoom* r, int i) {
    return is_grid_pos(r, i);
}

// The six GridEntity_Rock subclasses
IS_FN int is_rock_type(int type) {
    return (IS_GRID_ROCK <= type && type <= IS_GRID_ROCK_ALT) || type == IS_GRID_ROCK_SS;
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

// The door state of a door cell (GridEntity_Door's own members). Room::GetDoor(slot) in
// the game; here the cell carries its slot.
IS_FN IsDoor* is_door_state(IsRoom* r, int i) {
    assert(r->grid[i].type == IS_GRID_DOOR);
    return &r->door[r->grid[i].door];
}

// The sprite of an animated grid entity (see IsGridAnim); `load` selects/reloads it at the
// entity's Init
IS_FN IsSprite* is_grid_sprite(IsRoom* r, int cell, int file, int load) {
    (void)load;
    int slot = -1;
    for (int k = 0; k < IS_MAX_GRID_ANIM && slot < 0; k++) {
        if (r->anim[k].cell == cell) {
            slot = k;
        }
    }
    if (slot < 0) {
        // a cell the state import brought in has no entry yet: allocate it
        for (int k = 0; k < IS_MAX_GRID_ANIM && slot < 0; k++) {
            if (r->anim[k].cell < 0) {
                slot = k;
            }
        }
    }
    assert(slot >= 0);
    IsSprite* sp = &r->anim[slot].sprite;
    if (slot >= 0 && r->anim[slot].cell != cell) {
        r->anim[slot].cell = (int16_t)cell;
        is_sprite_reset(sp);
        is_sprite_load(sp, file);
        sp->speed = 1.0f;
    }
    return sp;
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
    if (type == IS_GRID_DOOR) {
        // GridEntity_Door's constructor: both ANM2s reset (no file, nothing selected) and
        // the four animation names empty
        int slot = -1;
        for (int s = 0; s < 8 && slot < 0; s++) {
            if (g->room.door_cell[s] == i) {
                slot = s;
            }
        }
        assert(slot >= 0);
        e->door = (uint8_t)slot;
        IsDoor* d = &g->room.door[slot];
        memset(d, 0, sizeof(*d));
        is_sprite_reset(&d->sprite);
        is_sprite_reset(&d->extra);
        d->open_anim = -1;
        d->close_anim = -1;
        d->locked_anim = -1;
        d->open_locked_anim = -1;
    }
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
    if (!is_rock_type(e->type)) {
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
    int bit = 1 << mask;    // the game's uVar5 = 1 << mask
    {
        if ((bit & 0x4c) != 0) {
            is_rock_set_big_frame(g, i, 2);
            if (found[1] >= 0) {
                is_rock_set_big_frame(g, found[1], 3);
            }
        } else if ((bit & 0x22) != 0) {
            is_rock_set_big_frame(g, i, 0);
            if (found[0] >= 0) {
                is_rock_set_big_frame(g, found[0], 1);
            }
        } else if ((bit & 0x80) != 0) {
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
        e->coll = IS_GC_SOLID;
    } else if (state == 2) {
        e->coll = IS_GC_NONE;
    } else if (state == 3) {
        e->coll = IS_GC_SOLID;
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
    if (is_desc(g, g->room_index)->flags & 0x20) {
        // the water pit's "highlights" overlay frame: grid_pit_water.anm2 has 165 frames
        // (the stage 5/10/11 blood/acid spritesheet pick draws from the descriptor's own
        // RNG, which Basement to Necropolis never reaches)
        (void)is_random_n(&g->mt, 165);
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
    if (is_desc(g, g->room_index)->flags & 2) {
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
    if (!(is_desc(g, g->room_index)->flags & 2)) {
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
    (void)is_grid_sprite(&g->room, i, IS_ANM2_grid_grid_locks_anm2, 1);
    if (e->state != 0) {
        e->coll = IS_GC_NONE;
        return;
    }
    e->coll = IS_GC_SOLID;
    e->path = 4000;
}

// GridEntity_Lock::TryUnlock: a player next to the lock spends a key and the lock plays
// "Breaking"; the 1-in-10 reward rolls from the InitSeed RNG (shift 1) into a heart or a
// coin after a second 0.25 roll
IS_FN void is_lock_try_unlock(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsSprite* sp = is_grid_sprite(&g->room, i, IS_ANM2_grid_grid_locks_anm2, 0);
    if (e->state != 0 || is_sprite_playing(sp, IS_AN_Breaking)) {
        return;
    }
    if (!is_try_use_key(g)) {
        return;
    }
    is_sound(g, 0x9c, 2);
    is_sound(g, 0xe5, 2);
    is_sprite_play(sp, IS_AN_Breaking, 1);
    e->state = 1;
    IsRng rng = is_rng(e->init_seed, 1);
    if (is_rng_float(&rng) < 0.1f) {
        V2 pos = is_grid_pos(&g->room, i);
        if (is_rng_float(&rng) < 0.25f) {
            assert(!is_has_trinket(g, &g->player, 0x16));   // Swallowed Penny's coins
            is_spawn(g, 5, 10, 0, pos, v2(0, 0), 0, is_rng_next(&rng));
        } else {
            is_spawn(g, 5, 0x14, 0, pos, v2(0, 0), 0, is_rng_next(&rng));
        }
    }
}

// GridEntity_Lock::Update: the "Breaking" animation ends the lock's collision, then a
// player within 31 units spends a key on it
IS_FN void is_lock_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsSprite* sp = is_grid_sprite(&g->room, i, IS_ANM2_grid_grid_locks_anm2, 0);
    if (is_sprite_finished(sp, IS_AN_Breaking)) {
        e->coll = 0;
        e->path = 0;
    }
    if (e->state == 0) {
        V2 d = v2_sub(g->ent[0].pos, is_grid_pos(&g->room, i));
        if (v2_len_sq(d) < 961.0f) {
            is_lock_try_unlock(g, i);
        }
    }
    is_sprite_update(sp);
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

// GridEntity_Poop::SetFullHearts: every player refills to its effective max
IS_FN void is_player_set_full_hearts(IsGame* g) {
    IsPlayer* p = &g->player;
    p->hearts = is_get_effective_max_hearts(g);
    is_update_red_hearts(p);
    is_update_golden_hearts(g);
    is_update_bone_hearts(g);
}

// Entity_Player::HasPlayerForm: only transformation items set a form (items slice)
IS_FN int is_has_player_form(const IsPlayer* p, int form) {
    (void)p;
    (void)form;
    return 0;
}

// GridEntity_Poop::Hurt's particle burst (LAB_0070380d): Random(state * 1) + 1 particles,
// each effect 0x3a spawned and updated at once; the rainbow variant rolls a colour per
// particle and moves it
IS_FN void is_poop_particles(IsGame* g, IsGrid* e, int state) {
    int n = is_random_n(&g->mt, (uint32_t)state) + 1;
    if (e->variant == 4) {
        for (int k = 0; k < n; k++) {
            (void)is_random_n(&g->mt, 5);   // colour
            is_spawn_particles(g, is_grid_pos(&g->room, e->index), 0x3a, 1);
        }
        return;
    }
    (void)is_random(&g->mt);   // particle speed
    is_spawn_particles(g, is_grid_pos(&g->room, e->index), 0x3a, n);
}

// GridEntity_Poop::Hurt's drop half: the variant's burst sound, the effect, the cell's
// weight, then the drop roll from the InitSeed RNG (shift 1) -- a red poop only sets its
// respawn timer, a rainbow poop heals, the others roll a pickup or a trinket
IS_FN IS_NOINLINE void is_poop_destroy(IsGame* g, IsGrid* e) {
    IsRng rng = is_rng(e->init_seed, 1);
    V2 pos = is_grid_pos(&g->room, e->index);
    is_sound(g, 0xed, 2);
    is_mt_u32(&g->mt);            // effect 0x2b's InitSeed
    is_cosmetic_effect(g, 0x2b);
    e->path = 900;
    e->coll = 0;
    int v = e->variant;
    if (v == 0 || v == 2 || v == 6) {
        // the drop chance is 10% (Swallowed Penny 0xec/trinkets 0x18/2 change it)
        assert(!is_has_trinket(g, &g->player, 0x18) && !is_has_trinket(g, &g->player, 2));
        float thr = 0.1f;
        float f = is_rng_float(&rng);
        if (thr <= f || (f = is_rng_float(&rng), 0.01f <= f && e->reduced_spawn != 0)) {
            assert(!is_has_collectible(&g->player, 0xec));   // the "collected" drop
        } else if (is_rng_int(&rng, 0x14) == 0) {
            assert(0);   // ItemPool::RemoveTrinket(2): the item pool is the items slice
        } else if (is_rng_float(&rng) < 0.25f) {
            assert(!is_has_trinket(g, &g->player, 0x16));   // Swallowed Penny's coins
            assert(!is_has_trinket(g, &g->player, 0x18));
            is_spawn(g, 5, 10, 0, pos, v2(0, 0), 0, is_rng_next(&rng));
        } else {
            is_spawn(g, 5, 0x14, 0, pos, v2(0, 0), 0, is_rng_next(&rng));
        }
    } else if (v == 1) {
        e->timer = 0x78;   // a red poop respawns
    } else if (v == 3) {
        if (is_rng_int(&rng, 3) == 0) {
            assert(0);   // ItemPool::RemoveTrinket(0x34): the item pool is the items slice
        } else {
            int n = is_rng_int(&rng, 3) + 5;
            for (int k = 0; k < n; k++) {
                V2 dir = v2(0, 0);
                for (int t = 10; t > 0; t--) {
                    dir = is_random_unit_vector(g);
                    V2 at = v2_add(pos, v2_mul(dir, 35.0f));
                    if (is_check_line(&g->room, pos, at, 1, 0, 0, 0)) {
                        break;
                    }
                }
                is_spawn(g, 5, 0x14, 0, pos, dir, 0, is_rng_next(&rng));
            }
        }
    } else if (v == 4) {
        // the rainbow poop shows the rainbow item name (an overlay with no delay, so the
        // game pauses for its animation) and plays the item sound
        is_item_overlay_show(g, 0x1d, 0);
        is_sound(g, 0x10e, 2);
        is_player_set_full_hearts(g);
    } else if (v == 5) {
        for (int k = 0; k < g->n_order; k++) {
            IsEnt* target = &g->ent[g->order[k]];
            assert(!target->exists || !is_vulnerable_enemy(target));
            // Vulnerable enemies take 10 damage and confusion; status effects are unported.
        }
        assert(!is_has_trinket(g, &g->player, 0x5b));
    }
    if (v != 1) {
        assert(!is_has_trinket(g, &g->player, 0x56));
        assert(!is_has_trinket(g, &g->player, 0x5a));
    }
    if ((v == 0 || v == 2 || v == 3 || v == 6) && is_has_player_form(&g->player, 9)) {
        assert(g->stage != 0x19);   // the "???" stage keeps the form's heart
        is_add_hearts(g, 1);
    }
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
        is_poop_destroy(g, e);
    }
    return 1;
}

// GridEntity_Rock::Destroy's big-rock neighbours: a big rock is one frame of a 2x2
// cluster, so its neighbour drops back to the "normal" frame (or to the cluster's other
// big frame); the variant is 1000 + the big-rock frame
IS_FN void is_rock_big_fixup(IsGame* g, int cell, int frame) {
    if (cell >= 0 && is_rock_type(g->room.grid[cell].type)) {
        is_rock_set_big_frame(g, cell, frame);
    }
}

// GridEntity_Rock::Destroy's drop direction: up to ten unit vectors from the InitSeed RNG
// (shift 3), the first whose 7-long path is clear; the velocity is 5 long (0.4 of that in
// a challenge room)
IS_FN V2 is_rock_drop_dir(IsGame* g, V2 pos, IsRng* rng3) {
    V2 vel = v2(0, 0);
    for (int t = 10; t > 0; t--) {
        vel = v2_mul(is_random_unit_vector_seed(is_rng_next(rng3)), 5.0f);
        if (g->room.type == IS_RT_CHALLENGE) {
            vel = v2_mul(vel, 0.4f);
        }
        V2 at = v2_add(pos, v2_mul(vel, 7.0f));
        if (is_check_line(&g->room, pos, at, 1, 0, 0, 0)) {
            break;
        }
    }
    return vel;
}

// GridEntity_Rock::Destroy's pickup burst (the tinted and super special rocks): a 1-in-10
// item, then `base` pickups (+1 for trinket 0x2a) with a direction from the seed RNG
IS_FN void is_rock_drop_burst(IsGame* g, int i, int base, IsRng* rng, IsRng* rng3) {
    V2 pos = is_grid_pos(&g->room, i);
    if (is_rng_int(rng, 10) == 0 && is_unlocked(g, 0xc)
            && !is_has_collectible(&g->player, 0x5a)) {
        int s = is_spawn(g, 5, 100, 0x5a, pos, v2(0, 0), 0, is_rng_next(rng));
        is_pickup_update(g, s);
        return;
    }
    int n = base;
    if (is_rng_int(rng, 3) != 0) {
        (void)is_rock_drop_dir(g, pos, rng3);
        assert(!is_has_trinket(g, &g->player, 0x2d) && !is_has_trinket(g, &g->player, 0x2c)
            && !is_has_trinket(g, &g->player, 0x24) && !is_has_trinket(g, &g->player, 0));
        n += is_has_trinket(g, &g->player, 0x2a) ? 1 : 0;
    }
    for (int k = 0; k < n; k++) {
        float f = is_rng_float(rng);
        V2 vel = is_rock_drop_dir(g, pos, rng3);
        int variant = 0x28;   // a nickel
        if (f < 0.6f) {
            assert(!is_has_trinket(g, &g->player, 0x16));
            int s = is_spawn(g, 5, 10, 3, pos, vel, 0, is_rng_next(rng));
            is_pickup_update(g, s);
            if (is_rng_int(rng, 2) == 0) {
                n--;
            }
            continue;
        } else if (f < 0.7f) {
            variant = 0x1e;   // a penny
        } else if (k == 0 && f < 0.71f) {
            variant = 0x32;   // a bomb
        } else if (k == 0 && f < 0.9f) {
            variant = 0x3c;   // a key
        }
        int s = is_spawn(g, 5, variant, 0, pos, vel, 0, is_rng_next(rng));
        is_pickup_update(g, s);
    }
}

// GridEntity_Rock::Destroy: a big rock's neighbours first, then the type's drop. The rock
// is a "big" frame when its Variant is 1000 + frame.
IS_FN IS_NOINLINE int is_rock_destroy(IsGame* g, int i, int immediate) {
    IsRoom* r = &g->room;
    IsGrid* e = &r->grid[i];
    int type = e->type;
    if (type == IS_GRID_ROCKB) {
        return 0;
    }
    IsRng rng = is_rng(e->init_seed, 0x23);
    IsRng rng3 = is_rng(e->init_seed, 3);
    V2 pos = is_grid_pos(r, i);
    if (e->state == 1 && is_rng_int(&rng, 0x32) == 0 && type != IS_GRID_ROCK_ALT) {
        // the 1-in-50 sparkle burst: effect 0x3f, each spawned and updated at once
        int k = is_rng_int(&rng, 5);
        int n = is_rng_int(&rng, k + 1);
        for (int j = 0; j < n; j++) {
            is_mt_u32(&g->mt);
            (void)is_random_unit_vector(g);
            is_cosmetic_effect(g, 0x3f);
            is_hook(g, 'U', 0x3f);
        }
    }
    if (type == IS_GRID_ROCK_BOMB) {
        // a bomb rock cracks on the first destroy, its rubble countdown runs, then it
        // explodes into a 40/62 BombDamage and the two explosion effects
        if (immediate) {
            goto drop;
        }
        if (e->state == 2) {
            return 0;
        }
        if (e->state == 1 || 0 < e->timer) {
            e->state = 3;
            return 0;
        }
        if (e->state != 3) {
            return 0;
        }
        e->state = 2;
        e->coll = 0;
        e->path = 900;
        is_bomb_damage(g, pos, 40.0f, 62.0f, 1, 0, 0, 4, 0);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x12);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 1);
        return 0;
    }
    if (type == IS_GRID_ROCK_SS && e->state != 4) {
        if (e->state != 1) {
            return 0;
        }
        e->state = 4;   // the broken superspecial rock ("ss_broken"), destroyed again
        return 0;
    }
    if (e->state != 1 && type != IS_GRID_ROCK_SS) {
        return 0;
    }
drop:
    // the destruction sound: a rock's own for the alt-rock types, a crack otherwise. Both
    // backdrop tests are unsigned in the game (`uVar11 = backdrop - 4; < 0x14`)
    if (type == IS_GRID_ROCK_ALT) {
        // the alt type's own crack sound (table DAT_00969350): index 1 outside the table
        assert((uint32_t)(r->backdrop - 4) >= 0x14);
        is_sound(g, 0x8a, 2);
    } else if ((uint32_t)(r->backdrop - 10) < 4) {
        is_sound(g, 0x4d, 2);
    } else {
        is_sound(g, 0x89, 2);
    }
    e->state = 2;
    e->coll = 0;
    e->path = 900;
    int n = is_random_n(&g->mt, 2) + 2;
    is_spawn_particles(g, pos, 4, n);
    if (1000 <= e->variant) {
        int w = r->w, x = i % w, y = i / w, h = r->h;
        int left = x > 0 ? i - 1 : -1, right = x + 1 < w ? i + 1 : -1;
        int up = y > 0 ? i - w : -1, down = y + 1 < h ? i + w : -1;
        int ul = x > 0 && y > 0 ? i - w - 1 : -1;
        int ur = x + 1 < w && y > 0 ? i - w + 1 : -1;
        int dl = x > 0 && y + 1 < h ? i + w - 1 : -1;
        int dr = x + 1 < w && y + 1 < h ? i + w + 1 : -1;
        switch (e->variant) {
        case 1001: is_rock_big_fixup(g, left, -1); break;
        case 1002: is_rock_big_fixup(g, down, -1); break;
        case 1003: is_rock_big_fixup(g, up, -1); break;
        case 1004:
            is_rock_big_fixup(g, dr, 1);
            is_rock_big_fixup(g, down, 0);
            is_rock_big_fixup(g, right, -1);
            break;
        case 1000: is_rock_big_fixup(g, right, -1); break;
        case 1005:
            is_rock_big_fixup(g, down, 1);
            is_rock_big_fixup(g, dl, 0);
            is_rock_big_fixup(g, left, -1);
            break;
        case 1006:
            is_rock_big_fixup(g, right, 3);
            is_rock_big_fixup(g, ur, 2);
            is_rock_big_fixup(g, up, -1);
            break;
        case 1007:
            is_rock_big_fixup(g, left, 3);
            is_rock_big_fixup(g, ul, 2);
            is_rock_big_fixup(g, up, -1);
            break;
        }
    }
    // the type's drop: the tinted and super special rocks burst into pickups, the alt
    // rock drops by its backdrop's alt type, a plain rock only hides a trapdoor
    if (type == IS_GRID_ROCK_SS || type == IS_GRID_ROCKT) {
        is_rock_drop_burst(g, i, type == IS_GRID_ROCKT ? 2 : 4, &rng, &rng3);
    } else if (type == IS_GRID_ROCK_ALT) {
        assert(0);   // the alt rock's skeleton/spider drops (Entity_NPC::ThrowSpider)
    } else {
        assert(!is_has_trinket(g, &g->player, 0x4a));   // the dungeon-rock trinket
        if (r->dungeon_rock == i) {
            assert(0);   // Room::SpawnGridEntity(0x12): the dungeon rock's trapdoor
        }
    }
    return 1;
}

// GridEntity_Fire::Hurt
IS_FN int is_fire_hurt(IsGame* g, IsGrid* e, int damage) {
    if (is_random_n(&g->mt, 3) == 0 && ++damage > 3) {
        damage = 4;
    } else if (damage < 1) {
        return 0;
    }
    if (e->state >= 4) {
        return 0;
    }
    e->state += damage;
    if (e->state < 4) {
        return 1;
    }
    e->state = 4;
    is_sound(g, 0x105, 2);
    (void)is_mt_u32(&g->mt);
    is_cosmetic_effect(g, 0xf);
    e->path = 900;
    if (is_random(&g->mt) < 0.1f) {
        float kind = is_random(&g->mt);
        assert(!is_has_trinket(g, &g->player, 0x16));
        uint32_t seed = is_mt_u32(&g->mt);
        (void)is_spawn(g, 5, kind < 0.25f ? 10 : 20, 0,
            is_grid_pos(&g->room, e->index), v2(0, 0), -1, seed);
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
        return is_fire_hurt(g, e, dmg);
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
    case IS_GRID_ROCK:
    case IS_GRID_ROCKB:
    case IS_GRID_ROCKT:
    case IS_GRID_ROCK_BOMB:
    case IS_GRID_ROCK_ALT:
    case IS_GRID_ROCK_SS:
        return is_rock_destroy(g, i, bomb);
    case IS_GRID_DOOR:
        return is_door_try_blow_open(g, i, bomb);
    case IS_GRID_STATUE:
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
            if (is_has_effect(&g->player, 0x53)) {   // the fire-immunity effect
                return;
            }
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
        : is_take_damage(g, e, damage, flags, 0x1e, -1);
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
        if ((flags & 0x80) && g->room.type == 0xd && !(is_desc(g, g->room_index)->flags & 4)) {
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

// GridEntity_Fire::InitSubclass and Update
IS_FN void is_fire_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->spawn_count < 2 && e->variant == 0 && is_random_n(&g->mt, 40) == 0) {
        e->variant = 1;
    }
    e->path = 1400;
    e->fire_cooldown = 0;
    e->fire_frame = (uint8_t)is_random_n(&g->mt, 3);
    e->n_embers = 0;
}

IS_FN void is_fire_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->state < 4) {
        is_grid_hurt_surroundings(g, i, 38.0f, 38.0f, 16.0f, 1, 2, 1);
        e->coll = IS_GC_OBJECT;
    } else {
        e->coll = IS_GC_NONE;
    }
    if (e->variant == 1 && e->fire_cooldown < 1) {
        if (e->state < 4 && is_random_n(&g->mt, 5) == 0
                && g->frame - g->room_start > 60) {
            V2 pos = is_grid_pos(&g->room, i);
            V2 delta = v2_sub(g->ent[0].pos, pos);
            V2 unit = v2_norm(delta);
            V2 from = v2_add(pos, v2_mul(unit, 25.0f));
            if (v2_len(delta) < 160.0f && is_check_line(&g->room, from, g->ent[0].pos,
                    3, 0, 0, 0) && is_random_n(&g->mt, 15) == 0) {
                uint32_t seed = is_mt_u32(&g->mt);
                int shot = is_spawn(g, 9, 0, 0, from, v2_mul(unit, 5.0f), -1, seed);
                g->ent[shot].u.proj.flags |= 0x8000;
                e->fire_cooldown = 84;
            }
        }
    } else if (e->fire_cooldown > 0) {
        e->fire_cooldown--;
    }
    if (is_random_n(&g->mt, 7) == 0 && e->n_embers < 5) {
        int n = e->n_embers++;
        e->ember_age[n] = 0;
        e->ember_life[n] = (uint8_t)is_random_n(&g->mt, 30);
        for (int k = 0; k < 4; k++) {
            (void)is_random(&g->mt);
        }
    }
    for (int k = 0; k < e->n_embers;) {
        (void)is_random(&g->mt);
        (void)is_random(&g->mt);
        if (++e->ember_age[k] >= e->ember_life[k]) {
            e->n_embers--;
            for (int j = k; j < e->n_embers; j++) {
                e->ember_age[j] = e->ember_age[j + 1];
                e->ember_life[j] = e->ember_life[j + 1];
            }
        } else {
            k++;
        }
    }
}

// GridEntity_Poop::InitSubclass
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
    if (v == 2) {
        uint32_t seed = is_mt_u32(&g->mt);
        int fly = is_spawn(g, 0x60, 0, 0, is_grid_pos(&g->room, i), v2(0, 0), -1, seed);
        g->ent[fly].u.npc.state = 0;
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
    // RNG::SetSeed(this+0x30, InitSeed, 0x23): the entity's own RNG drives the
    // spritesheet and facing rolls
    e->rng = is_rng(e->init_seed, 35);
    if (v == 0 || v == 1 || v == 6) {
        (void)is_rng_int(&e->rng, 3);   // spritesheet
    }
    e->pose = (uint8_t)(is_rng_int(&e->rng, 2) == 0);
    if (v == 6) {
        (void)is_mt_u32(&g->mt);     // effect 0x70's InitSeed
        is_cosmetic_effect(g, 0x70);
    }
}

// GridEntity_Poop::Update
IS_FN void is_poop_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    if (e->variant == 1 && (is_desc(g, g->room_index)->flags & 2)) {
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

// GridEntity_TNT::Update's state 4: "Blown" (played by Destroy or by the exploding update)
// never finishes in the game (GridEntity_TNT::Update does not advance its ANM2), so its
// presence is the Blown flag; the fuse counts down only while it is not playing
IS_FN void is_tnt_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    e->coll = e->state < 4 ? IS_GC_OBJECT : IS_GC_NONE;
    if (e->state != 4) {
        return;
    }
    if (!e->blown) {
        int old = e->timer;
        e->timer = old - 1;
        if (old - 1 < 1) {
            e->blown = 1;
            if (e->timer != 0) {
                return;
            }
            // the blast: effect 1 and the saved crater 0x12, BombDamage (60, 75, no line
            // check, flags 0x1004), the dust burst and the trinket drop
            V2 pos = is_grid_pos(&g->room, e->index);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
            // Grid updates precede the list pass, so this explosion updates this frame.
            g->effect[g->n_effect - 1].frame = g->frame;
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x12);
            is_bomb_damage(g, pos, 60.0f, 75.0f, 0, -1, 0, 0x1004, 0);
            (void)is_random(&g->mt);   // the dust burst's speed
            int n = is_random_n(&g->mt, 3) + 2;
            is_spawn_particles(g, pos, 0x1b, n);
            IsRng rng = is_rng(e->init_seed, 1);
            if (is_rng_int(&rng, 100) == 0) {
                (void)is_rng_int(&rng, 2);
                assert(0);   // ItemPool::RemoveTrinket(0x32/0x29): the items slice
            }
            e->path = 900;
        }
    } else if (e->timer < 1) {
        return;
    }
}

// -- pressure plate --

// Defined later in this file (the room update and the door section): the plate's reward
// reads the room's frame count and shuts the doors
IS_FN int is_room_frame_count(const IsGame* g);
IS_FN void is_door_close(IsGame* g, int i, int force);

// GridEntity_PressurePlate::reward's monster rows: four Random(6) rows by stage class and
// the Random(5) row of the late floors
IS_TABLE(uint16_t, IS_PLATE_T6, [3][6], {{0x12, 0xde, 0x100, 0xc, 0x17, 0x55},
    {0x17, 0x19, 0x16, 0xcd, 0x1a, 0xea}, {0x26, 0x18, 0xe3, 0x29, 0xd1, 0xed}})
IS_TABLE(uint16_t, IS_PLATE_T5, [5], {0x39, 0xdf, 0x38, 0xd5, 0xd8})
// the four plain pickup variants of the r100 in [0x46, 0x50) branch (DAT_00968ea0)
IS_TABLE(uint16_t, IS_PLATE_PICKUPS, [4], {0x32, 0x3c, 0x33, 0x168})

// GridEntity_PressurePlate::reward's floor table: the (type, variant) of the monster a
// reward plate rolls, one or two RNG draws in the same order as the game
IS_FN IS_NOINLINE void is_plate_reward_monster(IsGame* g, IsRng* rng, int* type, int* variant) {
    int t = 0, v = 0, k;
    int st = g->stage, stp = g->stage_type;
    if (stp == 3) {
        // the special floor types have their own stage classes
        if (st == 4) {
            t = IS_TAB(IS_PLATE_T5)[is_rng_int(rng, 5)];
        } else if (st == 5) {
            k = (int)is_rng_int(rng, 3);
            t = k == 0 ? 0x194 : k == 1 ? 0x32 : 0x195;
        } else if (st == 6) {
            switch (is_rng_int(rng, 4)) {
            case 0: t = 0x14; break;
            case 1: v = 1; t = 0x33; break;
            case 2: t = 0x194; break;
            default: t = 0xfc;
            }
        } else if (st == 7) {
            t = 0x66;
        } else if (1 <= st && st <= 3) {
            t = IS_TAB(IS_PLATE_T6)[st - 1][is_rng_int(rng, 6)];
        }
    } else if (st == 1 || st == 2) {
        t = IS_TAB(IS_PLATE_T6)[0][is_rng_int(rng, 6)];
    } else if (st == 3 || st == 4) {
        t = IS_TAB(IS_PLATE_T6)[1][is_rng_int(rng, 6)];
    } else if (st == 5 || st == 6) {
        t = IS_TAB(IS_PLATE_T6)[2][is_rng_int(rng, 6)];
    } else if (st == 7 || st == 8) {
        t = IS_TAB(IS_PLATE_T5)[is_rng_int(rng, 5)];
    } else if (st == 9) {
        switch (is_rng_int(rng, 2)) {
        case 0: v = 1; t = 0x17; break;
        case 1: v = 1; t = 0x101; break;
        }
    } else if (st == 10) {
        k = (int)is_rng_int(rng, 3);
        if (stp == 0) {
            t = k == 0 ? 0x194 : k == 1 ? 0x32 : 0x195;
        } else {
            t = k == 0 ? 0x14 : k == 1 ? 0x4f : 0x43;
        }
    } else if (st == 0xb) {
        k = (int)is_rng_int(rng, 2);
        if (stp == 0) {
            t = k == 0 ? 0x194 : 0xfc;
        } else if (k == 0) {
            t = 0x14;
        } else {
            v = 1;
            t = 0x33;
        }
    } else if (st == 0xc) {
        // the backdrops of the "???" floor pick the class
        int bd = g->room.backdrop;
        if (bd == 0xd) {
            switch (is_rng_int(rng, 2)) {
            case 0: v = 1; t = 0x17; break;
            case 1: v = 1; t = 0x101; break;
            }
        } else if (bd == 0xe) {
            k = (int)is_rng_int(rng, 3);
            t = k == 0 ? 0x194 : k == 1 ? 0x32 : 0x195;
        } else if (bd == 0xf) {
            k = (int)is_rng_int(rng, 3);
            t = k == 0 ? 0x14 : k == 1 ? 0x4f : 0x43;
        } else if (bd == 0x10) {
            t = (int)is_rng_int(rng, 2) == 0 ? 0x194 : 0xfc;
        } else if (bd == 0x11) {
            k = (int)is_rng_int(rng, 2);
            if (k == 0) {
                t = 0x14;
            } else {
                v = 1;
                t = 0x33;
            }
        } else if (1 <= bd && bd <= 3) {
            t = IS_TAB(IS_PLATE_T6)[0][is_rng_int(rng, 6)];
        } else if (4 <= bd && bd <= 6) {
            t = IS_TAB(IS_PLATE_T6)[1][is_rng_int(rng, 6)];
        } else if (7 <= bd && bd <= 9) {
            t = IS_TAB(IS_PLATE_T6)[2][is_rng_int(rng, 6)];
        } else if (10 <= bd && bd <= 0xc) {
            t = IS_TAB(IS_PLATE_T5)[is_rng_int(rng, 5)];
        } else {
            t = (int)is_rng_int(rng, 2) == 0 ? 0x194 : 0xfc;
        }
    }
    *type = t;
    *variant = v;
}

// Room::GetCenterPos: the geometric centre of the room's bounds (the 2x2 rooms' fixed
// centre cells need their shape, which the state import does not carry)
IS_FN V2 is_room_center_pos(const IsRoom* r) {
    assert(r->shape < 9);
    V2 d = v2_sub(v2(r->right, r->bottom), v2(r->left, r->top));
    return v2_add(v2(r->left, r->top), v2_mul(d, 0.5f));
}
// Room::GetNextShockwaveId and Room::SetShockwaveParam.
IS_FN int is_room_next_shockwave_id(IsRoom* r) {
    return ++r->shockwave_next % 2;
}

IS_FN void is_room_set_shockwave(IsRoom* r, int id, V2 pos, float value, float strength,
        float delta, int frame, int duration) {
    assert((uint32_t)id < 2);
    r->shockwave_pos[id] = pos;
    r->ambient_value[id] = value;
    r->shockwave_strength[id] = strength;
    r->ambient_delta[id] = delta;
    r->ambient_frame[id] = frame;
    r->ambient_duration[id] = duration;
}


IS_FN void is_plate_reward(IsGame* g, int i);

// GridEntity_PressurePlate::update_normal: the player standing on the plate plays
// "Switched"; when that one-shot ends the plate is pressed ("On") and a reward plate pays
// out. An unpressed silver plate keeps the room's clear countdown topped up, and a
// pressed reward plate pays out again on the 4th frame of the next clear (then settles
// back to pressed)
IS_FN void is_plate_update_normal(IsGame* g, int i) {
    IsRoom* r = &g->room;
    IsGrid* e = &r->grid[i];
    IsSprite* sp = is_grid_sprite(r, i, IS_ANM2_grid_grid_pressureplate_anm2, 0);
    V2 pos = is_grid_pos(r, i);
    if (e->state == 0 && v2_len_sq(v2_sub(g->ent[0].pos, pos)) < 900.0f) {
        if (!is_sprite_playing(sp, IS_AN_Switched)) {
            is_sound(g, 0x1d5, 2);
        }
        is_sprite_play(sp, IS_AN_Switched, 0);
    }
    if (is_sprite_finished(sp, -1)) {
        if (e->state != 0) {
            goto tail;
        }
        e->state = 3;
        is_sprite_play(sp, IS_AN_On, 0);
        if (e->variant == 1) {
            is_plate_reward(g, i);
        }
    }
    if (e->state == 0) {
        if (e->variant != 0) {
            return;
        }
        r->clear_countdown = 10;
    }
tail:
    if (e->state == 4 && e->variant == 1) {
        int fc = is_room_frame_count(g);
        if (fc == 4) {
            is_plate_reward(g, i);
        } else if (4 < fc && (is_desc(g, g->room_index)->flags & 1) != 0) {
            e->state = 3;
        }
    }
}

// GridEntity_PressurePlate::Update: the clock, then the variant's update (Greed mode's
// timer plate is unported), then an unpressed plate's heavy path weight
IS_FN void is_plate_update(IsGame* g, int i) {
    IsRoom* r = &g->room;
    IsGrid* e = &r->grid[i];
    is_sprite_update(is_grid_sprite(r, i, IS_ANM2_grid_grid_pressureplate_anm2, 0));
    if ((uint32_t)e->variant < 2) {
        is_plate_update_normal(g, i);
    } else if (e->variant == 2) {
        assert(0);   // Greed mode's timer plate (update_greed)
    }
    if ((uint32_t)e->index < 0x1c0 && r->grid[e->index].path < 300 && e->state == 0) {
        r->grid[e->index].path = 300;
    }
}

// GridEntity_PressurePlate::play_normal_animation
IS_FN void is_plate_play_animation(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsSprite* sp = is_grid_sprite(&g->room, i, IS_ANM2_grid_grid_pressureplate_anm2, 0);
    if (e->state == 0) {
        is_sprite_play(sp, IS_AN_Off, 0);
    } else if (3 <= e->state && e->state <= 4) {
        is_sprite_play(sp, IS_AN_On, 0);
    }
}

// GridEntity_PressurePlate::InitSubclass: the sprite (the silver spritesheet is cosmetic),
// the silver plate's clear countdown, the animation, and the Greed-mode RNG
IS_FN void is_plate_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    (void)is_grid_sprite(&g->room, i, IS_ANM2_grid_grid_pressureplate_anm2, 1);
    if (e->variant == 2) {
        assert(0);   // Greed mode: TimerPlate.anm2, play_greed_animation, GreedModeRNG
    }
    if (e->variant == 0 && e->state == 0) {
        g->room.clear_countdown = 10;
    }
    is_plate_play_animation(g, i);
}

// GridEntity_PressurePlate::reward. A fresh local RNG from the InitSeed (shift 0x23)
// decides the kind: monsters (spawned at the doors far from the player, each with its own
// seed draw, a global speed draw and a unit vector) or a pickup trapdoor/poop/pickup
// roll. With no enemy in the room the spawned monsters shut every door and un-clear the
// room, so clearing it pays out again.
IS_FN IS_NOINLINE void is_plate_reward(IsGame* g, int i) {
    IsRoom* r = &g->room;
    IsGrid* e = &r->grid[i];
    IsRng rng = is_rng(e->init_seed, 0x23);
    int r2 = (int)is_rng_int(&rng, 2);
    V2 pos;
    if (r2 != 0) {
        if (e->state != 4) {
            is_sound(g, 0x10b, 2);
        }
        int before = g->room_enemies_new + g->room_enemies;
        int n = (int)is_rng_int(&rng, 3);
        int type, variant;
        is_plate_reward_monster(g, &rng, &type, &variant);
        // the spawn spots: every door cell further than 80 from the player
        V2 spots[9];
        int n_spots = 0;
        for (int s = 0; s < 8; s++) {
            if (r->door_cell[s] < 0) {
                continue;
            }
            V2 dp = is_grid_pos(r, r->door_cell[s]);
            if (6400.0f < v2_len_sq(v2_sub(g->ent[0].pos, dp))) {
                spots[n_spots++] = dp;
            }
        }
        if (n_spots == 0) {
            spots[n_spots++] = is_room_center_pos(r);
        }
        int first = (int)is_rng_int(&rng, 4);
        for (int k = first; k < n + 2 + first; k++) {
            uint32_t seed = is_rng_next(&rng);
            float speed = is_random(&g->mt);
            V2 off = v2_mul(v2_mul(is_random_unit_vector(g), speed), 20.0f);
            pos = v2_add(is_find_free_spawn(g, spots[k % n_spots], 0.0f, 0), off);
            is_spawn(g, type, variant, 0, pos, v2(0, 0), -1, seed);
        }
        if (before < 1 && 0 < g->room_enemies_new + g->room_enemies) {
            for (int s = 0; s < 8; s++) {
                if (r->door_cell[s] >= 0) {
                    is_door_close(g, r->door_cell[s], 0);
                }
            }
            if (is_desc(g, g->room_index)->flags & 1) {
                is_desc(g, g->room_index)->flags |= 0x80;
            }
            is_desc(g, g->room_index)->flags &= ~1u;
        }
        if ((is_desc(g, g->room_index)->flags & 1) == 0) {
            e->state = 4;
        }
        return;
    }
    is_sound(g, 0x10c, 2);
    pos = is_find_free_spawn(g, is_grid_pos(r, i), 0.0f, 1);
    int r100 = (int)is_rng_int(&rng, 100);
    if (r100 < 5) {
        uint32_t seed = is_rng_next(&rng);
        is_grid_spawn(g, is_grid_index(r, pos), IS_GRID_TRAPDOOR, 0, seed, 0);
    } else if (r100 < 10) {
        uint32_t seed = is_rng_next(&rng);
        is_grid_spawn(g, is_grid_index(r, pos), IS_GRID_POOP, 3, seed, 0);
    } else if (r100 == 10) {
        uint32_t seed = is_rng_next(&rng);
        is_grid_spawn(g, is_grid_index(r, pos), IS_GRID_POOP, 0, seed, 0);
    } else if (r100 == 0xb) {
        is_spawn(g, 5, 100, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
    } else if (r100 < 0x1e) {
        int k = (int)is_rng_int(&rng, 3);
        for (int j = 0; j < k + 1; j++) {
            pos = is_find_free_spawn(g, is_grid_pos(r, i), 0.0f, 1);
            is_spawn(g, 5, 0x14, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
        }
    } else if (r100 < 0x32) {
        int k = (int)is_rng_int(&rng, 2);
        for (int j = 0; j < k + 1; j++) {
            pos = is_find_free_spawn(g, is_grid_pos(r, i), 0.0f, 1);
            is_spawn(g, 5, 10, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
        }
    } else if (r100 < 0x46) {
        int k = (int)is_rng_int(&rng, 2);
        for (int j = 0; j < k + 1; j++) {
            pos = is_find_free_spawn(g, is_grid_pos(r, i), 0.0f, 1);
            is_spawn(g, 5, 0x28, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
        }
    } else if (r100 < 0x50) {
        uint32_t seed = is_rng_next(&rng);
        is_spawn(g, 5, IS_TAB(IS_PLATE_PICKUPS)[is_rng_int(&rng, 4)], 0, pos, v2(0, 0),
            -1, seed);
    } else if (0x54 < r100) {
        if (0x59 < r100) {
            is_spawn(g, 4, 3, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
        } else {
            // a slot near a wall stays, else it moves to a free spot at the room's centre
            V2 q = v2_add(pos, v2(40.0f, 0.0f));
            int blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
            if (blocked) {
                q = v2_add(pos, v2(-40.0f, 0.0f));
                blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
            }
            if (!blocked) {
                q = v2_add(pos, v2(0.0f, 40.0f));
                blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
                if (blocked) {
                    q = v2_add(pos, v2(0.0f, -40.0f));
                    blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
                }
            }
            if (blocked) {
                pos = is_find_free_spawn(g, is_room_center_pos(r), 0.0f, 1);
            }
            is_spawn(g, 6, 8, 0, pos, v2(0, 0), -1, is_rng_next(&rng));
        }
    } else {
        V2 q = v2_add(pos, v2(40.0f, 0.0f));
        int blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
        if (blocked) {
            q = v2_add(pos, v2(-40.0f, 0.0f));
            blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
        }
        if (!blocked) {
            q = v2_add(pos, v2(0.0f, 40.0f));
            blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
            if (blocked) {
                q = v2_add(pos, v2(0.0f, -40.0f));
                blocked = is_grid_collision_at(r, q) != IS_GC_NONE;
            }
        }
        if (blocked) {
            pos = is_find_free_spawn(g, is_room_center_pos(r), 0.0f, 1);
        }
        is_spawn(g, 6, is_rng_int(&rng, 2) == 0 ? 1 : 3, 0, pos, v2(0, 0), -1,
            is_rng_next(&rng));
    }
}

// -- door --

// Defined in the level generation / pickups sections: the door logic reads the target
// room's descriptor and the player's collectibles, and the clear branch spawns pickups
IS_FN IsDesc* is_desc(IsGame* g, int idx);
IS_FN int is_has_collectible(const IsPlayer* p, int id);

// GridEntity_Door keeps four animation names (+0xa38 OpenAnimation, +0xa40 CloseAnimation,
// +0xa48 LockedAnimation, +0xa50 OpenLockedAnimation) as IS_AN_* ids (-1 the empty name),
// a base ANM2 (+0x48) and an ExtraSprite (+0x540) for a locked door's chains or a
// Greed-mode bar. The room's SetRoomTypes loads them; everything else only plays.

// GridEntity_Door::IsRoomType
IS_FN int is_door_is_room_type(const IsDoor* d, int type) {
    return d->cur_type == type || d->tgt_type == type;
}

// GridEntity_Door::IsTargetRoomArcade: the Member Card draws the shop/treasure/library
// doors as arcade doors, and the "???" challenge runs on an arcade door
IS_FN int is_door_target_arcade(IsGame* g, IsDoor* d) {
    if (d->tgt_type == IS_RT_ARCADE) {
        return 1;
    }
    if ((d->tgt_type == IS_RT_TREASURE || d->tgt_type == IS_RT_SHOP
            || d->tgt_type == IS_RT_LIBRARY) && is_has_collectible(&g->player, 0x17c)) {
        return 1;
    }
    if (g->challenge != 0x18) {
        return 0;
    }
    return d->tgt_type != IS_RT_SECRET && d->tgt_type != IS_RT_SUPERSECRET;
}

// GridEntity_Door::should_bar_greed_door: a Greed-mode wave door
IS_FN int is_door_should_bar_greed(IsGame* g) {
    (void)g;
    assert(0);   // Greed mode: Game::GetGreedWavesNum and Level+0x9a18 are unported
    return 0;
}

// Level::CanOpenChallengeRoom: the room was done (descriptor bit 3) or the player is at
// full health; on the alt floors the sum of the players' hearts decides instead
IS_FN int is_level_can_open_challenge_room(IsGame* g, int idx) {
    IsDesc* d = is_desc(g, idx);
    if (d->data < 0) {
        return 0;
    }
    if (d->flags & 8) {
        return 1;
    }
    int hearts = g->player.hearts;   // the players' Hearts, summed
    if (g->lev.is_alt) {
        return hearts < 3;
    }
    return g->player.max_hearts <= g->player.hearts + g->player.soul_hearts;
}

// GridEntity_Door::load_animation_file: the sprite by the door's room types, its four
// animation names and the ExtraSprite; the spritesheet replacements per backdrop/stage
// (dark room, womb, cathedral, caves art) are cosmetic
IS_FN IS_NOINLINE void is_door_load_anims(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    int cur = d->cur_type, tgt = d->tgt_type;
    d->open_anim = IS_AN_Open;
    d->close_anim = IS_AN_Close;
    if (cur == IS_RT_SECRET || tgt == IS_RT_SECRET || cur == IS_RT_SUPERSECRET
            || tgt == IS_RT_SUPERSECRET) {
        // a hole in the wall (the dark room's own file)
        is_sprite_load(&d->sprite, g->room.backdrop == 0x10
            ? IS_ANM2_grid_door_08_holeinwall__darkroom_anm2
            : IS_ANM2_grid_door_08_holeinwall_anm2);
    } else if (cur == IS_RT_CURSE || tgt == IS_RT_CURSE
            || ((g->curses & 0x10) != 0 && cur == IS_RT_DEFAULT && tgt == IS_RT_DEFAULT)) {
        is_sprite_load(&d->sprite, IS_ANM2_grid_door_04_selfsacrificeroomdoor_anm2);
    } else if (is_door_target_arcade(g, d)) {
        is_sprite_load(&d->sprite, IS_ANM2_grid_door_05_arcaderoomdoor_anm2);
        d->locked_anim = IS_AN_KeyClosed;
        d->open_anim = IS_AN_Open;
        d->open_locked_anim = IS_AN_KeyOpen;
    } else if (tgt == 0x17) {   // the Greed-mode exit door
        is_sprite_load(&d->sprite, IS_ANM2_grid_door_32_exitdoor_anm2);
        d->open_anim = IS_AN_Open;
    } else if (cur == IS_RT_TREASURE || tgt == IS_RT_TREASURE) {
        int greed = g->difficulty == 2 || g->difficulty == 3;
        int gidx = -1;   // Level+0x9a54 Greed mode's treasure room index
        if (!greed || gidx == d->target_index || gidx == g->room_index) {
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_02_treasureroomdoor_anm2);
        } else {
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_31_treasureroomdoorgreed_anm2);
        }
        d->open_anim = IS_AN_Open;
        d->open_locked_anim = IS_AN_KeyOpen;
        d->locked_anim = IS_AN_KeyClosed;
    } else if (cur == IS_RT_BOSSRUSH || tgt == IS_RT_BOSSRUSH) {
        is_sprite_load(&d->sprite, IS_ANM2_grid_door_15_bossrushdoor_anm2);
        d->open_anim = IS_AN_Opened;
    } else if (d->target_index != -8 && g->room_index != -8) {
        if (d->target_index == -7 || g->room_index == -7) {
            // the Mega Satan room: no opening animation
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_24_megasatandoor_anm2);
            d->close_anim = IS_AN_Closed;
            goto tail;
        }
        if (cur == IS_RT_BOSS || tgt == IS_RT_BOSS) {
            if (g->stage == 9) {   // the Hush door
                is_sprite_load(&d->sprite, IS_ANM2_grid_door_30_hushdoor_anm2);
                d->close_anim = IS_AN_Closed;
                d->locked_anim = IS_AN_Closed;
                d->open_locked_anim = IS_AN_Opening;
                d->open_anim = IS_AN_Opening;
                goto tail;
            }
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_10_bossroomdoor_anm2);
            goto tail;
        }
        if (cur == IS_RT_CHALLENGE || tgt == IS_RT_CHALLENGE) {
            is_sprite_load(&d->sprite, g->lev.is_alt
                ? IS_ANM2_grid_door_09_bossambushroomdoor_anm2
                : IS_ANM2_grid_door_03_ambushroomdoor_anm2);
        } else if (cur == IS_RT_DEVIL || tgt == IS_RT_DEVIL) {
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_07_devilroomdoor_anm2);
        } else if (cur == IS_RT_ANGEL || tgt == IS_RT_ANGEL) {
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_07_holyroomdoor_anm2);
        } else {
            is_sprite_load(&d->sprite, IS_ANM2_grid_door_01_normaldoor_anm2);
            d->locked_anim = IS_AN_KeyClosed;
            d->open_locked_anim = IS_AN_KeyOpen;
            d->locked_anim = IS_AN_KeyClosed;
        }
    } else {
        // the door to the Blue Womb
        is_sprite_load(&d->sprite, IS_ANM2_grid_door_29_doortobluewomb_anm2);
        d->open_anim = IS_AN_Opened;
    }
tail:
    if (e->variant == 2) {
        is_sprite_load(&d->extra, IS_ANM2_grid_door_16_doublelock_anm2);
    } else if (e->variant == 3) {
        is_sprite_load(&d->extra, IS_ANM2_grid_door_18_crackeddoor_anm2);
    } else if (e->variant == 4 || e->variant == 6) {
        is_sprite_load(&d->extra, IS_ANM2_grid_door_17_bardoor_anm2);
        d->close_anim = IS_AN_Closed;
    }
    d->extra_visible = 0;
}

// GridEntity_Door::play_animation: the animation of the new state and variant, the chains
// or bar of a locked door (ExtraVisible). Nothing happens before load_animation_file has
// loaded the sprite. Below 30 frames of life (10 for the Hush door) the animation jumps to
// its last frame instead.
IS_FN IS_NOINLINE void is_door_play_animation(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (!d->sprite.loaded) {
        return;
    }
    int elapsed = g->frame - e->created_frame;
    int st = e->state, var = e->variant;
    int golden = g->player.golden_key != 0;
    d->extra_visible = 0;
    if (d->tgt_type == 0) {
        return;
    }
    if (st != 4 && st != 1 && st != 3) {
        // the door opens: the unlocked animation, a golden key's, or the locked one
        if (var == 1) {
            if (golden && d->cur_type != IS_RT_ARCADE && d->tgt_type != IS_RT_ARCADE
                    && d->cur_type != IS_RT_CHALLENGE && d->tgt_type != IS_RT_CHALLENGE
                    && !is_has_collectible(&g->player, 0x17c)) {
                is_sprite_play(&d->sprite, IS_AN_GoldenKeyOpen, 0);
                goto opened;
            }
            is_sprite_play(&d->sprite, d->open_locked_anim, 0);
        } else {
            if (var == 2) {
                is_sprite_play(&d->extra, golden ? IS_AN_GoldenKeyOpenChain2
                    : IS_AN_KeyOpenChain2, 0);
                d->extra_visible = 1;
            }
            is_sprite_play(&d->sprite, d->open_anim, 0);
        }
opened:
        if (elapsed < 0x1e && (d->tgt_type != IS_RT_BOSS || g->stage != 9 || elapsed < 10)) {
            is_sprite_set_last_frame(&d->sprite);
            d->extra_visible = 0;
        }
    } else if (d->cur_type == IS_RT_SECRET || d->tgt_type == IS_RT_SECRET
            || d->cur_type == IS_RT_SUPERSECRET || d->tgt_type == IS_RT_SUPERSECRET) {
        // a hole in the wall is hidden until it opens
        if (var == 7) {
            is_sprite_play(&d->sprite, IS_AN_Hidden, 0);
        }
    } else if (var == 1) {
        is_sprite_play(&d->sprite, d->locked_anim, 0);   // locked: the closed door
    } else if (var == 2 || var == 3 || var == 4 || var == 6) {
        is_sprite_play(&d->sprite, d->close_anim, 0);
        if (d->extra.loaded) {
            d->extra_visible = 1;
            if (var == 2) {
                if (e->state == 3) {
                    is_sprite_play(&d->extra, d->prev_state == 3 ? IS_AN_OneChain
                        : golden ? IS_AN_GoldenKeyOpenChain1 : IS_AN_KeyOpenChain1, 0);
                } else {
                    is_sprite_play(&d->extra, IS_AN_TwoChains, 0);
                }
            } else if (e->state == 4) {
                is_sprite_play(&d->extra, IS_AN_Damaged, 0);
            } else {
                if ((var == 6 || var == 4) && 10 < elapsed) {
                    d->extra_visible = 1;
                    is_sprite_play(&d->extra, IS_AN_Appear, 0);
                } else {
                    is_sprite_play(&d->extra, IS_AN_Idle, 0);
                }
            }
        }
    } else if (d->close_anim >= 0) {
        // a plain closed door: the close animation, and the bar's appearance
        is_sprite_play(&d->sprite, d->close_anim, 0);
        if (d->extra.loaded && var != 8) {
            d->extra_visible = 1;
            is_sprite_play(&d->extra, IS_AN_Appear, 0);
        }
    }
    if (var != 6 && var != 4 && (d->prev_variant == 6 || d->prev_variant == 4)) {
        is_sprite_play(&d->extra, IS_AN_Vanish, 0);
        d->extra_visible = 1;
    }
    d->prev_variant = var;
    d->prev_state = st;
}

// GridEntity_Door::InitSubclass: the door starts closed (or opened), its cell impassable,
// with no room types and no target
IS_FN void is_door_init(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (e->state == 0 || e->state == 2) {
        e->state = 1;
    }
    d->prev_state = e->state;
    d->prev_variant = e->variant;
    e->path = 1000;
    d->tgt_type = 0;
    d->cur_type = 0;
    d->target_index = -1;
    d->busted = 0;
    d->extra_visible = 0;
}

// GridEntity_Door::SetRoomTypes: the variant of the door between a room of type `cur` and
// one of type `tgt` (hole in the wall, bar, double lock, cracked, key), then its sprite
IS_FN IS_NOINLINE void is_door_set_room_types(IsGame* g, int i, int cur, int tgt) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    int greed = g->difficulty == 2 || g->difficulty == 3;
    d->cur_type = cur;
    d->tgt_type = tgt;
    if (e->variant != 0) {
        goto load;
    }
    if (greed && is_door_should_bar_greed(g)) {
        e->variant = 6;
        goto load;
    }
    if (cur == IS_RT_SECRET || cur == IS_RT_SUPERSECRET || cur == IS_RT_CURSE) {
        goto normal;
    }
    if (tgt == IS_RT_ARCADE) {
        goto variant1;
    }
    if (tgt == IS_RT_TREASURE) {
        if (g->stage != 1 && !greed) {
            goto variant1;   // a treasure door off Basement 1
        }
        goto challenge;
    }
    if (tgt == IS_RT_LIBRARY) {
        goto variant1;
    }
    if (tgt == IS_RT_SHOP) {
        if (!greed) {
            goto variant1;
        }
        goto challenge;
    }
    if (tgt == IS_RT_BOSS && g->stage == 9) {
        goto variant1;   // the Hush door
    }
challenge:
    // the "???" challenge runs a plain door to everything but the secret rooms
    if (g->challenge != 0x18 || tgt == IS_RT_SECRET || tgt == IS_RT_SUPERSECRET) {
        goto normal;
    }
variant1:
    e->variant = 1;
    goto load;
normal:
    if (greed && tgt == IS_RT_TREASURE) {
        assert(0);   // Greed mode's treasure room index (Level+0x9a54)
    }
    if (cur == IS_RT_SECRET || cur == IS_RT_SUPERSECRET) {
        goto off_grid;
    }
    if (tgt == 0x12 || tgt == 0x13) {   // Isaacs/Barren: a cracked door
        e->variant = 3;
        goto load;
    }
    if (tgt == 0x14 || tgt == 0x15) {   // Chest/Dice: a double lock
        e->variant = 2;
        goto load;
    }
    if (cur != IS_RT_MINIBOSS) {
        goto off_grid;
    }
    // an uncleared miniboss room bars its doors
    if ((is_desc(g, g->room_index)->flags & 0x10) != 0 || (is_desc(g, g->room_index)->flags & 1) == 0) {
        if ((is_desc(g, g->room_index)->flags & 1) == 0 && tgt != IS_RT_SECRET
                && tgt != IS_RT_SUPERSECRET) {
            e->variant = 4;
            goto load;
        }
    }
off_grid:
    if (d->target_index == -7) {
        e->variant = 5;   // the Mega Satan room
    } else if (cur == IS_RT_SECRET || tgt == IS_RT_SECRET || cur == IS_RT_SUPERSECRET
            || tgt == IS_RT_SUPERSECRET) {
        e->variant = 7;
    } else {
        e->variant = 8;
    }
load:
    is_door_load_anims(g, i);
    is_door_play_animation(g, i);
}

// GridEntity_Door::Open
IS_FN void is_door_open(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (e->state == 2 || e->variant == 7) {
        return;
    }
    if (d->tgt_type == IS_RT_CHALLENGE) {
        if (!is_level_can_open_challenge_room(g, d->target_index)
                && !is_has_effect(&g->player, 0xaf)) {
            return;
        }
    } else if (d->cur_type == IS_RT_CHALLENGE) {
        if (g->ambush_active) {
            return;
        }
    } else {
        if (d->cur_type == 0 || d->tgt_type == 0) {
            return;
        }
        if (e->variant != 4) {
            if (e->variant == 6 && !is_door_should_bar_greed(g)) {
                goto open;
            }
            // a door to a room already visited opens, a locked one does not
            if (e->variant == 1 && is_desc(g, d->target_index)->visited != 0) {
                goto open;
            }
            if (e->variant != 8) {
                return;
            }
        }
    }
open:
    if (e->variant == 6 && d->tgt_type == IS_RT_TREASURE) {
        assert(0);   // the Greed-mode barred treasure door keeps its state
    }
    e->variant = 8;
    e->state = 2;
    is_door_play_animation(g, i);
}

// GridEntity_Door::Close
IS_FN void is_door_close(IsGame* g, int i, int force) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (e->state == 1 && !force) {
        return;
    }
    e->state = 1;
    is_door_play_animation(g, i);
    if (d->cur_type == IS_RT_SECRET || d->tgt_type == IS_RT_SECRET
            || d->cur_type == IS_RT_SUPERSECRET || d->tgt_type == IS_RT_SUPERSECRET) {
        d->open_anim = IS_AN_Open;   // a hole in the wall closes visibly
    }
}

// GridEntity_Door::Bar
IS_FN void is_door_bar(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    e->state = 1;
    e->variant = 4;
    if (!d->extra.loaded) {
        is_door_load_anims(g, i);
    }
    is_door_play_animation(g, i);
}

// GridEntity_Door::IsLocked: only the four locked/unlocked door variants count
IS_FN int is_door_is_locked(IsGrid* e) {
    int v = e->variant;
    return v == 4 || v == 1 || v == 3 || v == 2 || v == 5;
}

// GridEntity_Door::SetLocked
IS_FN void is_door_set_locked(IsGame* g, int i, int locked) {
    IsGrid* e = &g->room.grid[i];
    if (e->variant == 4) {
        if (!locked) {
            return;
        }
        e->variant = 1;
    } else {
        e->variant = locked ? 1 : 8;
    }
    is_door_play_animation(g, i);
}

// GridEntity_Door::SpawnDust: three to six dust effects along the door's axis, each
// spawned with its own seed and four speed draws and updated at once
IS_FN void is_door_spawn_dust(IsGame* g, int i) {
    int n = is_random_n(&g->mt, 4) + 3;
    for (int k = 0; k < n; k++) {
        is_mt_u32(&g->mt);
        (void)is_random(&g->mt);   // lateral speed
        (void)is_random(&g->mt);   // speed along the door's axis
        (void)is_random(&g->mt);   // spread
        (void)is_random_unit_vector(g);
        (void)is_random(&g->mt);   // sprite speed
        (void)is_random_n(&g->mt, 0xf);   // frame
        is_cosmetic_effect(g, 0x3b);
        is_hook(g, 'U', 0x3b);
    }
}

// GridEntity_Door::CanBlowOpen: a secret (or supersecret) door, a devil/angel door, and
// the door out of a boss room on a finished floor can be blown open; an ordinary door
// cannot
IS_FN int is_door_can_blow_open(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (g->stage_type != 3 && (g->stage == 0xb || g->stage == 0xc)
            && (is_desc(g, g->room_index)->flags & 1) == 0) {
        return 0;   // the devil/angel floors need the room cleared
    }
    int tgt = d->tgt_type, cur = d->cur_type, var = e->variant;
    if (tgt == 0 || e->state == 2) {
        return 0;
    }
    if (cur == IS_RT_DEFAULT && tgt == IS_RT_DEFAULT) {
        return var != 4 && var != 1 && var != 2 && var != 5;
    }
    if (cur != IS_RT_SECRET) {
        if (tgt != IS_RT_SECRET) {
            if (cur == IS_RT_SUPERSECRET) {
                goto tail;
            }
            if (tgt != IS_RT_SUPERSECRET) {
                return var == 3;
            }
        }
        if (cur == IS_RT_BOSS) {
            return var == 3;
        }
    }
tail:
    // a secret room's hole in the wall, a devil/angel door, or a door of a cleared room
    if (tgt != IS_RT_BOSS
            && (((is_desc(g, g->room_index)->flags & 0x10) == 0 && cur != IS_RT_MINIBOSS)
                || (is_desc(g, g->room_index)->flags & 1) != 0)) {
        if (cur != IS_RT_CHALLENGE) {
            return 1;
        }
        if ((is_desc(g, g->room_index)->flags & 8) != 0) {
            return 1;
        }
    }
    return var == 3;
}

// GridEntity_Door::TryBlowOpen(from_explosion): a blast on a blow-openable door opens it
// (a hole in the wall that Level::UncoverHiddenDoor reveals), on any other unlocked door it
// only swaps the door kind (8 open, 4 barred while the room is not cleared, 6 miniboss)
IS_FN int is_door_try_blow_open(IsGame* g, int i, int from_explosion) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (e->variant == 0 || e->variant == 7) {
        assert(0);   // Level::UncoverHiddenDoor (the minimap hole) and the discovery music
    }
    if (!is_door_can_blow_open(g, i)) {
        if (e->variant != 0 && e->variant != 7) {
            return 0;
        }
        e->variant = d->cur_type == IS_RT_MINIBOSS || (is_desc(g, g->room_index)->flags & 0x10) != 0
            ? 4 : 8;
        if (from_explosion) {
            is_door_spawn_dust(g, i);
        }
        is_door_play_animation(g, i);
        return 0;
    }
    assert(0);   // the blown-open door ("Opened"/"Break", Level::UncoverHiddenDoor)
    return 1;
}

// GridEntity_Door::TryUnlock(force): spends a key (or a coin for an arcade door, or
// nothing with the golden key / trinket 0x53) and opens the door; a variant-2 double lock
// switches to its cracking state first and opens on the second try
IS_FN int is_door_try_unlock(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    int force = 0;   // Room::check_player_enter_door's call
    if (!force) {
        if (e->state == 2 || (uint32_t)(e->variant - 1) > 1) {
            return 0;
        }
        if (d->extra_visible && e->state == 3
                && (is_sprite_playing(&d->extra, IS_AN_GoldenKeyOpenChain1)
                    || is_sprite_playing(&d->extra, IS_AN_KeyOpenChain1))) {
            return 0;
        }
        int arcade = is_door_target_arcade(g, d);
        if (arcade && 0 < g->player.num_coins) {
            goto unlock;
        }
        if (!arcade && d->tgt_type == IS_RT_SHOP && is_has_trinket(g, &g->player, 0x53)) {
            goto unlock;
        }
        if (d->tgt_type == IS_RT_BOSS && g->stage == 9) {
            goto unlock;   // the Hush door
        }
        if (is_door_target_arcade(g, d)) {
            return 0;
        }
        if (!is_try_use_key(g)) {
            return 0;
        }
    }
unlock:
    if (is_door_target_arcade(g, d) && !force) {
        is_add_coins(g, -1);
    }
    if (e->variant != 2 || e->state == 3 || force) {
        e->state = 2;
        is_door_play_animation(g, i);
        e->variant = 8;
        is_sound(g, d->tgt_type == IS_RT_BOSS && g->stage == 9 ? 0xe : 0x9c, 2);
        return 1;
    }
    e->state = 3;
    is_door_play_animation(g, i);
    return 0;
}

// GridEntity_Door::Update: the collision class, the closing animation's sound (frame 2 of
// "Close", +0x23), the open door's "Opened" animation, the challenge door that shuts again
// and the animation clock
IS_FN void is_door_update(IsGame* g, int i) {
    IsGrid* e = &g->room.grid[i];
    IsDoor* d = is_door_state(&g->room, i);
    if (e->state == 2) {
        if (g->player.item_state != 0x82
                && ((d->target_index != -7 && g->room_index != -7
                        && (d->tgt_type != IS_RT_BOSS || g->stage != 9))
                    || is_sprite_finished(&d->sprite, -1))) {
            e->coll = IS_GC_WALL_EXCEPT_PLAYER;
        }
    } else {
        e->coll = IS_GC_WALL;
        // the closing door's sound at frame 2 of a non-looping "Close"
        if (is_sprite_playing(&d->sprite, d->close_anim)
                && !IS_TAB(IS_ANIMS)[d->sprite.base.anim].loop
                && is_sprite_frame(&d->sprite) == 2) {
            is_sound(g, 0x23, 10);
        }
    }
    int hole = d->cur_type == IS_RT_SECRET || d->tgt_type == IS_RT_SECRET
        || d->cur_type == IS_RT_SUPERSECRET || d->tgt_type == IS_RT_SUPERSECRET;
    int boss = d->tgt_type == IS_RT_BOSS && (is_desc(g, d->target_index)->flags & 1) == 0;
    int opened = (hole || boss) && is_sprite_finished(&d->sprite, d->open_anim);
    if ((is_door_target_arcade(g, d) || d->tgt_type == 0x17)
            && d->cur_type == IS_RT_DEFAULT) {
        opened = is_sprite_finished(&d->sprite, -1) || opened;
    }
    if (opened) {
        is_sprite_play(&d->sprite, IS_AN_Opened, 0);
    }
    if ((g->curses & 0x10) != 0) {
        assert(0);   // the cursed door damages a player standing in a normal door
    }
    // a challenge room that can no longer be opened shuts its door again
    if (d->tgt_type == IS_RT_CHALLENGE && d->cur_type != IS_RT_SECRET
            && d->cur_type != IS_RT_SUPERSECRET && e->variant != 8
            && !is_level_can_open_challenge_room(g, d->target_index)
            && !is_has_effect(&g->player, 0xaf)) {
        is_door_close(g, i, 0);
    }
    is_sprite_update(&d->sprite);
    is_sprite_update(&d->extra);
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
    case IS_GRID_FIREPLACE:
        is_fire_update(g, i);
        break;
    case IS_GRID_POOP:
        is_poop_update(g, i);
        break;
    case IS_GRID_DOOR:
        is_door_update(g, i);
        break;
    case IS_GRID_PRESSURE_PLATE:
        is_plate_update(g, i);
        break;
    default:
        assert(0);  // fireplace, trapdoor, stairs, gravity, statue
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
    case IS_GRID_FIREPLACE:
        is_fire_init(g, i);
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
    case IS_GRID_PRESSURE_PLATE:
        is_plate_init(g, i);
        break;
    default:
        assert(0);  // fireplace, trapdoor, stairs, gravity, statue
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

// Defined later (pickups / level generation): the clear award, the trinket queries and
// the unlock bits
IS_FN void is_room_spawn_clear_award(IsGame* g);
IS_FN int is_has_trinket(const IsGame* g, const IsPlayer* p, int id);
IS_FN int is_unlocked(const IsGame* g, int id);
IS_FN const IsRoomCfg* is_desc_cfg(IsGame* g, int idx);

// Room::GetAliveEnemiesCount: EntityList::Update's CanShutDoors count plus the spawns
// since (a corpse still counts until its next update removes it)
IS_FN int is_room_alive_count(const IsGame* g) {
    int n = g->room_enemies_new + g->room_enemies;
    return n < 0 ? 0 : n;
}

// Level::CanSpawnDevilRoom: the devil room is still to come (stages 2..8, or stage 1 under
// the ??? challenge) and the floor's boss room has at least two doors
IS_FN int is_level_can_spawn_devil_room(IsGame* g) {
    int stage = g->stage + ((g->curses & 2) != 0);
    if (g->stage_type != 3) {
        if (stage == 1) {
            if (g->lin.challenge_id != 0x11) {
                return 0;
            }
        } else if (9 <= stage) {
            return 0;
        }
    }
    const IsDesc* d = &g->lev.desc[g->lev.last_boss];
    if (d->data < 0) {
        return 0;
    }
    int doors = IS_TAB(IS_ROOMCFG)[d->data].doors, n = 0;
    for (int s = 0; s < 8; s++) {
        n += (doors >> s) & 1;
    }
    return 1 < n;
}

// Room::TrySpawnDevilRoomDoor(force): only in the boss room, rolled on the level's second
// RNG; the room itself is built by Level::InitializeDevilAngelRoom (levelgen) and the door
// by make_door + a dust effect
IS_FN void is_room_try_spawn_devil_door(IsGame* g, int force) {
    (void)force;
    if (!is_level_can_spawn_devil_room(g) || g->room.list_index != g->lev.last_boss) {
        return;
    }
    assert(0);   // GetDevilRoomChance, the room RNG roll, InitializeDevilAngelRoom
}

// Room::TrySpawnBossRushDoor(force): the boss room of Womb 2 (stage 6, or 5 with the
// labyrinth curse) after the Mom fight, before the par time unless forced
IS_FN void is_room_try_spawn_boss_rush_door(IsGame* g, int force) {
    if (g->room.list_index != g->lev.last_boss
            || g->stage + 1 - ((g->curses & 2) == 0) != 6) {
        return;
    }
    for (int s = 0; s < 8; s++) {
        if (g->room.door_cell[s] >= 0
                && g->room.grid[g->room.door_cell[s]].type == IS_GRID_DOOR
                && g->room.door[s].target_index == -5) {
            return;   // the boss rush door is already there
        }
    }
    if (is_has_collectible(&g->player, 0x226)) {
        force = 1;
    }
    assert(force);   // Game+0x1f5dbc par time vs Game+0x1f5db8 (Mom clear time)
    assert(0);       // make_door and the room RNG (spawn seed, shifts 5)
}

// Room::TrySpawnBlueWombDoor(force, ignore_time): the boss room of Womb 2 before the time
// limit, when "???" is unlocked
IS_FN void is_room_try_spawn_blue_womb_door(IsGame* g, int force, int ignore_time) {
    (void)force;
    (void)ignore_time;
    if (!is_unlocked(g, 0xea) || g->room.list_index != g->lev.last_boss) {
        return;
    }
    int stage = g->stage + 1 - ((g->curses & 2) == 0);
    if (!(stage < g->lin.ch_70 || g->challenge == 0)
            || !(stage < g->lin.d_c0 || g->lin.daily == 0) || stage != 8) {
        return;
    }
    for (int s = 0; s < 8; s++) {
        if (g->room.door_cell[s] >= 0
                && g->room.grid[g->room.door_cell[s]].type == IS_GRID_DOOR
                && g->room.door[s].target_index == -8) {
            return;
        }
    }
    assert(0);   // the time limit, make_door and the room RNG (spawn seed, shifts 5)
}

// Room::TrySpawnTheVoidDoor: the boss room of the Void stage once it is unlocked
IS_FN void is_room_try_spawn_the_void_door(IsGame* g) {
    if (!is_unlocked(g, 0x140)) {
        return;
    }
    int stage = g->stage + 1 - ((g->curses & 2) == 0);
    if (!(stage < g->lin.ch_70 || g->challenge == 0)
            || !(stage < g->lin.d_c0 || g->lin.daily == 0) || stage != 9
            || is_desc_cfg(g, g->room_index) == 0
            || is_desc_cfg(g, g->room_index)->type != IS_RT_BOSS) {
        return;
    }
    assert(0);   // make_door(5) and SetRoomTypes for the door to the Void
}

// Room::TryTriggerShovelQuest: clearing the Basement 1 boss room within 11:45 starts the
// Broken Shovel quest (Level+0x9a70 bit 0x10000 and the sound +0x5a)
IS_FN void is_room_try_trigger_shovel_quest(IsGame* g) {
    // Game::AchievementUnlocksDisallowed is 0 for the recorded runs (no debug run's
    // Seeds+0 lock, no special seed and no mod locking achievements)
    if ((g->level_state & 0x10000) != 0 || g->manager_228 == 0) {
        return;
    }
    if (g->room.list_index != g->lev.last_boss || g->stage != 1 || 0x709 <= g->frame) {
        return;
    }
    g->level_state |= 0x10000;
    is_sound(g, 0x5a, 2);
    assert(0);   // Room+0x420c and the shovel quest's follow-up
}

// PlayerManager::TriggerRoomClear -> Entity_Player::TriggerRoomClear: every player's active
// item gains a charge (two in the arcade, curse, challenge, library-like room types) and
// the trinkets 0x48/0x2e/3 add their rolls. The sim has no items: the charge lives in the
// items slice and nothing else here draws or spawns.
IS_FN void is_player_manager_trigger_room_clear(IsGame* g) {
    assert(!is_has_trinket(g, &g->player, 0x143) && !is_has_trinket(g, &g->player, 0x146)
        && !is_has_trinket(g, &g->player, 0x48) && !is_has_trinket(g, &g->player, 0x2e)
        && !is_has_trinket(g, &g->player, 3));
}

// Room::check_pressure_plates_triggered: HasTriggerPressurePlates, and once every plate of
// the room is pressed the descriptor's "plates done" bit (2) plus the fireplaces' morph.
// Room::check_player_enter_door that follows it belongs to the rooms slice.
IS_FN void is_room_check_pressure_plates(IsGame* g) {
    IsRoom* r = &g->room;
    if (is_desc(g, g->room_index)->flags & 2) {
        return;
    }
    int plates = 0, unpressed = 0;
    for (int i = 0; i < r->w * r->h; i++) {
        const IsGrid* e = &r->grid[i];
        if (e->type == IS_GRID_PRESSURE_PLATE && e->variant == 0) {
            plates++;
            unpressed += e->state == 0;
        }
    }
    g->room_plates = plates != 0;
    if (plates == 0 || unpressed != 0) {
        return;
    }
    is_desc(g, g->room_index)->flags |= 2;
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (is_enemy(e) && e->type == 0x21 && (e->variant == 1 || e->variant == 3)) {
            assert(0);   // Entity_NPC::Morph and the fireplace's AI are unported
        }
    }
}

// Room::SetClear (Lua Room:SetClear): the current RoomDescriptor's clear bit
IS_FN void is_room_set_clear(IsGame* g, int clear) {
    if (clear) {
        is_desc(g, g->room_index)->flags |= 1;
    } else {
        is_desc(g, g->room_index)->flags &= ~1u;
    }
}

// Room::Update's room-clear branch: the countdown (Room+0x1598), the doors it opens, the
// clear events (the devil/boss rush/Blue Womb/Void doors, the Broken Shovel quest), the
// clear sound and the clear award, then Room::check_pressure_plates_triggered. Greed
// mode's waves (Room+0x41a8) and Ambush are not modelled.
IS_FN void is_room_update_clear(IsGame* g) {
    IsRoom* r = &g->room;
    assert(g->difficulty < 2);   // greed modes
    if (is_room_alive_count(g) < 1 && !g->ambush_active && r->greed_timer < 1) {
        if (r->clear_countdown < 1) {
            // Manager+0xefe8 (the room-clear music flag) is not modelled
            for (int s = 0; s < 8; s++) {
                // the game walks Room's door array (+0xe30), which only holds real doors
                int c = r->door_cell[s];
                if (c >= 0 && r->grid[c].type == IS_GRID_DOOR) {
                    is_door_open(g, c);
                }
            }
            if ((is_desc(g, g->room_index)->flags & 1) == 0) {
                is_desc(g, g->room_index)->flags |= 1;
                // the descriptor's ClearCount and ScoreSheet::AddClearedRoom are score only
                if (g->challenge == 0x1f && r->list_index == g->lev.last_boss
                        && g->stage + 1 - ((g->curses & 2) == 0) == 6) {
                    assert(0);   // Room::SpawnMomExitDoor (the challenge 0x1f Mom fight)
                }
                is_room_try_spawn_devil_door(g, 1);
                is_sound(g, 0x24, 2);
                is_room_try_spawn_boss_rush_door(g, 0);
                is_room_try_spawn_blue_womb_door(g, 1, 0);
                is_room_try_spawn_the_void_door(g);
                is_room_try_trigger_shovel_quest(g);
                if ((is_desc(g, g->room_index)->flags & 0x80) == 0) {
                    is_player_manager_trigger_room_clear(g);
                    is_room_spawn_clear_award(g);
                }
            }
        } else {
            r->clear_countdown--;
        }
    } else {
        r->clear_countdown = 10;
    }
    is_room_check_pressure_plates(g);
}

// ---- Pickups ----

// Entity_Player item queries. The collectible counts are the game's +0x28d8 vector; a
// collectible that is only held as the active item or as a temporary effect (neither is
// modelled) would count as not held.
IS_FN int is_has_collectible(const IsPlayer* p, int id) {
    assert(0 <= id && id < IS_MAX_COLLECTIBLE);
    return 0 < p->n_collectible[id];
}

// PersistentGameData::Unlocked: the save's unlock byte, or the debug-run shortcut (the
// recorder's sandboxed saves have none unlocked)
IS_FN int is_unlocked(const IsGame* g, int id) {
    assert(id < IS_MAX_UNLOCKED);
    if (g->lin.unlocked[id]) {
        return 1;
    }
    if (g->lin.manager_mode == 2) {
        return g->lin.daily == 0 ? g->lin.ea5 : 1;
    }
    return 0;
}

// Game+0x2160cc is written only by StartDailyChallenge; the traces are normal runs
IS_FN int is_daily(const IsGame* g) {
    (void)g;
    return 0;
}

// Game::HasSeedEffect: random run seeds carry no seed effects
IS_FN int is_seed_effect(const IsGame* g, int id) {
    (void)g;
    (void)id;
    return 0;
}

IS_FN int is_max_trinkets(const IsPlayer* p) {
    return is_has_collectible(p, 0x8b) || is_has_collectible(p, 0x1ca) ? 2 : 1;
}

// Entity_Player::HasTrinket. The rewrites for trinkets 0x15/0x40/0x4b only matter when
// those trinkets are held, which the traces do not do.
IS_FN int is_has_trinket(const IsGame* g, const IsPlayer* p, int id) {
    if (g->challenge == 0x1c) {
        static const int8_t k[10] = {0x1a, 0xc, 0x60, 0x42, 9, 0xb, 0x40, 0x1b, 0x41, 10};
        for (int i = 0; i < 10; i++) {
            if (k[i] == id) {
                return 1;
            }
        }
    }
    if (id != 0x40 && id != 0x15) {
        if (id == 0x4b) {
            goto slots;
        }
        if (is_has_trinket(g, p, 0x15)) {
            int f = g->frame % 4;
            if (id == 0x30 && f == 2) {
                return 1;
            }
            if (id == 0x17 && f == 3) {
                return 1;
            }
        }
        if (is_has_trinket(g, p, 0x40)) {
            static const int8_t k[8] = {9, 0xb, 0x41, 0x1b, 10, 0xc, 0x1a, 0x42};
            if (id == k[(g->frame / 0x5a) % 8]) {
                return 1;
            }
        }
        if (is_has_trinket(g, p, 0x4b)) {
            assert(0);  // trinket 0x4b reads the room descriptor's SpawnSeed
        }
    }
    if (id == 0x18) {
        if (0 < p->trinket_timer[0]) {
            return 1;
        }
    } else if (id == 0x13) {
        if (0 < p->trinket_timer[1]) {
            return 1;
        }
    }
slots:
    if (is_max_trinkets(p) == 0) {
        assert(0);  // the trinket bitfield / item queue path
    }
    for (int i = 0; i < 2; i++) {
        if (p->trinkets[i] == id) {
            return 1;
        }
    }
    return 0;
}

// Entity_Player::IsBlackHeart
IS_FN int is_black_heart(const IsPlayer* p, int n) {
    if (0 < n && n <= p->soul_hearts && (n & 1)) {
        return (p->black_hearts >> (((n - 1) >> 1) & 0x1f)) & 1;
    }
    return 0;
}

// Entity_Player::AdjustBlackHearts: the mask follows soul hearts from the top
IS_FN void is_adjust_black_hearts(IsPlayer* p) {
    int soul = p->soul_hearts;
    if (soul == 0) {
        p->black_hearts = 0;
        return;
    }
    int n = (soul + 1) / 2;
    if (n < 0x20) {
        int acc = 0, kept = 0;
        do {
            if (((uint32_t)p->black_hearts >> (n & 0x1f) & 1) != 0) {
                kept++;
                acc |= 1 << (n & 0x1f);
            }
            n++;
        } while (n != 0x20);
        p->black_hearts = ~acc & p->black_hearts;
        for (; 0 < kept; kept--) {
            for (;;) {
                if (soul < 1) {
                    return;
                }
                if ((soul & 1) && !is_black_heart(p, soul)) {
                    break;
                }
                soul--;
                if (kept < 1) {
                    return;
                }
            }
            p->black_hearts |= 1 << ((soul >> 1) & 0x1f);
            soul--;
        }
    }
}

// Entity_Player::update_red_hearts: only collectible 0x1ed's dirty flags
IS_FN void is_update_red_hearts(IsPlayer* p) {
    if (is_has_collectible(p, 0x1ed)) {
        assert(0);  // EvaluateItems is the items slice
    }
}

// Entity_Player::update_golden_hearts: golden hearts crumble when the health slot count
// drops (the coin/particle burst belongs to the damage slice)
IS_FN void is_update_golden_hearts(IsGame* g) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    if (e->dead == 0 && 0 < p->golden_hearts) {
        int h = p->max_hearts <= p->hearts ? p->max_hearts : p->hearts;
        int slots = (h + 1) / 2 + (p->soul_hearts + 1) / 2 + p->bone_hearts;
        if (slots < p->golden_slots) {
            assert(0);  // golden hearts crumble (damage slice)
        }
        p->golden_slots = slots;
    }
}

// Entity_Player::update_bone_hearts
IS_FN void is_update_bone_hearts(IsGame* g) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    int lim = 6;
    if (e->variant != 1 && p->player_type != 0x10 && p->player_type != 0x11) {
        lim = 0xc;
    }
    lim = lim - ((p->max_hearts + p->soul_hearts + 1) >> 1);
    if (p->bone_hearts < lim) {
        lim = p->bone_hearts;
    }
    p->bone_hearts = lim;
    if (lim < 1) {
        p->bone_hearts = 0;
        p->bone_mask = 0;
        return;
    }
    int n = (p->soul_hearts + 1) / 2 + lim;
    int mask = (int)(0xffffffffu >> ((0x20u - (unsigned)n) & 0x1f)) & p->bone_mask;
    p->bone_mask = mask;
    if (0 < n) {
        int i = 0;
        do {
            lim = lim - 1 + ((1 << (i & 0x1f) & mask) == 0);
            i++;
        } while (i != n);
    }
    n = n - 1;
    if (0 < lim && -1 < n) {
        for (;;) {
            int bit = 1 << (n & 0x1f);
            if ((bit & mask) == 0) {
                lim--;
                p->bone_mask = bit | mask;
            }
            n--;
            if (lim < 1 || n < 0) {
                break;
            }
            mask = p->bone_mask;
        }
    }
}

IS_FN int is_get_effective_max_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    assert(p->player_type != 4 && p->player_type != 10 && p->player_type != 0x11);
    return p->max_hearts + p->bone_hearts * 2;
}

IS_FN int is_get_heart_limit(const IsGame* g) {
    const IsPlayer* p = &g->player;
    return g->ent[0].variant != 1 && p->player_type != 0x10 && p->player_type != 0x11
        ? 0x18 : 0xc;
}

IS_FN int is_can_pick_red_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    assert(p->player_type != 0x11);
    return p->hearts < is_get_effective_max_hearts(g);
}

IS_FN int is_can_pick_soul_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    assert(p->player_type != 0x10 && p->player_type != 0x11);
    int lim = g->ent[0].variant != 1 ? 0x18 : 0xc;
    return p->max_hearts + p->bone_hearts * 2 + p->soul_hearts < lim;
}

IS_FN int is_can_pick_black_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    assert(p->player_type != 0x10);
    if (is_can_pick_soul_hearts(g)) {
        return 1;
    }
    int soul = p->soul_hearts;
    if (1 < soul) {
        int i = 1;
        while (is_black_heart(p, i)) {
            i += 2;
            if (soul <= i) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

IS_FN int is_can_pick_golden_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    int h = p->max_hearts <= p->hearts ? p->max_hearts : p->hearts;
    int slots = (p->soul_hearts + 1) / 2 + (h + 1) / 2 + p->bone_hearts;
    return p->golden_hearts < slots;
}

IS_FN int is_can_pick_bone_hearts(const IsGame* g) {
    const IsPlayer* p = &g->player;
    assert(p->player_type != 0x11 && p->player_type != 10);
    int lim = g->ent[0].variant != 1 && p->player_type != 0x10 ? 0xc : 6;
    return (p->max_hearts + p->bone_hearts * 2 + p->soul_hearts + 1) >> 1 < lim;
}

// Entity_Player::AddMaxHearts (Isaac: no Keeper/Forgotten/Bone paths)
IS_FN void is_add_max_hearts(IsGame* g, int n, int fill) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 10 && p->player_type != 0x11 && p->player_type != 4
        && p->player_type != 0x10 && p->player_type != 0xe);
    int lim = g->ent[0].variant != 1 ? 0x18 : 0xc;
    int m = n + p->max_hearts;
    if (lim <= m) {
        m = lim;
    }
    if (m < 0) {
        m = 0;
    }
    p->max_hearts = m;
    int eff = is_get_effective_max_hearts(g);
    if (lim < p->soul_hearts + eff) {
        int s = lim - eff;
        p->soul_hearts = s < 0 ? 0 : s;
    }
    if (eff < p->hearts) {
        p->hearts = eff;
    }
    (void)fill;
    is_adjust_black_hearts(p);
    is_update_red_hearts(p);
    is_update_golden_hearts(g);
    is_update_bone_hearts(g);
}

// Entity_Player::AddHearts
IS_FN void is_add_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 4 && p->player_type != 10 && p->player_type != 0x11
        && p->player_type != 0xe);
    int h = n + p->hearts;
    int cap = p->max_hearts + p->bone_hearts * 2;
    if (cap < h) {
        h = cap;
    }
    p->hearts = h > -1 ? h : 0;
    is_update_red_hearts(p);
    is_update_golden_hearts(g);
    is_update_bone_hearts(g);
}

// Entity_Player::AddSoulHearts
IS_FN void is_add_soul_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 10 && p->player_type != 0xe && p->player_type != 0x10
        && p->player_type != 0x11);
    int s = n + p->soul_hearts;
    if (s < 0) {
        s = 0;
    }
    int lim = g->ent[0].variant != 1 ? 0x18 : 0xc;
    p->soul_hearts = s;
    int cap = p->max_hearts + p->bone_hearts * 2;
    if (lim < cap + s) {
        s = lim - cap;
        p->soul_hearts = s;
    }
    is_adjust_black_hearts(p);
    is_update_golden_hearts(g);
    is_update_bone_hearts(g);
}

// Entity_Player::AddBlackHearts
IS_FN void is_add_black_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 10 && p->player_type != 0x10 && p->player_type != 0xe
        && p->player_type != 0x11);
    int soul = p->soul_hearts;
    int odd = n & 1;
    int back = 0;
    if (soul & 1) {
        soul = soul + 1;
        odd = 0;
        back = -(n & 1);
    }
    int lim = g->ent[0].variant != 1 ? 0x17 : 0xb;
    if (soul + p->bone_hearts * 2 + p->max_hearts < lim) {
        int a = (back + soul) / 2;
        int b = (soul + odd + n) / 2;
        for (; a < b; a++) {
            p->black_hearts |= 1 << (a & 0x1f);
        }
    } else {
        int i = soul - 1;
        if (0 < i && 0 < n) {
            int got = 0;
            do {
                if (!is_black_heart(p, i)) {
                    got += 2;
                    p->black_hearts |= 1 << ((i >> 1) & 0x1f);
                }
                i -= 2;
            } while (0 < i && got < n);
        }
    }
    is_add_soul_hearts(g, n);
    is_update_golden_hearts(g);
    is_update_bone_hearts(g);
}

// Entity_Player::AddGoldenHearts
IS_FN void is_add_golden_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    int h = p->max_hearts <= p->hearts ? p->max_hearts : p->hearts;
    int slots = (p->soul_hearts + 1) / 2 + (h + 1) / 2 + p->bone_hearts;
    int v = n + p->golden_hearts;
    if (slots <= v) {
        v = slots;
    }
    p->golden_hearts = v;
    is_update_golden_hearts(g);
}

// Entity_Player::AddBoneHearts (the positive path)
IS_FN void is_add_bone_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 10 && p->player_type != 0xe && p->player_type != 0x11);
    assert(0 <= n);
    int lim = g->ent[0].variant != 1 && p->player_type != 0x10 ? 0xc : 6;
    int old = p->bone_hearts;
    lim = lim - ((p->soul_hearts + old * 2 + p->max_hearts + 1) >> 1);
    if (lim <= n) {
        n = lim;
    }
    if (n < 1) {
        return;
    }
    p->bone_hearts = old + n;
    int mask = p->bone_mask;
    for (int i = 0; i < n; i++) {
        mask |= 1 << ((i + ((p->soul_hearts + 1) >> 1) + old) & 0x1f);
    }
    p->bone_mask = mask;
}

// Entity_Player::AddEternalHearts
IS_FN void is_add_eternal_hearts(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(p->player_type != 10 && p->player_type != 0xe);
    int v = n + p->eternal_hearts;
    if (v < 1) {
        p->eternal_hearts = 0;
        return;
    }
    p->eternal_hearts = v;
    if (v != 1) {
        int even = (v - (v >> 31)) & ~1;
        is_add_max_hearts(g, even, 0);
        if (g->challenge != 0x19) {
            is_add_hearts(g, even);
        }
        p->eternal_hearts = v % 2;
    }
}

// Entity_Player::AddCoins
IS_FN void is_add_coins(IsGame* g, int n) {
    IsPlayer* p = &g->player;
    assert(!(0 < n && p->player_type == 0xe));
    int c = n + p->num_coins;
    p->num_coins = c < 99 ? (c < 1 ? 0 : c) : 99;
    if (is_has_collectible(p, 0x6d)) {
        assert(0);  // EvaluateItems
    }
    if (is_has_collectible(p, 0x1f5)) {
        assert(0);  // Keeper's sack thresholds
    }
}

IS_FN void is_add_keys(IsPlayer* p, int n) {
    int k = n + p->num_keys;
    p->num_keys = k < 99 ? (k < 1 ? 0 : k) : 99;
}

IS_FN void is_add_bombs(IsPlayer* p, int n) {
    int b = n + p->num_bombs;
    p->num_bombs = b < 99 ? (b < 1 ? 0 : b) : 99;
}

IS_FN void is_add_golden_key(IsPlayer* p) {
    p->golden_key = 1;
}

IS_FN void is_add_golden_bomb(IsPlayer* p) {
    p->golden_bomb = 1;
}

// Entity_Player::TriggerHeartPickedUp: only collectible 0x19d's pregnancy counter
IS_FN void is_trigger_heart_picked_up(IsGame* g) {
    if (is_has_collectible(&g->player, 0x19d)) {
        assert(0);  // Isaac's Heart pregnancy counter
    }
}

IS_FN int is_get_max_pocket(const IsPlayer* p) {
    assert(!is_has_collectible(p, 0xfb) && !is_has_collectible(p, 0xfc)
        && !is_has_collectible(p, 0x1a0) && !is_has_collectible(p, 0x1c6));
    return 1;
}

// Entity_Player::AddCard / AddPill: one pocket slot, spilling the old item in front
IS_FN void is_add_pocket(IsGame* g, int id, int card) {
    IsPlayer* p = &g->player;
    int last = is_get_max_pocket(p) - 1;
    if (p->pocket_id[last] != 0) {
        int s = is_spawn(g, 5, p->pocket_card[last] ? 300 : 70, p->pocket_id[last],
            g->ent[0].pos, v2(0, 0), 0, is_mt_u32(&g->mt));
        if (s >= 0) {
            g->ent[s].u.pickup.delay = 4;
        }
    }
    if (p->pocket_id[last] == 0 && last != 0) {
        for (int i = 0; i < last; i++) {
            p->pocket_id[i + 1] = p->pocket_id[i];
            p->pocket_card[i + 1] = p->pocket_card[i];
        }
    }
    p->pocket_id[0] = id;
    p->pocket_card[0] = card ? 1 : 0;
}

// Entity_Player::TryUseKey
IS_FN int is_try_use_key(IsGame* g) {
    IsPlayer* p = &g->player;
    if (p->golden_key) {
        return 1;
    }
    if (p->num_keys < 1) {
        return 0;
    }
    p->num_keys = p->num_keys - 1;
    if (is_has_trinket(g, p, 0x57)) {
        assert(0);  // Mom's Key spawns a heart pickup
    }
    return 1;
}

// Entity_Player::FullCharge with no active item (items are a later slice)
IS_FN int is_full_charge(IsGame* g) {
    (void)g;
    return 0;
}

// Entity_Player::TryHoldTrinket
IS_FN int is_try_hold_trinket(IsGame* g, int id) {
    IsPlayer* p = &g->player;
    int max = is_max_trinkets(p);
    int ok = 1;
    if (max < 2) {
        if (id != 0x29) {
            ok = 0;
            if (p->trinkets[0] != 0x35) {
                if (p->trinkets[0] == 0x40) {
                    ok = g->challenge != 0x1c;
                } else {
                    ok = 1;
                    if (p->trinkets[0] == 0x10) {
                        ok = !is_daily(g);
                    }
                }
            }
        }
    }
    return ok;
}

// Entity_Player::AddTrinket: the first free slot takes the trinket and its cache flags
// (EvaluateItems then runs if they were set). AddCostume is cosmetic. Trinket 7 (Rosary)
// raises the pools' Bible-upgrade chance; trinket 0x79 adds a temporary effect.
IS_FN void is_add_trinket(IsGame* g, int id) {
    IsPlayer* p = &g->player;
    const IsItemCfg* c = is_trinket_config(id);
    assert(c != NULL);
    int max = is_max_trinkets(p);
    if (max == 0) {
        assert(0);  // the trinket bitfield path
    }
    int slot = 0;
    if (p->trinkets[0] != 0) {
        for (;;) {
            slot++;
            if (slot == max) {
                assert(p->dirty == 0);  // no free slot: the game writes nothing
                goto effects;
            }
            if (p->trinkets[slot] == 0) {
                break;
            }
        }
    }
    p->trinkets[slot] = id;
    p->dirty |= c->cache;
    if (p->dirty) {
        is_evaluate_items(g);
    }
effects:
    assert(id != 7 && id != 0x79);  // AddBibleUpgrade / the temporary effect
}

// Entity_Player::DropTrinket for the sim's single normal trinket: the held one becomes a
// pickup at pos (a global MT draw for its seed)
IS_FN void is_drop_trinket(IsGame* g, V2 pos) {
    IsPlayer* p = &g->player;
    is_flush_queue_item(g);
    int id = p->trinkets[0];
    assert(p->trinkets[1] == 0);
    assert(id != 0x35 && id != 0x40 && id != 0x10);
    p->trinkets[0] = 0;
    if (id != 0) {
        p->dirty |= is_trinket_config(id)->cache;
        if (p->dirty) {
            is_evaluate_items(g);
        }
        int s = is_spawn(g, 5, 0x15e, id, pos, v2(0, 0), 0, is_mt_u32(&g->mt));
        if (s >= 0) {
            g->ent[s].u.pickup.delay = 4;
        }
    }
}

// Entity_Player::IsHoldingItem: the item animation (+0x750) plays one of these
IS_FN int is_holding_item(const IsPlayer* p) {
    const IsAnimState* s = &p->item_sprite.base;
    if (s->anim < 0) {
        return 0;
    }
    int n = IS_TAB(IS_ANIMS)[s->anim].name;
    return n == IS_AN_Pickup || n == IS_AN_LiftItem || n == IS_AN_HideItem
        || n == IS_AN_UseItem;
}

// Entity_Player::IsHeldItemVisible: the item animation's null-0 frame "visible" byte
// (the player anm2's null frames; the item queue flushes when it goes 1 -> 0)
IS_FN int is_item_visible(const IsPlayer* p) {
    if (!is_holding_item(p)) {
        return 0;
    }
    const IsSprite* sp = &p->item_sprite;
    int n = sp->base.anim < 0 ? -1 : IS_TAB(IS_ANIMS)[sp->base.anim].name;
    static const float pickup_at[9] = {0, 2, 4, 6, 8, 35, 37, 39, 41};
    static const uint8_t pickup_v[9] = {0, 1, 1, 1, 1, 1, 0, 0, 0};
    static const float use_at[6] = {0, 2, 11, 13, 15, 17};
    static const uint8_t use_v[6] = {0, 1, 1, 0, 0, 0};
    static const float lift_at[5] = {0, 2, 4, 6, 8};
    static const uint8_t lift_v[5] = {0, 1, 1, 1, 1};
    const float* at;
    const uint8_t* v;
    int nf;
    if (n == IS_AN_Pickup) {
        at = pickup_at;
        v = pickup_v;
        nf = 9;
    } else if (n == IS_AN_UseItem) {
        at = use_at;
        v = use_v;
        nf = 6;
    } else if (n == IS_AN_LiftItem) {
        at = lift_at;
        v = lift_v;
        nf = 5;
    } else {
        assert(0);  // HideItem / other item animations
        return 0;
    }
    int i = 0;
    while (i + 1 < nf && at[i + 1] <= sp->base.position) {
        i++;
    }
    return v[i];
}

// Entity_Player::CanPickupItem
IS_FN int is_can_pickup_item(IsGame* g) {
    IsEnt* e = &g->ent[0];
    IsPlayer* p = &g->player;
    int n = e->sprite.base.anim < 0 ? -1 : IS_TAB(IS_ANIMS)[e->sprite.base.anim].name;
    if (p->extra_anim || p->extra_item) {
        if (n != IS_AN_Hit && !is_holding_item(p)) {
            return 0;
        }
    }
    if (e->dead) {
        return 0;
    }
    return n != IS_AN_Death;  // the item action timer +0x2af4 is 0 with no items
}

// Entity_Player::PlayItemNullAnimation + AnimatePickup(ANM2 const&, bool): the item
// animation is a copy of the player's ANM2 with the pickup animation forced
IS_FN void is_player_animate_pickup(IsGame* g, int anim) {
    IsPlayer* p = &g->player;
    p->item_sprite = g->ent[0].sprite;
    p->item_sprite.speed = 1.0f;
    is_sprite_play(&p->item_sprite, anim, 1);
    p->extra_item = 1;
    p->extra_anim = 0;
}

// Entity_Player::FlushQueueItem
IS_FN void is_flush_queue_item(IsGame* g) {
    IsPlayer* p = &g->player;
    if (p->queue_kind == 0) {
        return;
    }
    if (p->queue_kind == 2) {
        is_add_trinket(g, p->queue_id);
    } else {
        is_add_collectible(g, p->queue_id, p->queue_charge, p->queue_touched ^ 1);
    }
    p->queue_kind = 0;
    p->queue_charge = 0;
    p->queue_touched = 0;
}

// Room::GetFrameCount
IS_FN int is_room_frame_count(const IsGame* g) {
    return g->room_loaded ? g->frame - g->room_start : -1;
}

// KAGE::Math::Vector2::FromAngle
IS_FN V2 is_from_angle(float deg) {
    float s, c;
    is_sincosf(is_degrees_to_radians(deg), &s, &c);
    return v2(c, s);
}

// RandomUnitVector(unsigned int): RNG(seed, 0x12) then one float through 2*pi
IS_FN V2 is_random_unit_vector_seed(uint32_t seed) {
    IsRng r = is_rng(seed, 0x12);
    double a = (double)is_rng_float(&r) * 3.141592653589793;
    float s, c;
    is_sincosf((float)(a + a), &s, &c);
    return v2(c, s);
}

// Room::GetClampedPosition with margins (the L-room corner boundaries are the
// zero-margin ones; no trace uses an L room)
IS_FN V2 is_clamped_position_margin(const IsRoom* r, V2 p, float l, float t, float rr,
        float b) {
    p.x = p.x < r->left + l ? r->left + l : p.x > r->right - rr ? r->right - rr : p.x;
    p.y = p.y < r->top + t ? r->top + t : p.y > r->bottom - b ? r->bottom - b : p.y;
    assert(r->shape < 9);
    return p;
}

// Room::GetShopItemPrice: 5 for most wares, 3 for the half hearts, 15 for a collectible
// outside a devil room and heart prices inside one (-1 one heart, -2 two, -3 soul hearts
// when the player has none). No items: NumCollectibleHeld(0x40) is 0, so the count is 1.
IS_FN int is_room_get_shop_item_price(const IsGame* g, int variant, int subtype) {
    IsRng r = is_rng((uint32_t)(subtype + variant)
        | (is_desc((IsGame*)g, g->room_index)->award_seed & 0xfffff800u), 0x23);
    int has38 = is_has_trinket(g, &g->player, 0x38);   // the "Discount" trinket
    int price = 5;
    if (variant == 100) {
        if (g->room.type == IS_RT_DEVIL || g->room.type == IS_RT_BLACK_MARKET) {
            if (g->player.max_hearts < 1) {
                price = -3;
            } else if (has38) {
                price = -1;
            } else {
                const IsItemCfg* c = is_item_config(subtype);
                if (c == NULL) {
                    price = is_rng_int(&r, 2) == 0 ? -1 : -2;
                } else {
                    price = (c->devilprice < 2) - 2;
                }
            }
        } else {
            price = 0xf;
        }
    } else if (variant == 10) {
        price = ((unsigned)(subtype - 1) < 2 ? -2 : 0) + 5;
    }
    if (g->room.type == IS_RT_SHOP && is_has_trinket(g, &g->player, 0xd)) {
        return -1000;
    }
    int held = 0;  // NumCollectibleHeld(0x40) + 1 - TemporaryEffects::HasEffect(0x40)
    if (held < 2 || price < 1) {
        if (0 < held) {
            if (price < 6) {
                if (price < 1) {
                    return price;
                }
                price = price + 1;
            }
            price = price >> 1;
        }
        return price;
    }
    return -1000;
}

// Room::TryGetShopDiscount
IS_FN int is_room_try_get_shop_discount(const IsGame* g, int shop_id, int price) {
    if (0 < price && (int)g->shop_discount == shop_id) {
        if (5 < price) {
            return price >> 1;
        }
        price = (price + 1) >> 1;
    }
    return price;
}

// Room::FindFreePickupSpawnPosition: random points on a growing circle around p
IS_FN V2 is_find_free_pickup_spawn(IsGame* g, V2 p, float radius, int players) {
    const IsRoom* room = &g->room;
    IsRng rng = is_rng(0x441c1dfd, 3);
    int tries = 100, idx = -1;
    V2 cur = v2(0, 0);
    for (;;) {
        int c = is_grid_collision(room, is_grid_index(room, cur));
        int bad = c != 0;
        if (!bad) {
            int i = is_grid_index(room, cur);
            if (i > -1 && room->grid[i].type != IS_GRID_NULL
                    && (room->grid[i].type == 0x11 || room->grid[i].type == 0x12
                    || room->grid[i].type == 0x14)) {
                bad = 1;
            } else if (idx < 0) {
                bad = 1;
            } else if (599 < room->grid[idx].path) {
                bad = 1;
            }
        }
        if (!bad) {
            break;
        }
        tries--;
        if (tries == -1) {
            V2 cl = is_clamped_position_margin(room, p, 20.0f, 20.0f, 20.0f, 20.0f);
            return is_grid_pos(room, is_grid_index(room, cl));
        }
        radius = radius <= 500.0f ? radius + 5.0f : 5.0f;
        V2 dir = is_from_angle(is_rng_float(&rng) * 360.0f);
        V2 np = v2_add(p, v2_mul(dir, radius));
        cur = np;
        V2 cl = is_clamped_position(room, cur);
        if (cl.x != cur.x || cl.y != cur.y) {
            continue;
        }
        idx = is_grid_index(room, cur);
        if (idx < 0 || 600 <= room->grid[idx].path) {
            continue;
        }
        cur = is_grid_pos(room, idx);
        for (int k = 0; k < g->n_order; k++) {
            const IsEnt* e = &g->ent[g->order[k]];
            int t = e->type;
            if (t != 5 && t != 4 && t != 6 && !(players && (is_enemy(e) || t == 1))) {
                continue;
            }
            if (v2_dist(e->pos, cur) < 20.0f) {
                idx = -1;
            }
        }
    }
    return cur;
}

// Entity_Pickup::PlayDropSound
IS_FN void is_pickup_drop_sound(IsGame* g, const IsEnt* e) {
    int v = e->variant, st = e->subtype;
    if (v == 10) {
        is_sound(g, st == 7 ? 0x1d2 : st == 0xb ? 0x1d3 : 0x44, 2);
    } else if (v == 0x14) {
        if (st == 5 || st == 1 || st == 4) {
            is_sound(g, 0xe9, 2);
        } else if (st == 6 || st == 2) {
            is_sound(g, 0xe7, 2);
        } else if (st == 3) {
            is_sound(g, 0xc6, 2);
        }
    } else if (v == 0x1e) {
        is_sound(g, 0x3b, 2);
    } else if (v == 0x28) {
        is_sound(g, st != 4 ? 0x28 : 0x1d2, 2);
    } else if (v == 0x45 || v == 0x46) {
        is_sound(g, 0x26, 2);
    } else if (v == 0x3c || v == 0x32 || v == 0x168 || v == 0x33 || v == 0x35 || v == 0x34
            || v == 0x36) {
        is_sound(g, 0x15, 2);
    } else if (v == 0x15e || v == 300) {
        is_sound(g, 0xf9, 2);
    } else if (v == 0x6e) {
        is_sound(g, 0x1cf, 2);
    }
}

// Entity_Pickup::PlayPickupSound
IS_FN IS_NOINLINE void is_pickup_pickup_sound(IsGame* g, const IsEnt* e) {
    int v = e->variant, st = e->subtype;
    if (v == 10) {
        if (st == 4) {
            is_sound(g, 0x10a, 2);
        } else if (st == 8 || st == 3) {
            is_sound(g, 0x36, 2);
        } else if (st == 6) {
            is_sound(g, 0x1d4, 2);
        } else if (st == 7) {
            is_sound(g, 0x1d1, 2);
        } else if (st == 0xb) {
            is_sound(g, 0x1cd, 2);
        } else if (st != 10) {
            is_sound(g, 0xb9, 2);
        }
    } else if (v == 0x14) {
        if (st == 4 || st == 1 || st == 5) {
            is_sound(g, 0xea, 2);
        } else if (st == 6 || st == 2) {
            is_sound(g, 0xe8, 2);
        } else if (st == 3) {
            is_sound(g, 199, 2);
        }
    } else if (v == 0x1e) {
        if (st == 3 || st == 1 || st == 4) {
            is_sound(g, 0x3a, 2);
        } else if (st == 2) {
            is_sound(g, 0xcc, 2);
        }
    } else if (v == 0x28) {
        if (st != 4) {
            is_sound(g, 0xc9, 2);
        } else {
            is_sound(g, 0x1d6, 2);
        }
    } else if (v == 0x15e || v == 0x46 || v == 0x45) {
        is_sound(g, 0xfc, 2);
    } else if (v == 300) {
        int type = e->subtype < 0x17 ? 1 : e->subtype < 0x20 ? 2 : e->subtype < 0x24 ? 3
            : e->subtype < 0x29 ? 4 : e->subtype == 0x29 ? 7 : e->subtype == 0x31 ? 6
            : e->subtype == 0x32 ? 5
            : (e->subtype == 0x34 || e->subtype == 0x2a || e->subtype == 0x36
                || e->subtype == 0x35) ? 8 : e->subtype == 0x2d ? 9 : e->subtype == 0x2b ? 10
            : e->subtype == 0x33 ? 0xb : e->subtype == 0x2f ? 0xc : 2;
        is_sound(g, (1 < (unsigned)(type - 3) && type != 6 && type != 7) ? 8 : 0xfc, 2);
    } else if (v == 100) {
        unsigned k = (unsigned)(st - 0xb);
        if (k < 0x3d && ((0x1000000000000003ull >> (k & 0x3f)) & 1) != 0) {
            is_sound(g, 1, 0x1e);
        } else {
            int rt = g->room.type;
            if (rt == 5 || rt == 6) {
                is_sound(g, 0x81, 2);
            } else if (rt == 0xc || rt == 4) {
                is_sound(g, 0x80, 2);
            } else if (rt == 2) {
                is_sound(g, 0x82, 2);
            } else if (rt == 0xe) {
                is_sound(g, 0x13c, 2);
            } else {
                is_sound(g, 0x17, 2);
            }
        }
    }
}

// Entity_Pickup::SetPrice: the price sprite (+0x740) only draws; the main animation and
// the collision class are gameplay
IS_FN void is_pickup_set_price(IsGame* g, IsEnt* e, int price) {
    IsPickup* k = &e->u.pickup;
    k->price = price;
    if (price == 0) {
        if (e->variant == 100 && g->room.type != 0x10) {
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        }
        return;
    }
    if (e->variant == 100) {
        is_sprite_set_frame_named(&e->sprite, IS_AN_ShopIdle, 0);
    } else {
        is_sprite_set_frame_named(&e->sprite, IS_AN_Idle, 0);
    }
    e->ent_coll = 1;
}

// ItemConfig::Card::Type by card id (LoadPocketItems): 1 tarot, 2 suit, 3 rune, ...
IS_FN int is_card_type(int id) {
    if (id < 0x17) {
        return 1;
    }
    if (id < 0x20) {
        return 2;
    }
    if (id < 0x24) {
        return 3;
    }
    if (id < 0x29) {
        return 4;
    }
    if (id == 0x29) {
        return 7;
    }
    if (id == 0x31) {
        return 6;
    }
    if (id == 0x32) {
        return 5;
    }
    if (id == 0x34 || id == 0x2a || id == 0x36 || id == 0x35) {
        return 8;
    }
    if (id == 0x2d) {
        return 9;
    }
    if (id == 0x2b) {
        return 10;
    }
    if (id == 0x33) {
        return 0xb;
    }
    return id == 0x2f ? 0xc : 2;
}

// Entity_Player::GetTrinketMultiplier: 2 while the active item is collectible 0x1b7 (the
// trinket doubler), 1 otherwise. The sim models no active item, so the slot is empty.
IS_FN int is_trinket_multiplier(const IsPlayer* p) {
    (void)p;
    return 1;
}

// Manager+0x642: the Butter Bean easter egg that turns its pedestal into collectible
// 0x1e4. No gameplay code writes the byte (it comes from the save's boot path) and the
// recorder's sandboxed saves have it clear.
IS_FN int is_wait_what(const IsGame* g) {
    (void)g;
    return 0;
}

// Entity_Pickup::Init's chest type chain: LAB_0064765e for a plain chest, LAB_00647694 for
// a locked one and LAB_006476af for the rest (a mimic/elemental chest only rerolls into a
// red one when The Left Hand is held). 0x45 is the grab bag, which the caller handles.
IS_FN int is_pickup_chest_roll(IsGame* g, IsRng* rng, int variant) {
    if (variant == 0x32) {
        if (is_rng_int(rng, 0x28) == 0) {
            variant = 0x36;
        } else if (is_rng_int(rng, 0x14) == 0) {
            variant = 0x168;
        } else if (is_rng_int(rng, 0x32) == 0) {
            variant = 0x33;
        } else if (is_rng_int(rng, 0x50) == 0) {
            variant = 0x34;
        } else if (is_rng_int(rng, 100) == 0) {
            return 0x45;
        }
    }
    if (variant == 0x32 || variant == 0x3c) {
        if (is_rng_int(rng, 0x640) == 0) {
            variant = 0x35;
        }
    }
    if (is_has_trinket(g, &g->player, 0x3d)) {   // The Left Hand
        variant = 0x168;
    }
    return variant;
}

// RandomShuffle (0x73f960): the swap loop from the top down, one Random(i+1) each
IS_FN void is_random_shuffle(int* v, int n, IsRng* rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)is_rng_int(rng, (uint32_t)(i + 1));
        int t = v[i];
        v[i] = v[j];
        v[j] = t;
    }
}

// Room::init_shop: the descriptor's eight shop item kinds, shuffled from its AwardSeed,
// one of the first three replaced by kind 7 (a pedestal); a devil room's or black market's
// slots are all 7. The RNG's advanced seed is written back to the descriptor.
IS_FN void is_room_init_shop(IsGame* g) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    IsRng rng = is_rng(d->award_seed, 0x23);
    if (r->type == IS_RT_DEVIL || r->type == IS_RT_BLACK_MARKET) {
        for (int i = 0; i < 8; i++) {
            d->shop_slot[i] = 7;
        }
        d->award_seed = rng.seed;
        return;
    }
    assert((uint32_t)(g->difficulty - 2) >= 2);   // greed mode's fixed shop
    int v[8], n = 0;
    for (int i = 0; i < 7; i++) {
        v[n++] = i;
    }
    if (3 < r->shop_level) {
        v[n++] = 7;
    }
    is_random_shuffle(v, n, &rng);
    for (int i = 0; i < n; i++) {
        d->shop_slot[i] = v[i];
    }
    d->shop_slot[is_rng_int(&rng, 3)] = 7;
    d->shop_idx = 0;
    d->shop_disc = is_rng_int(&rng, 3) == 0 ? -1 : (int)is_rng_int(&rng, 6);
    d->award_seed = rng.seed;
}

// Room::GetShopItem: the slot's kind selects the ware and its subtype; kind 7 and 9 are a
// room-pool collectible, 8 the boss pool (greed mode's 0x11) and 10 a trinket
IS_FN void is_room_get_shop_item(IsGame* g, int slot, int* variant, int* subtype,
        uint32_t seed) {
    if (slot > 7) {
        slot = 8;
    }
    if (slot < 0) {
        slot = 0;
    }
    int greed = (uint32_t)(g->difficulty - 2) < 2;
    switch (is_desc(g, g->room_index)->shop_slot[slot]) {
    case 0:
        *variant = 10;
        *subtype = 1;
        break;
    case 1:
        *variant = 0x28;
        *subtype = 1;
        break;
    case 2:
        *variant = 0x46;
        *subtype = (int)(seed % 13) + 1;   // ItemPool::GetPill
        break;
    case 3:
        *variant = 0x1e;
        *subtype = 1;
        break;
    case 4:
        *variant = 10;
        *subtype = 3;
        break;
    case 5:
        *variant = 0x5a;
        break;
    case 6:
        *variant = 300;
        *subtype = is_item_pool_get_card(g, seed, 1, 0, 0);
        break;
    case 7:
        *variant = 100;
        *subtype = (int)is_room_get_seeded_collectible(g, seed);
        break;
    case 8:
        *variant = 100;
        *subtype = (int)is_item_pool_get_collectible(g, greed ? 0x11 : 2, 1, seed);
        break;
    case 9:
        *variant = 100;
        *subtype = (int)is_item_pool_get_collectible(g, greed ? 0x10 : 0, 1, seed);
        break;
    case 10:
        *variant = 0x15e;
        *subtype = is_item_pool_get_trinket(g);
        break;
    default:
        assert(0);   // a shop kind above 10
    }
}

// Room::MakeShopItem: the next slot's ware, priced by GetShopItemPrice with the sale
// discount of the descriptor's discount slot; the descriptor's counter wraps at 8 and the
// slot's index is returned as the pickup's ShopItemId
IS_FN int is_room_make_shop_item(IsGame* g, int* variant, int* subtype, int* price_out,
        uint32_t seed) {
    IsDesc* d = is_desc(g, g->room_index);
    if (d->shop_idx < 0) {
        is_room_init_shop(g);
    }
    is_room_get_shop_item(g, d->shop_idx, variant, subtype, seed);
    int price = is_room_get_shop_item_price(g, *variant, *subtype);
    *price_out = price;
    if (0 < price && d->shop_idx == d->shop_disc) {
        if (price < 6) {
            price++;
        }
        *price_out = price >> 1;
    }
    int slot = d->shop_idx;
    d->shop_idx = (slot + 1) & 7;
    return slot;
}

// Entity_Pickup::Init: the variant/subtype resolution from a local RNG(InitSeed, 0x23),
// then Entity::Init with the resolved pair, the sprite and the price
IS_FN IS_NOINLINE void is_pickup_init(IsGame* g, IsEnt* e) {
    IsPickup* k = &e->u.pickup;
    IsPlayer* p = &g->player;
    k->charge = 0;
    k->price = 0;
    k->shop_item_id = 0;
    k->timeout = -1;
    k->wait = 0;
    k->c44 = 0;
    k->touched = 0;
    k->c2e = 0;
    k->delay = 0;
    k->magnet = 0;
    k->anim_state = 0;
    k->auto_update_price = 1;
    k->options = 0;
    IsRng rng = is_rng(e->init_seed, 0x23);
    int variant = e->variant, subtype = e->subtype;
    int rolled = 0;            // the variant-0 roll already picked a chest's type
    int hint = subtype;        // the roll's table selector
    if (variant == 0) {
        // the "random pickup" roll: one float over the table its SubType names picks the
        // variant (the layouts' random pickup entries and most drops pass SubType 0)
        assert((unsigned)subtype < 5);
        float f = is_rng_float(&rng);
        subtype = 0;
        if (hint == 1) {  // a room's contents: no hearts
            if (f < 0.2f) {
                variant = 0x14;
            } else if (f < 0.3f && is_has_trinket(g, p, 0x54)) {
                variant = 0x14;
            } else if (f < 0.35f) {
                variant = 0x1e;
            } else if (f < 0.5f) {
                variant = 0x28;
            } else if (f < 0.55f) {
                variant = 0x5a;
            } else if (f < 0.65f) {
                variant = 0x46;
            } else if (f < 0.7f) {
                variant = 300;
            } else if (f < 0.72f) {
                variant = 0x15e;
            } else {
                variant = 10;
            }
        } else if (hint == 2) {
            if (f < 0.15f || (f < 0.2f && is_has_trinket(g, p, 0))) {
                variant = 0x14;
            } else if (f < 0.35f) {
                variant = 0x1e;
            } else if (f < 0.5f) {
                variant = 0x28;
            } else if (f < 0.55f) {
                variant = 0x32;
            } else if (f < 0.6f) {
                variant = 0x3c;
            } else if (f < 0.65f) {
                variant = 0x33;
            } else if (f < 0.75f || (f < 0.77f && is_has_trinket(g, p, 0x48))) {
                variant = 0x5a;   // Watch Battery: 1/2 of the hearts stay batteries
            } else if (f < 0.79f) {
                variant = 0x46;
            } else if (f < 0.83f) {
                variant = 300;
            } else if (f < 0.84f) {
                variant = 0x15e;
            } else {
                variant = 10;
            }
        } else if (hint == 3) {
            if (f < 0.2f) {
                variant = 0x1e;
            } else if (f < 0.5f) {
                variant = 0x28;
            } else if (f < 0.55f) {
                variant = 0x5a;
            } else if (f < 0.65f) {
                variant = 0x46;
            } else if (f < 0.7f) {
                variant = 300;
            } else if (f < 0.72f) {
                variant = 0x15e;
            } else {
                variant = 10;
            }
        } else if (hint == 4) {
            if (f < 0.2f || (f < 0.3f && is_has_trinket(g, p, 0x54))) {
                variant = 0x14;
            } else if (f < 0.35f) {
                variant = 0x1e;
            } else if (f < 0.55f) {
                variant = 0x28;
            } else if (f < 0.6f) {
                variant = 0x5a;
            } else if (f < 0.7f) {
                variant = 0x46;
            } else if (f < 0.75f) {
                variant = 300;
            } else {
                variant = 10;
            }
        } else {
            // SubType 0: the widest table, the one the layouts and the clear award use
            if (f < 0.15f) {
                variant = 10;
            } else if (f < 0.3f || (f < 0.35f && is_has_trinket(g, p, 0))) {
                variant = 0x14;
            } else if (f < 0.5f) {
                variant = 0x1e;
            } else if (f < 0.65f) {
                variant = 0x28;
            } else if (f < 0.7f) {
                variant = is_pickup_chest_roll(g, &rng, 0x32);
                rolled = 1;
            } else if (f < 0.75f) {
                variant = is_pickup_chest_roll(g, &rng, 0x3c);
                rolled = 1;
            } else if (f < 0.8f) {
                variant = is_pickup_chest_roll(g, &rng, 0x33);
                rolled = 1;
            } else if (f < 0.9f) {
                variant = 0x5a;
            } else if (f < 0.92f && is_has_trinket(g, p, 0x48)) {
                variant = 0x5a;
            } else if (f < 0.94f) {
                variant = 0x46;
            } else if (f < 0.98f) {
                variant = 300;
            } else if (f < 0.99f) {
                variant = 0x15e;
            } else {
                variant = 100;
            }
        }
    }
    if (rolled) {
        // a chest's chain above already fixed the variant and wrote SubType 1 (the grab bag
        // keeps 0) and the game skips the per-variant resolution here
        if (variant != 0x45) {
            subtype = 1;
        }
    } else if (variant == 10) {
        if (subtype == 0) {
            subtype = 1;
            if (is_rng_int(&rng, 2) == 0) {
                subtype = 2;
            }
            if (is_rng_int(&rng, 0x28) == 0) {
                subtype = 9;
            }
            if (is_rng_int(&rng, 100) == 0) {
                subtype = 10;
            }
            if (is_rng_int(&rng, 0x32) == 0) {
                subtype = 4;
            } else {
                if (is_has_trinket(g, p, 0x12)
                        && is_rng_int(&rng, (uint32_t)(0x1e / is_trinket_multiplier(p)))
                            == 0) {
                    subtype = 4;
                }
                if (is_has_collectible(p, 0xee) && is_rng_int(&rng, 0x28) == 0) {
                    subtype = 4;
                }
                if (is_has_collectible(p, 0xef) && is_rng_int(&rng, 0x28) == 0) {
                    subtype = 4;
                }
            }
            if (is_rng_int(&rng, 10) == 0) {
three:
                subtype = 3;
                if (is_rng_int(&rng, 4) == 0 && is_unlocked(g, 0x148)) {
                    subtype = 8;
                }
                if (is_rng_int(&rng, 0x14) == 0 && is_unlocked(g, 0x187)) {
                    subtype = 0xb;
                }
                if (is_rng_int(&rng, 0x14) == 0) {
                    subtype = 6;
                } else if (is_has_trinket(g, p, 0)
                        && is_rng_int(&rng, (uint32_t)(10 / is_trinket_multiplier(p)))
                            == 0) {
                    subtype = 6;
                }
                if (is_rng_int(&rng, 5) == 0
                        && (p->player_type == 0x10 || p->player_type == 0x11)) {
                    subtype = 0xb;
                }
            } else {
                if (is_has_collectible(p, 0xad) && is_rng_int(&rng, 2) == 0) {
                    goto three;
                }
                if (is_has_trinket(g, p, 0x26)
                        && is_rng_int(&rng, (uint32_t)(10 / is_trinket_multiplier(p)))
                            == 0) {
                    goto three;
                }
                if (p->player_type == 5 && is_rng_int(&rng, 0x10) == 0) {
                    goto three;
                }
            }
            if (is_rng_int(&rng, 0xa0) == 0 && is_unlocked(g, 0xe0)) {
                subtype = 7;
            }
            if (is_has_trinket(g, p, 0x16)) {
                if (g->room.type != 8) {
                    subtype = 6;
                    goto heart_done;
                }
            }
            if (g->room.type == 8) {
                assert(0);  // room-config based heart subtypes
            }
            if (subtype == 2 && is_has_trinket(g, p, 0x57)) {
                subtype = 1;
            }
heart_done:;
        }
    } else if (variant == 0x14) {
        if (subtype == 0) {
            subtype = 1;
            if (is_rng_int(&rng, 0x14) == 0) {
                subtype = 2;
                if (is_rng_int(&rng, 0x14) == 0 && is_unlocked(g, 0xf0)) {
                    subtype = 6;
                }
            }
            if (is_rng_int(&rng, 100) != 0) {
                if (subtype == 1 && is_rng_int(&rng, 0x32) == 0 && is_unlocked(g, 0xf2)) {
                    subtype = 5;
                }
            } else {
                subtype = 3;
            }
            if (subtype == 2 && is_daily(g) == 7) {
                subtype = 6;
            }
        }
    } else if (variant == 0x1e) {
        if (subtype == 0) {
            subtype = 1;
            if (is_rng_int(&rng, 0x32) == 0) {
                subtype = 2;
            } else if (is_rng_int(&rng, 0x32) == 0 && is_unlocked(g, 0x14d)) {
                subtype = 4;
            }
        }
    } else if (variant == 0x28) {
        if (subtype == 0) {
            subtype = 1;
            if (is_rng_int(&rng, 7) == 0) {
                subtype = 2;
            }
            if (is_rng_int(&rng, 100) == 0 && is_unlocked(g, 0xe2)) {
                subtype = 4;
            }
            if (is_rng_int(&rng, 0x32) == 0) {
                subtype = 5;
            }
            if (is_rng_int(&rng, 10) == 0) {
                subtype = 3;
            }
        }
    } else if (variant == 0x32 || variant == 0x3c || variant == 0x33 || variant == 0x34
            || variant == 0x35 || variant == 0x36) {
        variant = is_pickup_chest_roll(g, &rng, variant);
        if (variant != 0x45) {
            subtype = 1;   // a grab bag keeps SubType 0
        }
    } else if (variant == 0x168) {
        subtype = 1;
    } else if (variant == 0x46 || variant == 300) {
        // Starter Deck turns pills into cards, Little Baggy the cards into pills
        if (variant == 0x46) {
            if (is_has_collectible(p, 0xfb)) {
                variant = 300;
                subtype = 0;
            }
        } else if (is_has_collectible(p, 0xfc) && !is_has_collectible(p, 0xfb)) {
            variant = 0x46;
            subtype = 0;
        }
        if (subtype == 0) {
            subtype = variant == 300 ? is_item_pool_get_card(g, is_rng_next(&rng), 1, 1, 0)
                : (int)(is_rng_next(&rng) % 13) + 1;  // ItemPool::GetPill
        }
    } else if (variant == 0x15e) {
        if (subtype == 0) {
            // ItemPool::GetTrinket; an empty pool falls back to a card, then a pill
            subtype = is_item_pool_get_trinket(g);
            assert(subtype != 0);
        }
    } else if (variant == 100) {
        if (subtype == 0) {
            subtype = (int)is_room_get_seeded_collectible(g, is_rng_next(&rng));
        }
        const IsItemCfg* c = is_item_config(subtype);
        if (c == NULL) {
            subtype = (int)is_room_get_seeded_collectible(g, is_rng_next(&rng));
            c = is_item_config(subtype);
            assert(c != NULL);
        }
        k->charge = c->maxcharges;
        if (is_rng_int(&rng, 10) == 0 && subtype == 0x126 && is_wait_what(g)) {
            subtype = 0x1e4;   // Butter Bean's easter egg: "Wait What?"
            k->charge = is_item_config(subtype)->maxcharges;
        }
        if (c->discharged) {
            k->charge = 0;
        }
        k->wait = 0x14;
    } else if (variant == 0x96) {
        uint32_t seed = is_rng_next(&rng);
        k->shop_item_id = is_room_make_shop_item(g, &variant, &subtype, &k->price, seed);
        if (is_has_collectible(p, 0xfb) && variant == 0x46) {
            variant = 300;
            subtype = is_item_pool_get_card(g, seed, 1, 0, 0);
        }
        if (p->player_type == 0xe && variant == 10) {
            assert(0);  // the Keeper's shop hearts
        }
        if (variant == 100) {
            k->charge = is_item_config(subtype)->maxcharges;
        }
    } else if (variant == 0x6e) {
        subtype = 0x226;   // the Broken Shovel's own collectible
        k->charge = is_item_config(subtype)->maxcharges;
    }
    // Humbleing Bundle and BOGO Bombs double the pickups this one spawns
    if (is_has_collectible(p, 0xcb) || (variant == 0x28 && is_has_collectible(p, 0xfa))) {
        if (variant == 10) {
            if (subtype == 9 || subtype == 1) {
                subtype = 5;
            }
        } else if (variant == 0x14) {
            if (subtype == 1) {
                subtype = 4;
            }
        } else if (variant == 0x1e) {
            if (subtype == 1) {
                subtype = 3;
            }
        } else if (variant == 0x28 && subtype == 1) {
            subtype = 2;
        }
    }
    if (g->challenge == 0x19 && variant == 10) {
        if ((unsigned)(subtype - 1) < 2 || subtype == 5) {
            variant = 0x14;
            if (subtype == 1) {
                subtype = 4;
            } else if (subtype == 5) {
                subtype = 2;
            } else {
                variant = 0x14;
                subtype = 1;
            }
        } else if (subtype == 9) {
            variant = 0x14;
            subtype = 1;
        }
    }
    if (variant == 300) {
        int type = is_card_type(subtype);
        is_entity_init(g, e, e->type, 300, type, e->init_seed);
        e->variant = 300;
        e->subtype = subtype;
    } else {
        is_entity_init(g, e, e->type, variant, subtype, e->init_seed);
    }
    if (e->config >= 0) {
        is_sprite_load(&e->sprite, IS_TAB(IS_CONFIGS)[e->config].anm2);
    }
    if (variant == 0x154 || variant == 0x172 || variant == 0x17c || variant == 100
            || variant == 0x96) {
        e->flags |= 0x4000000;
    }
    if (variant == 0x17c) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
    } else if (variant == 100) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        e->ent_coll = 4;  // SetOverlayFrame("Alternates",0) is render-only
    } else if (e->sprite.loaded == 0) {
        assert(0);  // no sprite for this variant
    } else if (g->room_first_visit == 0 && is_room_frame_count(g) < 1) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        e->ent_coll = 4;
    } else {
        is_sprite_play(&e->sprite, IS_AN_Appear, 0);
        e->ent_coll = 0;
    }
    is_pickup_set_price(g, e, k->price);
    if (variant == 10 && g->challenge == 0x22) {
        is_remove(e);
    }
    if (variant == 0x172 && g->challenge == 0x1f) {
        assert(0);  // challenge 31 removes the bed
    }
}

// Entity_Pickup::update_magnet_effect: without the Magnet item/trinket only the grid
// class reset runs (the attraction and duplicate spawns are item paths)
IS_FN void is_pickup_magnet(IsGame* g, IsEnt* e) {
    IsPlayer* p = &g->player;
    if (is_has_collectible(p, 0x35) || is_has_trinket(g, p, 0x44)
            || is_has_trinket(g, p, 6)) {
        assert(0);
    }
    if (e->grid_coll == IS_EGC_WALLS) {
        e->grid_coll = IS_EGC_GROUND;
    }
}

// Entity_Pickup::Update
IS_FN IS_NOINLINE void is_pickup_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsPickup* k = &e->u.pickup;
    IsPlayer* p = &g->player;
    if (k->price == 0 && e->variant == 10 && p->player_type == 0xe) {
        assert(0);  // Keeper's coin hearts
    }
    if (is_has_collectible(p, 0x1a8) && k->price == 0) {
        assert(0);  // the Magnet item's duplicate-pickup logic
    }
    if (e->variant == 0x28) {
        if (e->subtype == 3 || e->subtype == 5) {
            assert(0);  // troll bombs spawn bomb entities
        }
        if (e->spawner_type == 4 && (unsigned)(e->spawner_variant - 3) < 2
                && is_sprite_playing(&e->sprite, IS_AN_Appear)) {
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
            e->ent_coll = 4;
        }
    }
    if (is_has_trinket(g, p, 0x67)) {
        assert(0);  // Swallowed Penny's duplicate spawns
    }
    if (e->target_pos.x == 0.0f && e->target_pos.y == 0.0f) {
        e->target_pos = e->pos;
        if (e->variant == 100) {
            // a pedestal destroys the grid entity it stands on
            int i = is_grid_index(&g->room, e->pos);
            if (-1 < i) {
                is_grid_destroy(g, i, 0);
            }
        }
    }
    assert(k->magnet == 0);  // grid pull / swallowed item retarget
    if (e->variant == 100 || k->price != 0 || e->variant == 0x17c
            || (e->variant == 0x14 && e->subtype == 6)) {
        e->vel = v2_sub(e->target_pos, e->pos);
    }
    if (e->variant == 0x17c) {
        e->size = 30.0f;
        e->size_multi = v2(1.0f, 1.6f);
    }
    if (e->variant == 10 && e->subtype == 9 && k->price == 0 && !e->dead) {
        V2 d = v2_sub(g->ent[0].pos, e->pos);
        float l2 = v2_len_sq(d);
        if (l2 < 2500.0f) {
            V2 r = v2_resize(d, (l2 * 3.0f) / 2500.0f);
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2(-r.x, -r.y), e->friction));
            }
        }
    } else if (e->variant == 100 && e->subtype == 0x226 && k->touched
            && is_room_frame_count(g) == 4) {
        assert(0);  // the swallowed-item pickup
    }
    is_entity_update(g, e);
    int chest = e->variant == 0x3c || e->variant == 0x32 || e->variant == 0x168
        || e->variant == 0x33 || e->variant == 0x35 || e->variant == 0x34
        || e->variant == 0x36;
    if (chest) {
        e->vel = v2_mul(e->vel, 0.8f);
    } else if (e->variant == 0x172 || e->variant == 0x154) {
        e->vel = v2_mul(e->vel, 0.6f);
        e->vel = v2_sub(e->target_pos, e->pos);
        e->size_multi = v2(2.0f, 1.0f);
    }
    if (e->variant == 100) {
        e->mass = 8.0f;
        e->friction = e->friction * 0.8f;
    } else {
        e->friction = e->friction * 0.965f;
    }
    is_pickup_magnet(g, e);
    if (k->auto_update_price && k->price != 0) {
        int q = is_room_get_shop_item_price(g, e->variant, e->subtype);
        q = is_room_try_get_shop_discount(g, k->shop_item_id, q);
        if (q != k->price) {
            int r = is_room_get_shop_item_price(g, e->variant, e->subtype);
            k->price = r;
            r = is_room_try_get_shop_discount(g, k->shop_item_id, r);
            k->price = r;
            is_pickup_set_price(g, e, r);
        }
    }
    if (!e->dead || !is_sprite_finished(&e->sprite, -1)) {
        if (!is_sprite_finished(&e->sprite, IS_AN_Appear)
                && !is_sprite_finished(&e->sprite, IS_AN_AppearFast)) {
            if (is_sprite_event(&e->sprite, IS_EV_DropSound)) {
                is_pickup_drop_sound(g, e);
                if (!chest && (is_sprite_playing(&e->sprite, IS_AN_Appear)
                        || is_sprite_playing(&e->sprite, IS_AN_AppearFast))) {
                    e->ent_coll = 4;
                }
            }
        } else if (chest && e->subtype == 0) {
            is_sprite_play(&e->sprite, IS_AN_Opened, 0);
        } else {
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
            e->ent_coll = 4;
        }
    } else {
        is_remove(e);
    }
    if (0 < k->timeout) {
        k->timeout = k->timeout - 1;
        if (k->timeout == 0) {
            is_remove(e);
        }
    }
    if (0 < k->wait) {
        k->wait = k->wait - 1;
    }
    if (0 < k->c44) {
        k->c44 = k->c44 - 1;
        if (k->c44 == 0 && e->variant == 0x35) {
            e->subtype = 1;
            is_sprite_play(&e->sprite, IS_AN_Close, 0);
            is_sound(g, 0x15, 2);
            k->wait = 0x1e;
        }
    }
    if (g->room.type == 0x10) {
        assert(0);  // shop-room gravity
    }
    if (is_seed_effect(g, 72)) {
        assert(0);  // pickups time out
    }
    if (e->variant == 0x14 && e->subtype == 6
            && is_sprite_finished(&e->sprite, IS_AN_Touched)) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
    }
    if (0 < k->delay && !is_sprite_playing(&e->sprite, IS_AN_Appear)
            && !is_sprite_playing(&e->sprite, IS_AN_AppearFast)) {
        k->delay = k->delay - 1;
    }
    if (e->variant == 0x154 || e->variant == 0x172) {
        assert(0);  // the bed's stage transition
    }
    if (e->variant == 0x36 && e->subtype == 1 && k->delay < 1 && e->ent_coll != 0) {
        assert(0);  // the mimic chest morph
    }
}

// A random direction whose 7-unit step stays in the room (10 tries), used by the chest
// contents; draws come from the chest's position RNG
IS_FN V2 is_chest_dir(IsGame* g, const IsEnt* e, IsRng* rng) {
    V2 dir = v2(0, 0);
    int tries = 10;
    for (;;) {
        dir = v2_mul(is_random_unit_vector_seed(is_rng_next(rng)), 5.0f);
        if (g->room.type == 0xb) {
            dir = v2_mul(dir, 0.4f);
        }
        if (is_check_line(&g->room, e->pos, v2_add(e->pos, v2_mul(dir, 7.0f)), 1, 0, 0, 0)) {
            break;
        }
        if (--tries == 0) {
            break;
        }
    }
    return dir;
}

// Entity_Pickup::TryOpenChest for the normal chest (variant 50): the contents spawn from
// the chest's drop RNG; the item-pool and trinket-effect branches are not ported
IS_FN int is_try_open_chest(IsGame* g, IsEnt* e) {
    IsRng pos_rng = is_rng(e->drop_rng.seed, 4);
    if (e->subtype == 0) {
        return 0;
    }
    e->subtype = 0;
    is_sprite_play(&e->sprite, IS_AN_Open, 1);
    is_sound(g, 0x16, 2);
    assert(e->variant == 0x32);  // other chest variants are other slices
    if (is_rng_int(&e->drop_rng, 5) == 0) {
        V2 dir = is_chest_dir(g, e, &pos_rng);
        int v = is_rng_int(&e->drop_rng, 2) != 0 ? 0x46 : 0x15e;
        is_spawn(g, 5, v, 0, e->pos, v2_mul(dir, 0.4f), -1, is_rng_next(&e->drop_rng));
        return 1;
    }
    float f = is_rng_float(&e->drop_rng);
    if (f < 0.01f || (is_daily(g) == 7 && (e->drop_rng.seed & 1) == 0)) {
        is_spawn(g, 5, 0x32, 0, v2_add(e->pos, v2(0, 10)), v2(0, 0), -1,
            is_rng_next(&e->drop_rng));
        return 1;
    }
    f = is_rng_float(&e->drop_rng);
    if (f < 0.01f || (is_daily(g) == 7 && (e->drop_rng.seed & 1) == 0)) {
        is_spawn(g, 5, 0x3c, 0, v2_add(e->pos, v2(0, 10)), v2(0, 0), -1,
            is_rng_next(&e->drop_rng));
        return 1;
    }
    int n = is_rng_int(&e->drop_rng, 4);
    int r3 = is_rng_int(&e->drop_rng, 3);
    int cnt = n < 2 ? 2 : n;
    if (r3 != 0) {
        (void)is_chest_dir(g, e, &pos_rng);
        cnt = (cnt + 1) - 1;  // no trinket 0x2a
    }
    for (int i = 0; i < cnt; i++) {
        float f2 = is_rng_float(&e->drop_rng);
        if (f2 < 0.35f) {
            int m = is_rng_int(&e->drop_rng, 3);
            for (int j = 0; j < m + 1; j++) {
                V2 dir = is_chest_dir(g, e, &pos_rng);
                is_spawn(g, 5, 0x14, 0, e->pos, dir, -1, is_rng_next(&e->drop_rng));
            }
        } else if (f2 < 0.55f) {
            V2 dir = is_chest_dir(g, e, &pos_rng);
            is_spawn(g, 5, 10, 0, e->pos, dir, -1, is_rng_next(&e->drop_rng));
            if (is_rng_int(&e->drop_rng, 2) == 0) {
                cnt--;
            }
        } else if (f2 < 0.7f) {
            V2 dir = is_chest_dir(g, e, &pos_rng);
            is_spawn(g, 5, 0x1e, 0, e->pos, dir, -1, is_rng_next(&e->drop_rng));
        } else {
            V2 dir = is_chest_dir(g, e, &pos_rng);
            is_spawn(g, 5, 0x28, 0, e->pos, dir, -1, is_rng_next(&e->drop_rng));
        }
    }
    return 1;
}

// LAB_0064fc4a: whether the pickup handler suppresses the shared physical response
IS_FN int is_pickup_response(const IsGame* g, const IsEnt* e, const IsEnt* o, int c5,
        int b30) {
    if (b30 && (g->room.type == 0xb || g->room.type == 0x11)) {
        assert(0);  // Ambush::StartChallenge
    }
    int u = 1;
    if (g->room.type != 0x10 && (o->type != 0x196 || e->variant != 0x154)
            && (c5 == 0 || e->variant == 100)) {
        u = 0;  // (uVar10 = 0, this_06 != NULL) sets the flag before the test
        if (e->u.pickup.price != 0) {
            u = 1;
        } else if (o->type == 1) {
            u = g->ent[0].variant == 1;
        }
    }
    return u;
}

// Entity_Pickup::handle_collision for the player and pickup pairs
IS_FN IS_NOINLINE int is_pickup_collision(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    IsPickup* k = &e->u.pickup;
    IsPlayer* p = &g->player;
    IsEnt* pe = &g->ent[0];
    int slot = (int)(e - g->ent);
    if (o->type == 1) {
        if (0 < k->delay) {
            k->delay = 10;
            return 1;
        }
        if (is_seed_effect(g, 72)) {
            is_remove(e);
        }
    }
    if (e->variant == 0x14 && e->subtype == 6) {
        if (o->type == 1) {
            is_sprite_play(&e->sprite, IS_AN_Touched, 0);
            k->delay = 10;
            is_sound(g, 0xe7, 2);
        }
        return 1;
    }
    (void)first;
    int price = k->price;
    int c5 = 0, b30 = 0, b4 = 0, v;  // v: declared before the gotos (C++ for nvcc)
    if (o->type != 1) {
        // pickup vs pickup: no acquisition; the response predicate still decides the push
        goto tail;
    }
    if (!is_can_pickup_item(g)) {
        int v = e->variant;
        int go = 0;
        if (v == 10) {
            if (e->subtype == 4) {
                go = 1;
            }
        } else if (v != 0x14) {
            if (v == 0x28) {
                if (e->subtype == 5 || e->subtype == 3) {
                    go = 1;
                }
            } else if (v != 0x45 && v != 0x1e) {
                go = 1;
            }
        }
        if (!go && !pe->dead) {
            return price != 0;
        }
    }
    assert(pe->variant == 0);  // coop babies
    if (0 < k->wait) {
        goto tail;
    }
    if (price != 0) {
        if (is_holding_item(p)) {
            return 1;
        }
        int need = price;
        int effects = 0;
        if (need < 1) {
            if (need == -3) {
                need = p->soul_hearts;
                effects = 1;
            }
        } else {
            if (p->num_coins < need) {
                return 1;
            }
            effects = 1;
        }
        if (!effects) {
            if (1 < (unsigned)(need + 2)) {
                effects = 1;
            } else {
                need = p->max_hearts;
            }
        }
        if (!effects && need < 1) {
            return 1;
        }
    }
    v = e->variant;
    if (v == 10) {
        int st = e->subtype;
        if (st == 1 || st == 2 || st == 5 || st == 9) {
            int n = st == 2 ? 1 : st == 5 ? 4 : 2;
            if (is_has_collectible(p, 0x138)) {
                n = n * 2;
            }
            if (!is_can_pick_red_hearts(g)) {
                goto bounce;
            }
            int room = is_get_effective_max_hearts(g) - p->hearts;
            int here = n;
            if (room < n) {
                here = room;
            }
            is_add_hearts(g, here);
            is_trigger_heart_picked_up(g);
            goto success;
        }
        if (st == 8 || st == 3) {
            if (!is_can_pick_soul_hearts(g)) {
                goto bounce;
            }
            is_add_soul_hearts(g, (st == 3) + 1);
            is_trigger_heart_picked_up(g);
            goto success;
        }
        if (st == 4) {
            if (!(p->max_hearts < is_get_heart_limit(g) || p->eternal_hearts == 0)) {
                goto bounce;
            }
            is_add_eternal_hearts(g, 1);
            is_trigger_heart_picked_up(g);
            goto success;
        }
        if (st == 6) {
            if (!is_can_pick_black_hearts(g)) {
                goto bounce;
            }
            is_add_black_hearts(g, 2);
            is_trigger_heart_picked_up(g);
            goto success;
        }
        if (st == 7) {
            if (!is_can_pick_golden_hearts(g)) {
                goto bounce;
            }
            is_add_golden_hearts(g, 1);
            goto success;
        }
        if (st == 10) {
            if (is_can_pick_red_hearts(g)) {
                is_add_hearts(g, 1);
                if (is_can_pick_red_hearts(g)) {
                    is_add_hearts(g, 1);
                    is_sound(g, 0xb9, 2);
                } else {
                    b30 = 1;
                    if (is_can_pick_soul_hearts(g)) {
                        b4 = 1;
                        is_add_soul_hearts(g, 1);
                        is_sound(g, 0xb9, 2);
                        is_sound(g, 0x36, 2);
                    } else {
                        is_sound(g, 0xb9, 2);
                    }
                }
            } else {
                if (!is_can_pick_soul_hearts(g)) {
                    goto bounce;
                }
                b4 = 1;
                is_add_soul_hearts(g, 2);
                is_sound(g, 0x36, 2);
            }
            c5 = 1;
            b30 = 0;
            goto tail;
        }
        if (st == 11) {
            if (!is_can_pick_bone_hearts(g)) {
                goto bounce;
            }
            is_add_bone_hearts(g, 1);
            is_trigger_heart_picked_up(g);
            goto success;
        }
        goto bounce;
    }
    if (v == 0x14) {
        if (g->challenge == 0x20) {
            assert(0);  // the greed challenge's random resources
        }
        static const int8_t coin[11] = {1, 5, 10, 2, 1, 5, 0, 0, 0, 0, 0};
        is_add_coins(g, coin[e->subtype - 1]);
        if (is_has_trinket(g, p, 0x32) || is_has_trinket(g, p, 0x33)
                || is_has_trinket(g, p, 0x31) || is_has_trinket(g, p, 0x34)
                || is_has_trinket(g, p, 0x18) || is_has_trinket(g, p, 0x7e)) {
            assert(0);  // coin trinket effects
        }
        if (e->subtype == 5) {
            assert(0);  // DonateLuck + EvaluateItems
        }
        goto success;
    }
    if (v == 0x1e) {
        if (e->subtype == 1) {
            is_add_keys(p, 1);
        } else if (e->subtype == 3) {
            is_add_keys(p, 2);
        } else if (e->subtype == 4) {
            is_add_keys(p, 1);
            (void)is_full_charge(g);
        } else if (e->subtype == 2) {
            is_add_golden_key(p);
        } else {
            goto bounce;
        }
        goto success;
    }
    if (v == 0x28) {
        if (e->subtype == 1) {
            is_add_bombs(p, 1);
        } else if (e->subtype == 2) {
            is_add_bombs(p, 2);
        } else if (e->subtype == 4) {
            is_add_golden_bomb(p);
        } else {
            goto bounce;
        }
        goto success;
    }
    if (v == 0x5a) {
        if (is_full_charge(g)) {
            b30 = 0;
            b4 = 0;
            goto success;
        }
        goto tail;
    }
    if (v == 0x32 || v == 0x168 || v == 0x34 || v == 0x36) {
        if (v != 0x32) {
            assert(0);  // red/spiked/mimic chests are other slices
        }
        (void)is_try_open_chest(g, e);
        b30 = 1;
        c5 = 0;
        goto tail;
    }
    if (v == 0x3c || v == 0x35) {
        assert(0);  // locked/eternal chests are other slices
    }
    if (v == 0x6e || v == 100) {
        if (v == 0x6e) {
            assert(0);  // the Broken Shovel pickup
        }
        if (e->subtype != 0) {
            c5 = is_holding_item(p);
            if (c5 == 0 && p->item_hold_cooldown == 0 && k->wait < 1 && k->timeout < 0) {
                int id = e->subtype;
                int charge = k->charge;
                is_item_pool_remove_collectible(g, id);
                is_pickup_pickup_sound(g, e);
                assert(id != 0x227);  // The Battery's swap for the active item
                is_sprite_remove_overlay(&e->sprite);
                is_sprite_play(&e->sprite, IS_AN_PlayerPickupSparkle, 0);
                is_player_animate_pickup(g, IS_AN_Pickup);
                b4 = 0;
                p->queue_kind = 1;
                p->queue_id = id;
                p->queue_charge = charge;
                p->queue_touched = k->touched;
                e->subtype = 0;
                if (k->price != 0) {
                    is_remove(e);
                } else {
                    is_sprite_set_frame_named(&e->sprite, IS_AN_Empty, 0);
                }
                c5 = 1;
                b30 = 1;
                b4 = 1;
                goto tail;
            }
        }
    }
    if (v == 0x46 || v == 300) {
        c5 = is_holding_item(p);
        if (c5 == 0) {
            is_add_pocket(g, e->subtype, v == 300);
            is_player_animate_pickup(g, IS_AN_UseItem);
            goto success;
        }
    }
    if (v == 0x15e) {
        c5 = is_holding_item(p);
        if (c5 == 0) {
            b30 = 0;
            int st = e->subtype;
            int max = is_max_trinkets(p);
            for (int i = 0; i < max; i++) {
                if (b30) {
                    goto bounce;
                }
                b30 = st == p->trinkets[i];
            }
            if (b30) {
                goto bounce;
            }
            c5 = is_try_hold_trinket(g, st);
            b30 = 0;
            if (c5) {
                if (p->trinkets[0] != 0) {
                    is_drop_trinket(g, pe->pos);
                }
                p->queue_kind = 2;
                p->queue_id = st;
                p->queue_charge = 0;
                p->queue_touched = 0;
                goto success;
            }
            goto bounce;
        }
    }
    if (v == 0x45) {
        int n = is_rng_int(&e->drop_rng, 2) + 2;
        IsRng dir_rng = is_rng(e->init_seed, 0x17);
        for (int i = 0; i < n; i++) {
            IsRng pick = is_rng(is_rng_next(&e->drop_rng), 0x23);
            int r = is_rng_int(&pick, 58);
            int out = r < 15 ? 0x28 : r < 35 ? 0x1e : r < 50 ? 0x14 : r < 54 ? 0x5a : 300;
            int seed = is_rng_next(&e->drop_rng);
            float speed = is_random(&g->mt) * 3.0f + 2.0f;
            V2 dir = is_random_unit_vector_seed(is_rng_next(&dir_rng));
            is_spawn(g, 5, out, 0, e->pos, v2_mul(dir, speed), slot, seed);
        }
        c5 = 1;
        b30 = 1;
        b4 = 0;
        goto tail;
    }
    goto bounce;
bounce:
    b30 = 0;
    c5 = 0;
    b4 = 0;
    if (e->dead == 0 && e->variant != 0x172 && e->variant != 0x17c && e->variant != 0x154
            && e->variant != 100 && e->grid_hit) {
        e->vel = v2_add(e->vel, v2_mul(v2(e->grid_normal.y, -e->grid_normal.x), 0.1f));
    }
    goto tail;
success:
    c5 = 1;
    b30 = 0;
    b4 = 0;
tail:
    if (price == -1000) {
        if (c5 != 0) {
            assert(0);  // TryRemoveTrinket(0xd)
        }
        return is_pickup_response(g, e, o, 0, b30);
    }
    if (c5 == 0) {
        return is_pickup_response(g, e, o, 0, b30);
    }
    if (!b4) {
        is_pickup_pickup_sound(g, e);
    }
    int vv = e->variant;
    if (price == 0) {
        if (vv == 0x15e) {
            is_sprite_play(&e->sprite, IS_AN_PlayerPickupSparkle, 0);
            goto animate_remove;
        }
        if (vv == 100) {
            return is_pickup_response(g, e, o, 1, b30);
        }
        e->vel = v2(0, 0);
        e->ent_coll = 0;
        e->grid_coll = IS_EGC_WALLS;
        is_sprite_play(&e->sprite, IS_AN_Collect, 0);
        e->dead = 1;
        goto collected;
    }
    if (vv == 0x15e) {
        is_sprite_play(&e->sprite, IS_AN_PlayerPickupSparkle, 0);
    }
animate_remove:
    if (vv != 100) {
        is_player_animate_pickup(g, IS_AN_Pickup);
    }
    if (price != 0) {
        if (price < 1) {
            assert(0);  // devil-deal prices
        } else {
            is_add_coins(g, -price);
        }
    }
    if (vv != 100) {
        is_remove(e);
        goto collected;
    }
    return is_pickup_response(g, e, o, 1, b30);
collected:
    return is_pickup_response(g, e, o, 1, b30);
}

// Room::SpawnClearAward: the normal-room award roll from the room's AwardSeed, which is
// written back after the draws
IS_FN IS_NOINLINE void is_room_spawn_clear_award(IsGame* g) {
    IsRng rng = is_rng(g->room.award_seed, 0x23);
    int w = g->room.w, h = g->room.h;
    int center = -1;
    int hw = w / 2;
    if (-1 < hw) {
        if (h - (h >> 31) < 0 || w <= hw) {
            center = -1;
        } else if (h / 2 < h) {
            center = hw + w * (h / 2);
        }
    }
    V2 pos = is_grid_pos(&g->room, center);
    if (g->room.type == 0xb || g->room.type == 0xc || g->room.type == 9
            || g->room.type == 10) {
        assert(0);  // special clear-award centers
    }
    int variant = 0, count = 1;
    if (g->difficulty == 2 || g->difficulty == 3) {
        assert(0);  // greed mode clear awards
    }
    if (g->room.type == 5 || g->room.type == 0x11 || g->room.type == 0x10) {
        assert(0);  // boss/angel/shop clear awards
    }
    float f = is_rng_float(&rng);
    float f2 = is_rng_float(&rng);
    f = f2 * 0.0f * 0.1f + f;  // luck is 0 and no 0x2e/0x2a
    if (f <= 0.22f) {
        variant = 0;
    } else {
        if (f < 0.3f) {
            int r = is_rng_int(&rng, 3);
            variant = 300;
            if (r != 0) {
                int q = is_rng_int(&rng, 2);
                variant = (-(q == 0) & 0x118) + 0x46;
            }
        } else if (f < 0.45f) {
            variant = 0x14;
        } else {
            if (f < 0.5f && is_has_trinket(g, &g->player, 0x54)) {
                variant = 0x14;
                goto draws;
            }
            if (f < 0.6f) {
                if (is_has_trinket(g, &g->player, 0x16)) {
                    if (is_rng_int(&rng, 5) == 0) {
                        variant = 10;
                        goto draws;
                    }
                } else {
                    variant = 10;
                    goto draws;
                }
            }
            variant = 0x1e;
            if (0.8f <= f) {
                variant = 0x32;
                if (f < 0.95f) {
                    variant = 0x28;
                }
            }
        }
draws:;
        int r = is_rng_int(&rng, 0x14);
        if (r == 0) {
            variant = 0x5a;
        } else {
            r = is_rng_int(&rng, 0xf);
            if (r == 0 && is_has_trinket(g, &g->player, 0x48)) {
                variant = 0x5a;
            }
        }
        if (is_rng_int(&rng, 0x32) == 0) {
            variant = 0x45;
        }
        // trinket 0x2d/0x2c/0x29/0/0x24 and collectibles 0x1df/0x86/0xf1/0x202: no items
        if (g->difficulty == 1 && variant == 10 && 0x22 < (int)is_rng_int(&rng, 100)) {
            count = 0;
        }
    }
    if (0 < count) {
        int subtype = 0;
        for (int i = 0; i < count; i++) {
            if (variant != 0) {
                V2 at = is_find_free_pickup_spawn(g, pos, 0.0f, 0);
                int s = is_spawn(g, 5, variant, subtype, at, v2(0, 0), -1, is_rng_next(&rng));
                subtype = g->ent[s].subtype;
            }
        }
    }
    g->room.award_seed = rng.seed;
}

// ---- Items ----

// ItemConfig::GetCollectible / GetTrinket: an id's items.xml entry, NULL past the table or
// for an id with no entry (the game's empty vector slot)
IS_FN const IsItemCfg* is_item_config(int id) {
    if (id < 0 || IS_N_ITEMCFG <= id || IS_TAB(IS_ITEMCFG)[id].type == 0) {
        return NULL;
    }
    return &IS_TAB(IS_ITEMCFG)[id];
}

IS_FN const IsItemCfg* is_trinket_config(int id) {
    if (id < 0 || IS_N_TRINKETCFG <= id || IS_TAB(IS_TRINKETCFG)[id].type == 0) {
        return NULL;
    }
    return &IS_TAB(IS_TRINKETCFG)[id];
}

// ItemPool::ItemPool's room type -> eItemPoolType table (+0x7d0): -1 hands out nothing
IS_TABLE(int8_t, IS_POOL_FOR_ROOM, [24], {-1, -1, 1, -1, 0, 2, -1, 5, -1, -1, 12, 0, 6,
    -1, 3, 4, 0, 0, 0, 0, 8, 0, 1, -1})

// ItemPool::RemoveCollectible: the pool's "decreased away" bit (+0x780)
IS_FN void is_item_pool_remove_collectible(IsGame* g, int id) {
    assert(0 <= id && id < IS_MAX_COLLECTIBLE);
    g->pool_removed[id >> 6] |= 1ull << (id & 0x3f);
}

// ItemPool::ResetTrinkets: every trinket items.xml defines and the save has unlocked is
// available again (its entry's exists/in-pool byte pair becomes 2)
IS_FN void is_item_pool_reset_trinkets(IsGame* g) {
    int n = 0;
    for (int id = 0; id < IS_N_TRINKETCFG; id++) {
        const IsItemCfg* c = is_trinket_config(id);
        int st = 0;
        if (c != NULL) {
            st = 1;
            if (c->achievement < 0 || is_unlocked(g, c->achievement)) {
                st = 2;
                n++;
            }
        }
        g->trinket_state[id] = (uint8_t)st;
    }
    g->trinket_n = n;
    if (n < 1) {
        assert(0);  // "[warn] trinket pool is empty from the start"
    }
}

// ItemPool::GetTrinket: a trinket from the pool's own RNG, retried size/2 times and then by
// a wrapping scan; the entry is used up and ResetTrinkets refills an emptied pool
IS_FN int is_item_pool_get_trinket(IsGame* g) {
    if (g->trinket_n < 1) {
        is_item_pool_reset_trinkets(g);
    }
    const int n = IS_N_TRINKETCFG;
    int idx = (int)is_rng_int(&g->trinket_rng, (uint32_t)n);
    IsRng r = is_rng(g->trinket_rng.seed, 0x23);
    int tries = n / 2;      // the vector's byte size >> 4
    int found = -1;
    for (;;) {
        tries--;
        if (g->trinket_state[idx] == 2) {
            found = idx;
            break;
        }
        idx = (int)is_rng_int(&r, (uint32_t)n);
        if (tries < 1) {
            // "no tries left": scan on from the drawn entry, wrapping once
            uint32_t u = is_rng_int(&r, (uint32_t)n);
            for (int k = 0; k < n && found < 0; k++) {
                int j = (int)((u + 1 + (uint32_t)k) % (uint32_t)n);
                if (g->trinket_state[j] == 2) {
                    found = j;
                }
            }
            break;
        }
    }
    if (found < 0) {
        return 0;
    }
    g->trinket_state[found] = 1;
    g->trinket_n--;
    return found;
}

// ItemPool::Init's fresh state and load_pools' weights. The pool seed is the run start's
// second Seeds RNG draw (Fortunes::Init takes the first) and the trinket pool's RNG the
// first draw of an RNG(seed, 3). The pools' own two RNGs (+0x28/+0x38) and the pill shuffle
// are not modelled: no ported path draws from them.
IS_FN void is_item_pool_init(IsGame* g) {
    (void)is_rng_next(&g->seeds.rng);
    IsRng pool = is_rng(is_rng_next(&g->seeds.rng), 3);
    g->trinket_rng = is_rng(is_rng_next(&pool), 2);
    for (int p = 0; p < IS_N_POOLS; p++) {
        IsPool* pl = &g->pool[p];
        pl->first = IS_TAB(IS_POOLRANGE)[p][0];
        pl->n = IS_TAB(IS_POOLRANGE)[p][1];
        pl->total = 0.0f;
        pl->bible = 0;
        for (int i = 0; i < pl->n; i++) {
            int k = pl->first + i;
            g->pool_weight[k] = IS_TAB(IS_POOLITEM)[k].weight;
            pl->total = pl->total + IS_TAB(IS_POOLITEM)[k].weight;
        }
    }
    memset(g->pool_removed, 0, sizeof(g->pool_removed));
    memset(g->pool_collected, 0, sizeof(g->pool_collected));
    g->last_pool = 0;
    g->pool_mult = 1.0f;
    is_item_pool_reset_trinkets(g);
}

// load_pools' PoolItem spawnable byte (+0x14): the item's config exists and its unlock is
// already earned when the pools load
IS_FN int is_pool_spawnable(const IsGame* g, int id) {
    const IsItemCfg* c = is_item_config(id);
    return c != NULL && (c->achievement < 0 || is_unlocked(g, c->achievement));
}

// ItemPool::pick_collectible at param_1: the weighted pick, the up-to-20 re-pick loop (the
// special-item multiplier decays with every accepted pick) and the pool's weight decrease;
// -1 is a NULL return. The Watch Battery (trinket 0x58) reroll bonus is not modelled.
IS_FN IS_NOINLINE int is_item_pool_pick_collectible(IsGame* g, float param_1, IsPool* pl,
        int decrease) {
    assert(!is_has_trinket(g, &g->player, 0x58));
    int tries = 20;
    int cur = 0, found = -1, exhausted = 0;
    for (;;) {
        float acc = 0.0f;
        int i = 0, hit = 0;
        for (; i < pl->n; i++) {
            int k = pl->first + i;
            float w = IS_TAB(IS_POOLITEM)[k].weight;
            acc = acc + w;
            if (acc <= param_1) {
                continue;
            }
            hit = 1;
            float frac = (acc - param_1) / w;
            float mult = is_item_config(IS_TAB(IS_POOLITEM)[k].id)->special ? g->pool_mult : 1.0f;
            if (1.0f - frac < (g->pool_weight[k] / w) * mult
                    && !(g->pool_removed[IS_TAB(IS_POOLITEM)[k].id >> 6]
                        & (1ull << (IS_TAB(IS_POOLITEM)[k].id & 0x3f)))
                    && !(g->pool_collected[IS_TAB(IS_POOLITEM)[k].id >> 6]
                        & (1ull << (IS_TAB(IS_POOLITEM)[k].id & 0x3f)))) {
                found = i;
                break;
            }
            cur = i;
            if (tries < 1) {
                exhausted = 1;
                break;
            }
            float total = pl->total;
            param_1 = frac * total;
            if (total == param_1) {
                param_1 = total / 3.3731698989868164f;
            }
            tries--;
            break;
        }
        if (found >= 0 || exhausted || !hit) {
            break;
        }
    }
    if (found < 0 && exhausted) {
        // "item pool ran out of repicks": the first item on from the failed one, wrapping,
        // that still has weight and neither pool bit
        for (int k = 1; k <= pl->n && found < 0; k++) {
            int i = (cur + k) % pl->n;
            int id = IS_TAB(IS_POOLITEM)[pl->first + i].id;
            if (0.0f < g->pool_weight[pl->first + i]
                    && !(g->pool_removed[id >> 6] & (1ull << (id & 0x3f)))
                    && !(g->pool_collected[id >> 6] & (1ull << (id & 0x3f)))) {
                found = i;
            }
        }
    }
    if (found < 0) {
        return -1;
    }
    int k = pl->first + found;
    const IsPoolItem* it = &IS_TAB(IS_POOLITEM)[k];
    float curw = g->pool_weight[k];
    if (0.0f < curw && decrease) {
        float nw = curw - it->decrease;
        g->pool_weight[k] = nw;
        if (it->remove_on > nw) {
            g->pool_weight[k] = 0.0f;
            is_item_pool_remove_collectible(g, it->id);
        }
    }
    if (is_item_config(it->id)->special) {
        float m = g->pool_mult;
        if (m <= 0.5f) {
            g->pool_mult = 0.01f < m * 0.2f ? m * 0.2f : 0.01f;
        } else {
            g->pool_mult = m * 0.5f;
        }
    }
    return it->id;
}

// ItemPool::GetPoolForRoom: the room type's pool, or a random one for boss rooms and for
// Chaos (collectible 0x192)
IS_FN int is_item_pool_get_pool_for_room(IsGame* g, int type, uint32_t seed) {
    assert(type < 24);
    IsRng r = is_rng(seed, 7);
    if (type == 3 || is_has_collectible(&g->player, 0x192)) {
        type = (int)is_rng_int(&r, 0x17) + 1;
    }
    return IS_TAB(IS_POOL_FOR_ROOM)[type];
}

// ItemPool::GetCard: the card id the RNG's range rolls select (1/25 the special cards
// 42..54, 1/10 the runes 32..41, else the tarot 1..22 or, 1/5 of the time, the suits
// 23..31 when playing), filtered to the unlocked cards; an empty range falls back to every
// card. LuaEngine::GetCard returns its input with no hook.
IS_FN int is_item_pool_get_card(IsGame* g, uint32_t seed, int playing, int runes,
        int only_runes) {
    IsRng r = is_rng(seed, 0x23);
    int lo, hi;
    if (is_rng_int(&r, 0x19) != 0) {
        goto runes_range;
    }
    lo = 0x2a;
    hi = 0x36;
    if (!only_runes) {
        goto collect;
    }
runes_range:
    if (is_rng_int(&r, 10) == 0) {
        lo = 0x20;
        hi = 0x29;
        if (runes) {
            goto collect;
        }
    }
    lo = 0x20;
    hi = 0x29;
    if (!only_runes) {
        int k = is_rng_int(&r, 5);
        lo = 1;
        hi = 0x16;
        if (k == 0) {
            lo = playing ? 0x17 : 1;
            hi = playing ? 0x1f : 0x16;
        }
    }
collect:;
    int cand[IS_N_CARDS], nc = 0;
    for (int id = lo; id <= hi; id++) {
        const IsCardCfg* c = &IS_TAB(IS_CARDS)[id];
        if ((c->achievement < 0 || is_unlocked(g, c->achievement))
                && (c->greedmode || g->difficulty < 2)) {
            cand[nc++] = id;
        }
    }
    if (nc == 0) {
        // the cards vector has more than 15 entries, so every card is tried
        assert(15 < IS_N_CARDS);
        for (int id = 1; id < IS_N_CARDS; id++) {
            const IsCardCfg* c = &IS_TAB(IS_CARDS)[id];
            if ((c->achievement < 0 || is_unlocked(g, c->achievement))
                    && (c->greedmode || g->difficulty < 2)) {
                cand[nc++] = id;
            }
        }
    }
    assert(nc != 0);  // "No unlocked cards/runes to pick from!"
    return cand[is_rng_int(&r, (uint32_t)nc)];
}

// ItemPool::GetCollectible: pick_collectible at the pool RNG's Random(seed, 0x16) fraction,
// the re-picks for locked items (a fresh Random() each), the collected bit and the Bible
// upgrade roll; a NULL pick falls back to the treasure pool (or Breakfast)
IS_FN uint32_t is_item_pool_get_collectible(IsGame* g, int pool, int decrease, uint32_t seed) {
    if (pool == -1) {
        return 0;
    }
    IsRng rng = is_rng(seed, 0x16);
    int p = pool;
    if (is_has_collectible(&g->player, 0x192)) {
        p = (int)is_rng_int(&rng, 0x11);
        if (p == 0x10) {
            p = 0x19;
        }
    }
    g->last_pool = p;
    // the challenge-specific substitutions (LuaEngine::PreGetCollectible has no hook)
    assert(g->challenge != 0x10 && g->challenge != 0x12 && g->challenge != 1
        && g->challenge != 0x2d && g->challenge != 0x2f && g->challenge != 0x33);
    IsRng r = is_rng(seed, 4);
    IsPool* pl = &g->pool[p];
    int id = is_item_pool_pick_collectible(g, is_rng_float(&r) * pl->total, pl, decrease);
    int fallback = 0;
    int tries = 0x13;
    if (id >= 0 && !is_pool_spawnable(g, id)) {
        for (;;) {
            if (is_has_collectible(&g->player, 0x192)) {
                p = (int)is_rng_int(&rng, 0x11);
                if (p == 0x10) {
                    p = 0x19;
                }
                g->last_pool = p;
                pl = &g->pool[p];
            }
            id = is_item_pool_pick_collectible(g, is_rng_float(&r) * pl->total, pl, decrease);
            if (id < 0 || is_pool_spawnable(g, id)) {
                if (tries == 0 || id < 0) {
                    fallback = 1;
                }
                break;
            }
            tries--;
            if (tries == -1) {
                break;
            }
        }
    }
    if (fallback) {
        return pool != 0 ? is_item_pool_get_collectible(g, 0, decrease, seed) : 0x19;
    }
    g->pool_collected[id >> 6] |= 1ull << (id & 0x3f);
    // The Bible's upgrade: once the pool's Bible-upgrade chance is raised, a Roll() below it
    // hands out The Bible instead
    if (!(g->pool_removed[0] & 0x200000000ull) && !(g->pool_collected[0] & 0x200000000ull)) {
        if ((int)is_rng_int(&r, (uint32_t)(long)pl->total) < pl->bible) {
            id = 0x21;
            g->pool_collected[0] |= 0x200000000ull;
        }
    }
    return (uint32_t)id;
}

// Room::GetSeededCollectible: the room type's pool item (a normal room's pedestal)
IS_FN uint32_t is_room_get_seeded_collectible(IsGame* g, uint32_t seed) {
    assert(g->difficulty < 2);  // greed modes reroute the treasure pool
    int p = is_item_pool_get_pool_for_room(g, g->room.type, seed);
    if (p == -1) {
        p = 0;
    }
    return is_item_pool_get_collectible(g, p, 1, seed);
}

// TemporaryEffects::GetEffectNum / HasEffect: the sim models no temporary effects, and every
// item that adds one is in AddCollectible's effect switch (asserted there), so 0 is exact
IS_FN int is_effect_num(const IsPlayer* p, int id) {
    (void)p;
    (void)id;
    return 0;
}

IS_FN int is_has_effect(const IsPlayer* p, int id) {
    (void)p;
    (void)id;
    return 0;
}

// Entity_Player::NumCollectibleHeld: an active item and the temporary-effect collectibles
// (Zodiac 0x188, 0x19c, 0x19d) count differently; the sim holds neither
IS_FN int is_num_held(const IsPlayer* p, int id) {
    assert(id != 0x188 && id != 0x19c && id != 0x19d);
    const IsItemCfg* c = is_item_config(id);
    return c != NULL && c->type == 3 ? 0 : p->n_collectible[id];
}

// Entity_Player::EvaluateItems' firedelay block (cache flag 2): the tears stat from the held
// collectibles, the delay formula (16 - sqrt(tears * 1.3 + 1) * 6, floored at 5), the items'
// multipliers and adds, then the truncation and the TearDelayMultiplier divisor.
IS_FN IS_NOINLINE void is_evaluate_fire_delay(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_collectible(p, 0x130));   // 20/20 forces the tear statistics dirty
    int a, b, c, d, e, f, h, i, j, k, l, m, n, o, q, r, s, t, u, v, w, x, y, z;
    a = is_effect_num(p, 6) + is_num_held(p, 6);
    b = is_num_held(p, 0x20);
    c = is_num_held(p, 0x50);
    d = is_num_held(p, 0x17d);
    e = is_num_held(p, 1);
    f = is_effect_num(p, 1);
    h = is_num_held(p, 0x172);
    i = is_num_held(p, 0x78);
    j = is_effect_num(p, 0x78);
    k = is_num_held(p, 0x155);
    l = is_num_held(p, 0x156);
    m = is_num_held(p, 0xb7);
    n = is_num_held(p, 0x223);
    o = is_num_held(p, 0xc4);
    q = is_has_trinket(g, p, 10) ? 1 : 0;
    r = is_num_held(p, 0xb6);
    s = is_num_held(p, 0x65);
    t = is_num_held(p, 0x5a);
    u = is_num_held(p, 0xbd);
    v = is_num_held(p, 0xed);
    w = is_effect_num(p, 0xed);
    x = is_num_held(p, 0xff);
    y = is_num_held(p, 0x14b);
    z = is_num_held(p, 0x18d);
    // the +0x2908 statistics struct's Talisman-like fields: 0 without items
    int stats40 = 0, stats3c = 0;
    float f57 = (float)a * 1.5f;
    f57 = f57 + ((float)n + (((float)b + (float)stats40 * 0.5f) - (float)stats3c * 0.4f)
        + (float)c + (float)d + (float)e + (float)f + (float)h + (float)i + (float)j
        + (float)k + (float)l + (float)m) * 0.7f;
    f57 = f57 + (float)((q + o) - r) * 0.4f;
    f57 = f57 + (float)(s + t + u) * 0.2f;
    f57 = f57 - (float)(v + w) * 0.3f;
    f57 = f57 + (float)x * 0.5f;
    f57 = f57 - (float)y * 0.3f;
    f57 = f57 + (float)z * 0.5f;
    f57 = f57 + (float)is_num_held(p, 0x18a) * 0.7f;
    f57 = f57 + (float)is_num_held(p, 0x1b6) * 0.75f;
    f57 = f57 + (float)is_num_held(p, 0x1bb) * 0.3f;
    f57 = f57 + (float)is_num_held(p, 0x1d1) * 0.35f;
    f57 = f57 + (float)p->tears_up * 0.5f;
    if (is_has_collectible(p, 0x78) || is_has_effect(p, 0x78)) {
        f57 = f57 + 1.0f;
    }
    float f140 = 1.0f;
    // trinkets 0x65/100 read the active item and its charge, which the sim holds never
    assert(!is_has_trinket(g, p, 0x65) && !is_has_trinket(g, p, 100));
    if (is_has_effect(p, 0x1ba)) {
        f57 = f57 + 0.75f;
    }
    int pt = p->player_type;
    if (pt == 6) {
        f57 = f57 - 0.1f;
    } else if (pt == 7) {
        f57 = f57 + 0.5f;
    } else if (pt == 9) {
        assert(0);  // the 0x27cc tears modifier
    } else if (pt == 0xe) {
        f57 = f57 - 2.0f;
    }
    if (2 < p->conjoined) {
        f57 = f57 - 0.3f;
    }
    assert(p->tear_delay_frames < 1);   // +0x2ac4
    f57 = (float)p->tear_delay_short * 0.5f + f57;   // +0x2a90 (int16)
    float f52 = f57 * 1.3f + 1.0f;
    f52 = 0.0f < f52 ? f52 : 0.0f;
    float f53 = (float)sqrt((double)f52);
    f52 = 0.0f;
    if (f57 <= 0.0f) {
        f52 = f57 * 6.0f;
    }
    f52 = (16.0f - f53 * 6.0f) - f52;
    f57 = 5.0f < f52 ? f52 : 5.0f;
    if (is_has_collectible(p, 0x45)) {
        if (!p->weapon_tears || is_has_collectible(p, 0x14a)) {
            f57 = f57 * 0.8f;
        } else {
            f57 = f57 * 2.5f;
        }
    }
    if (is_has_collectible(p, 2) || is_has_collectible(p, 0x99)
            || is_has_collectible(p, 0xa9) || is_has_effect(p, 2)) {
        f57 = f57 * 2.1f + 3.0f;
    }
    if (is_has_trinket(g, p, 0x27)) {
        assert(0);  // Ouroboros Worm's 0x27fc active-item test
    }
    if (is_has_collectible(p, 0x197) && is_has_effect(p, 0x197)) {
        assert(0);  // +0x2b28 (an active use counter)
    }
    if (is_has_collectible(p, 0x95) && p->weapon_tears) {
        f57 = f57 + f57 + 10.0f;
    }
    if (is_has_collectible(p, 0x213)) {
        if (!is_has_collectible(p, 0x95) && p->weapon_tears) {
            f57 = f57 + f57;
        }
        f52 = 0.0f;
        if (is_has_collectible(p, 0x76)) {
            f52 = 20.0f;
        } else if (is_has_collectible(p, 0x34)) {
            f52 = 10.0f;
        }
        if (p->wflags.extra) {   // +0x262f
            f52 = f52 * 0.5f;
        }
        f57 = f57 + 10.0f + f52;
    }
    if (!p->wflags.triple) {        // +0x262a
        if (p->wflags.quad) {       // +0x262d
            f57 = f57 * 2.5f;
        } else if (p->wflags.charger) {     // +0x2632
            f57 = f57 + f57;
        }
    } else {
        f57 = f57 * 3.0f;
        if (p->player_type == 7 && !is_has_collectible(p, 0x76)) {
            f57 = f57 * 1.25f;
        }
    }
    if (is_has_collectible(p, 0xce) || is_has_effect(p, 0xce)) {
        f57 = f57 - 1.0f;
    }
    if (is_has_collectible(p, 0xde)) {
        f57 = f57 - 2.0f;
    }
    if (is_has_collectible(p, 0xe0)) {
        f57 = f57 - 1.0f;
    }
    if (is_has_collectible(p, 0xe4)) {
        f57 = f57 - 1.0f;
    }
    if (is_has_collectible(p, 0x133)) {
        f57 = f57 - 1.0f;
    }
    if (is_has_collectible(p, 0x135)) {
        f57 = f57 - 1.0f;
    }
    assert(!is_has_effect(p, 0x1b4));   // its +8 counter
    if (is_has_collectible(p, 0x136)) {
        f57 = f57 + f57;
    }
    if (!p->wflags.extra) {
        if (p->wflags.ludovico && is_has_collectible(p, 0xe5)) {   // +0x2631
            f57 = f57 * 3.1f;
        }
    } else {
        f57 = f57 * 4.3f;
    }
    f52 = f57;
    if (is_has_collectible(p, 0x14a)) {
        if (!p->wflags.quad) {
            f52 = (f57 - 6.0f) * 0.25f;
        } else if (!is_has_collectible(p, 0x95)) {
            f52 = f140;
        }
    }
    assert(!p->ludovico_hold);   // +0x3900
    if (is_has_trinket(g, p, 0x5c)) {
        assert(0);  // Cancer's TrinketMultiplier loop
    }
    if (is_has_collectible(p, 0x170)) {
        assert(0);  // +0x2aa4 / the Wavy Cap timer
    }
    assert(p->delay_frames <= 0);   // +0x2af8 / +0x2afc
    assert(g->ent[0].variant == 0);  // a co-op baby's own delay caps assert below
    p->max_fire_delay = (int)f52;
    int v2 = (int)((float)p->max_fire_delay / p->tear_delay_mult);   // +0x2b44
    if (v2 < 1) {
        v2 = 1;
    }
    p->max_fire_delay = v2;
}

// the binary's player-type damage multiplier bases (DAT_009644e0) and MoveSpeed bases
// (DAT_00d68cc0), indexed by PlayerType
IS_TABLE(float, IS_PLAYER_DAMAGE_BASE, [18], {0.0f, 0.0f, 0.2f, 0.35f, 0.05f, -0.25f,
    0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.2f, 1.0f, 0.0f, 0.2f, 0.0f, 0.5f, 0.0f});
IS_TABLE(float, IS_PLAYER_SPEED_BASE, [18], {0.0f, -0.15f, 0.3f, 0.0f, 0.1f, 0.23f,
    0.1f, 0.25f, 0.0f, 0.0f, 0.0f, 0.25f, 0.1f, 0.0f, -0.15f, 0.0f, 0.0f, 0.3f});

// Entity_Player::EvaluateItems' damage block (cache flag 1), TearPoisonDamage included: the
// flat item adds, the groups, the sqrt curve, the player type's multiplier and the item
// multipliers. Temporary effects and trinkets are asserted (neither is modelled).
IS_FN IS_NOINLINE void is_evaluate_damage(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(g->ent[0].variant == 0);   // a co-op baby's skin branches
    assert(g->challenge == 0);        // the challenge's damage parameters
    assert(!is_has_effect(p, 0x22) && !is_has_effect(p, 0x7a) && !is_has_effect(p, 0x53));
    assert(!is_has_effect(p, 0x19b) && !is_has_effect(p, 0x3a) && !is_has_effect(p, 0x7e)
        && !is_has_effect(p, 0x28));
    assert(!is_has_trinket(g, p, 0x65) && !is_has_trinket(g, p, 100)
        && !is_has_trinket(g, p, 0x50) && !is_has_trinket(g, p, 0x23)
        && !is_has_trinket(g, p, 0x5c));
    float d = 0.0f;
    if (is_has_collectible(p, 7)) {
        d = d + 1.0f;
    }
    if (is_has_collectible(p, 0x5a)) {
        d = d + 1.0f;
    }
    if (is_has_collectible(p, 0xd8)) {
        d = d + 1.0f;
    }
    if (2 < p->damage_up_3) {
        d = d + 2.0f;
    }
    if (2 < p->conjoined) {
        d = d - 0.3f;
    }
    if (is_has_collectible(p, 0x6d)) {
        d = (float)p->num_coins * 0.04f + d;
    }
    int i7 = is_num_held(p, 0x32);
    int i29 = is_num_held(p, 0x33);
    int i27 = is_num_held(p, 0x46);
    int i8 = is_num_held(p, 0x159);
    int i9 = is_num_held(p, 0x4f);
    int i10 = is_num_held(p, 0x103);
    int i11 = is_effect_num(p, 0x103);
    int i12 = is_num_held(p, 0x50);
    int i13 = is_num_held(p, 4);
    int i14 = is_num_held(p, 0xc5);
    int i15 = is_num_held(p, 0xc);
    int i16 = is_effect_num(p, 0xc);
    int i17 = is_num_held(p, 0x65);
    int i18 = is_num_held(p, 0x79);
    int i19 = is_effect_num(p, 0x79);
    int i20 = is_num_held(p, 0x8a);
    int i21 = is_num_held(p, 0xc1);
    int i22 = is_num_held(p, 0xbd);
    int i23 = is_num_held(p, 0xc9);
    int i24 = is_effect_num(p, 0xc9);
    int i25 = is_num_held(p, 0xed);
    int i26 = is_effect_num(p, 0xed);
    int i28 = is_num_held(p, 0xce);
    int i32 = is_effect_num(p, 0xce);
    int i33 = is_num_held(p, 0xe6);
    int i34 = is_num_held(p, 0x133);
    int i35 = is_num_held(p, 0xd0);
    int i36 = is_num_held(p, 399);
    int i37 = is_num_held(p, 0x14b);
    int i38 = is_num_held(p, 0xa5);
    int i39 = is_num_held(p, 0x167);
    int i30 = is_num_held(p, 0x1cf);
    int i31 = is_num_held(p, 0x1bd);
    d = (float)(i11 + i7 + i29 + i27 + i8 + i9 + i10)
        + (float)(i12 + i13 + i14) * 0.5f
        + (float)(i15 + i16 + i17 + i18 + i19 + i20 + i21 + i22 + i23 + i24) * 0.3f
        + (float)(i25 + i26) * 1.5f + (float)i28 + (float)i32 + (float)i33 * 1.5f
        + (float)i34 * 0.5f + (float)i35 + (float)i36 + (float)i37 * 0.5f + (float)i38
        + (float)i39 * 1.5f + (float)i30 * 0.3f + (float)i31 * 0.3f + d;
    if (is_has_collectible(p, 0x78)) {
        d = d * 0.9f - 0.4f;
    }
    if (0 < p->damage_up_2) {
        d = d + 2.0f;
    }
    if (is_has_collectible(p, 0x197) && is_has_effect(p, 0x197)) {
        assert(0);  // the Purity counter at +0x2b28
    }
    if (is_has_collectible(p, 0x1ed)) {
        d = (float)(((p->max_hearts + p->bone_hearts * 2) - p->hearts) / 2) * 0.2f + d;
    }
    float f = d * 1.2f + 1.0f;
    if (f <= 0.0f) {
        f = 0.0f;
    }
    d = (float)(sqrt((double)f) * 3.5);
    if (is_has_collectible(p, 0xa9)) {
        if (!is_has_collectible(p, 2) && !is_has_collectible(p, 0x99) && !is_has_effect(p, 2)) {
            d = d + 4.0f;
            d = d + d;
        } else {
            d = d + 5.0f;
        }
    }
    int pt = p->player_type;
    if (pt <= 0x11 && !(pt == 5 && is_has_effect(p, 0x7a))) {
        d = (IS_TAB(IS_PLAYER_DAMAGE_BASE)[pt] + 1.0f) * d;
    }
    if (pt == 9) {
        d = d + p->type_damage;
    }
    float q = d + p->damage_add + (float)p->damage_up;
    d = 0.5f <= q ? q : 0.5f;
    if (is_has_collectible(p, 0x201)) {
        d = d + 0.1f;
    }
    if (is_has_collectible(p, 0x45) && is_has_collectible(p, 0x14a)) {
        d = d + 5.0f;
    }
    if (p->wflags.charger && is_has_collectible(p, 0x72)) {
        d = d + 4.0f;
    }
    if (is_has_collectible(p, 0x105) || is_has_effect(p, 0x105)) {
        d = d + d;
    }
    if (is_has_collectible(p, 0x19f) && is_has_effect(p, 0x19f)) {
        d = d + d;
    }
    if (is_has_collectible(p, 0xb6)) {
        d = d * 2.3f + 1.0f;
    }
    if (is_has_collectible(p, 0x98)) {
        d = d * 0.65f;
    }
    if (is_has_collectible(p, 0x9d)) {
        float cl = (float)p->bloody_lust / 3.0f;
        cl = is_clamp(1.0f, 2.0f, cl);
        float half = (float)p->bloody_lust * 0.5f;
        if (3.0f <= half) {
            half = 3.0f;
        }
        d = cl * d + half;
    }
    if (pt == 7) {
        if (p->wflags.triple && !is_has_collectible(p, 0x76)
                && is_has_collectible(p, 0x149)) {
            d = d * 0.5f;
        }
    } else if (p->wflags.triple && is_has_collectible(p, 0x44)) {
        d = d * 1.5f;
    }
    if (is_has_collectible(p, 0x213)) {
        d = d * 1.3125f;
    }
    float poison = d;
    if (is_has_collectible(p, 0x95)) {
        if (!p->wflags.triple && !p->wflags.extra && !p->wflags.quad && !p->wflags.ludovico) {
            d = d + 4.0f;
        } else {
            d = d + 40.0f;
        }
        poison = poison + 4.0f;
    }
    if (is_has_collectible(p, 4) || (is_has_effect(p, 0x22) && is_has_collectible(p, 7))
            || is_has_collectible(p, 0xc) || is_has_effect(p, 0xc)) {
        d = d * 1.5f;
        poison = poison * 1.5f;
    }
    if (is_has_collectible(p, 0x136)) {
        d = d + d;
        poison = poison + poison;
    }
    if (is_has_collectible(p, 0x14a)) {
        d = d * 0.2f;
        poison = poison * 0.2f;
    }
    if (is_has_collectible(p, 0x175)) {
        float m = (float)p->bloody_lust_2 * 0.125f + 1.0f;
        d = d * m;
        poison = m * poison;
    }
    assert(!is_has_collectible(p, 0x1a1));   // the familiar proximity multiplier
    d = d * p->damage_mult;
    poison = p->damage_mult * poison;
    if ((g->debug_flags & 8) == 0) {
        q = poison;
    } else {
        d = d + 40.0f;
        q = poison + 40.0f;
    }
    float fd = 0.5f;
    if (0.5f <= d) {
        fd = d;
    }
    float fp = 0.5f;
    if (0.5f <= q) {
        fp = q;
    }
    p->damage = fd;
    p->tear_poison_damage = fp;
}

// Entity_Player::EvaluateItems' shotspeed block (cache flag 4)
IS_FN void is_evaluate_shotspeed(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_effect(p, 0x19f) && !is_has_effect(p, 0x1ba));
    assert(!is_has_trinket(g, p, 0x65) && !is_has_trinket(g, p, 100)
        && !is_has_trinket(g, p, 0x1b) && !is_has_trinket(g, p, 0x42)
        && !is_has_trinket(g, p, 0x5c));
    assert(g->ent[0].variant == 0);
    int a = is_num_held(p, 0x8f);
    int b49 = a != 0 || is_effect_num(p, 0x8f) != 0;
    int b = is_num_held(p, 0xa5);
    int c = is_num_held(p, 0xb0);
    int e = is_num_held(p, 0xb7);
    int f = is_num_held(p, 0x153);
    int h = is_num_held(p, 0x155);
    int i = is_num_held(p, 0x18d);
    int j = is_num_held(p, 0xc2);
    int k = is_num_held(p, 0x156);
    int l = is_num_held(p, 0xb6);
    int m = is_num_held(p, 0xd5);
    int n = is_num_held(p, 0x136);
    int o = is_effect_num(p, 0x19f);
    int q = is_num_held(p, 0xff);
    int r = is_num_held(p, 0x150);
    int s = is_num_held(p, 0x14b);
    float ss = (float)b49 * 0.2f + 1.0f + (float)b * 0.23f + (float)c * 0.16f
        + (float)((e + f + h + i + j) - k) * 0.16f;
    ss = ss - (float)l * 0.25f;
    ss = ss - (float)m * 0.15f;
    ss = ss - (float)n * 0.5f;
    ss = ss - (float)o * 0.3f;
    ss = ss + (float)q * 0.2f;
    ss = ss - (float)r * 0.4f;
    ss = ss - (float)s * 0.3f;
    ss = ss + (float)p->shotspeed_up * 0.2f;
    if (p->player_type == 6) {
        ss = ss + 0.31f;
    } else if (p->player_type == 9) {
        ss = ss + p->type_shotspeed;
    }
    if (0 < p->shotspeed_up_2) {
        ss = ss + 0.5f;
    }
    if (is_has_collectible(p, 5) || is_has_effect(p, 5)) {
        ss = ss * 1.6f;
    }
    assert(g->challenge == 0);   // the challenge shot-speed table
    if (ss < 0.6f) {
        ss = 0.6f;
    }
    p->shot_speed = ss;
}

// Entity_Player::EvaluateItems' range block (cache flag 8): TearHeight, TearFallingSpeed
// and TearFallingAcceleration from the held items and the player type
IS_FN IS_NOINLINE void is_evaluate_range(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_collectible(p, 0x188));   // Zodiac's own effect table
    assert(!is_has_effect(p, 0xc) && !is_has_effect(p, 0x47) && !is_has_effect(p, 0x19f)
        && !is_has_effect(p, 5) && !is_has_effect(p, 0x6e) && !is_has_effect(p, 0x79)
        && !is_has_effect(p, 0x1ba) && !is_has_effect(p, 0x29) && !is_has_effect(p, 0xd6));
    assert(!is_has_trinket(g, p, 0x65) && !is_has_trinket(g, p, 100)
        && !is_has_trinket(g, p, 0x1a) && !is_has_trinket(g, p, 0x42)
        && !is_has_trinket(g, p, 0x60) && !is_has_trinket(g, p, 0x41)
        && !is_has_trinket(g, p, 0x5c));
    assert(g->ent[0].variant == 0);
    assert(g->challenge == 0);
    p->tear_height = -23.75f;
    p->tear_falling_speed = 0.0f;
    p->tear_falling_accel = 0.0f;
    float h = -23.75f;
    if (!is_has_collectible(p, 6) && !is_has_effect(p, 6)) {
        if (is_has_collectible(p, 0x1b8)) {
            h = h + 18.0f;
            p->tear_falling_speed = p->tear_falling_speed + 2.0f;
        } else {
            int pt = p->player_type;
            if (pt == 8 || pt == 2 || pt == 7) {
                h = h + 6.0f;
            } else if (pt == 6) {
                h = h + 5.0f;
            } else if (pt == 9) {
                h = h + p->type_range;
            }
        }
    } else {
        h = h + 18.0f;
        p->tear_falling_speed = p->tear_falling_speed + 0.76f;
    }
    int i7 = is_num_held(p, 0xc);
    int i8 = is_effect_num(p, 0xc);
    int i9 = is_num_held(p, 0x47);
    int i10 = is_effect_num(p, 0x47);
    int i11 = is_num_held(p, 0x1e);
    int i12 = is_num_held(p, 0x1f);
    int i13 = is_num_held(p, 0x18d);
    int i14 = is_effect_num(p, 0x19f);
    int i15 = is_num_held(p, 0x1d);
    int i16 = is_num_held(p, 0x153);
    int i17 = is_num_held(p, 0x159);
    int i18 = is_num_held(p, 0xe);
    int i19 = is_num_held(p, 0x172);
    int i20 = is_num_held(p, 0x163);
    int i21 = is_num_held(p, 0x150);
    int i22 = is_num_held(p, 0x14b);
    int i23 = is_num_held(p, 0x1c7);
    int i24 = is_num_held(p, 5);
    int i25 = is_effect_num(p, 5);
    int i26 = is_num_held(p, 0x171);
    int i28 = is_num_held(p, 0x18a);
    int i32 = is_num_held(p, 0x1c5);
    int i33 = is_num_held(p, 0x1ce);
    int pill30 = 0, pill2c = 0;   // the +0x2908 pill-use counters (no pills modelled)
    h = h - ((float)i33
        + (((float)(((i7 + i8) - (i9 + i10)) + i11 + i12 + i13 + i14 + i15)
            + (float)pill30 * 0.5f) - (float)pill2c * 0.4f
        + (float)i16 + (float)i17 + (float)i18 + (float)i19) * 5.0f
        + (float)i20 + (float)i21 * 0.5f + (float)i22 * 0.8f + (float)i23
        + (float)i24 + (float)i25 + (float)i26 * 1.5f + (float)i28 * 3.0f
        + (float)i32);
    float fs = p->tear_falling_speed;
    int j7 = is_num_held(p, 0xc);
    int j29 = is_effect_num(p, 0xc);
    int j27 = is_num_held(p, 0x1e);
    int j8 = is_num_held(p, 0x1f);
    int j9 = is_num_held(p, 0x172);
    int j10 = is_num_held(p, 0x1d);
    int j11 = is_num_held(p, 0x18d);
    int j12 = is_effect_num(p, 0x19f);
    int j13 = is_num_held(p, 0x47);
    int j14 = is_effect_num(p, 0x47);
    int j15 = is_num_held(p, 0x65);
    int j16 = is_num_held(p, 0x6e);
    int j17 = is_effect_num(p, 0x6e);
    int j18 = is_num_held(p, 0x79);
    int j19 = is_num_held(p, 0x159);
    int j20 = is_num_held(p, 0xe);
    int j21 = is_effect_num(p, 0x79);
    int j22 = is_num_held(p, 0xb6);
    int j23 = is_num_held(p, 0xc5);
    int j24 = is_num_held(p, 0x153);
    int j25 = is_num_held(p, 0x163);
    int j26 = is_num_held(p, 0x150);
    int j28 = is_num_held(p, 0x14b);
    int j32 = is_num_held(p, 0xbd);
    int j33 = is_num_held(p, 0x1c7);
    int j34 = is_num_held(p, 5);
    int j35 = is_effect_num(p, 5);
    int j36 = is_num_held(p, 0x171);
    int j37 = is_num_held(p, 0x18a);
    int j38 = is_num_held(p, 0x1c5);
    int j39 = is_num_held(p, 0x1ce);
    fs = (float)j39
        + (((float)(j12 + j7 + j29 + j27 + j8 + j9 + j10 + j11)
            + (float)(j13 + j14) * 3.0f + (float)j15 + (float)j16 + (float)j17
            + (float)j18 + (float)j19 + (float)j20 + (float)j21 + (float)j22 * 1.5f
            + (float)j23 + (float)j24 + (float)j25) * 0.5f - (float)j26 * 0.5f)
        + (float)j28 * 0.8f + (float)j32 + (float)j33 + (float)j34 + (float)j35
        + (float)j36 * 1.5f + (float)j37 * 0.3f + (float)j38 + fs;
    if (p->player_type == 7) {
        fs = fs - 1.0f;
    }
    if (0 < p->shotspeed_up_2) {
        h = h - 5.0f;
        fs = fs + 0.5f;
    }
    if (is_has_collectible(p, 0x197) && is_has_effect(p, 0x197)) {
        assert(0);   // the Purity counter at +0x2b28
    }
    h = (h - (float)p->tear_range_modifier * 0.5f) - fs * 0.5f;
    if (is_has_collectible(p, 0x95)) {
        p->tear_falling_accel = 0.6f;
        fs = 13.0f;
    }
    if (is_has_collectible(p, 0xe0)) {
        h = h + 10.0f;
    }
    if (is_has_collectible(p, 0xe9)) {
        fs = fs + 7.0f;
        p->tear_falling_accel = p->tear_falling_accel * 0.01f;
    }
    if (is_has_collectible(p, 0x133)) {
        h = h - 1.5f;
    }
    if (is_has_collectible(p, 0xd6) || is_has_effect(p, 0xd6)) {
        h = h - 5.0f;
    }
    h = h * p->tear_height_mult;
    if (-5.0f < h) {
        h = -5.0f;
    }
    p->tear_height = h;
    p->tear_falling_speed = fs;
}

// Entity_Player::EvaluateItems' speed block (cache flag 0x10)
IS_FN IS_NOINLINE void is_evaluate_speed(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_effect(p, 0x42) && !is_has_effect(p, 0xc) && !is_has_effect(p, 0x47)
        && !is_has_effect(p, 0x7a) && !is_has_effect(p, 0x78) && !is_has_effect(p, 0x8f)
        && !is_has_effect(p, 0x79) && !is_has_effect(p, 0x4d) && !is_has_effect(p, 0x12a)
        && !is_has_effect(p, 0x53) && !is_has_effect(p, 0x2a));
    assert(!is_has_trinket(g, p, 0x65) && !is_has_trinket(g, p, 100)
        && !is_has_trinket(g, p, 0x25) && !is_has_trinket(g, p, 0x5c));
    assert(!is_has_collectible(p, 0x130));   // Libra
    float m = 0.0f;
    if (p->player_type < 0x12) {
        m = IS_TAB(IS_PLAYER_SPEED_BASE)[p->player_type];
    }
    int a = is_num_held(p, 0x77);
    int b = is_num_held(p, 0x1b);
    int c = is_num_held(p, 0xe8);
    int e = is_num_held(p, 0x1c);
    int f = is_num_held(p, 0x154);
    int h = is_num_held(p, 0xc);
    int i = is_effect_num(p, 0xc);
    int j = is_num_held(p, 0x47);
    int k = is_effect_num(p, 0x47);
    int l = is_num_held(p, 0x65);
    int n = is_effect_num(p, 0x7a);
    int o = is_num_held(p, 0x78);
    int q = is_effect_num(p, 0x78);
    int r = is_num_held(p, 0x8f);
    int s = is_effect_num(p, 0x8f);
    int t = is_num_held(p, 0xe);
    int u = is_num_held(p, 0xd);
    int v = is_num_held(p, 0x79);
    int w = is_effect_num(p, 0x79);
    int x = u + v + w;
    if (0 < x) {
        x = 1;
    }
    int y = is_num_held(p, 0x46);
    int z = is_num_held(p, 0x4f);
    int aa = is_num_held(p, 0x52);
    int pill38 = 0, pill34 = 0;   // the +0x2908 pill-use counters (no pills modelled)
    float sum = (float)(a + b + c + e) + (float)pill38 * 0.5f;
    sum = sum - (float)pill34 * 0.4f;
    sum = sum + (float)f + (float)h + (float)i + (float)j + (float)k + (float)l
        + (float)n + (float)o + (float)q + (float)r + (float)s;
    float g1 = sum * 0.3f + (t < 1 ? (float)t : 1.0f) * 0.6f;
    g1 = g1 - (float)x * 0.1f;
    g1 = g1 + m;
    g1 = g1 + (float)y * 0.4f;
    g1 = g1 + (float)z * 0.2f;
    float f57 = (float)aa * 0.3f + g1;
    float base = f57 < 1.0f ? f57 : 1.0f;   // the inlined min(f57, 1.0)
    int b1 = is_num_held(p, 0x5a);
    int b2 = is_num_held(p, 0x81);
    int b3 = is_num_held(p, 0xbd);
    int b4 = is_num_held(p, 0x1b8);
    int b5 = is_num_held(p, 0x1bd);
    float ms = (float)b5 * 0.1f
        + ((((base + 1.0f) - (float)(b1 + b2) * 0.2f) + (float)b3 * 0.2f)
            - (float)b4 * 0.2f)
        + (float)p->speed_up * 0.2f;
    if (0 < p->speed_up_2) {
        ms = ms + 0.15f;
    }
    if (is_has_collectible(p, 0xe6)) {
        ms = ms + 0.2f;
    }
    if (2 < p->damage_up_3) {
        ms = ms + 0.15f;
    }
    if (2 < p->speed_up_3) {
        ms = ms + 0.2f;
    }
    if (is_has_collectible(p, 0x82) || is_has_collectible(p, 0xb5)) {
        ms = 1.5f < ms ? 1.5f : ms;
    }
    assert(!is_has_collectible(p, 0x188));   // Zodiac's own effect table
    if (is_has_collectible(p, 299)) {
        ms = ms - 0.3f;
    }
    if (is_has_collectible(p, 300)) {
        ms = ms + 0.25f;
    }
    if (is_has_collectible(p, 0x132)) {
        ms = ms + 0.2f;
    }
    if (is_has_collectible(p, 0x133)) {
        ms = ms + 0.1f;
    }
    if (is_has_collectible(p, 0x13a)) {
        ms = ms - 0.4f;
    }
    if (is_has_collectible(p, 0x197) && is_has_effect(p, 0x197)) {
        assert(0);   // the Purity counter at +0x2b28
    }
    ms = ms * p->speed_mult;
    if (g->challenge == 0x16) {
        ms = ms * 1.75f;
    }
    if (g->lin.challenge_id == 0x2c) {
        ms = ms - 1.0f;
    }
    if (2.0f <= ms) {
        ms = 2.0f;
    } else if (ms <= 0.1f) {
        ms = 0.1f;
    }
    p->move_speed = ms;
}

// Entity_Player::EvaluateItems' tearflag block (cache flag 0x20)
IS_FN IS_NOINLINE void is_evaluate_tear_flags(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_effect(p, 3) && !is_has_effect(p, 0xc0) && !is_has_effect(p, 0xed)
        && !is_has_effect(p, 5) && !is_has_effect(p, 0x73) && !is_has_effect(p, 0x166)
        && !is_has_effect(p, 0x101) && !is_has_effect(p, 0x13d) && !is_has_effect(p, 0x105));
    assert(!is_has_trinket(g, p, 10) && !is_has_trinket(g, p, 0x1a)
        && !is_has_trinket(g, p, 9) && !is_has_trinket(g, p, 0x4d)
        && !is_has_trinket(g, p, 0xb) && !is_has_trinket(g, p, 0xc)
        && !is_has_trinket(g, p, 0x60));
    assert(g->ent[0].variant == 0);
    uint64_t f = 0;
    if (is_has_collectible(p, 0xb6) || is_has_collectible(p, 3) || is_has_effect(p, 0xc0)
            || is_has_effect(p, 3) || is_has_collectible(p, 0x14b)) {
        f |= 4;   // homing
    }
    if (is_has_collectible(p, 0x84)) {
        f |= 0x80;   // grow
    }
    if (is_has_collectible(p, 0x20c)) {
        f |= 0x80000000000000ull;   // laser
    }
    if (is_has_collectible(p, 0x105) || is_has_effect(p, 0x105)) {
        f |= 0x200000;   // shrink
    }
    if (is_has_collectible(p, 0xb9) || is_has_collectible(p, 0x73)
            || is_has_collectible(p, 0x9f) || is_has_effect(p, 0x73)
            || p->wflags.ipecac || is_has_collectible(p, 0x150)
            || is_has_collectible(p, 0x17b) || is_has_collectible(p, 0x166)
            || is_has_effect(p, 0x166) || p->player_type == 10 || p->player_type == 0x11) {
        f |= 1;   // spectral
    }
    if (is_has_collectible(p, 0x30) || is_has_collectible(p, 0xed) || is_has_effect(p, 0xed)
            || is_has_collectible(p, 0x132) || p->wflags.ipecac
            || is_has_collectible(p, 0x150)) {
        f |= 2;   // piercing
    }
    if (is_has_collectible(p, 0xa9)) {
        f |= 0x200;   // persistent
    }
    if (is_has_collectible(p, 0x131)) {
        f |= 0x10;   // poison
    }
    if (is_has_collectible(p, 0x68)) {
        f |= 0x40;   // split
    }
    if (is_has_collectible(p, 5) || is_has_effect(p, 5)) {
        f |= 0x100;   // boomerang
    }
    if (is_has_collectible(p, 0x95) && !is_has_collectible(p, 0x21c)) {
        f |= 0x1010;   // poison + explosive
    }
    if (is_has_collectible(p, 0xe9)) {
        f |= 0x10001;   // spectral + orbit
    }
    if (is_has_collectible(p, 0xde)) {
        f |= 0x20000;   // wait
    }
    if (is_has_collectible(p, 0xe0)) {
        f |= 0x40000;   // quad split
    }
    if (is_has_collectible(p, 0xdd)) {
        f |= 0x80000;   // bounce
    }
    if (is_has_collectible(p, 0x13b)) {
        f |= 0x800000;   // attractor
    }
    if (is_has_collectible(p, 0x135) || is_has_collectible(p, 0x167)) {
        f |= 0x1000000;   // knockback
    }
    if (is_has_collectible(p, 0x14b)) {
        f |= 0x100000000ull;   // glow
    }
    if (is_has_collectible(p, 0x171)) {
        f |= 0x1000000001ull;   // spectral + continuum
    }
    if (is_has_collectible(p, 0x18d)) {
        f |= 0x10000000000ull;   // tractor beam
    }
    if (is_has_collectible(p, 0x215)) {
        f |= 0x400000000000000ull;   // laser shot
    }
    if (is_has_collectible(p, 0x101) || is_has_effect(p, 0x101)) {
        f |= 0x400000;   // burn
    }
    if (is_has_collectible(p, 0x13d) || is_has_effect(p, 0x13d)) {
        f |= 0x80000000000ull;   // mysterious liquid
    }
    if (is_has_collectible(p, 0x1c5)) {
        f |= 0x2000000000000ull;   // bone
    }
    if (is_has_collectible(p, 0x1ce)) {
        f |= 0x4000000000002ull;   // piercing + belial
    }
    if (is_has_collectible(p, 0x1ee)) {
        f |= 0x20000000000000ull;   // jacob's ladder
    }
    if (is_has_collectible(p, 0x211)) {
        f |= 0x100000000000000ull;   // pop
    }
    if (is_has_collectible(p, 0x21c)) {
        f |= 0x800000000000000ull;   // flat stone
    }
    p->tear_flags = f;
}

// Entity_Player::EvaluateItems' flying block (cache flag 0x80)
IS_FN void is_evaluate_flying(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_effect(p, 0x21) && !is_has_effect(p, 0x14) && !is_has_effect(p, 0x199)
        && !is_has_effect(p, 0x76));
    int n = is_num_held(p, 0x14) + is_num_held(p, 0x52) + is_num_held(p, 0x82)
        + is_num_held(p, 0xb5) + is_num_held(p, 0xb8) + is_num_held(p, 0xb3)
        + is_num_held(p, 0x9f) + is_num_held(p, 0xb9) + is_effect_num(p, 0x14);
    int fly = n >= 1 || 3 <= p->fly_e4 || 3 <= p->fly_e8 || 3 <= p->fly_f0
        || 3 <= p->fly_04 || 3 <= p->speed_up_3 || g->ent[0].variant == 1
        || p->player_type == 10 || p->player_type == 7 || p->player_type == 0x11;
    IsEnt* e = &g->ent[0];
    if (!fly) {
        p->can_fly = 0;
        e->grid_coll = IS_EGC_GROUND;
    } else {
        p->can_fly = 1;
        e->grid_coll = IS_EGC_WALLS;
    }
}

// Entity_Player::EvaluateItems' luck block (cache flag 0x400)
IS_FN void is_evaluate_luck(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_trinket(g, p, 0x2a) && !is_has_trinket(g, p, 0x65)
        && !is_has_trinket(g, p, 100));
    int i7 = is_num_held(p, 0xfd);
    int i8 = is_num_held(p, 0x2e);
    int i9 = is_num_held(p, 0x157);
    int i10 = is_num_held(p, 0x163);
    int i11 = is_num_held(p, 0x1b7);
    float l = (float)i11 + (float)(p->luck_up + p->donate_luck + i7 + i8 + i9)
        + p->luck_add + (float)i10;
    if (p->player_type == 8) {
        l = l - 1.0f;
    } else if (p->player_type == 0xe) {
        l = l - 2.0f;
    }
    if (0 < p->luck_up_2) {
        l = l + 2.0f;
    }
    if (is_has_collectible(p, 0x1ec)) {
        l = l + 1.0f;
    }
    if (g->lin.challenge_id == 0x17) {
        l = l + 50.0f;
    }
    if (g->debug_flags & 0x100) {
        l = l + 50.0f;
    }
    p->luck = l;
}

// Entity_Player::EvaluateItems' closing clamps and the dirty flag reset
IS_FN void is_evaluate_tail(IsGame* g) {
    IsPlayer* p = &g->player;
    assert(!is_has_collectible(p, 0x130));   // Libra's rebalance
    int fd = p->max_fire_delay;
    float ms = 2.0f;
    if (p->move_speed < 2.0f) {
        ms = p->move_speed;
        if (p->move_speed <= 0.1f) {
            ms = 0.1f;
        }
    }
    p->move_speed = ms;
    if (p->shot_speed < 0.6f) {
        p->shot_speed = 0.6f;
    }
    if (-5.0f < p->tear_height) {
        p->tear_height = -5.0f;
    }
    if (p->damage < 0.5f) {
        p->damage = 0.5f;
    }
    if (fd < 1) {
        fd = 1;
    }
    p->max_fire_delay = fd;
    p->dirty = 0;
}

// Entity_Player::InitPostLevelInitStats' EvaluateItems with the cache flags dirty: a fresh
// player's stats come from its (empty) item list. The trace imports the item list but not
// the item-derived stats, so the test runs the ported blocks once per trace.
IS_FN void is_player_init_stats(IsGame* g) {
    IsPlayer* p = &g->player;
    p->damage_mult = 1.0f;          // Entity_Player::Init's +0x2b38..+0x2b44
    p->speed_mult = 1.0f;
    p->tear_height_mult = 1.0f;
    p->tear_delay_mult = 1.0f;
    // Init's dirty mask is all ones; the weapon, tear-color and familiar blocks (which
    // set imported state) stay out, the ported stat blocks all run
    p->dirty = 0x4bf;
    is_evaluate_items(g);
}

// Entity_Player::EvaluateItems: recomputes every stat from the held collectibles behind the
// dirty cache flags, in the game's block order. The weapon (0x100) and familiars (0x200)
// blocks are unported and assert; tear color (0x40) is render-only and skipped.
IS_FN void is_evaluate_items(IsGame* g) {
    IsPlayer* p = &g->player;
    uint32_t d = p->dirty;
    assert(!(d & 0x100));   // the weapon-type flags at +0x2628
    if (d & 2) {
        is_evaluate_fire_delay(g);
    }
    if (d & 4) {
        is_evaluate_shotspeed(g);
    }
    if (d & 1) {
        is_evaluate_damage(g);
    }
    if (d & 8) {
        is_evaluate_range(g);
    }
    if (d & 0x10) {
        is_evaluate_speed(g);
    }
    if (d & 0x20) {
        is_evaluate_tear_flags(g);
    }
    // the tear-color block (0x40) only writes the player's ColorMod (render-only)
    if (d & 0x80) {
        is_evaluate_flying(g);
    }
    assert(!(d & 0x200));   // familiars
    if (d & 0x400) {
        is_evaluate_luck(g);
    }
    assert(!(d & ~0x4ffu));
    is_evaluate_tail(g);
}

// AddCollectible's per-item effect switch (spawns, transformations, level reveals, extra
// hearts, per-item RNGs): none of it is ported, so reaching one of these ids asserts
IS_FN int is_item_has_effect(int id) {
    static const int16_t k[] = {
        8, 9, 10, 11, 12, 29, 30, 31, 33, 34, 35, 36, 39, 41, 42, 51, 54, 55, 57, 58,
        65, 67, 70, 71, 72, 76, 78, 79, 80, 81, 83, 89, 91, 97, 100, 101, 102, 110, 112,
        114, 116, 118, 120, 121, 123, 128, 133, 134, 139, 140, 141, 143, 145, 148, 149,
        151, 153, 155, 159, 167, 171, 173, 184, 185, 187, 192, 194, 195, 196, 199, 200,
        211, 212, 217, 221, 228, 230, 236, 240, 246, 248, 251, 252, 254, 258, 264, 268,
        269, 272, 273, 274, 279, 282, 287, 288, 291, 292, 302, 313, 320, 322, 342, 343,
        344, 345, 354, 355, 363, 364, 365, 370, 376, 392, 398, 399, 402, 403, 407, 412,
        424, 425, 426, 430, 434, 451, 454, 458, 493, 496, 508, 511, 537, 541, 545, 549,
        551};
    for (int i = 0; i < (int)(sizeof(k) / sizeof(k[0])); i++) {
        if (k[i] == id) {
            return 1;
        }
    }
    return 0;
}

// Entity_Player::AddCollectible: the config's consumable and health grants, the held count,
// the active-item swap and the cache flags, then EvaluateItems. Costumes and the persistent
// collection are cosmetic/save state; param_4 is the queue's "not touched".
IS_FN void is_add_collectible(IsGame* g, int id, int charge, int touched) {
    IsPlayer* p = &g->player;
    const IsItemCfg* c = is_item_config(id);
    if (c == NULL) {
        return;  // "[warn] no config for collectible"
    }
    if (c->discharged && touched) {
        charge = 0;
    }
    assert(g->ent[0].variant == 0);
    p->n_collectible[id]++;
    if (c->type == 3 && !touched) {
        assert(0);  // the active-item slot, its charges and ResetItemState
    }
    is_add_bombs(p, c->bombs);
    is_add_keys(p, c->keys);
    is_add_coins(g, c->coins);
    is_add_max_hearts(g, c->maxhearts, 0);
    if (g->challenge != 0x19) {
        is_add_hearts(g, c->hearts);
    }
    is_add_soul_hearts(g, c->soulhearts);
    is_add_black_hearts(g, c->blackhearts);
    if (c->type == 3) {
        assert(0);  // the active-item slot (LAB_006a1d29)
    }
    p->dirty |= c->cache;
    assert(!is_item_has_effect(id));
    is_evaluate_items(g);
}

// ---- Bombs and explosions ----

// EntityList::QueryRadius (defined with the other list queries below)
IS_FN int is_query_radius(const IsGame* g, V2 pos, float rad, int mask, int16_t* out);

// Room::TryMakeBridge: a pit bridges when it is not walled in by pits on both axes
IS_FN int is_room_try_make_bridge(IsGame* g, int i) {
    IsRoom* r = &g->room;
    if ((uint32_t)i >= 0x1c0 || r->grid[i].type != IS_GRID_PIT) {
        return 0;
    }
    V2 p = is_grid_pos(r, i);
    int right = is_grid_index(r, v2(p.x + 40.0f, p.y));
    int left = is_grid_index(r, v2(p.x - 40.0f, p.y));
    int down = is_grid_index(r, v2(p.x, p.y + 40.0f));
    int up = is_grid_index(r, v2(p.x, p.y - 40.0f));
    int rp = right >= 0 && r->grid[right].type == IS_GRID_PIT;
    int lp = left >= 0 && r->grid[left].type == IS_GRID_PIT;
    int dp = down >= 0 && r->grid[down].type == IS_GRID_PIT;
    int upit = up >= 0 && r->grid[up].type == IS_GRID_PIT;
    if ((!rp && !lp) || (!upit && !dp)) {
        is_pit_make_bridge(g, i);   // GridEntity_Pit::MakeBridge
        return 1;
    }
    return 0;
}

// Game::BombDamage: the blast's knockback and damage to the entities in reach, then the
// grid entities destroyed by rays from the centre. `strength` is the damage (also the
// player's half hearts above 50), `radius` the reach; `line_check` makes the blast spare
// what a wall hides, and `friendly` blasts do not skip their own source
IS_FN IS_NOINLINE void is_bomb_damage(IsGame* g, V2 pos, float strength, float radius,
        int line_check, int source, uint64_t tear_flags, uint32_t dmg_flags, int friendly) {
    if (100.0f <= strength) {
        (void)is_random_n(&g->mt, 7);   // ShakeScreen(Random(7) + 7): a camera effect
    }
    int16_t q[IS_MAX_ENT];
    int n = is_query_radius(g, pos, radius, -1, q);
    for (int k = 0; k < n; k++) {
        int s = q[k];
        IsEnt* e = &g->ent[s];
        if (s == source && !friendly) {
            continue;   // a blast does not hurt what fired it
        }
        int t = e->type;
        if (e->dead || e->ent_coll == 0 || e->grid_coll == 4 || e->mass == 0.0f || t == 2
                || t == 9) {
            continue;
        }
        (void)s;
        assert(t != 0x112);   // the "two of a kind ignore each other" NPC case
        V2 d = v2_sub(e->pos, pos);
        float dist = v2_len(d);
        if (line_check && !is_check_line(&g->room, pos, e->pos, 2, 0, 1, 0)) {
            continue;
        }
        uint64_t tf = tear_flags;
        if (source >= 0 && g->ent[source].type == 4) {
            tf |= g->ent[source].u.bomb.flags;
        }
        assert(tf == 0);   // BombTearflagEffects and the status effects are item-based
        if (t == 1000 && (e->variant == 0x15 || e->variant == 0x21
                || e->variant == 0x3f || e->variant == 0x40)) {
            e->dead = 1;
            continue;
        }
        if (0.0f < dist && !(e->flags & 0x4000000) && !(t == 1 && e->mass == 1000.0f)) {
            float knock = (e->size + radius) - dist;
            knock = knock <= 15.0f ? knock : 15.0f;
            if (20.0f < e->mass) {
                knock = knock * 0.5f;
            }
            if ((tf & 0x1000000) && t != 1) {
                knock = knock + knock;
            }
            V2 push = v2_mul(v2_div(d, dist), knock);
            if (t == 1) {
                V2 nv = v2_add(v2_mul(e->vel, 0.5f), push);
                if (10.0f < v2_len(nv)) {
                    nv = v2_resize(nv, 10.0f);
                }
                e->vel = nv;
            } else {
                e->vel = v2_add(v2_mul(e->vel, 0.5f), push);
            }
        }
        if (t == 1 || t == 3) {
            // a blast takes whole half hearts from the player, not hit points
            if (strength <= 0.0f) {
                continue;
            }
            assert(t == 1);   // no familiars take blast damage
            is_player_take_damage(g, 50.0f <= strength ? 2.0f : 1.0f, dmg_flags);
        } else if (t != 1000) {
            assert(!is_has_collectible(&g->player, 0x161));   // Ghost Bombs' split damage
            is_take_damage(g, e, strength, dmg_flags, 30, source);
        } else {
            assert(0);   // the effect variants' blast cases (bomb rocks, spike rocks)
        }
    }
    // the grid pass: every 2pi/n ray, n = ceil(radius * 8 / 40), samples 20 units at a
    // time, collects the first grid entity it meets per step (stopping at a rock) and the
    // centre, then destroys them in cell order, bridging a pit next to a destroyed one
    int hit[IS_GRID_MAX];
    int n_hit = 0;
    int center = is_grid_index(&g->room, pos);
    if (0 <= center) {
        hit[n_hit++] = center;
    }
    int rays = (int)ceilf((radius * 8.0f) / 40.0f);
    float ang = 0.0f, sn = 0.0f, cs = 1.0f;
    for (int i = 0; i < rays; i++) {
        V2 dir = v2(cs, sn);
        float walked = 0.0f;
        for (;;) {
            if (radius <= walked) {
                break;
            }
            walked = walked + 20.0f;
            if (radius <= walked) {
                walked = radius;
            }
            int idx = is_grid_index(&g->room, v2_add(pos, v2_mul(dir, walked)));
            if (idx < 0 || g->room.grid[idx].type == IS_GRID_NULL) {
                continue;
            }
            int dup = 0;
            for (int j = 0; j < n_hit; j++) {
                dup |= hit[j] == idx;
            }
            if (!dup) {
                hit[n_hit++] = idx;
            }
            if (g->room.grid[idx].type != IS_GRID_ROCKB) {
                continue;   // only a 2x2 rock blocks the ray
            }
            break;
        }
        if (i + 1 == rays) {
            break;
        }
        ang = ang + 6.2831855f / (float)rays;
        is_sincosf(ang, &sn, &cs);
    }
    // the game's set<int> is walked in ascending cell order
    for (int i = 0; i < n_hit; i++) {
        for (int j = i + 1; j < n_hit; j++) {
            if (hit[j] < hit[i]) {
                int tmp = hit[i];
                hit[i] = hit[j];
                hit[j] = tmp;
            }
        }
    }
    for (int i = 0; i < n_hit; i++) {
        V2 gp = is_grid_pos(&g->room, hit[i]);
        if (!is_check_line(&g->room, pos, gp, 2, 0, 0, 0)) {
            continue;
        }
        int coll = is_grid_collision(&g->room, hit[i]);
        int destroyed = is_room_destroy_grid(g, hit[i], 0);
        if (destroyed && coll == IS_GC_SOLID) {
            V2 dir = is_axis_unit(v2_sub(gp, pos));
            int bi = is_grid_index(&g->room, v2_add(gp, v2_mul(dir, 40.0f)));
            if (0 <= bi) {
                is_room_try_make_bridge(g, bi);
            }
        }
    }
}

// The two effects of a blast: 0x12 (the saved crater) then 1 (the explosion itself).
// Their scales and colours are visual; Room::SaveEffect and TrySpawnBrokenShovel (The
// Forgotten only) draw nothing
IS_FN void is_spawn_explosion(IsGame* g) {
    is_mt_u32(&g->mt);
    is_cosmetic_effect(g, 0x12);
    is_mt_u32(&g->mt);
    is_cosmetic_effect(g, 1);
}

// Game::BombExplosionEffects: the reach from the blast's damage (75, 90 or 105 times the
// radius multiplier), the damage itself, then the effects
IS_FN void is_bomb_explosion_effects(IsGame* g, V2 pos, float damage, uint64_t tear_flags,
        int source, float radius_mult, int line_check, int friendly) {
    float radius = 105.0f;
    if (damage < 105.0f) {
        radius = 85.0f < damage ? 90.0f : 75.0f;
    }
    is_bomb_damage(g, pos, damage, radius * radius_mult, line_check, source, tear_flags, 4,
        friendly);
    is_spawn_explosion(g);
    assert(tear_flags == 0);   // BombTearflagEffects is item-based
}

// Entity_Bomb::Init: the fuse (45 frames, longer for troll bombs), the blast damage and
// the arc state; the sprite plays "Pulse" unless it is a decoy or a troll bomb. The
// config's anm2 was already loaded by load_entity_config
IS_FN void is_bomb_init(IsGame* g, IsEnt* e) {
    IsBomb* b = &e->u.bomb;
    int v = e->variant;
    b->explosion_damage = 60.0f;
    b->countdown = 0x2d;
    if (v == 6 || v == 1 || v == 10) {
        b->explosion_damage = 110.0f;
    } else if (v == 2) {
        b->explosion_damage = 110.0f;
    } else if (v == 3 || v == 4) {
        b->countdown = 0x2d + (int)is_rng_int(&e->drop_rng, 0x1e);
    }
    e->grid_coll = IS_EGC_GROUND;
    b->c754 = 4;
    b->is_fetus = 0;
    b->c770 = 0;
    b->c774 = 0;
    b->c775 = 0;
    b->bounces = 0;
    b->arc_vel = 0;
    b->radius_mult = 1.0f;
    b->follow = -1;
    e->pos_offset = v2(0, 0);
    if (e->config >= 0) {
        is_sprite_load(&e->sprite, IS_TAB(IS_CONFIGS)[e->config].anm2);
    }
    if (v == 2) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
    } else if (v == 3 || v == 4) {
        is_sprite_play(&e->sprite, e->subtype == 1 ? IS_AN_BombReturn : IS_AN_Appear, 1);
    } else {
        is_sprite_play(&e->sprite, IS_AN_Pulse, 1);
    }
}

// Entity_Bomb::Update for the plain bomb: the animation, the fall arc (PositionOffset.Y
// with its bounce), the fuse, the blast, the velocity damping and the collision classes
IS_FN IS_NOINLINE void is_bomb_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsBomb* b = &e->u.bomb;
    int fc = is_frame_count(g, e);
    if (fc == 1) {
        assert(!(e->flags & 0x800000000000000ull));   // the cursed-bomb arc
    }
    // UpdatePitfallState only acts inside a pit (the pitfall state is not modelled)
    if (e->visible && !e->dead) {
        float y = e->pos_offset.y;
        float vy = b->arc_vel;
        if (y < 0.0f || vy < 0.0f) {
            y = y + vy;
            e->pos_offset.y = y;
            b->arc_vel = vy + 0.8f;
            if (-26.0f <= y) {
                e->grid_coll = y < -3.0f || b->is_fetus ? IS_EGC_NOPITS : IS_EGC_GROUND;
            } else {
                e->grid_coll = IS_EGC_WALLS;
            }
            if (0.0f <= y) {
                // the bomb lands: the dust poof is spawned and updated at once
                e->pos_offset.y = 0.0f;
                b->arc_vel = 0.0f;
                e->coll_damage = 0.0f;
                is_sound(g, 0x28, 2);
            }
        }
    }
    if (is_sprite_finished(&e->sprite, -1) && e->variant != 2) {
        is_sprite_play(&e->sprite, IS_AN_Pulse, 0);
    }
    assert(!b->is_fetus);   // Dr. Fetus's bombs
    assert(!(e->flags & 0x400000));   // the glitter bomb's pickup magnet
    is_entity_update(g, e);
    assert(!(e->spawner_type == 1 && (e->flags & 4)));   // Bobby bomb's target seeking
    assert(!(e->spawner_type == 1 && is_has_trinket(g, &g->player, 0x47)));
    e->vel = v2_mul(e->vel, 0.95f);
    if (v2_len_sq(e->vel) < 1.0f) {
        e->vel = v2_mul(e->vel, 0.5f);
    }
    if (e->dead) {
        // the blast played "Explode"; the bomb is removed when the animation ends
        if (is_sprite_finished(&e->sprite, -1) || e->variant == 2) {
            is_remove(e);
        }
    } else if (b->countdown < 1) {
        // the fuse ran out: the blast, then the death animation
        is_bomb_explosion_effects(g, e->pos, b->explosion_damage, b->flags, s, b->radius_mult,
            1, 0);
        assert(!is_has_collectible(&g->player, 0x161));   // Ghost Bombs
        assert(!(b->flags & 0x400000000ull));   // scatter bombs
        e->dead = 1;
        is_sprite_play(&e->sprite, IS_AN_Explode, 0);
        assert(!(e->flags & 0x800000000ull));   // the followed bomb's target marking
        assert(!(e->spawner_type == 1 && is_has_trinket(g, &g->player, 0x49)));
    } else {
        b->countdown = b->countdown - 1;
        assert(!(e->flags & 0x800000));   // Strange Attractor
        assert(!is_has_trinket(g, &g->player, 0x3f));
    }
    if (e->variant == 4) {
        V2 target = v2_add(g->ent[0].pos, v2_mul(g->ent[0].vel, 5.0f));
        V2 d = v2_sub(target, e->pos);
        if (v2_len_sq(d) < 72900.0f) {
            e->vel = v2_add(e->vel, v2_mul(v2_norm(d), 1.5f));
        }
        e->vel = v2_mul(e->vel, 0.8f);
        if (fc < 20) {
            e->friction *= 0.8f;
        }
    }
    if (0 < b->c754) {
        b->c754--;
    }
    if (0xf < fc && e->ent_coll == 1) {
        e->ent_coll = 4;
    }
    if (b->countdown < is_frame_count(g, e) && e->ent_coll == 0) {
        e->ent_coll = 4;
    }
    if (g->room.type == 0x10) {
        e->vel.y = e->vel.y + 0.9f;
    }
    assert(b->follow < 0);   // a bomb carried by another entity
    if (e->grid_coll == IS_EGC_NONE) {
        e->grid_coll = IS_EGC_GROUND;
    }
    if (!e->visible) {
        e->ent_coll = 0;
        e->grid_coll = 0;
        b->c754 = 4;
    }
    if (is_sprite_event(&e->sprite, IS_EV_DropSound)) {
        is_sound(g, 0x28, 4);
    }
}

// ---- Effects (gameplay Entity_Effect) ----

// Entity_Effect::IsPlayerCreep: the variants a charmed spawner's creeps become
IS_FN int is_player_creep(int variant) {
    switch (variant) {
    case 0x2d: case 0x36: case 0x2e: case 0x5c: case 0x25: case 0x2c:
    case 0x20: case 0x35: case 0x5a: case 0x4e: case 0x5d:
        return 1;
    default:
        return 0;
    }
}

// Entity_Effect::Init for the variants this slice models. The rest are visual and spawn
// through is_cosmetic_effect (their Init's draws come back from the 'I' record).
IS_FN void is_effect_init(IsGame* g, IsEnt* e) {
    IsEffect* f = &e->u.eff;
    e->max_hp = 0;
    const IsConfig* c = &IS_TAB(IS_CONFIGS)[e->config];
    if (c->anm2 >= 0) {
        is_sprite_load(&e->sprite, c->anm2);
        const IsAnm2* a = &IS_TAB(IS_ANM2)[c->anm2];
        if (a->default_anim >= 0) {
            is_sprite_play(&e->sprite,
                IS_TAB(IS_ANIMS)[a->first_anim + a->default_anim].name, 0);
        }
    }
    f->state = 0;
    f->timeout = -1;
    f->lifespan = 1;
    f->follow_offset = v2(0, 0);
    f->rotation = 0.0f;
    f->is_following = 0;
    f->scale = 1.0f;
    f->min_radius = 0.0f;
    f->max_radius = 0.0f;
    f->sprite_scale = v2(1, 1);
    e->grid_coll = IS_EGC_NONE;   // Entity_Effect's own load_entity_config
    e->ent_coll = 0;
    if ((uint32_t)(e->variant - 0x16) < 5 || e->variant == 0x20) {
        // the creeps: gone after 0x7d frames unless the spawner lengthens it (the mega
        // clotty does), and they reach the tail's Mass/ent_coll
        f->timeout = 0x7d;
        assert(e->variant == 0x16 || e->variant == 0x17 || e->variant == 0x18
            || e->variant == 0x19 || e->variant == 0x1a);  // 0x20 is the lost-contact creep
        assert(!is_has_trinket(g, &g->player, 0x6a));   // its creeps are 1.75x bigger
        is_hook(g, 'i', (int)(e - g->ent));            // MC_POST_EFFECT_INIT
        return;
    }
    if (e->variant == 0x3d || e->variant == 0x43) {
        // the roundy's wave: invisible, radius 20..95 over 0x14 frames (0x43: 45..320)
        e->visible = 0;
        f->timeout = e->variant == 0x3d ? 0x14 : 0x32;
        f->min_radius = e->variant == 0x3d ? 20.0f : 45.0f;
        f->max_radius = e->variant == 0x3d ? 95.0f : 320.0f;
        is_hook(g, 'i', (int)(e - g->ent));            // MC_POST_EFFECT_INIT
        return;
    }
    // the room's ambient dust (0x15), the Duke of Flies' fly (0x21), the gaper's blood
    // explosion (0x33) and the dark fire (0x42): Init sets nothing the sim reads past the
    // defaults (the 0x21's "White" animation is a stage-id sprite swap, the 0x15 sets
    // field_0x680, which nothing reads, and the 0x42's State/Timeout are drawn by its
    // first update; the 0x33's spawner passes SubType 1 for its player damage)
    assert(e->variant == 0x15 || e->variant == 0x21 || e->variant == 0x33
        || e->variant == 0x42);
    if (e->variant == 0x15 || e->variant == 0x21) {
        e->mass = 1.0f;
        e->ent_coll = 4;
    }
    is_hook(g, 'i', (int)(e - g->ent));                // MC_POST_EFFECT_INIT
}

// GetRenderPosition(v, true): the room position -> screen point of the 480x270 rig
// (WIDTH, HEIGHT, POINTSCALE 2 and DISPLAYPIXELSPERPOINT 1 measured from the running
// game), rounded to half pixels; the camera shake (Game+0x1f5dc8) stays 0 here because
// only a blast of strength 100 shakes it
IS_FN V2 is_effect_screen_pos(V2 v) {
    float f = 2.0f;   // POINTSCALE * DISPLAYPIXELSPERPOINT
    V2 p = v2((v.x - 60.0f) * 0.65f + (480.0f - 338.0f) * 0.5f,
        (270.0f - 182.0f) * 0.5f + (v.y - 140.0f) * 0.65f);
    p.x = is_floorf(p.x * f + 0.5f) / f;
    p.y = is_floorf(p.y * f + 0.5f) / f;
    return p;
}

// Image::GetTexel's alpha test: white (opaque) outside the sheet, else the texel's alpha
// bit. The creep sprites' cell sizes are 32, 48 and 96, all inside the 448x192 sheet.
IS_FN int is_effect_texel_alpha(int x, int y) {
    if ((uint32_t)x >= IS_EFFECT_SHEET_W || (uint32_t)y >= IS_EFFECT_SHEET_H) {
        return 1;
    }
    int k = x + y * IS_EFFECT_SHEET_W;
    return (IS_TAB(IS_EFFECT_ALPHA)[k >> 3] >> (k & 7)) & 1;
}

// ANM2::GetTexel's contact test of a creep: the query point (a player's screen position)
// against the current animation's layer rect, then the source texel it maps to. Creeps
// never scale, rotate or flip their sprite, so the rect is the frame's XPosition/XPosition
// offset by the pivot, and the sheet coords are the rect mapped onto the frame's crop.
IS_FN int is_effect_texel(const IsEnt* e, V2 q, V2 base) {
    const IsSprite* sp = &e->sprite;
    if (sp->file < 0 || sp->base.anim < 0) {
        return 0;
    }
    const IsAnm2* file = &IS_TAB(IS_ANM2)[sp->file];
    int a = sp->base.anim - file->first_anim;
    assert((uint32_t)a < IS_N_EFFECT_ANIMS);
    const IsEffectFrame* fr = &IS_TAB(IS_EFFECT_ANIMS)[a];
    float x0 = (base.x + fr->xpos) - fr->xpiv;
    float y0 = (base.y + fr->ypos) - fr->ypiv;
    float x1 = x0 + (float)fr->w;
    float y1 = y0 + (float)fr->h;
    if (!(x0 < q.x && q.x < x1 && y0 < q.y && q.y < y1)) {
        return 0;
    }
    float sx = is_map_to_range(q.x, x0, x1, (float)fr->crop_x, (float)(fr->crop_x + fr->w), 1);
    float sy = is_map_to_range(q.y, y0, y1, (float)fr->crop_y, (float)(fr->crop_y + fr->h), 1);
    return is_effect_texel_alpha((int)sx, (int)sy);
}

// The creeps' size classes: the pooled blood animations 1..6 (the game builds the name with
// snprintf from Random(6) + 1) in the order Small, Blood, Big, Biggest
IS_TABLE(int16_t, IS_EFFECT_BLOOD_ANIMS, [4][6], {
    {IS_AN_SmallBlood01, IS_AN_SmallBlood02, IS_AN_SmallBlood03, IS_AN_SmallBlood04,
        IS_AN_SmallBlood05, IS_AN_SmallBlood06},
    {IS_AN_Blood01, IS_AN_Blood02, IS_AN_Blood03, IS_AN_Blood04, IS_AN_Blood05,
        IS_AN_Blood06},
    {IS_AN_BigBlood01, IS_AN_BigBlood02, IS_AN_BigBlood03, IS_AN_BigBlood04,
        IS_AN_BigBlood05, IS_AN_BigBlood06},
    {IS_AN_BiggestBlood01, IS_AN_BiggestBlood02, IS_AN_BiggestBlood03,
        IS_AN_BiggestBlood04, IS_AN_BiggestBlood05, IS_AN_BiggestBlood06},
})

// A creep's first update: the spawner's SpriteScale picks the pooled blood sprite and the
// collision radius, the sprite scale becomes the entity's own, and the animation starts at
// the game frame
IS_FN void is_effect_creep_first(IsGame* g, IsEnt* e) {
    IsEffect* f = &e->u.eff;
    float sx = f->sprite_scale.x;
    f->state = 1;
    int row;
    if (sx < 0.99f) {
        row = 0;
    } else if (sx < 1.3f) {
        row = 1;
    } else if (2.1f <= sx) {
        row = 3;
    } else {
        row = 2;
    }
    int anim = IS_TAB(IS_EFFECT_BLOOD_ANIMS)[row][is_random_n(&g->mt, 6)];
    e->size = sx * 20.0f * f->scale;
    f->sprite_scale = v2(f->scale, f->scale);
    is_sprite_play(&e->sprite, anim, 0);
    is_sprite_set_frame(&e->sprite,
        g->frame % IS_TAB(IS_ANIMS)[e->sprite.base.anim].frame_num);
}

// FUN_00555f70: Velocity += v / Friction (a zero friction adds nothing)
IS_FN void is_effect_add_vel(IsEnt* e, V2 v) {
    if (e->friction != 0.0f) {
        e->vel = v2_add(e->vel, v2_div(v, e->friction));
    }
}

// The fly's burst (Entity_Effect::Update's case 0x21): the fly dies, leaves a blood poof
// 16 units above itself (spawned and updated at once) and stops its animation
IS_FN void is_effect_fly_burst(IsGame* g, IsEnt* e) {
    e->dead = 1;
    is_mt_u32(&g->mt);
    is_cosmetic_effect(g, 2);
    is_hook(g, 'U', 2);
    is_sprite_stop(&e->sprite);
}

// Entity_Effect::Update's case 0x15: the room's ambient dust. It drifts along its rotation
// while its burst counter lasts and re-bursts at random (with a smaller nudge), is shoved
// away from a player within 100 units, bounces off the pit it floats over, and dies when a
// moving player touches it or a dead tear lands on it
IS_FN void is_effect_dust_update(IsGame* g, IsEnt* e) {
    IsEffect* f = &e->u.eff;
    e->friction = e->friction * 0.8f;
    if (f->state <= 0) {
        if (is_random_n(&g->mt, 0x1e) == 0) {
            f->state = (int)is_random_n(&g->mt, 0x78) + 0xf;
        } else if (is_random_n(&g->mt, 5) == 0) {
            float k = is_random(&g->mt) * 0.5f;
            is_effect_add_vel(e, v2_mul(is_from_angle(f->rotation), k));
        }
    } else {
        float k = is_random(&g->mt) * 0.5f + 0.5f;
        is_effect_add_vel(e, v2_mul(is_from_angle(f->rotation), k));
        f->state--;
    }
    const IsEnt* pl = &g->ent[0];
    float distsq = v2_dist_sq(pl->pos, e->pos);
    if (distsq < 10000.0f && is_random_n(&g->mt, 3) == 0) {
        float k = 1.0f - distsq / 10000.0f;
        k = k + k;
        is_effect_add_vel(e, v2_mul(v2_norm(v2_sub(e->pos, pl->pos)), k));
        f->state = (int)is_random_n(&g->mt, 0x64) + 0x1e;
    }
    f->rotation = is_normalize_angle(is_random(&g->mt) * 50.0f + f->rotation - 25.0f);
    e->pos = is_clamped_position_margins(&g->room, e->pos, -2, -2, -2, -2);
    int cell = is_grid_index(&g->room, e->pos);
    if (is_grid_collision(&g->room, cell) != IS_GC_NONE) {
        // Room::GetGridEntity/GetGridPosition: the mote snaps to the cell edge it leans
        // over (gpos - pos picks the side) and loses nine tenths of that axis' speed; the
        // cell's own type decides whether it bounces back to its last TargetPosition
        // (pits do)
        const IsGrid* gp = cell >= 0 ? &g->room.grid[cell] : 0;
        V2 gpos = is_grid_pos(&g->room, is_grid_index(&g->room, e->pos));
        V2 delta = v2_sub(gpos, e->pos);
        if (fabsf(delta.x) > fabsf(delta.y)) {
            e->pos.x = delta.x > 0.0f ? gpos.x - 20.0f : 20.0f + gpos.x;
            e->vel.x = e->vel.x * 0.1f;
        } else {
            e->pos.y = delta.y > 0.0f ? gpos.y - 20.0f : 20.0f + gpos.y;
            e->vel.y = e->vel.y * 0.1f;
        }
        if (gp != 0 && gp->type == IS_GRID_PIT
                && is_grid_collision(&g->room, is_grid_index(&g->room, e->pos)) != IS_GC_NONE) {
            e->pos = e->target_pos;
            f->rotation = is_normalize_angle(is_random(&g->mt) * 360.0f);
            if (is_grid_collision(&g->room, is_grid_index(&g->room, e->pos)) == IS_GC_PIT) {
                e->pos = v2_add(e->pos, is_random_unit_vector(g));
            }
        }
    }
    e->target_pos = e->pos;
    if (e->dead) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 7);
        is_hook(g, 'U', 7);
        is_remove(e);
    }
    if (distsq < 100.0f && 1.0f < v2_len_sq(pl->vel) && !is_flying(pl)) {
        e->dead = 1;
    }
    int16_t q[IS_MAX_ENT];
    int nq = is_query_radius(g, e->pos, 1.0f, 4, q);   // tears
    for (int i = 0; i < nq && !e->dead; i++) {
        const IsEnt* o = &g->ent[q[i]];
        if (o->type == 2 && o->dead && v2_dist_sq(o->pos, e->pos) < 400.0f) {
            e->dead = 1;
        }
    }
}

// Entity_Effect::Update for the wave: an expanding ring of BombDamage rays (10 damage in a
// radius of 20, flags 4) with a cosmetic ground break each, every 5th Timeout value, and
// the 0x43 variant's rays limited to a window around the top of the ring
IS_FN IS_NOINLINE void is_effect_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsEffect* f = &e->u.eff;
    // Entity_Effect::Update's stopped-entity gate, then Entity::Update
    if (e->stop_timer != 0) {
        if (v2_is_zero(e->stop_pos)) {
            e->stop_pos = e->pos;
        }
        if (0 < e->stop_timer) {
            e->stop_timer--;
        }
        e->pos = e->stop_pos;
        e->vel = v2_mul(e->vel, 0.6f);
        uint64_t flags = e->flags;
        uint8_t dead = e->dead;
        e->flags = flags | 0x100000000ull;
        is_entity_update(g, e);
        e->flags = flags;
        if (e->dead == dead) {
            return;
        }
    }
    is_entity_update(g, e);
    if (e->parent >= 0 && f->is_following) {
        const IsEnt* p = &g->ent[e->parent];
        e->pos = v2_add(v2_add(p->pos, p->vel), f->follow_offset);
    }
    int timeout = f->timeout;
    if (e->variant == 0x3d || e->variant == 0x43) {
        int st = f->state;
        if (st < timeout) {
            f->state = timeout;
            st = timeout;
        }
        float r = is_map_to_range((float)timeout, (float)st, 0.0f, f->min_radius,
            f->max_radius, 1);
        float win = is_map_to_range((float)timeout * (float)timeout, (float)(st * st), 0.0f,
            1.5707964f, 0.15707964f, 1);
        if (timeout == (timeout / 5) * 5) {
            int n = (int)((r * 3.1415927f + r * 3.1415927f) / 30.0f);
            for (int i = 0; i < n; i++) {
                // the step is a double multiply (the game's cvtps2pd/mulsd)
                float ang = (float)(((double)((float)i / (float)n)) * 6.283185307179586);
                if (e->variant != 0x3d
                        && !(fabsf((float)((double)ang - 1.5707963267948966)) < win)) {
                    continue;
                }
                V2 dir = v2(is_cosf(ang), is_sinf(ang));
                float rad = is_random(&g->mt) * 15.0f + r;
                dir = v2_add(v2_mul(dir, rad), e->pos);
                int cell = is_grid_index(&g->room, dir);
                int gt = cell >= 0 ? g->room.grid[cell].type : IS_GRID_NULL;
                V2 clamped = is_clamped_position(&g->room, dir);
                if (dir.x == clamped.x && dir.y == clamped.y
                        && (gt == IS_GRID_NULL || (gt != IS_GRID_PIT && gt != IS_GRID_WALL))) {
                    (void)is_mt_u32(&g->mt);       // the ground break's InitSeed
                    is_cosmetic_effect(g, 0x3e);
                    is_bomb_damage(g, dir, 10.0f, 20.0f, 0, e->parent, 0, 4, 0);
                }
            }
            is_sound(g, 0x89, 2);
        }
        if (e->dead) {
            is_remove(e);
        }
        timeout = f->timeout;
    } else if (e->variant == 0x21) {
        // the Duke of Flies' fly (and the room's ambient ones): it drifts after the
        // nearest player, nudged by random bursts, pulled when the player is close, and
        // bursts when a tear, a knife or a fireplace touches it; a dead fly spirals down
        // its animation's Y offset and leaves a poof once that offset passes 16
        V2 d = v2_sub(g->ent[0].pos, e->pos);
        float len = v2_len(d);
        V2 dir = len == 0.0f ? v2_div(d, 0.01f) : v2_div(d, len);
        e->friction = e->friction * 0.98f;
        if (!e->dead) {
            if (is_random_n(&g->mt, 5) == 0) {
                if (e->parent < 0) {
                    is_effect_add_vel(e, v2_mul(dir, is_random(&g->mt) * 0.5f));
                } else {
                    const IsEnt* par = &g->ent[e->parent];
                    V2 pd = v2_sub(par->pos, e->pos);
                    pd = v2_resize(pd, v2_len(pd) - par->size);
                    V2 v = v2_mul(v2_norm(pd), is_random(&g->mt) * 0.5f);
                    is_effect_add_vel(e, v);
                }
            }
            if (is_frame(g, e, 5, e->index)) {
                // Random() first, then the unit vector (the caller's argument order)
                float k = is_random(&g->mt) * 0.9f;
                is_effect_add_vel(e, v2_mul(is_random_unit_vector(g), k));
            }
            if (len < 60.0f) {
                float k = (1.0f - (len * len) / 3600.0f) * -0.2f;
                is_effect_add_vel(e, v2_mul(dir, k));
            }
            int16_t q[IS_MAX_ENT];
            int burst = 0;
            int nq = is_query_radius(g, e->pos, 0.5f, 4, q);   // tears
            for (int i = 0; i < nq && !burst; i++) {
                burst = g->ent[q[i]].type == 2;
            }
            for (int i = 0; !burst && i < g->n_order; i++) {   // knives
                const IsEnt* o = &g->ent[g->order[i]];
                float reach = o->size * 1.5f;
                burst = o->type == 8 && v2_dist_sq(o->pos, e->pos) < reach * reach;
            }
            for (int i = 0; !burst && i < g->n_order; i++) {   // fireplaces
                const IsEnt* o = &g->ent[g->order[i]];
                float reach = o->size + 2.0f;
                burst = o->type == 0x21 && v2_dist_sq(o->pos, e->pos) < reach * reach;
            }
            if (burst) {
                is_effect_fly_burst(g, e);
            }
        } else {
            // dead: the layer's Y offset is the shrink's clock (0.25 a frame up to 16)
            // and the flight drifts along a spiral that winds up with it
            if (f->layer_off <= 16.0f) {
                f->layer_off = f->layer_off + 0.25f;
                float sign = (float)(e->index & 1) * 2.0f - 1.0f;
                V2 v = is_from_angle((float)g->frame * 15.0f * sign);
                v = v2_mul(v, fabsf(f->layer_off) * 0.0625f);
                e->pos = v2_add(e->pos, v2_mul(v, 3.0f));
                e->friction = e->friction * 0.8f;
            } else {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 7);
                is_hook(g, 'U', 7);
                is_remove(e);       // Entity::Kill: the fly is already dead
            }
        }
        e->flip_x = e->pos.x - e->target_pos.x < 0.0f;
        e->pos = is_clamped_position_margins(&g->room, e->pos, 2, 2, 2, 2);
        e->target_pos = e->pos;
        timeout = f->timeout;
    } else if (e->variant == 0x15) {
        is_effect_dust_update(g, e);
        timeout = f->timeout;
    } else if (e->variant == 0x33) {
        // the gaper's blood explosion: alive it hits the vulnerable enemies in its radius
        // (its CollisionDamage, 0 for this config, with damage flags 2); dead it removes
        // itself but still runs that pass, and SubType 1 (the gaper's own spawn) damages
        // the player for one heart within its Size + the player's + 10
        if (e->dead) {
            is_remove(e);
        }
        int16_t q[IS_MAX_ENT];
        int nq = is_query_radius(g, e->pos, e->size, 8, q);    // enemies
        for (int i = 0; i < nq; i++) {
            IsEnt* o = &g->ent[q[i]];
            if (is_vulnerable_enemy(o)) {
                (void)is_take_damage(g, o, e->coll_damage, 2, 0x1e, s);
            }
        }
        if (e->subtype == 1) {
            const IsEnt* pl = &g->ent[0];
            float reach = e->size + pl->size + 10.0f;
            if (v2_dist_sq(pl->pos, e->pos) < reach * reach) {
                (void)is_player_take_damage(g, 1.0f, 2);
            }
        }
        timeout = f->timeout;
    } else if (e->variant == 0x42) {
        // the dark fire's ember (the Crispy, a burning fireplace): its drift and its
        // sprite frame run on the Timeout/State pair its first update draws, the frame
        // walking the animation by Timeout/State
        if (f->state == 0) {
            int r = (int)is_random_n(&g->mt, 0x1e);
            f->timeout = r + 1;
            f->state = r + 2;
        }
        float ry = is_random(&g->mt);
        float rx = is_random(&g->mt);
        e->vel.x = e->vel.x + (rx * 0.4f - 0.2f);
        e->vel.y = e->vel.y + (ry * 0.1f - 0.05f);
        e->vel.x = e->vel.x * 0.98f;
        e->vel.y = e->vel.y * 0.97f;
        int frames = e->sprite.base.anim < 0 ? 0
            : IS_TAB(IS_ANIMS)[e->sprite.base.anim].frame_num;
        is_sprite_set_frame(&e->sprite, (int)((float)frames
            * ((float)f->timeout / (float)f->state)));
        if (e->dead) {
            is_remove(e);
        }
        timeout = f->timeout;
    } else {
        // the creeps: 0x16..0x1a
        assert((uint32_t)(e->variant - 0x16) < 5);
        if (f->state == 0) {
            is_effect_creep_first(g, e);
        }
        if (e->dead) {
            // a dead creep shrinks away, its scale 0.98 per update, then is removed
            f->sprite_scale = v2_mul(f->sprite_scale, 0.98f);
            f->state++;
            if (0x28 < f->state) {
                is_remove(e);
            }
        } else if (e->variant <= 0x18) {
            const IsEnt* pl = &g->ent[0];
            V2 d = v2_sub(pl->pos, e->pos);
            float reach = e->size * f->sprite_scale.x + pl->size;
            if (v2_len(d) < reach) {
                V2 q = is_effect_screen_pos(pl->pos);
                if (is_effect_texel(e, q, is_effect_screen_pos(e->pos))) {
                    if (pl->dead || pl->ent_coll == 0 || pl->grid_coll != IS_EGC_GROUND
                            || is_has_trinket(g, &g->player, 0xe)) {
                        return;   // a whole Update return: the tail is skipped
                    }
                    if (v2_len(d) < reach) {
                        is_player_take_damage(g, 1.0f, 0x10);
                    }
                }
            }
        } else {
            // the slowing creeps: Entity::AddSlowing with a -1 count sets the two-frame
            // slow and flag 0x80, and the factor the player's friction takes the root of
            if (e->variant != 0x19 && e->variant != 0x1a) {
                assert(e->variant == 0x38);
            }
            if (f->timeout == 0 && e->parent < 0) {
                f->timeout = (int)is_random_n(&g->mt, 0x1e);
            }
            const IsEnt* pl = &g->ent[0];
            if (!pl->dead && pl->ent_coll != 0 && pl->grid_coll == IS_EGC_GROUND
                    && !is_has_trinket(g, &g->player, 0xe)) {
                V2 d = v2_sub(pl->pos, e->pos);
                if (v2_len(d) < e->size * f->sprite_scale.x + pl->size) {
                    V2 q = is_effect_screen_pos(pl->pos);
                    if (is_effect_texel(e, q, is_effect_screen_pos(e->pos))) {
                        if (!(g->ent[0].flags & 1)) {
                            g->ent[0].status[4] = 2;
                            g->ent[0].flags |= 0x80;
                        }
                        g->ent[0].slow_speed = e->variant == 0x38 ? 0.8f : 0.9f;
                    }
                }
            }
        }
        // they only survive while the room still has enemies and is not cleared yet
        if (!(e->flags & 0x20000000) && (is_desc(g, g->room_index)->flags & 1)
                && g->room_enemies + g->room_enemies_new < 1) {
            e->dead = 1;
        }
    }
    timeout = f->timeout;
    if (0 < timeout) {
        f->timeout = timeout - 1;
        if (timeout - 1 == 0) {
            e->dead = 1;
        }
    }
    e->stop_pos = e->pos;
}

// ---- NPC AI ----

IS_FN void is_npc_update(IsGame* g, int s);  // a moter's flies are updated at once

// Entity_NPC::ai_eternalfly: the corn-poop fly orbits its target until it disappears.
IS_FN void is_ai_eternalfly(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        e->flags |= 1;
        e->ent_coll = 2;
        e->grid_coll = 0;
        e->invincible = 1;
        n->state = 4;
        n->state_frame = is_random_n(&g->mt, 10);
        e->target_pos = e->pos;
        e->flags &= ~4ull;
    }
    is_sprite_play(&e->sprite, IS_AN_Fly, 0);
    int dead = 0, parent_type = -1;
    if (e->parent < 0) {
        int cell = is_grid_index(&g->room, e->target_pos);
        if (cell >= 0) {
            const IsGrid* grid = &g->room.grid[cell];
            dead = grid->type != IS_GRID_POOP || grid->coll == 0;
        }
    } else {
        IsEnt* parent = &g->ent[e->parent];
        e->target_pos = parent->pos;
        parent_type = parent->type;
        dead = parent->dead;
    }
    if (dead) {
        e->grid_coll = 3;
        is_npc_morph(g, s, 0x12, 0, 0, -1);
        e->invincible = 0;
        e->flags &= ~1ull;
        e->ent_coll = 4;
        return;
    }
    int wide = e->parent < 0 || parent_type == 0x5a;
    float rate = wide ? 0.02f : 0.04f;
    float angle = (float)((double)((float)g->frame * rate) * 3.141592653589793
        + (double)n->state_frame * 3.141592653589793 / 10.0);
    if (!(n->state_frame & 1)) {
        angle = -angle;
    }
    float sn, cs;
    is_sincosf(angle, &sn, &cs);
    int max = e->parent >= 0 && parent_type == 0x5a ? 30 : 90;
    int age = is_frame_count(g, e);
    float scale = (float)(age < max ? age : max) / (float)max;
    V2 orbit = v2((cs * (wide ? 60.0f : 25.0f)) * scale,
        (sn * (wide ? 50.0f : 20.0f)) * scale);
    float speed = parent_type == 0x66 ? 1.0f : 0.5f;
    e->pos = v2_add(e->pos, v2_mul(v2_sub(v2_add(e->target_pos, orbit), e->pos), speed));
    e->friction *= 0.9f;
}

// Entity_NPC::ai_fly for the black fly (13), the pooter (14), the attack fly (18), the
// sucker (61), the moter (80), the level-2 fly (214) and the full fly (249), without
// Skatole or Guppy's player form and not one of ???'s flies
IS_FN IS_NOINLINE void is_ai_fly(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    if (n->state == 0) {
        e->grid_coll = IS_EGC_WALLS;
        n->v2 = v2(0, 0);
        n->state = 3;
    }
    // Skatole (collectible 9) turns the flies friendly and gives them another steering;
    // Guppy's player form turns 13/18/214/249 into blue flies
    assert(t == 13 || t == 14 || t == 18 || t == 61 || t == 80 || t == 214 || t == 249);
    if (e->dead) {
        if (t == 61) {
            // the sucker bursts into a ring of homing shots, the spit into one boss shot
            if (e->variant == 0) {
                int16_t out[IS_MAX_SHOTS];
                IsParams q = is_params(g);
                is_fire_projectiles(g, s, e->pos, v2(8, 0), 6, &q, out);
            } else if (e->variant == 1) {
                assert(0);  // the spit's boss projectile: with the explosion work
            }
        } else if (t == 80 && -20.0f < e->hp) {
            // the moter splits into two attack flies thrown to either side
            V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
            float len = v2_len(d);
            V2 dir;
            if (len <= 0.0f) {
                dir = v2_mul(is_random_unit_vector(g), 10.0f);
            } else {
                dir = v2_mul(v2_div(d, len), 10.0f);
                float x = -dir.y;
                dir.y = dir.x;
                dir.x = x;
            }
            uint32_t seed = is_mt_u32(&g->mt);
            int a = is_spawn(g, 0x12, 0, 0, v2_add(e->pos, dir), dir, s, seed);
            seed = is_mt_u32(&g->mt);
            int b = is_spawn(g, 0x12, 0, 0, v2_sub(e->pos, dir), v2_sub(v2(0, 0), dir), s, seed);
            g->ent[a].flags &= ~4ull;
            g->ent[b].flags &= ~4ull;
            is_npc_update(g, a);
            is_npc_update(g, b);
        }
    }
    if (t != 14 && t != 214 && t != 249) {
        is_sprite_play(&e->sprite, IS_AN_Fly, 0);
        if (t == 61) {
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        }
    } else if (t == 14) {
        if (n->state < 5) {
            is_sprite_play(&e->sprite, IS_AN_Fly, 0);
        } else if (n->state == 8 && is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
        }
    } else {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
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
            e->flip_x = g->ent[is_player_target(g, e)].pos.x - e->pos.x < 0.0f;
        }
        if (0 < n->projectile_cooldown) {
            e->friction = e->friction * 0.8f;
            n->v1 = v2_mul(n->v1, 0.7f);
        }
    }
    if (is_frame(g, e, 3, 0)) {
        if ((t == 80 || t == 18 || t == 214 || t == 249) && e->parent >= 0) {
            // a fly of a hive or a mulligan circles its parent
            V2 d = v2_sub(g->ent[e->parent].pos, e->pos);
            float len = v2_len(d);
            if (len < 260.0f) {
                float k = len - (is_sinf((float)g->frame * 0.02f) * 5.0f + 65.0f);
                if (-5.0f < k) {
                    if (5.0f <= k) {
                        k = 5.0f;
                    }
                } else {
                    k = -5.0f;
                }
                e->vel = v2_add(e->vel, v2_div(v2_div(v2_mul(v2_mul(d, k), 0.5f), len),
                    e->friction));
                float f = e->friction;
                float sw = (d.x * 0.2f) / (fabsf(-k) + 2.0f) / f;
                e->vel.y = sw / f + e->vel.y;
                e->vel.x = e->vel.x - (((d.y * 0.2f) / (fabsf(-k) + 2.0f) / f) / f);
            }
        }
        if (t == 61 || t == 18 || t == 80 || t == 214 || t == 249) {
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
        float stop = 30.0f;
        if (t == 80 || t == 18 || t == 214 || t == 249) {
            stop = 25.0f;
        }
        if (t == 61) {
            stop = 15.0f;
        }
        if (n->sprite_scale > 1.1f) {
            stop = 15.0f;
        }
        V2 d = v2_sub(e->target_pos, e->pos);
        if (t == 214) {
            d = v2_add(d, v2(-d.y, d.x));
        } else if (t == 249) {
            d = v2_add(d, v2(d.y, -d.x));
        }
        d.y = d.y * 0.5f;
        float len = v2_len(d);
        if (0.0f < len) {
            d = v2_div(d, len);
        }
        if (e->x54c) {
            e->friction = e->friction * 0.9f;
        }
        if (!(t == 61 || t == 18 || t == 80 || t == 214 || t == 249)) {
            n->v1 = v2_mul(n->v1, 0.7f);
        }
        if (stop < len) {
            float k = (len - stop) * 0.08f;
            if (1.2f <= k) {
                k = 1.2f;
            }
            if (t == 214 || t == 249) {
                k = k + k;
            }
            e->vel = v2_add(e->vel, v2_div(v2_mul(d, k), e->friction));
        }
    }
    if (t == 214 || t == 249) {
        // after a wall hit the fly is nudged away from it for a few frames
        if (e->grid_hit && is_random_n(&g->mt, 3) == 0) {
            n->v2 = v2_resize(e->grid_normal, is_random(&g->mt) * -1.5f - 2.0f);
        }
        if (v2_len_sq(n->v2) <= 1.0f) {
            n->v2 = v2(0, 0);
        } else {
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(n->v2, e->friction));
            }
            n->v2 = v2_mul(n->v2, 0.9f);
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
    if (t == 249 && e->dead) {
        // the full fly bursts into a ring of fourteen shots
        int16_t out[IS_MAX_SHOTS];
        IsParams q = is_params(g);
        is_fire_projectiles(g, s, e->pos, v2(8, 6), 9, &q, out);
    }
    if (t == 61 && e->variant == 2 && e->dead) {
        // the soul sucker dissolves (effect 110, updated at once)
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x6e);
        is_hook(g, 'U', 0x6e);
    }
}

// Entity_NPC::ai_horf for the horf (12) and the psychic horf (248), which fires bigger
// projectiles that vanish into a burst of shards
IS_FN void is_ai_horf(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    e->friction = e->friction * 0.7f;
    IsParams q = is_params(g);
    q.flags = e->type == 248 ? 1 : 0;  // the psychic horf's shots home in
    if (is_try_shoot(g, s, 200.0f, 4, 7, 0, 0, &q)) {
        is_sprite_play(&e->sprite, IS_AN_Attack, 1);
    }
    if (e->u.npc.projectile_delay == 0) {
        is_sound(g, 0x92, 2);
    }
    // the firing animation holds until it finishes, then the horf shakes again
    if (is_sprite_finished(&e->sprite, -1)) {
        is_sprite_play(&e->sprite, IS_AN_Shake, 0);
    }
}

// Entity_NPC::ai_dip for the dip (217): it sits still, then hops off in a random
// direction, drifting to a stop; it leaves splats and squelches when hurt
IS_FN void is_ai_dip(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    uint32_t st = n->state;
    if (st == 0) {
        n->state = 3;
        return;
    }
    if (st == 3) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        if (is_random_n(&g->mt, 10) == 0) {
            n->state = 4;
            assert(!(e->flags & 0x1000800));  // fleeing
            float f = is_random(&g->mt);
            V2 v = v2_mul(is_random_unit_vector(g), f * 5.0f + 5.0f);
            if (e->variant == 1) {
                v = v2_mul(v, 2.0f);
            }
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v, e->friction));
            }
        }
        e->friction = e->friction * 0.8f;
    } else if (st == 4) {
        is_sprite_play(&e->sprite, IS_AN_Move, 0);
        e->friction = e->friction * 0.95f;
        if (v2_len_sq(e->vel) < 1.0f) {
            n->state = 3;
        }
    }
    e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
    int r = is_random_n(&g->mt, 10);
    if (r == 0) {
        float f = is_random(&g->mt);
        is_make_splat(g, e->pos, f * 0.5f + 0.2f);
    }
    if (0.0f < e->damage_taken && is_random_n(&g->mt, 2) == 0) {
        is_sound(g, 0x3c, 0xf);  // the squish, at 0.8 pitch
    }
}

IS_TABLE(int8_t, IS_L_ROOM_TILES, [4][8], {
    {14, 1, 26, 7, 1, 8, 26, 14}, {1, 1, 13, 7, 1, 8, 26, 14},
    {1, 1, 26, 7, 14, 8, 26, 14}, {1, 1, 26, 7, 1, 8, 13, 14},
})

// Room::GetClampedPosition, including the missing quadrant of L-shaped rooms.
IS_FN V2 is_clamped_position_margins(const IsRoom* r, V2 p, float l, float t, float rr, float b) {
    V2 q = p;
    q.x = q.x < r->left + l ? r->left + l : q.x > r->right - rr ? r->right - rr : q.x;
    q.y = q.y < r->top + t ? r->top + t : q.y > r->bottom - b ? r->bottom - b : q.y;
    if ((uint32_t)(r->shape - 9) < 4) {
        const int8_t* a = IS_TAB(IS_L_ROOM_TILES)[r->shape - 9];
        V2 p0 = is_grid_pos(r, a[0] + a[1] * r->w);
        V2 p1 = is_grid_pos(r, a[2] + a[3] * r->w);
        V2 p2 = is_grid_pos(r, a[4] + a[5] * r->w);
        V2 p3 = is_grid_pos(r, a[6] + a[7] * r->w);
        float left0 = p0.x - 20.0f + l, right0 = p1.x + 20.0f - rr;
        float bottom0 = p1.y + 20.0f - b;
        float left1 = p2.x - 20.0f + l, top1 = p2.y - 20.0f + t;
        float right1 = p3.x + 20.0f - rr;
        if (right1 - left1 <= right0 - left0) {
            top1 = bottom0;
        }
        float edge = r->shape == 9 ? left0 : r->shape == 10 ? right0
            : r->shape == 11 ? left1 : right1;
        int inside_x = (r->shape == 9 || r->shape == 11) ? q.x < edge : q.x > edge;
        int inside_y = r->shape < 11 ? q.y < top1 : q.y > top1;
        if (inside_x && inside_y) {
            float dx = fabsf(q.x - edge), dy = fabsf(q.y - top1);
            if (dx < dy) {
                q.x = edge;
            } else {
                q.y = top1;
            }
        }
    }
    return q;
}

// Entity_NPC::ai_maw for the maw (26) and the red maw (variant 1, whose death bursts into
// a ring of shots); variant 2 is a red maw that keeps an eternalfly child, not ported
IS_FN void is_ai_maw(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        assert(e->variant != 2);  // spawns an eternalfly (type 96): not ported
        return;
    }
    e->pos = is_clamped_position_margins(&g->room, e->pos, 0.0f, 30.0f, 0.0f, 10.0f);
    if (is_random_n(&g->mt, 10) == 0) {
        float f = is_random(&g->mt);
        is_make_splat(g, e->pos, f * 0.5f + 0.4f);
    }
    V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
    int shot = 0;
    if (e->variant != 1) {
        IsParams q = is_params(g);
        q.scale = e->variant == 2 ? 1.5f : 1.0f;
        q.flags = e->variant == 2 ? 1 : 0;
        if (is_try_shoot(g, s, 200.0f, 4, 7, 0, 0, &q)) {
            is_sprite_play(&e->sprite, IS_AN_Shoot, 1);
            e->flip_x = d.x < 0.0f;
            shot = 1;
        }
    } else {
        is_random(&g->mt);  // the unused circle angle
    }
    if (!shot) {
        if (n->projectile_delay == 0) {
            is_sound(g, 0x92, 2);
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        }
        if (is_sprite_playing(&e->sprite, IS_AN_Idle)) {
            // it drifts toward the player while it idles
            float k = 0.13f / v2_len(d);
            if (e->variant == 1) {
                k = k * 3.0f;
            }
            e->vel = v2_add(e->vel, v2_div(v2_mul(d, k), e->friction));
        }
    }
    e->friction = e->friction * 0.93f;
    if (e->dead && e->variant == 1) {
        int16_t out[IS_MAX_SHOTS];
        IsParams q = is_params(g);
        is_fire_projectiles(g, s, e->pos, v2(8, 0), 6, &q, out);
        is_sound(g, 0x92, 2);
    }
}

// Entity_NPC::ai_squirt for the squirt (220): it winds up (the horizontal squirt leaves a
// trail of its own effects), slides at the player and dies into two dips
IS_FN IS_NOINLINE void is_ai_squirt(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 3;
        return;
    }
    if (e->dead) {
        assert(e->variant == 0);  // variant 1 spawns hoppies (type 15): not ported
        uint32_t seed = is_mt_u32(&g->mt);
        is_spawn(g, 0xd9, 0, 0, v2_add(e->pos, v2(10, 0)), v2(0, 0), s, seed);
        seed = is_mt_u32(&g->mt);
        is_spawn(g, 0xd9, 0, 0, v2_add(e->pos, v2(-10, 0)), v2(0, 0), s, seed);
        return;
    }
    e->friction = e->friction * 0.95f;
    if (n->state == 3) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        if (is_random_n(&g->mt, 5) == 0 && is_frame(g, e, 5, e->index)) {
            assert(!(e->flags & 0x1000800));  // fleeing
            if (!(e->flags & 0x200)) {
                n->state = 8;
                n->i1 = 0;
            } else {
                n->state_frame = 0;
                n->state = 4;
                n->i1 = 0;
                e->vel = is_random_unit_vector(g);
            }
        }
        e->friction = e->friction * 0.7f;
    } else if (n->state == 4) {
        is_sprite_play(&e->sprite, IS_AN_Slide, 0);
        int sf = n->state_frame;
        n->state_frame = sf + 1;
        if (sf < 0xf) {
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2_resize(e->vel, 0.5f), e->friction));
            }
        } else if (1.0f <= v2_len_sq(e->vel)) {
            if (v2_len_sq(e->vel) < 9.0f) {
                e->friction = e->friction * 0.8f;
            }
        } else {
            n->state = 3;
        }
        int i1 = n->i1;
        if (e->grid_hit) {
            i1++;
            n->i1 = i1;
        }
        if (4 < i1) {
            e->friction = e->friction * 0.6f;
        }
    } else if (n->state == 8) {
        is_sprite_play(&e->sprite, IS_AN_Attack01, 0);
        if (is_sprite_event(&e->sprite, IS_EV_Slide)) {
            V2 d = v2_norm(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos));
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2_mul(d, 20.0f), e->friction));
            }
            is_sound(g, 0x39, 100);
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state_frame = 0;
            n->state = 4;
        }
    }
    int r = is_random_n(&g->mt, 10);
    if (r == 0) {
        float f = is_random(&g->mt);
        is_make_splat(g, e->pos, f * 0.5f + 0.2f);
    }
    e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
    if (e->variant == 1 && is_frame(g, e, 3, 0) && (n->state == 4
            || (n->state == 8 && is_sprite_event_seen(&e->sprite, IS_EV_Slide)))) {
        // the squirt's own slowing trail: it follows the squirt, 60 frames, updated at once
        uint32_t seed = is_mt_u32(&g->mt);
        int c = is_spawn(g, 1000, 0x1a, 0, e->pos, v2(0, 0), s, seed);
        IsEffect* cf = &g->ent[c].u.eff;
        g->ent[c].parent = s;
        cf->sprite_scale = v2(1, 1);      // Vector2::One * 1.0
        cf->timeout = 0x3c;
        cf->lifespan = 0x3c;
        is_effect_update(g, c);
        is_hook(g, 'E', c);
    }
}

// Entity_NPC::ai_dart_fly for the dart fly (256): it spirals in on where the player is
// heading, and flies off at a fixed speed
IS_FN void is_ai_dart_fly(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state_frame = 0;
        n->state = 4;
        float f = is_random(&g->mt);
        n->v1.x = (float)((double)(f + f) * 3.141592653589793);
        return;
    }
    if (n->state == 4) {
        // the spiral angle turns in double, rounded back to float
        float a = (float)((double)n->v1.x + 0.18849556670552814);
        if (6.283185307179586 <= (double)a) {
            a = (float)((double)a - 6.283185307179586);
        }
        n->v1.x = a;
        V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
        float len = v2_len(d);
        V2 lead = v2_mul(v2_mul(v2_mul(g->ent[is_player_target(g, e)].vel, 2.0f), len), 0.25f);
        V2 v = v2_mul(v2_mul(v2_norm(v2_add(d, lead)), 15.0f), 0.9f);
        float x = v.x, y = v.y;
        v.x = is_cosf(a * 0.5f) * 10.0f + x;
        v.y = is_sinf(a) * 10.0f + y;
        e->vel = v2_add(e->vel, v2_mul(v2_mul(v2_mul(v, 0.75f), 0.9f), 0.033333335f));
        if (8.0f < v2_len(e->vel)) {
            e->vel = v2_resize(e->vel, 8.0f);
        }
        e->friction = e->friction * 0.95f;
    }
    is_sprite_play(&e->sprite, IS_AN_Fly, 0);
    e->flip_x = 0.0f < e->vel.x;
}

IS_FN int is_fire_boss_projectiles(IsGame* g, int npc, int n, V2 target, float speed,
        const IsParams* q);
IS_FN int is_alive_enemy_count(const IsGame* g, const IsEnt* e);

// EntityList::QueryType for one type (and variant, -1 any): the game's per-type list, in
// spawn order
IS_FN int is_query_type(const IsGame* g, int type, int variant, int16_t* out) {
    int n = 0;
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (e->type == type && (variant < 0 || e->variant == variant)) {
            out[n++] = (int16_t)g->order[k];
        }
    }
    return n;
}

// ProjectVector(a, b): a projected on b
IS_FN V2 is_project_vector(V2 a, V2 b) {
    return v2_mul(b, v2_dot(a, b));
}

// Camera::IsPosVisible: the camera of a one-screen room shows the whole room
IS_FN int is_pos_visible(const IsGame* g, V2 p) {
    (void)p;
    assert(g->room.shape == 1);   // larger rooms scroll: the camera's rectangle is unported
    return 1;
}

// Entity_NPC::ai_round_worm for the round worm (244), the night crawler (255), the roundy
// (276) and the ulcer (289): it burrows, surfaces at a random spot near the player and
// shoots while it digs out
IS_FN IS_NOINLINE void is_ai_round_worm(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->dead) {
        e->vel = v2(0, 0);
        return;
    }
    uint32_t st = n->state;
    int16_t out[IS_MAX_SHOTS];
    if (st == 0) {
        n->state = 6;
        e->target_pos = e->pos;
        // swap_ground_sprites only swaps the spritesheets (visual)
        return;   // the velocity/friction tail below is the game's else: not for state 0
    }
    if (st == 6) {
        is_sprite_play(&e->sprite, IS_AN_DigIn, 0);
        if (is_sprite_finished(&e->sprite, -1)) {
            if (!is_mortal_damage(e)) {
                n->state = 4;
                e->target_pos = v2(0, 0);
                e->ent_coll = 0;
                e->visible = 0;
            } else {
                n->state = 8;
                n->i1 = 0;
            }
        }
    } else if (st == 4) {
        // a random spot around the room's centre, kept only if it is near the player
        const IsRoom* r = &g->room;
        V2 center = v2((r->left + r->right) * 0.5f, (r->top + r->bottom) * 0.5f);
        float f = is_random(&g->mt);
        float rad = f * 250.0f + 60.0f;
        V2 p = v2_add(center, v2_mul(is_random_unit_vector(g), rad));
        p = is_clamped_position_margins(r, p, 20.0f, 20.0f, 20.0f, 20.0f);
        p = is_find_free_pickup_spawn(g, p, 0.0f, 1);
        V2 d = v2_sub(p, g->ent[0].pos);
        float l2 = v2_len_sq(d);
        if (is_random_n(&g->mt, 2) == 0 && 10000.0f < l2 && l2 < 1000000.0f) {
            e->target_pos = p;
            e->pos = p;
        }
        if (!v2_is_zero(e->target_pos)) {
            n->state = 8;
            n->i1 = 0;
            e->visible = 1;
        }
    } else if (st == 8) {
        is_sprite_play(&e->sprite, IS_AN_DigOut, 0);
        e->ent_coll = 4;
        if (e->variant == 1) {
            // the tube worm sprays a fan of shots led at the player's velocity
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                n->i1 = 10;
                is_sound(g, 0x13e, 2);
            }
            if (0 < n->i1) {
                n->i1--;
                int pt = is_player_target(g, e);
                const IsEnt* pl = &g->ent[pt];
                V2 jitter = v2_mul(v2_mul(is_random_unit_vector(g), is_random(&g->mt)),
                    30.0f);
                float dist = v2_dist(pl->pos, e->pos);
                V2 aim = v2_add(pl->pos, v2_mul(v2_mul(pl->vel, 0.2f), dist));
                aim = is_clamped_position_margins(&g->room, aim, 4.0f, 4.0f, 4.0f, 4.0f);
                V2 vel = v2_mul(v2_sub(v2_add(aim, jitter), e->pos), 0.025f);
                IsParams q = is_params(g);
                q.height_mod = is_random(&g->mt) * 25.0f;
                q.falling_accel_mod = 3.0f;
                q.falling_speed_mod = is_random(&g->mt) * 8.0f - 56.0f;
                q.scale = is_random(&g->mt) + 0.5f;
                is_fire_projectiles(g, s, e->pos, vel, 0, &q, out);
                if (n->i1 == (n->i1 / 6) * 6) {
                    float vy = is_random(&g->mt) * -2.0f;
                    is_mt_u32(&g->mt);
                    is_cosmetic_effect(g, 2);   // the spray's blood poof
                    (void)is_random(&g->mt);    // its sprite rotation
                    (void)is_random(&g->mt);    // its scale
                    (void)vy;
                }
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 6;
            }
        } else {
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                V2 aim = v2_add(g->ent[is_player_target(g, e)].pos,
                    v2_mul(g->ent[is_player_target(g, e)].vel, 10.0f));
                aim = is_clamped_position_margins(&g->room, aim, 20.0f, 20.0f, 20.0f, 20.0f);
                if (is_check_line(&g->room, e->pos, aim, 3, 0, 0, 0)
                        && !(e->flags & 0x1000800) && !(e->flags & 0x200)) {
                    V2 d = v2_sub(aim, e->pos);
                    is_sound(g, 0x13e, 2);
                    if (e->type == 0xff) {
                        // the night crawler's ring of shots
                        IsParams q = is_params(g);
                        q.flags = 0x800;
                        q.target = e->pos;
                        is_fire_projectiles(g, s, e->pos, v2(10, 5), 6, &q, out);
                    } else if (e->type == 0x114) {
                        // the roundy's lone arcing shot
                        IsParams q = is_params(g);
                        int sp = is_fire_boss_projectiles(g, s, 1,
                            g->ent[is_player_target(g, e)].pos, 10.0f, &q);
                        IsEnt* pj = &g->ent[sp];
                        pj->u.proj.falling_accel = pj->u.proj.falling_accel - 0.3f;
                        pj->u.proj.falling_speed = pj->u.proj.falling_speed * 0.7f - 13.0f;
                        pj->u.proj.flags |= 2;
                        V2 pv = v2(pj->vel.x, pj->vel.y);
                        pj->u.proj.height = pj->u.proj.height - 20.0f;
                        pj->u.proj.scale = 1.6f;   // 0x3fcccccd, then the colour tint
                        pj->vel = v2_mul(pv, 0.55f);
                    } else if (e->type == 0x121) {
                        if (is_pos_visible(g, e->pos)) {
                            if (is_alive_enemy_count(g, e) < 7) {
                                if (is_random_n(&g->mt, 100) < 0x4b) {
                                    uint32_t seed = is_mt_u32(&g->mt);
                                    int sp = is_spawn(g, 0x100, 0, 0, e->pos, v2(0, 0), s, seed);
                                    g->ent[sp].flags &= ~4ull;   // it can appear at once
                                }
                            } else {
                                IsParams q = is_params(g);
                                is_fire_projectiles(g, s, e->pos,
                                    v2_mul(v2_norm(d), 10.0f), 0, &q, out);
                            }
                        }
                    } else {
                        IsParams q = is_params(g);
                        is_fire_projectiles(g, s, e->pos, v2_mul(v2_norm(d), 10.0f), 0, &q,
                            out);
                    }
                }
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 6;
            }
        }
        if (e->type == 0x114 && e->sprite.base.position == 0.0f) {
            // the roundy's wave (Entity_Effect's 0x3d): it overrides the effect's own
            // radii and 20-frame timeout with the roundy's size and five frames, and its
            // damage source is the roundy
            uint32_t seed = is_mt_u32(&g->mt);
            int w = is_spawn(g, 1000, 0x3d, 0, e->pos, v2(0, 0), s, seed);
            IsEffect* wf = &g->ent[w].u.eff;
            g->ent[w].parent = s;
            wf->min_radius = e->size;
            wf->max_radius = 50.0f;
            wf->timeout = 5;
            wf->lifespan = 5;
            is_sound(g, 0x34, 2);
        }
    }
    if (!v2_is_zero(e->target_pos)) {
        e->vel = v2_sub(e->target_pos, e->pos);
    }
    e->friction = e->friction * 0.8f;
}

// Entity_NPC::ai_swarm for the swarm (281): the parent spawns four children, the children
// orbit their parent's target position and push each other apart
IS_FN IS_NOINLINE void is_ai_swarm(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        if (e->parent < 0) {
            for (int i = 4; i != 0; i--) {
                uint32_t seed = is_rng_next(&e->drop_rng);
                V2 at = v2_add(e->pos, v2_mul(is_random_unit_vector(g), 10.0f));
                int c = is_spawn(g, e->type, e->variant, e->subtype, at, v2(0, 0), s, seed);
                g->ent[c].parent = s;
            }
        }
        e->target_pos = e->pos;
        n->state = 4;
    } else {
        if (e->parent < 0 && e->dead) {
            // the parent died: the children re-parent to the first of them
            int16_t q[IS_MAX_ENT];
            int nq = is_query_type(g, e->type, e->variant, q);
            int first = -1;
            for (int i = 0; i < nq; i++) {
                IsEnt* o = &g->ent[q[i]];
                if (o != e && o->parent == s) {
                    o->parent = first;
                    if (first < 0) {
                        first = q[i];
                    }
                }
            }
            if (first >= 0) {
                g->ent[first].target_pos = e->target_pos;
            }
        }
        if (n->state == 4) {
            e->vel = v2_add(e->vel, n->v1);
            V2 tgt = e->target_pos;
            if (e->parent < 0) {
                V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
                e->target_pos = v2_add(e->target_pos, v2_resize(d, 5.0f));
            } else {
                tgt = g->ent[e->parent].target_pos;
            }
            float sign = (e->index & 1) ? -1.0f : 1.0f;
            float k = is_random(&g->mt) * 0.8f;
            float ang = (float)is_frame_count(g, e) * sign * 5.0f + (float)e->index * 25.0f;
            V2 wob = v2_mul(is_from_angle(ang), k);
            n->v1 = v2_add(v2_mul(v2_sub(tgt, e->pos), 0.03f), wob);
            int16_t q[IS_MAX_ENT];
            int nq = is_query_radius(g, e->pos, 50.0f, 8, q);
            for (int i = 0; i < nq; i++) {
                IsEnt* o = &g->ent[q[i]];
                if ((uint32_t)o->index < (uint32_t)e->index) {
                    continue;   // each pair is pushed once, by the lower Index
                }
                V2 d = v2_sub(e->pos, o->pos);
                float len = v2_len(d);
                V2 push = v2_resize(d, (1.0f - len / 50.0f) * 0.75f);
                e->vel = v2_add(e->vel, push);
                o->vel = v2_sub(o->vel, push);
            }
            if (e->parent < 0 && 0 < nq) {
                for (int i = 0; i < nq; i++) {
                    IsEnt* o = &g->ent[q[i]];
                    if (o->parent >= 0) {
                        continue;
                    }
                    V2 d = v2_sub(e->target_pos, o->target_pos);
                    if (v2_len_sq(d) < 10000.0f) {
                        e->target_pos = v2_add(e->target_pos,
                            v2_resize(d, (1.0f - v2_len(d) / 100.0f) * 0.5f));
                    }
                }
            }
            e->friction = e->friction * 0.8f;
        }
        is_sprite_play(&e->sprite, IS_AN_Fly, 0);
        e->flip_x = 0.0f < e->vel.x;
    }
}

// Entity_NPC::ai_ring_of_flies for the ring fly (222): the first fly is the ring's
// anchor, the others orbit it at 40..70 units and take its target position
IS_FN IS_NOINLINE void is_ai_ring_of_flies(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (is_has_collectible(&g->player, 9)) {
        assert(0);   // Skatole turns the ring into a friendly blue fly
    }
    int16_t q[IS_MAX_ENT];
    int nq = is_query_type(g, 0xde, -1, q);
    if (nq < 1) {
        assert(0);   // "ai_ring_of_flies: NumFlies <= 0" would fault in the game
    }
    if (e->parent < 0) {
        e->parent = q[0];
    }
    if (n->state == 0) {
        e->grid_coll = IS_EGC_NONE;
        e->target_pos = e == &g->ent[e->parent] ? e->pos : g->ent[e->parent].target_pos;
        n->i1 = 1;
        n->v1.y = 40.0f;
        n->state = 4;
    } else if (n->state == 4) {
        if (is_sprite_finished(&e->sprite, -1)) {
            is_sprite_play(&e->sprite, IS_AN_Fly, 0);
        }
        V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
        int mine = 0;
        for (int i = 0; i < nq; i++) {
            mine++;
            if (q[i] == s) {
                mine--;
                break;
            }
        }
        if (e->parent == s) {
            if (v2_len_sq(d) <= (float)(n->i2 * n->i2)) {
                e->target_pos = v2_sub(e->target_pos, v2_mul(v2_norm(d), 2.0f));
            } else {
                e->target_pos = v2_add(e->target_pos, v2_mul(v2_norm(d), 2.0f));
            }
            if (n->i1 == 0) {
                n->v1.y = n->v1.y - 0.5f;
                if (n->v1.y < 40.0f) {
                    n->i1 = 1;
                }
            } else {
                n->v1.y = n->v1.y + 0.5f;
                if (70.0f < n->v1.y) {
                    n->i1 = 0;
                }
            }
        } else {
            e->target_pos = g->ent[e->parent].target_pos;
            n->v1.y = g->ent[e->parent].u.npc.v1.y;
        }
        // the orbit: (i * 2pi) / n + frame * -0.03 * pi, wrapped in double precision
        float a = ((float)mine * 6.2831855f) / (float)nq;
        n->v1.x = a;
        double ang = (double)((float)g->frame * -0.03f) * 3.141592653589793 + (double)a;
        ang = is_fmod_l(ang, 6.283185307179586);
        float sn, cs;
        is_sincosf((float)ang, &sn, &cs);
        n->v2 = v2_add(e->target_pos, v2_mul(v2(cs, sn), n->v1.y));
        V2 md = v2_sub(n->v2, e->pos);
        if (v2_len_sq(md) <= 100.0f) {
            e->vel = v2(0, 0);
            e->pos = n->v2;
        } else {
            e->vel = v2_mul(v2_norm(md), 6.0f);
        }
    }
}

// Entity_NPC::ai_boomfly for the boom fly (25), the red boom fly (variant 1        ) and the
// drowned boom fly (variant 2): it drifts and bursts into a blast when it dies
IS_FN void is_ai_boomfly(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    if (e->u.npc.state == 0) {
        e->u.npc.state = 4;
        e->grid_coll = IS_EGC_WALLS;
        e->vel = is_random_unit_vector(g);
        return;
    }
    e->friction = e->friction * 0.9f;
    is_sprite_play(&e->sprite, IS_AN_Fly, 0);
    if (!(e->flags & 0x200)) {
        V2 acc = v2(0.45f, 0.45f);
        if (e->variant == 2) {
            acc = v2(0.4f, 0.4f);
        }
        if (is_has_collectible(&g->player, 9)) {
            acc = v2(0.25f, 0.25f);   // Skatole: the fly is friendly
        }
        if (e->vel.x <= 0.0f && e->vel.x != 0.0f) {
            acc.x = -acc.x;
        }
        if (e->vel.y <= 0.0f && e->vel.y != 0.0f) {
            acc.y = -acc.y;
        }
        e->vel = v2_add(e->vel, v2_div(acc, e->friction));
        if (e->flags & 0x1000800) {
            // fleeing: it steers away from the player
            V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
            V2 away = v2(0, 0);
            away.x = -d.x;
            away.y = -d.y;
            float k = is_clamp(0.0f, 1.0f, (120.0f - v2_len(away)) * 0.02f);
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2_resize(away, k), e->friction));
            }
        }
    } else {
        assert(0);   // NPCAI_Pathfinder::MoveRandomly (the scared boom fly)
    }
    if (e->dead) {
        if (e->variant == 0) {
            is_bomb_explosion_effects(g, e->pos, 40.0f, 0, s, 1.0f, 1, 0);
        } else if (e->variant == 2) {
            is_bomb_explosion_effects(g, e->pos, 40.0f, 0, s, 1.0f, 1, 0);
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(8, 0), 6, &q, out);
            if (is_random_n(&g->mt, 3) == 0) {
                uint32_t seed = is_mt_u32(&g->mt);
                int sp = is_spawn(g, 0x17, 1, 0, e->pos, v2(0, 0), s, seed);
                is_npc_update(g, sp);   // the game updates the new fly at once
            }
        } else {
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(8, 6), 9, &q, out);
        }
    }
}

// Entity_NPC::ai_host for the host (27) and the red host (variant 1): it hides while its
// damage is queued, then shoots a pair of shots at a range, and turns red when bombed
IS_FN IS_NOINLINE void is_ai_host(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 3;
        n->state_frame = 0;
        is_sprite_set_frame_named(&e->sprite, IS_AN_Idle, 0);
        if (e->variant == 0) {
            e->invincible = 1;
        }
        return;
    }
    e->invincible = 0;
    if (e->variant == 0 && 0.0f < e->damage_taken
            && (n->state == 3 || (n->state == 8 && 0x2c < (uint32_t)(n->state_frame - 10)))) {
        // the queued damage is swallowed: the host's frame count grows instead
        float total = 0.0f;
        for (int i = 0; i < e->n_damage; i++) {
            uint32_t f = e->damage[i].flags;
            if (f & 0x8000) {
                continue;
            }
            if (!(f & 0x400000)) {
                total = total + e->damage[i].amount;
            }
            e->damage[i].amount = 0.0f;
        }
        if (n->state == 3 && 0.0f < total) {
            int k = (int)(e->damage_taken + 0.5f) / 2 + n->state_frame;
            if (9 < k) {
                k = 10;
            }
            n->state_frame = k;
            if (20.0f < total) {
                is_sprite_set_frame_named(&e->sprite, IS_AN_Bombed, 0);
            }
        }
    }
    e->friction = e->friction * 0.7f;
    float dx = g->ent[is_player_target(g, e)].pos.x - e->pos.x;
    (void)is_random(&g->mt);   // the game draws once here and drops the value
    int mode = e->variant == 1 ? 5 : 2;
    if (n->state != 3) {
        if (n->state != 9) {
            if (e->variant == 0) {
                e->flags &= ~0x10ull;
            }
            if (n->state_frame == 0x37 || n->state_frame == 9) {
                is_sound(g, 0xa6, 2);
            }
            n->state_frame++;
            is_sprite_play(&e->sprite, IS_AN_Shoot, 0);
            e->flip_x = dx < 0.0f;
            IsParams q = is_params(g);
            if (is_try_shoot(g, s, 240.0f, 10, 0x19, 0, mode, &q)) {
                // the shot starts on the frame the delay runs out
            }
            if (n->state_frame == 0x18) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 2);   // the blast's blood poof
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 3;
                n->state_frame = 0;
                is_sprite_set_frame_named(&e->sprite, IS_AN_Idle, 0);
            }
            return;
        }
        if (e->variant == 0) {
            e->flags &= ~0x10ull;
        }
        if (n->state_frame == 0x37 || n->state_frame == 9) {
            is_sound(g, 0xa6, 2);
        }
        n->state_frame++;
        is_sprite_play(&e->sprite, IS_AN_Shoot, 0);
        e->flip_x = dx < 0.0f;
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 3;
            n->state_frame = 0;
        }
        return;
    }
    if (e->variant == 0) {
        e->flags |= 0x10ull;
    }
    if (n->state_frame < 1) {
        is_sprite_set_frame_named(&e->sprite, IS_AN_Idle, 0);
        if (n->state_frame < 1) {
            if (e->flags & 0x1000a00) {
                if (is_random_n(&g->mt, 0x32) == 0) {
                    n->state = 9;
                    n->state_frame = 0;
                }
                return;
            }
            IsParams q = is_params(g);
            if (is_try_shoot(g, s, 240.0f, 10, 0x19, 0, mode, &q)) {
                n->state = 8;
                n->state_frame = 0;
                return;
            }
        }
    }
    if (!is_frame(g, e, 7, e->index)) {
        return;
    }
    if (0 < n->state_frame) {
        n->state_frame--;
    }
}

// Entity_NPC::ai_fat_bat for the fat bat (258): it drifts at the player, pushed away from
// the shots flying at it, and spits when it has a clear diagonal
IS_FN IS_NOINLINE void is_ai_fat_bat(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        // the sprite's render offset only
        return;
    }
    V2 tgt = is_calc_target_position(g, e);
    V2 d = v2_sub(tgt, e->pos);
    if (n->state == 4) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        static const float diag[4][2] = {{-0.7071f, -0.7071f}, {0.7071f, -0.7071f},
            {0.7071f, 0.7071f}, {-0.7071f, 0.7071f}};
        float best = -50.0f;
        int bi = 0;
        for (int i = 0; i < 4; i++) {
            float f = v2_dot(v2(diag[i][0], diag[i][1]), d);
            if (best < f) {
                best = f;
                bi = i;
            }
        }
        V2 perp = v2(0, 0);
        V2 proj = is_project_vector(d, v2(diag[bi][0], diag[bi][1]));
        perp.x = -proj.x;
        perp.y = -proj.y;
        if (n->projectile_cooldown == 0 && is_random_n(&g->mt, 0xf) == 0) {
            V2 aim = v2_add(tgt, perp);
            V2 dd = v2_sub(aim, e->pos);
            if (v2_len_sq(dd) < 100.0f && v2_len_sq(d) < 562500.0f) {
                n->state = 8;
                n->projectile_cooldown = 0x1e;
            }
        }
        e->vel = v2_add(e->vel, v2_resize(
            v2_sub(v2_add(tgt, v2_mul(perp, 0.8f)), e->pos), 0.45f));
        int16_t q[IS_MAX_ENT];
        int nq = is_query_radius(g, e->pos, 100.0f, 4, q);
        if (0 < nq) {
            float k = is_clamp(0.0f, 10000.0f, v2_len_sq(d));
            V2 push = v2(0, 0);
            int cnt = 0;
            for (int i = 0; i < nq; i++) {
                IsEnt* o = &g->ent[q[i]];
                V2 rel = v2_sub(e->pos, o->pos);
                if (!(0.0f < v2_dot(o->vel, rel))) {
                    continue;
                }
                float l2 = v2_len_sq(rel);
                V2 side = v2(o->vel.y, -o->vel.x);
                if (v2_dot(side, rel) < 0.0f) {
                    side.x = -side.x;
                    side.y = -side.y;
                }
                push = v2_add(push, v2_resize(side,
                    (1.0f - l2 / 10000.0f) * 0.5f * (k / 10000.0f)));
                cnt++;
            }
            if (cnt != 0) {
                if (!e->grid_hit || is_random_n(&g->mt, 2) != 0) {
                    e->vel = v2_add(e->vel, v2_div(push, (float)cnt));
                } else {
                    e->vel = v2_sub(e->vel, v2_mul(v2_div(push, (float)cnt), 2.0f));
                }
            }
        }
    } else if (n->state == 8) {
        is_sound(g, 0x92, 2);
        is_sprite_play(&e->sprite, IS_AN_Shooting, 0);
        if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
            n->state = 4;
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2_resize(d, 10.0f), 0, &q, out);
        }
    }
    e->friction = e->friction * 0.8f;
    if (0 < n->projectile_cooldown) {
        n->projectile_cooldown--;
    }
}

// Entity_NPC::ai_black_maw for the black maw (225): it walks at the player, charges when
// the player lines up above or below it, summons flies and bursts on death
IS_FN IS_NOINLINE void is_ai_black_maw(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        e->grid_coll = IS_EGC_WALLS;
        n->state = 4;
        n->v1 = v2(0, 0);
        // the colour tint is visual
        return;
    }
    if (n->state == 4) {
        is_sprite_play(&e->sprite, IS_AN_Walk, 0);
        V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
        if (e->flags & 0x200) {
            // confused: it heads for a remembered direction
            int r = is_random_n(&g->mt, 0x1e);
            if (is_frame(g, e, r + 0xf, e->index) || e->grid_hit) {
                n->v1 = d;
            }
            d = n->v1;
            float l2 = v2_len_sq(d);
            if (l2 < 400.0f && l2 != 0.0f) {
                d = v2_resize(d, 20.0f);
            }
        }
        e->friction = e->friction * 0.8f;
        V2 step = v2_resize(d, 1.0f);
        if (e->friction != 0.0f) {
            e->vel = v2_add(e->vel, v2_div(step, e->friction));
        }
        e->flip_x = d.x < 0.0f;
        if (!(e->flags & 0x1000a00)) {
            if (20.0f <= fabsf(d.y) || is_frame_count(g, e) < 0x2e) {
                if (is_random_n(&g->mt, 0x78) == 0 && is_alive_enemy_count(g, e) < 8) {
                    is_sprite_play(&e->sprite, IS_AN_Summon, 1);
                    n->state = 0xd;
                    e->vel = v2(0, 0);
                    n->state_frame = 0;
                }
            } else {
                is_sprite_play(&e->sprite, IS_AN_Charge, 1);
                is_sound(g, 0x77, 2);
                e->target_pos = e->pos;
                n->state = 8;
                e->vel = v2(0, 0);
                n->state_frame = 0;
                e->grid_coll = IS_EGC_WALLS_Y;
            }
        }
    } else if (n->state == 8) {
        e->vel.y = 0.0f;
        if (is_sprite_finished(&e->sprite, -1)) {
            is_sprite_play(&e->sprite, IS_AN_Charge_Shake, 0);
        }
        if (!is_sprite_playing(&e->sprite, IS_AN_Charge_Shake)) {
            float vx = e->vel.x;
            if (0.0f < vx) {
                if (800.0f < e->pos.x) {
                    e->flip_x ^= 1;
                    n->state_frame++;
                    n->state = 9;
                }
            } else if (vx <= 0.0f) {
                if (e->pos.x < -200.0f) {
                    e->flip_x ^= 1;
                    n->state_frame++;
                    n->state = 9;
                }
            }
        } else {
            if (e->flip_x) {
                e->vel.x = -25.0f;
                if (e->pos.x < -200.0f) {
                    e->flip_x ^= 1;
                    n->state_frame++;
                    n->state = 9;
                }
            } else {
                e->vel.x = 25.0f;
                if (800.0f < e->pos.x) {
                    e->flip_x ^= 1;
                    n->state_frame++;
                    n->state = 9;
                }
            }
        }
    } else if (n->state == 9) {
        float vx = e->flip_x ? -18.0f : 18.0f;
        e->vel.y = 0.0f;
        e->vel.x = vx;
        int skip = n->state_frame < 1 || ((0.0f <= vx || e->target_pos.x <= e->pos.x)
            && (vx <= 0.0f || e->pos.x <= e->target_pos.x));
        if (!skip) {
            // the charge is over: it walks again
            e->grid_coll = IS_EGC_WALLS;
            n->state = 4;
        }
    } else if (n->state == 0xd) {
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
            e->grid_coll = IS_EGC_WALLS;
        } else if (is_sprite_event(&e->sprite, IS_EV_Summon)) {
            is_sound(g, 0x109, 2);
            uint32_t seed = is_mt_u32(&g->mt);
            V2 at = v2_add(e->pos, v2_mul(is_random_unit_vector(g), 20.0f));
            is_spawn(g, 0x37, 0, 0, at, v2(0, 0), s, seed);
        }
    }
    if (e->dead) {
        // the maw's own blast, then the explosion effects
        is_bomb_damage(g, e->pos, 40.0f, 60.0f, 1, s, 0, 4, 0);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x12);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 1);
    }
}

// Entity_NPC::ai_hopper for the hopper (29), the trite (29 variant 1), the leaper (34),
// the flaming hopper (54), the keeper (86), the ragling (246), the Rag Man's rag ling
// (246 variant 1) and the ministro (305). A sum of fire damage turns a hopper into a
// flaming hopper; state 3 picks the next jump, state 4 jumps, 6/7 are the leaper's big
// jump and 8 shoots
IS_FN IS_NOINLINE void is_ai_hopper(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    int v = e->variant;
    int16_t out[IS_MAX_SHOTS];
    if (n->state == 0) {
        n->state = 3;
        // the keeper's and the rag ling's colour tints are visual
        return;   // only the rag ling (246 variant 1) continues, for another tint
    }
    for (int i = 0; i < e->n_damage; i++) {
        if (!(e->damage[i].flags & 2)) {
            continue;
        }
        if (t == 0x1d && v == 0) {
            // the burning hopper becomes a flaming hopper with the same health fraction
            float hp = e->hp;
            float max = e->max_hp;
            is_npc_morph(g, s, 0x36, 0, 0, -1);
            e->hp = (hp / max) * e->max_hp;
        } else if (t != 0x36) {
            continue;
        }
        for (int k = i; k + 1 < e->n_damage; k++) {
            e->damage[k] = e->damage[k + 1];
        }
        e->n_damage--;
        i--;
    }
    int shoot_anim = t == 0x131 ? IS_AN_Attack : t == 0x56 ? IS_AN_ShootDown : -1;
    int hop_anim = t == 0x56 ? IS_AN_JumpDown : IS_AN_Hop;
    int idle_anim = t == 0x56 ? IS_AN_Down : IS_AN_Idle;
    if (is_sprite_finished(&e->sprite, -1)) {
        if (n->state == 6) {
            is_sprite_play(&e->sprite, IS_AN_BigJumpUp, 0);
        } else if (n->state == 7) {
            is_sprite_play(&e->sprite, IS_AN_BigJumpDown, 0);
        } else if (n->state == 3) {
            is_sprite_play(&e->sprite, idle_anim, 0);
        }
    }
    float jump_dist = 0.0f;
    int sf_threshold = 0;
    if ((t == 0x1d && v == 1) || t == 0xf6) {
        float f = is_random(&g->mt);
        jump_dist = f * 50.0f + jump_dist;
        f = is_random(&g->mt);
        jump_dist = f * 70.0f + jump_dist;
        sf_threshold = 0xf;
    } else if (t == 0x36) {
        float f = is_random(&g->mt);
        jump_dist = f * 50.0f + jump_dist;
    }
    V2 target = is_calc_target_position(g, e);
    V2 d = v2_sub(target, e->pos);
    if (n->state == 3 && v2_is_zero(e->target_pos) && (t == 0x131 || t == 0x56)
            && !(e->flags & 0x1000a00)) {
        if (n->projectile_cooldown < 1) {
            if (v2_len_sq(d) < 40000.0f && is_check_line(&g->room, e->pos, target, 3, 0, 0, 0)) {
                n->projectile_cooldown = 2;
                n->projectile_delay = t == 0x131 ? 10 : 7;
                n->state = 8;
                assert(shoot_anim >= 0);
                is_sprite_play(&e->sprite, shoot_anim, 1);
                n->state_frame = 0;
            }
        } else {
            n->projectile_cooldown--;
        }
    }
    if (n->state == 8) {
        if (t == 0xf6) {
            if (10 < n->state_frame) {
                n->state = 3;
                n->state_frame = 0;
                e->target_pos = v2(0, 0);
            } else if (n->state_frame == 4) {
                is_sound(g, 0xb2, 2);
                IsParams q = is_params(g);
                q.flags = 0x2800;
                q.target = e->pos;
                V2 v7 = v2_mul(v2_norm(d), 7.0f);
                is_fire_projectiles(g, s, e->pos, v7, 0, &q, out);
                is_fire_projectiles(g, s, e->pos, v2(-v7.x, -v7.y), 0, &q, out);
            }
        } else {
            if (0x14 < n->state_frame) {
                n->state = 3;
                n->state_frame = 0;
                e->target_pos = v2(0, 0);
            } else {
                int delay = n->projectile_delay - 1;
                n->projectile_delay = delay;
                if (delay == 0) {
                    is_sound(g, 0xb2, 2);
                    V2 dir = v2_norm(d);
                    V2 shot = v2_mul(dir, 7.0f);
                    if (t == 0x131) {
                        // the ministro's boss shot comes from just ahead of it
                        IsParams q = is_params(g);
                        q.scale = 0.5f;
                        is_fire_boss_projectiles(g, s, 5, v2_add(e->pos, shot), 10.0f, &q);
                        e->flip_x = dir.x < 0.0f;
                    } else {
                        IsParams q = is_params(g);
                        is_fire_projectiles(g, s, e->pos, shot, 1, &q, out);
                    }
                }
            }
        }
    }
    if (n->state == 6) {
        e->friction = e->friction * 0.8f;
        if (n->state_frame < 7) {
            e->ent_coll = 4;
            e->grid_coll = IS_EGC_GROUND;
        } else {
            float k = n->v1.x + 0.02f;
            e->ent_coll = 0;
            e->grid_coll = 0;
            n->v1.x = k;
            e->pos = v2_add(v2_mul(e->pos, 1.0f - k), v2_mul(e->target_pos, k));
            if (0xd <= n->state_frame) {
                n->state = 7;
                n->state_frame = 0;
            }
        }
    } else if (n->state == 7) {
        int sf = n->state_frame;
        if (0x11 < sf) {
            e->ent_coll = 4;
            e->grid_coll = IS_EGC_GROUND;
            if (sf == 0x13) {
                is_sound(g, 0x45, 2);
                is_sound(g, 0xb2, 2);
                IsParams q = is_params(g);
                is_fire_projectiles(g, s, e->pos, v2(9, 0), 6, &q, out);
            } else if (0x29 <= sf) {
                n->state = 3;
                n->state_frame = 0;
                e->target_pos = v2(0, 0);
            }
        } else {
            float k = n->v1.x + 0.02f;
            e->ent_coll = 0;
            e->grid_coll = 0;
            n->v1.x = k;
            e->pos = v2_add(v2_mul(e->pos, 1.0f - k), v2_mul(e->target_pos, k));
        }
    } else if (n->state == 3 && sf_threshold <= n->state_frame) {
        if (v2_is_zero(e->target_pos)) {
            // the next jump goes to a random spot far from the player, or towards it
            float reach = jump_dist * 1.3f + 130.0f;
            if (t == 0x1d && v == 1) {
                reach = reach * 0.7f;
            }
            V2 jump = v2(0, 0);
            if (reach * reach <= v2_len_sq(d)) {
                jump = v2_add(e->pos, v2_mul(is_random_unit_vector(g), jump_dist + 95.0f));
            } else {
                jump = v2_add(target, v2_mul(d, jump_dist / 200.0f));
                if (t == 0x36) {
                    jump = v2_add(jump,
                        v2_mul(g->ent[is_player_target(g, e)].vel, 5.0f));
                }
            }
            jump = is_clamped_position_margins(&g->room, jump, 5.0f, 5.0f, 5.0f, 5.0f);
            int coll = is_grid_collision_at(&g->room, jump);
            if (is_random_n(&g->mt, 3) == 0 && t == 0xf6 && !(e->flags & 0x1000a00)) {
                n->state = 8;
                is_sprite_play(&e->sprite, IS_AN_Appear, 1);
                n->state_frame = 0;
            } else if (coll == IS_GC_NONE) {
                int gi = is_grid_index(&g->room, jump);
                if (0 <= gi) {
                    e->target_pos = is_grid_pos(&g->room, gi);
                    n->state = 4;
                    is_sprite_play(&e->sprite, hop_anim, 1);
                    n->state_frame = 0;
                }
            }
        }
    } else if (n->state == 4) {
        if (n->state_frame == 0x13) {
            is_sound(g, 0x45, 2);
        }
        V2 jd = v2_sub(e->target_pos, e->pos);
        float len = v2_len(jd);
        if (n->state_frame < 5) {
            jd = v2_mul(jd, 0.1f);
            e->grid_coll = IS_EGC_GROUND;
        } else {
            e->grid_coll = IS_EGC_WALLS;
        }
        if ((len < 10.0f || (v2_len(e->vel) < 0.75f && is_random_n(&g->mt, 10) == 0))
                && 0x19 < n->state_frame) {
            e->target_pos = v2(0, 0);
            n->state = 3;
            is_sprite_play(&e->sprite, idle_anim, 0);
            n->state_frame = 0;
        }
        if (30.0f <= len) {
            e->vel = v2_add(e->vel, v2_div(v2_mul(jd, 0.05f), e->friction));
        } else {
            e->vel = v2_add(e->vel, v2_div(v2_norm(jd), e->friction));
        }
        if (t == 0x131) {
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        }
    }
    if (t == 0x22 && v2_is_zero(e->target_pos)) {
        // the leaper's big jump: at rest it sometimes shrinks towards the target and
        // reappears above it
        int r = (int)is_random_n(&g->mt, 7);
        if (r == 0 && !(e->flags & 0x1000a00)) {
            e->target_pos = target;
            n->v1.x = 0.0f;
            n->state_frame = 0;
            n->state = 6;
        }
    }
    if (n->state == 3) {
        // after the leaper's jump start, so a jump picked this frame keeps its class
        e->grid_coll = IS_EGC_GROUND;
    }
    if (t == 0xf6 && v == 1) {
        // the Rag Man's rag ling marks its cell so its other flies keep away
        int gi = is_grid_index(&g->room, e->pos);
        if (gi >= 0x1c0 || (0 <= gi && is_room_grid_path(&g->room, gi) < 500)) {
            gi = is_grid_index(&g->room, e->pos);
            if (gi < 0x1c0 && 0 <= gi) {
                is_room_set_grid_path(&g->room, gi, 500);
            }
        }
        if (n->state == 0x10) {
            // revived: it poofs and the AI removes it
            if (e->parent < 0) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0xf);
                is_remove(e);
            }
        } else {
            assert(!(e->dead && e->parent >= 0));   // the rag man's revive
            if (n->state == 2 || n->state == 0x10) {
                assert(0);   // the revive's Regen/Die animations
            }
        }
    }
    if (n->state == 3) {
        e->target_pos = v2(0, 0);
    }
    n->state_frame++;
    e->friction = e->friction * 0.7f;
}

// ---- NPC AI: walking enemies ----

// Entity_NPC::anim_walkframe: the walk animation for a moving NPC (`vert` when standing
// still or moving mostly vertically), flipped; render-only
IS_FN void is_anim_walkframe(IsNpc* n, IsEnt* e, int hori, int vert, float speed) {
    if (n->champion && n->champion_friction <= 1.0f && n->champion_friction != 1.0f) {
        speed = speed * 0.5f;
    }
    float l2 = v2_len_sq(e->vel);
    if (speed * speed <= l2) {
        if (fabsf(e->vel.x) <= fabsf(e->vel.y)) {
            is_sprite_play(&e->sprite, vert, 0);
        } else {
            is_sprite_play(&e->sprite, hori, 0);
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        }
    } else {
        is_sprite_set_frame_named(&e->sprite, vert, 0);
    }
}

// Entity_NPC::get_alive_enemy_count: the room's alive enemies for a plain NPC
IS_FN int is_alive_enemy_count(const IsGame* g, const IsEnt* e) {
    assert(!(e->flags & 0x20000000));  // bosses count their own lists
    int n = g->room_enemies + g->room_enemies_new;
    return n < 0 ? 0 : n;
}

IS_FN IS_NOINLINE int is_space_cell(const IsSpace* sp, int cell, int16_t* out);  // collision

// The slot of the entity with this Entity::Index in the current update list, -1 when it
// is gone: the cell spaces carry the previous pass's slots, which the frame's import has
// renumbered since
IS_FN int is_find_index(const IsGame* g, int32_t index) {
    for (int s = 1; s < IS_MAX_ENT; s++) {
        if (g->ent[s].index == index) {
            return s;
        }
    }
    return -1;
}

// EntityList::QueryRadius(pos, radius, mask): the last EntityList::collide pass's cell
// spaces the mask selects, in the order QueryRadius queries them (familiars 1, tears 4,
// enemies 8, projectiles 2, pickups 0x10), cells row by row with the cell's entries in
// insertion order, each entity once per space; then the players (0x20), the circle test,
// and finally the effects list (0x40) with its own circle test.
// The spaces hold only entities with a nonzero EntityCollisionClass, and the players are
// in no space at all: an enemy AI's query for enemies alone never sees the player
IS_FN int is_query_radius(const IsGame* g, V2 pos, float rad, int mask, int16_t* out) {
    static const int bit[5] = {1, 4, 8, 2, 0x10};
    const IsSpace* sp[5] = {&g->scratch.collide.f, &g->scratch.collide.t,
        &g->scratch.collide.n, &g->scratch.collide.p, &g->scratch.collide.k};
    int16_t at[IS_MAX_ENT];
    int n = 0;
    int x0 = (int)((pos.x - rad) / 80.0f), x1 = (int)((pos.x + rad) / 80.0f);
    int y0 = (int)((pos.y - rad) / 80.0f), y1 = (int)((pos.y + rad) / 80.0f);
    for (int k = 0; k < 5; k++) {
        if (!(mask & bit[k])) {
            continue;
        }
        const IsSpace* s = sp[k];
        for (int j = 0; j < s->n; j++) {
            at[j] = (int16_t)is_find_index(g, s->idx[j]);
        }
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int cell = x + 15 * y;
                if (cell < 0 || 135 <= cell) {
                    continue;
                }
                // the cell's first 40 entries, in insertion order
                int m = 0;
                for (int w = 0; w < IS_MAX_ENT / 32 && m < 40; w++) {
                    for (uint32_t b = s->cell[cell][w]; b != 0 && m < 40; b &= b - 1) {
                        int j = 32 * w + is_ctz(b);
                        m++;
                        if (at[j] < 0) {
                            continue;   // it left the room since the pass built this space
                        }
                        int seen = 0;
                        for (int i = 0; i < n; i++) {
                            seen |= out[i] == at[j];
                        }
                        if (!seen) {
                            out[n++] = at[j];
                        }
                    }
                }
            }
        }
    }
    if (mask & 0x20) {
        out[n++] = 0;   // the players, in player order (one)
    }
    // then the entities outside the circle are dropped (the cell query is only a box):
    // kept while dist^2 < (radius + the entity's own Size)^2, in the same order
    int m = 0;
    for (int i = 0; i < n; i++) {
        const IsEnt* o = &g->ent[out[i]];
        float reach = rad + o->size;
        if (v2_dist_sq(o->pos, pos) < reach * reach) {
            out[m++] = out[i];
        }
    }
    if (mask & 0x40) {
        for (int i = 0; i < g->n_order; i++) {
            int s = g->order[i];
            const IsEnt* e = &g->ent[s];
            float reach = rad + e->size;
            if (e->exists && e->type == 1000 && v2_dist_sq(e->pos, pos) < reach * reach) {
                out[m++] = s;
            }
        }
    }
    return m;
}

// Game::ButterBeanFart: a 120-unit puff that pushes the player and vulnerable enemies
// away (grids and TNT are not modelled: the sim has none yet)
IS_FN void is_butter_bean_fart(IsGame* g, V2 pos, float radius, int spawner, int splash) {
    if (splash) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x22);
    }
    int16_t q[IS_MAX_ENT];
    int n = is_query_radius(g, pos, radius, -1, q);
    int from_player = spawner >= 0 && g->ent[spawner].type == 1;
    for (int i = 0; i < n; i++) {
        IsEnt* o = &g->ent[q[i]];
        if (o->type == 1 && spawner >= 0 && (g->ent[spawner].flags & 0x20000000)) {
            continue;
        }
        int push = is_vulnerable_enemy(o) || (o->type == 9 && from_player)
            || (!from_player && o->type == 1);
        if (!push || q[i] == spawner || o->mass == 0.0f || (o->flags & 0x4000000)) {
            continue;
        }
        V2 d = v2_sub(o->pos, pos);
        float len = v2_len(d);
        if (!(0.0f < len)) {
            continue;
        }
        float reach = radius + o->size;
        if (o->type == 9) {
            float f = (float)(is_clamp(0.0, 0.8, len / reach));
            o->vel = v2_resize(d, (1.0f - f) * v2_len(o->vel));
        } else {
            float r = reach - len;
            float k = 14.0f;
            if (r <= 7.0f) {
                k = r + r;
            }
            if (20.0f < o->mass) {
                k = k * 0.5f;
            }
            o->vel = v2_add(v2_mul(o->vel, 0.5f), v2_mul(v2_div(d, len), k));
        }
    }
}

// Entity_NPC::ThrowSpider: drop a spider at the target (or a free cell near it), marking
// the cell so it cannot be walked through; the spider starts airborne (state 6) with the
// arc's velocity in V1 and the fall speed in V2
IS_FN void is_throw_spider(IsGame* g, int s, V2 at, V2 target, int big, float height) {
    if (v2_is_zero(target)) {
        target = is_find_free_spawn(g, at, 100.0f, 0);
    }
    int i = is_grid_index(&g->room, target);
    is_room_set_grid_path(&g->room, i, 900);
    uint32_t seed = is_mt_u32(&g->mt);
    int sp = is_spawn(g, big ? 0x5e : 0x55, 0, 0, at, v2(0, 0), s, seed);
    IsEnt* e = &g->ent[sp];
    e->u.npc.state = 6;
    e->target_pos = target;
    e->vel = v2_mul(v2_sub(e->target_pos, e->pos), 0.04f);
    e->u.npc.v1 = e->vel;
    e->u.npc.v2.y = -8.0f;
    e->pos_offset.y = height;
    e->ent_coll = 0;
}

// Entity_NPC::fire_boss_projectiles: n shots at a target (random directions for Zero),
// each with a randomised fall and scale
IS_FN int is_fire_boss_projectiles(IsGame* g, int npc, int n, V2 target, float speed,
        const IsParams* q) {
    IsEnt* ne = &g->ent[npc];
    int last = -1;
    for (int i = 0; i < n; i++) {
        V2 v;
        if (v2_is_zero(target)) {
            v = v2_mul(is_random_unit_vector(g), 7.0f);
        } else {
            V2 d = v2_sub(target, ne->pos);
            // the game draws Random() for the spread before the unit vector, then
            // scales in two steps: (unit * r) * 3.5
            float k = is_random(&g->mt);
            V2 spread = v2_mul(v2_mul(is_random_unit_vector(g), k), 3.5f);
            v = v2_add(v2_mul(v2_norm(d), 7.0f), spread);
        }
        uint32_t seed = is_mt_u32(&g->mt);
        int s = is_spawn(g, 9, q->variant, 0, v2_add(ne->pos, q->offset), v, npc, seed);
        last = s;
        IsEnt* e = &g->ent[s];
        IsProj* p = &e->u.proj;
        p->falling_accel = speed * 0.1f + 0.32f;
        p->falling_speed = (-is_random(&g->mt) * 30.0f * 0.8f + 5.0f) - speed;
        uint32_t r2 = is_random_n(&g->mt, 2);
        float r3 = is_random(&g->mt);
        p->scale = ((float)r2 * 0.4f + 0.9f + r3 * 0.05f) * q->scale;
        p->height = p->height + q->height_mod;
        p->falling_accel = p->falling_accel + q->falling_accel_mod;
        p->falling_speed = p->falling_speed + q->falling_speed_mod;
        e->vel = v2_mul(e->vel, q->velocity_multi);
        p->flags |= q->flags;
        e->parent = npc;
        if (ne->flags & 0x80) {
            e->vel = v2_mul(e->vel, 0.5f);
            p->flags |= 0x1000000;
        }
        if (ne->flags & 0x100) {
            p->flags |= 0x80;
            e->parent = npc;
        }
        if (ne->flags & 0x20000000) {
            p->flags |= 0x80000000;
        }
        assert(!ne->u.npc.champion);
    }
    return last;
}

// Entity_NPC::ai_gaper: the gaper family (10, 208, 252, 257, 284, 302)
IS_FN IS_NOINLINE void is_ai_gaper(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    // a gaper drops queued damage from an NPC of its own type; the sim's only damage
    // source is the player's tears (type 2), which no NPC type can equal
    if (n->state == 0) {
        if (t == 0x12e) {
            e->invincible = 1;
            e->flags |= 1;
            n->state = 4;
            n->state_frame = 0;
        } else {
            n->state = 4;
            n->state_frame = 0;
            if (t != 0x101 && t != 0xd0) {
                if (t == 10 && e->variant == 2) {
                    is_sprite_play_overlay(&e->sprite, IS_AN_Head, 0);
                } else {
                    is_sprite_set_overlay_frame(&e->sprite, IS_AN_Head, 0);
                }
            }
        }
        is_sprite_set_frame_named(&e->sprite, IS_AN_WalkVert, 0);
        if (t == 0x12e) {
            e->ent_coll = 2;
            n->i1 = (int)is_random_n(&g->mt, 0x3c) + 0x5a;
            if (e->variant == 10) {
                is_sprite_play_overlay(&e->sprite, IS_AN_HeadIdle, 0);
            }
        }
        return;
    }
    if (e->dead) {
        if (e->hp <= -25.0f) {
            return;
        }
        if (is_random_n(&g->mt, 2) != 0) {
            return;
        }
        if (t == 10) {
            int r = (int)is_random_n(&g->mt, 3);
            is_npc_morph(g, s, 0xb, r == 0 && e->variant != 2, 0, -1);
            e->dead = 0;
            n->projectile_cooldown = (int)is_random_n(&g->mt, 0x14) + 0x14;
            e->hp = e->max_hp;
            return;
        }
        if (t == 0xd0) {
            if (e->variant == 1) {
                is_npc_morph(g, s, 0xd2, 0, 0, -1);
                e->dead = 0;
                e->hp = e->max_hp;
            } else if (e->variant == 2) {
                // the blood explosion: SubType 1 (it damages the player) for 150 frames
                uint32_t seed = is_mt_u32(&g->mt);
                int c = is_spawn(g, 1000, 0x33, 1, e->pos, v2(0, 0), s, seed);
                IsEffect* cf = &g->ent[c].u.eff;
                cf->timeout = 0x96;
                cf->lifespan = 0x96;
            }
            return;
        }
        if (t == 0x101 && e->variant == 0) {
            is_npc_morph(g, s, 0xd0, 0, 0, -1);
            e->dead = 0;
            e->hp = e->max_hp;
        }
        return;
    }
    if (t == 0x101 || t == 0xd0) {
        if (n->state == 4) {
            if (n->state_frame < 100) {
                n->state_frame++;
            }
            V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
            if (v2_len_sq(d) < 40000.0f && is_random_n(&g->mt, 0x78) == 0
                    && 99 < n->state_frame) {
                is_sound(g, 0xa7, 5);
                float vx = e->vel.x, vy = e->vel.y;
                n->state = 8;
                n->state_frame = 0;
                if (fabsf(vy) < fabsf(vx)) {
                    is_sprite_play(&e->sprite, IS_AN_AttackHori, 0);
                    e->flip_x = vx <= 0.0f && vx != 0.0f;
                } else {
                    is_sprite_play(&e->sprite, IS_AN_AttackVert, 0);
                }
                return;
            }
        } else if (n->state == 8) {
            if (t == 0x101 && e->variant == 0) {
                if (is_sprite_event(&e->sprite, IS_EV_Target)) {
                    V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
                    e->target_pos = v2_norm(d);
                }
                if (is_sprite_event_seen(&e->sprite, IS_EV_Shoot)
                        && !is_sprite_event_seen(&e->sprite, IS_EV_Stop)) {
                    int f = n->state_frame;
                    if (f == 0) {
                        is_sound(g, 0xd4, 2);
                        is_sound(g, 0x25, 2);
                    }
                    V2 at = v2_add(e->pos, v2_mul(e->target_pos, (float)f * 25.0f));
                    // the attack's red creep: 15 frames, its scale from the attack's frame
                    uint32_t cseed = is_mt_u32(&g->mt);
                    int c = is_spawn(g, 1000, 0x17, 0, at, v2(0, 0), s, cseed);
                    IsEffect* cf = &g->ent[c].u.eff;
                    float fs = (float)n->state_frame * 0.07f + 0.9f;
                    cf->sprite_scale = v2(fs, fs);
                    cf->timeout = 0xf;
                    cf->lifespan = 0xf;
                    is_effect_update(g, c);
                    is_hook(g, 'E', c);
                    // its poof (rotated and dropped) and the stain under it
                    is_mt_u32(&g->mt);
                    is_cosmetic_effect(g, 2);
                    (void)is_random(&g->mt);    // SpriteRotation = Random() * 360
                    (void)is_random(&g->mt);    // PositionOffset.Y = -16 * Random()
                    is_mt_u32(&g->mt);
                    is_cosmetic_effect(g, 7);
                    is_hook(g, 'U', 7);
                    n->state_frame++;
                }
            } else if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                // 0x101 with a variant fires its own 0xd5 burst; the plain gapers puff
                assert(t != 0x101);
                is_butter_bean_fart(g, e->pos, 120.0f, s, 1);
                if (e->variant == 1) {
                    IsParams q = is_params(g);
                    q.scale = 1.5f;
                    q.flags = 3;
                    V2 v = v2_resize(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos), 7.0f);
                    int16_t out[IS_MAX_SHOTS];
                    is_fire_projectiles(g, s, e->pos, v, 0, &q, out);
                }
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 4;
                n->state_frame = 0;
            }
            e->friction = e->friction * 0.4f;
            return;
        }
    } else if (t == 0x11c) {
        if (n->state == 8) {
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                IsParams q = is_params(g);
                q.circle_angle = (float)((double)q.circle_angle * 3.141592653589793);
                V2 v = v2_resize(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos), 7.0f);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v, 0, &q, out);
            }
            if (is_sprite_overlay_finished(&e->sprite, -1)) {
                n->state = 4;
                n->state_frame = 0;
                is_sprite_set_overlay_frame(&e->sprite, IS_AN_Head, 0);
            }
            e->friction = e->friction * 0.4f;
        }
    }
    if (t == 0x12e && n->state == 0x10) {
        n->ai_speed = e->variant == 10 ? 0.48f : 0.6f;
    } else {
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        n->ai_speed = 0.6f;
        if (t == 0x101 || t == 0xd0) {
            n->ai_speed = t == 0xd0 && e->variant == 2 ? 0.33f : 0.3f;
        } else if (t == 0x12e) {
            n->ai_speed = 0.6f;
        } else if (t == 0xfc) {
            n->ai_speed = 0.9f;
        } else if (e->variant == 1 || t == 0x11c) {
            n->ai_speed = 0.498f;
        } else if (e->variant == 2) {
            n->ai_speed = 0.5478f;
            is_sprite_play_overlay(&e->sprite, IS_AN_Head, 0);
        } else if (0 < is_sprite_overlay_frame(&e->sprite)) {
            n->ai_speed = n->ai_speed * 1.2f;
        }
        if (t == 0x12e && e->variant == 10) {
            n->ai_speed = 0.48f;
        }
    }
    if (!(e->flags & 0x1000800)) {
        is_pf_find_grid_path(g, s, is_calc_target_position(g, e), n->ai_speed,
            t == 0x12e ? 100 : 900, 1);
    } else {
        is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
        float f = e->friction * 0.8f;
        e->friction = f;
        if ((t == 0x101 || t == 0xd0) && 0 < n->pf.evade) {
            e->friction = f * 0.8f;
        }
    }
    // when the target is in plain sight the NPC mostly just walks on; the occasional roll
    // plays its sound, and both arms meet again at the "Head"/0x11c block below
    if (n->pf.direct != 0 && is_random_n(&g->mt, 3) == 0) {
        t = e->type;
        if (t == 0x101 || t == 0xd0) {
            is_sound(g, 0x74, 0x3c);
        } else if (t != 0x12e) {
            is_sound(g, 0xa5, 0x28);
        } else if (n->state == 0x10) {
            goto disperse;
        } else if (e->variant != 10) {
            is_sound(g, 0xa5, 0x3c);
        }
    }
    {
        t = e->type;
        if (e->variant == 0 && n->pf.direct != 0) {
            if (t == 0xd0 || t == 0x101) {
                return;
            }
            if (t == 0x12e) {
                goto disperse;
            }
            if (is_sprite_overlay_frame(&e->sprite) < 1) {
                is_sprite_play_overlay(&e->sprite, IS_AN_Head, 1);
            }
            t = e->type;
        }
        if (t == 0x11c) {
            if (is_frame(g, e, 7, e->index)) {
                // the head gaper's red creep: sized after the spawn (it reads the scale on
                // its first update) with a 20-frame life, then updated at once
                uint32_t seed = is_mt_u32(&g->mt);
                int c = is_spawn(g, 1000, 0x16, 0, e->pos, v2(0, 0), s, seed);
                IsEffect* cf = &g->ent[c].u.eff;
                float f = is_random(&g->mt) * 0.3f + 0.2f;
                cf->sprite_scale = v2(f, f);
                cf->timeout = 0x14;
                cf->lifespan = 0x14;
                is_effect_update(g, c);
                is_hook(g, 'E', c);
            }
            if (n->pf.direct == 0 || n->state != 4) {
                if (0 < n->projectile_cooldown) {
                    n->projectile_cooldown--;
                }
            } else if (is_random_n(&g->mt, 0x1e) == 0) {
                if (n->projectile_cooldown < 1) {
                    V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
                    if (v2_len_sq(d) < 40000.0f) {
                        n->state = 8;
                        n->projectile_cooldown = 0x3c;
                        is_sprite_play_overlay(&e->sprite, IS_AN_Attack, 0);
                    }
                } else {
                    n->projectile_cooldown--;
                }
            } else if (0 < n->projectile_cooldown) {
                n->projectile_cooldown--;
            }
            t = e->type;
        }
        if (t != 0x12e) {
            return;
        }
    }
disperse:
    if (is_alive_enemy_count(g, e) < 1 && (!g->room_plates || g->room.clear_countdown < 9)) {
        if (n->state != 0x12) {
            n->state = 0x12;
            n->state_frame = 0;
            e->ent_coll = 0;
            if (e->variant == 10) {
                is_sprite_remove_overlay(&e->sprite);
            }
        }
    } else if (n->state == 4) {
        if (e->variant != 10) {
            int i = n->i1;
            n->i1 = i - 1;
            if (-1 < i) {
                return;
            }
            n->state = 0x10;
            is_sprite_play(&e->sprite, IS_AN_Pant, 0);
            n->i1 = (int)is_random_n(&g->mt, 4) * 0x15 + 0x2a;
        } else {
            is_sprite_play_overlay(&e->sprite, n->i2 != 1 ? IS_AN_ShootAndRotate2
                : IS_AN_ShootAndRotate1, 0);
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                is_sound(g, 0x106, 0);
                IsParams q = is_params(g);
                q.height_mod = -15.0f;
                q.falling_accel_mod = 0.3f;
                V2 v = v2(10.0f, 0.0f);
                V2 at = v2_add(e->pos, v2_mul(e->vel, 2.0f));
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, at, v, (n->i2 != 1) + 6, &q, out);
            }
            if (is_sprite_overlay_finished(&e->sprite, -1)) {
                n->i2 = 1 - n->i2;
            }
        }
    } else if (n->state == 0x10) {
        e->vel = v2_mul(e->vel, 0.0f);   // Vector2 *= 0.0: signed zeros survive
        int i = n->i1;
        n->i1 = i - 1;
        if (i < 1) {
            n->state = 4;
            n->i1 = (int)is_random_n(&g->mt, 0x3c) + 0x5a;
        }
    }
}


// Entity_NPC::ai_gusher: the gusher family (11, 210, 211, 238, 280): a blood shot in the
// direction of travel, splats behind, and a body that throws spiders
IS_FN IS_NOINLINE void is_ai_gusher(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    if (n->state == 0) {
        n->state = 4;
        n->projectile_cooldown = (int)is_random_n(&g->mt, 0x14) + 0x14;
        return;
    }
    if (e->dead && t == 0xd2) {
        if (e->hp <= -25.0f) {
            return;
        }
        if (is_random_n(&g->mt, 2) != 0) {
            return;
        }
        is_npc_morph(g, s, 0xd3, 0, 0, -1);
        e->dead = 0;
        e->hp = e->max_hp;
        return;
    }
    if (t == 0xee && 0.0f < e->damage_taken) {
        // the 238 champion drops queued damage it is immune to; sources are the player's
        // tears, which that test never matches
    }
    is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
    if (t == 0xb || t == 0xee) {
        is_sprite_play_overlay(&e->sprite, IS_AN_Blood, 0);
        if (0 < n->projectile_cooldown || (e->flags & 0x1000a00)) {
            n->projectile_cooldown--;
        } else {
            float len = v2_len(e->vel);
            if (0.0f < len) {
                V2 dir = v2_div(e->vel, len);
                if (t == 0xb) {
                    n->projectile_cooldown = (int)is_random_n(&g->mt, 0x14) + 0x28;
                }
                IsParams q = is_params(g);
                q.falling_speed_mod = -5.0f;
                q.falling_accel_mod = 0.3f;
                if (t == 0xee) {
                    n->projectile_cooldown = (int)is_random_n(&g->mt, 0x1e) + 0x3c;
                    q.flags |= 2;
                }
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2_mul(dir, 5.0f), 0, &q, out);
                is_sound(g, 0xb2, 2);
            }
        }
    } else if (t == 0xd2) {
        if (0 < n->projectile_cooldown || (e->flags & 0x1000a00)) {
            n->projectile_cooldown--;
        } else if (0.0f < v2_len(e->vel)) {
            n->projectile_cooldown = (int)is_random_n(&g->mt, 0x1e) + 0x1e;
            IsParams q = is_params(g);
            q.height_mod = -15.0f;
            q.falling_speed_mod = 5.0f;
            q.offset = v2(0.0f, 5.0f);  // its shots start below it
            is_fire_boss_projectiles(g, s, (int)is_random_n(&g->mt, 3) + 3, v2(0, 0), 10.0f, &q);
            is_sound(g, 0xb2, 2);
        }
    }
    e->friction = e->friction * 0.75f;
    if (!(e->flags & 0x1000800)) {
        is_pf_move_randomly(g, s, 0);
    } else {
        is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
        if (0 < n->pf.evade) {
            e->friction = e->friction * 0.8f;
        }
    }
    if (is_frame(g, e, 10, 0)) {
        if (t == 0xd3) {
            // the gusher dribbles a small blood creep every 10th frame
            uint32_t seed = is_mt_u32(&g->mt);
            int w = is_spawn(g, 1000, 0x16, 0, e->pos, v2(0, 0), s, seed);
            IsEffect* wf = &g->ent[w].u.eff;
            float r = is_random(&g->mt) * 0.3f + 0.2f;
            wf->sprite_scale = v2(r, r);
            is_effect_update(g, w);
            is_hook(g, 'E', w);
        } else {
            if (t == 0xd2) {
                is_make_splat(g, e->pos, is_random(&g->mt) * 0.4f + 0.4f);
            }
            if (t == 0xee) {
                is_make_splat(g, e->pos, is_random(&g->mt) * 0.3f + 0.2f);
            } else {
                is_make_splat(g, e->pos, is_random(&g->mt) * 0.3f + 0.2f);
            }
        }
    }
    if (t == 0x118) {
        int every = ((int)is_random_n(&g->mt, 2) + 1) * 0x5a;
        if (is_frame(g, e, every, e->index) && is_alive_enemy_count(g, e) < 5) {
            is_throw_spider(g, s, e->pos, v2(0, 0), 0, -30.0f);
            is_sound(g, 0xb5, 2);
        }
    }
    if ((uint32_t)(t - 0xd2) < 2 && is_frame(g, e, 0x32, e->index)
            && is_random_n(&g->mt, 2) == 0) {
        is_sound(g, 3, 2);
    }
}

// Entity_NPC::ai_clotty: the clotty family (15, 282): hops randomly, then spits
// (Mega Clotty shoots a ring or spawns clots, and splits into two on death)
IS_FN IS_NOINLINE void is_ai_clotty(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    if (is_frame(g, e, 5, e->index)) {
        is_make_splat(g, e->pos, is_random(&g->mt) * 0.7f + 0.5f);
    }
    if (e->dead && t == 0x11a) {
        for (int i = 2; i != 0; i--) {
            uint32_t seed = is_mt_u32(&g->mt);
            V2 off = v2_mul(is_random_unit_vector(g), 20.0f);
            is_spawn(g, 0xf, 0, 0, v2_add(e->pos, off), v2(0, 0), s, seed);
        }
    }
    uint32_t st = n->state;
    e->friction = e->friction * 0.9f;
    if (st < 3 || (st != 8 && st >= 5)) {
        n->ed0 = 0x1e;
        n->state = is_random_n(&g->mt, 2) == 0 ? 4 : 5;
        is_sprite_play(&e->sprite, IS_AN_Hop, 0);
        return;
    }
    if (st < 5) {
        n->ed0 = 0x1e;
        is_anim_walkframe(n, e, IS_AN_Hop, IS_AN_Hop, 0.5f);
        if (!(e->flags & 0x1000800) || (e->flags & 0x720)) {
            if (is_pf_move_randomly(g, s, 0) && !(e->flags & 0x200)) {
                n->state = 8;
                n->state_frame = 0;
            }
        } else {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            if (0 < n->pf.evade) {
                e->friction = e->friction * 0.8f;
            }
        }
        if (t != 0x11a) {
            return;
        }
        e->friction = e->friction * 0.85f;
        return;
    }
    int ed0;
    if (!is_sprite_finished(&e->sprite, -1)) {
        ed0 = (int)is_random_n(&g->mt, 0x1e);
        if (ed0 == 0 || 0 < (ed0 = n->ed0)) {
            n->state_frame++;
            is_sprite_play(&e->sprite, IS_AN_Attack, 0);
            if (t == 0x11a) {
                if (n->state_frame == 0x1e) {
                    is_sound(g, 0x30, 2);
                    if (is_random_n(&g->mt, 4) != 0) {
                        IsParams q = is_params(g);
                        q.circle_angle = is_random(&g->mt) * 360.0f - 180.0f;
                        int16_t out[IS_MAX_SHOTS];
                        is_fire_projectiles(g, s, e->pos, v2(10.0f, 6.0f), 9, &q, out);
                    } else if (is_random_n(&g->mt, 3) == 0 && is_alive_enemy_count(g, e) < 5) {
                        if (is_random_n(&g->mt, 3) == 0) {
                            uint32_t seed = is_mt_u32(&g->mt);
                            V2 at = is_find_free_spawn(g, e->pos, 40.0f, 0);
                            int sp = is_spawn(g, 0x18, 0, 0, at, v2(0, 0), s, seed);
                            is_sprite_play(&g->ent[sp].sprite, IS_AN_ReGen, 0);
                            g->ent[sp].u.npc.state = 3;
                            assert(0);  // ai_globin is another slice's
                        } else {
                            uint32_t seed = is_mt_u32(&g->mt);
                            V2 at = is_find_free_spawn(g, e->pos, 40.0f, 0);
                            is_spawn(g, 0xf, 0, 0, at, v2(0, 0), s, seed);
                        }
                    } else {
                        // the mega clotty's four creeps, each sized by a fresh scale the
                        // spawner sets after the spawn (so the first update takes it)
                        for (int i = 4; i != 0; i--) {
                            uint32_t seed = is_mt_u32(&g->mt);
                            float dist = is_random(&g->mt) * 40.0f;
                            V2 at = v2_add(e->pos,
                                v2_mul(is_random_unit_vector(g), dist));
                            int c = is_spawn(g, 1000, 0x16, 0, at, v2(0, 0), s, seed);
                            IsEffect* cf = &g->ent[c].u.eff;
                            float sc = is_random(&g->mt) * 0.5f + 1.0f;
                            cf->sprite_scale = v2(sc, sc);   // Vector2::One * sc
                            cf->timeout = 0xd2;
                            cf->lifespan = 0xd2;
                        }
                    }
                }
            } else if (n->state_frame == 8) {
                // the plain clotties spit four tears along their facing axis
                int mode = e->variant == 0 ? 6 : e->variant == 2 ? 8 : 7;
                IsParams q = is_params(g);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2(7.0f, 0.0f), mode, &q, out);
            }
            ed0 = n->ed0;
            n->ed0 = ed0 - 1;
            return;
        }
    } else {
        n->ed0 = n->ed0 - 1;
        n->state = 4;
        return;
    }
    n->state = 4;
    n->ed0 = ed0 - 1;
}

// Entity_NPC::ai_mulligan: Mulligan (16) walks at the player and bursts into flies; the
// Mulligoon shoots and leaves a bomb, the Mulliboom chases and explodes (bombs and blast
// damage belong to the bombs slice)
IS_FN IS_NOINLINE void is_ai_mulligan(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 16);
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    V2 target = is_calc_target_position(g, e);
    if (n->state == 4) {
        if (e->variant == 2) {
            is_pf_find_grid_path(g, s, target, 1.2f, 0, 1);
            if (is_frame(g, e, 5, 0)) {
                V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
                if (v2_len_sq(d) < 1600.0f) {
                    is_kill(g, e);
                }
            }
            e->friction = e->friction * 0.9f;
        } else {
            is_pf_evade_target(g, s, target);
            if (0 < n->pf.evade && 10 < is_frame_count(g, e)) {
                int r = (int)is_random_n(&g->mt, 100);
                is_sound(g, 0x8f, r + 0x2d);
            }
            e->friction = e->friction * 0.8f;
        }
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        int eye = 0 < n->pf.evade && e->variant != 2;
        if (!is_sprite_playing(&e->sprite, -1)) {
            is_sprite_set_overlay_frame(&e->sprite, eye ? IS_AN_WalkOpenEye : IS_AN_Walk, 0);
        } else {
            is_sprite_play_overlay(&e->sprite, eye ? IS_AN_WalkOpenEye : IS_AN_Walk, 0);
        }
        if (e->grid_hit && is_random_n(&g->mt, 300) == 0 && e->variant != 2) {
            is_sprite_play_overlay(&e->sprite, IS_AN_Explode, 0);
            n->state = 5;
        }
    } else if (n->state == 5) {
        e->friction = e->friction * 0.8f;
        if (is_sprite_overlay_finished(&e->sprite, -1)) {
            is_bomb_damage(g, e->pos, 40.0f, 60.0f, 1, s, 0, 4, 0);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x12);
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(7.0f, 0.0f), 6, &q, out);
            is_kill(g, e);
        }
    }
    if (e->dead) {
        if (e->variant == 2) {
            is_bomb_damage(g, e->pos, 40.0f, 60.0f, 1, s, 0, 4, 0);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x12);
        } else if (e->variant == 1) {
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(7.0f, 0.0f), 7, &q, out);
            uint32_t seed = is_mt_u32(&g->mt);
            (void)seed;
            assert(0);  // the bomb it leaves (type 4)
        } else if (-10.0f < e->hp) {
            for (int i = 4; i != 0; i--) {
                int type = 0x12;
                uint32_t r = is_random_n(&g->mt, 0xb);
                if (r < 8) {
                    type = (r == 7) + 0xd;
                }
                double r1 = (double)is_random(&g->mt);
                float a = (float)(r1 * 3.141592653589793 + r1 * 3.141592653589793);
                float r2 = is_random(&g->mt);
                float sn = is_sinf(a), cs = is_cosf(a);
                V2 off = v2(cs * r2 * 6.0f, sn * r2 * 6.0f);
                uint32_t seed = is_mt_u32(&g->mt);
                int sp = is_spawn(g, type, 0, 0, v2_add(e->pos, off), v2(0, 0), s, seed);
                g->ent[sp].flags &= ~4ull;
            }
        }
    }
}

// Entity_NPC::ai_maggot_leech: the Maggot (0x15), the Charger and its Drowned (0x17/1) and
// Dank (0x17/2) variants, the 0x37 chargers, the Spitty (0x1f) and the Holy Leech (0xf3).
// A dead 0x37 with a variant explodes (BombDamage 40/60, line-checked, flags 4) into an
// explosion; the Drowned Charger fires an eight-shot on death and walks slower; the Dank
// Charger charges along v1, steers by it and leaves a creep. The 0xed boss shares this
// function in the game and stays asserted, as does the climbable host (0x191).
IS_FN IS_NOINLINE void is_ai_maggot_leech(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    assert(t == 0x15 || t == 0x17 || t == 0x37 || t == 0x1f || t == 0xf3);
    for (int i = 0; i < g->n_order; i++) {
        assert(g->ent[g->order[i]].type != 0x191);  // the climbable host
    }
    if (e->dead) {
        if (t == 0x37 && e->variant != 0) {
            is_bomb_damage(g, e->pos, 40.0f, 60.0f, 1, s, 0, 4, 0);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
        } else if (t == 0x17 && e->variant == 1) {
            IsParams q = is_params(g);   // Reset's Random() is the circle angle
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(8.0f, 0.0f), 7, &q, out);
        }
    }
    if (n->state == 0) {
        if (t == 0x37 && e->variant == 2) {
            // the variant 0x37 charger drags an Eternal Fly along
            uint32_t seed = is_mt_u32(&g->mt);
            int c = is_spawn(g, 0x60, 0, 0, e->pos, v2(0, 0), s, seed);
            g->ent[c].parent = s;
        }
        if (t == 0x37) {
            e->grid_coll = IS_EGC_WALLS;
        }
        n->state = 4;
        return;
    }
    int fly = t == 0x17 && e->variant == 2;
    int charge = t == 0x17 || t == 0x37;
    if (g->ent[is_player_target(g, e)].type == 1 && (e->flags & 0x20000000)) {
        charge = 0;   // a charmed charger does not charge the player
    }
    float speed = 0.75f;
    if (t != 0x15) {
        speed = 0.85f;
        if (t != 0x37) {
            if (t == 0x1f || t == 0xf3) {
                speed = 0.72f;
            } else if (t == 0x17 && e->variant == 1) {
                speed = 0.54f;
            } else {
                speed = 0.6f;
            }
        }
    }
    int gi = is_grid_index(&g->room, e->pos);
    if ((uint32_t)gi < 0x1c0) {
        is_room_set_grid_path(&g->room, gi, 900);
    }
    V2 src = e->vel;
    if (fly && (n->state == 8 || n->state == 0x10)) {
        src = n->v1;   // the charge steers by v1
    }
    int dir;
    if (fabsf(src.y) < fabsf(src.x)) {
        dir = 0;
        e->flip_x = src.x < 0.0f;
        if (src.x < 0.0f) {
            e->sprite_rotation = -e->sprite_rotation;
        }
    } else {
        dir = (0.0f <= src.y) + 1;   // 1 is up, 2 is down
    }
    int move = t == 0x37 ? (dir == 0 ? IS_AN_Hori : dir == 1 ? IS_AN_Up : IS_AN_Down)
        : t == 0xf3 ? (dir == 0 ? IS_AN_Move_Hori : IS_AN_Move_Vert)
        : (dir == 0 ? IS_AN_Move_Hori : dir == 1 ? IS_AN_Move_Up : IS_AN_Move_Down);
    int attack = dir == 0 ? IS_AN_Attack_Hori : dir == 1 ? IS_AN_Attack_Up
        : IS_AN_Attack_Down;
    if (n->state == 3) {
        assert(0);   // the 0xed boss's charge end
    } else if (n->state == 4) {
        is_sprite_play(&e->sprite, move, 0);
        is_pf_move_randomly_axis_aligned(g, s, speed, 0);
        e->friction = e->friction * 0.85f;
        e->vel.y = e->vel.y * 0.9647058f;
        if (charge && is_frame(g, e, 4, e->index)) {
            V2 cell = is_grid_pos(&g->room, gi);
            float random = is_random(&g->mt);
            int player = is_player_target(g, e);
            V2 lead = v2_mul(v2_mul(g->ent[player].vel, random), 16.0f);
            V2 target = v2_add(is_calc_target_position(g, e), lead);
            target = is_clamped_position_margins(&g->room, target, 20, 20, 20, 20);
            V2 d = v2_sub(target, cell);
            if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f)
                    && (t == 0x37 || v2_len_sq(d) < 40000.0f)
                    && is_check_line(&g->room, cell, target, t == 0x37 ? 2 : 0, 0, 0, 0)
                    && !(e->flags & 0x1000a00)) {
                is_sound(g, t == 0x37 ? 0xdd : 0xe0, 20);
                n->v1 = v2_mul(is_axis_unit(d), t == 0x37 ? 1.55f : 1.3f);
                if (t == 0x17 && e->variant == 1) {
                    n->v1 = v2_mul(n->v1, 0.9f);
                }
                if (fly) {
                    n->v1 = v2_mul(n->v1, 14.0f);
                }
                n->state = 8;
                n->state_frame = 0;
                if (fly) {
                    int alert;
                    if (fabsf(n->v1.y) < fabsf(n->v1.x)) {
                        alert = 0;
                        e->flip_x = n->v1.x < 0.0f;
                        if (n->v1.x < 0.0f) {
                            e->sprite_rotation = -e->sprite_rotation;
                        }
                    } else {
                        alert = (0.0f <= n->v1.y) + 1;
                    }
                    is_sprite_play(&e->sprite, alert == 0 ? IS_AN_Alert_Hori
                        : alert == 1 ? IS_AN_Alert_Up : IS_AN_Alert_Down, 0);
                }
            }
        }
        if ((t == 0x1f || t == 0xf3)
                && is_random_n(&g->mt, 35) == 0 && !(e->flags & 0x1000a80)) {
            n->state = 9;
            n->state_frame = 0;
            n->i1 = dir;
            int spit = n->i1 == 0 ? IS_AN_Attack_Hori
                : t == 0xf3 || n->i1 == 2 ? IS_AN_Attack_Down : IS_AN_Attack_Up;
            is_sprite_play(&e->sprite, spit, 1);
        }
    } else if (n->state == 8) {
        if (fly) {
            e->friction = e->friction * 0.8f;
            if (is_sprite_finished(&e->sprite, -1)) {
                is_sprite_play(&e->sprite, attack, 0);
            }
            // the charge only lers its way while the current animation loops
            if (e->sprite.base.anim >= 0
                    && IS_TAB(IS_ANIMS)[e->sprite.base.anim].loop) {
                if (e->grid_hit) {
                    n->v1 = v2_mul(n->v1, -1.0f);
                }
                if (n->state_frame < 0x2e || 2.0f <= v2_len(n->v1)) {
                    e->friction = 1.0f;
                    e->vel = v2(is_lerp(e->vel.x, n->v1.x, 0.8f),
                        is_lerp(e->vel.y, n->v1.y, 0.8f));
                    n->v1 = v2_mul(n->v1, is_map_to_range((float)n->state_frame,
                        10.0f, 80.0f, 1.0f, 0.94f, 1));
                    V2 cell = is_grid_pos(&g->room, gi);
                    if (fabsf(e->vel.y) <= fabsf(e->vel.x)) {
                        e->pos.y = e->pos.y * 0.9f + cell.y * 0.1f;
                    } else {
                        e->pos.x = e->pos.x * 0.9f + cell.x * 0.1f;
                    }
                    is_sprite_play(&e->sprite, attack, 0);
                } else {
                    is_pf_reset_movement_target(n);
                    is_sprite_play(&e->sprite, dir == 0 ? IS_AN_Recover_Hori
                        : dir == 1 ? IS_AN_Recover_Up : IS_AN_Recover_Down, 0);
                    n->state = 0x10;
                }
                if (is_random_n(&g->mt, 10) == 0) {
                    is_make_splat(g, e->pos, is_random(&g->mt) * 0.5f + 0.2f);
                }
                if (!is_frame(g, e, 3, 0)) {
                    uint32_t seed = is_mt_u32(&g->mt);
                    int w = is_spawn(g, 1000, 0x1a, 0, e->pos, v2(0, 0), s, seed);
                    IsEffect* wf = &g->ent[w].u.eff;
                    g->ent[w].parent = s;
                    wf->sprite_scale = v2(0.8f, 0.8f);
                    wf->timeout = 0x5a;
                    wf->lifespan = 0x5a;
                    is_effect_update(g, w);
                    is_hook(g, 'E', w);
                }
            }
        } else {
            assert(t == 0x17 || t == 0x37);
            // the reset when the charge hit a wall, a tear or too slowly
            if (e->grid_hit || (e->flags & 0x1000a00)
                    || ((e->flags & 0x80) && v2_len(e->vel) < 3.0f)) {
                is_pf_reset_movement_target(n);
                n->state = 4;
                n->state_frame++;
                return;
            }
            e->friction = e->friction * (t == 0x17 ? 0.8f : 0.9f);
            e->vel = v2_add(e->vel, v2_div(n->v1, e->friction));
            V2 cell = is_grid_pos(&g->room, gi);
            if (fabsf(e->vel.y) <= fabsf(e->vel.x)) {
                e->pos.y = e->pos.y * 0.9f + cell.y * 0.1f;
            } else {
                e->pos.x = e->pos.x * 0.9f + cell.x * 0.1f;
            }
            is_sprite_play(&e->sprite, t == 0x37 ? (dir == 0 ? IS_AN_Hori
                : dir == 1 ? IS_AN_Up : IS_AN_Down) : attack, 0);
        }
    } else if (n->state == 9) {
        assert(t == 0x1f || t == 0xf3);
        e->friction = e->friction * 0.85f;
        if (n->state_frame == 8) {
            is_sound(g, 0xb2, 2);
            is_sound(g, 0x13f, 2);
            IsParams q = is_params(g);
            q.height_mod = 14.0f;
            q.falling_speed_mod = -0.08f;
            int axis = n->i1 == 0 ? (e->flip_x ? 0 : 2) : n->i1 == 1 ? 1 : 3;
            V2 shot = v2_mul(is_axis_dir(axis), 8.0f);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, shot, 0, &q, out);
            if (t == 0xf3) {
                is_fire_projectiles(g, s, e->pos, v2(-shot.x, -shot.y), 0, &q, out);
            }
        } else if (22 < n->state_frame) {
            n->state = 4;
        }
    } else if (n->state == 0x10) {
        e->friction = e->friction * 0.8f;
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
        }
    }
    n->state_frame++;
}


// Entity_NPC::ai_hive for the hive (22) and the small hive (205): wanders while the
// player is close (with the head overlay walking), shoots a fly (a spider for the small
// hive) at a player in sight, and bursts into flies on death (into spiders and a hopper
// for the small hive). Variant 1 is the black hive that spawns leeches.
IS_FN IS_NOINLINE void is_ai_hive(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    assert(t == 0x16 || t == 0xcd);
    if (n->state == 0) {
        n->state = 4;
        n->projectile_cooldown = 0;
        return;
    }
    if (n->state == 4) {
        is_pf_evade_target(g, s, is_calc_target_position(g, e));
        if (0 < n->pf.evade) {
            is_sound(g, 0x8f, is_random_n(&g->mt, 100) + 0x2d);
        }
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        if (!is_sprite_playing(&e->sprite, -1)) {
            is_sprite_set_overlay_frame(&e->sprite, IS_AN_HeadWalk, 0);
        } else {
            is_sprite_play_overlay(&e->sprite, IS_AN_HeadWalk, 0);
        }
        e->friction = e->friction * 0.8f;
        if (t == 0x16 && e->variant == 1) {
            e->friction = e->friction * 0.95f;
        }
    } else if (is_sprite_overlay_finished(&e->sprite, -1)) {
        n->state = 4;
    }
    if (n->projectile_cooldown < 2) {
        int r = is_random_n(&g->mt, 5);
        if (r + 3 < is_alive_enemy_count(g, e)) {
            n->projectile_cooldown = n->projectile_cooldown + 0x14 + is_random_n(&g->mt, 0x32);
        }
    }
    V2 d;           // declared before the gotos (C++ forbids jumping over initializations)
    float len;
    if (n->pf.evade < 1) {
        goto death;
    }
    if (0 < n->projectile_cooldown) {
        n->projectile_cooldown--;
        goto death;
    }
    d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
    len = v2_len(d);
    if (300.0f <= len || (e->flags & 0x1000a00)) {
        n->projectile_cooldown = 3;
        goto death;
    }
    if (!is_check_line(&g->room, g->ent[is_player_target(g, e)].pos, e->pos, 2, 0, 0, 0)) {
        n->projectile_cooldown = 7;
        goto death;
    }
    if (t == 0x16) {
        is_sound(g, 0x9e, 2);
        n->projectile_cooldown = 0x4b;
    } else {
        is_sound(g, 0x9f, 2);
        n->projectile_cooldown = is_random_n(&g->mt, 0x14) + 0x82;
    }
    is_sprite_play_overlay(&e->sprite, IS_AN_HeadAttack, 1);
    n->state = 8;
    e->flip_x = d.x < 0.0f;
    if (t == 0x16 && e->variant == 1) {
        // the black hive spits a leech that is not appearing
        uint32_t seed = is_mt_u32(&g->mt);
        int sp = is_spawn(g, 0x17, 1, 0, e->pos, v2(0, 0), s, seed);
        g->ent[sp].flags &= ~4ull;
    } else {
        uint32_t seed = is_mt_u32(&g->mt);
        int sp = is_spawn(g, t != 0x16 ? 0x55 : 0x12, 0, 0, e->pos, v2(0, 0), s, seed);
        g->ent[sp].x54c = 1;
        g->ent[sp].flags &= ~4ull;
    }
death:
    if (e->dead && -20.0f < e->hp) {
        int alive = is_alive_enemy_count(g, e);
        int cnt = (int)ceilf(4.0f / ((float)alive * 0.2f + 1.0f));
        if (t == 0x16 && e->variant == 1) {
            int r = is_random_n(&g->mt, 3);
            if (cnt <= r) {
                cnt = r;
            }
        }
        if (cnt != 0) {
            if (t == 0x16) {
                for (int i = 0; i < cnt; i++) {
                    int r = is_random_n(&g->mt, 0xb);
                    int type = r < 8 ? 13 + (r == 7) : 0x12;
                    if (e->variant == 1) {
                        type = 0x17;
                    }
                    // (float)((double)Random() * pi * 2): the game doubles the product
                    float ang = (float)((double)is_random(&g->mt) * 3.141592653589793 * 2.0);
                    float spd = is_random(&g->mt) * 6.0f;
                    if (!(2.0f < spd)) {
                        spd = 2.0f;
                    }
                    V2 off = v2(is_cosf(ang) * spd, is_sinf(ang) * spd);
                    uint32_t seed = is_mt_u32(&g->mt);
                    int sp = is_spawn(g, type, e->variant == 1, 0, v2_add(e->pos, off),
                        v2(0, 0), s, seed);
                    g->ent[sp].flags &= ~4ull;
                }
            } else {
                int r = is_random_n(&g->mt, 2);
                uint32_t seed = is_mt_u32(&g->mt);
                int sp = is_spawn(g, r == 0 ? 0x5e : 0x1d, r != 0, 0, e->pos, v2(0, 0), s, seed);
                g->ent[sp].flags &= ~4ull;
            }
        }
    }
}

// The queued damage an AI drops (ai_boil, ai_fred, ai_walking_boil, the mobile host): the
// entries flagged 4 whose source is neither the player nor fired by one (spawner types 1
// and 3), unless flagged 0x1000. Returns the damage that stays queued, which the boil
// family uses to reset its regeneration. Entity::Update still applies the entries one by
// one, so zeroing the amount is the whole effect (the +0x20 total keeps its stale value in
// the game too).
IS_FN float is_drop_refused_damage(IsEnt* e) {
    float kept = 0.0f;
    for (int i = 0; i < e->n_damage; i++) {
        IsDamage* d = &e->damage[i];
        if ((d->flags & 4) && d->src_type != 1 && d->src_spawner != 1 && d->src_spawner != 3
                && !(d->flags & 0x1000)) {
            d->amount = 0.0f;
        } else {
            kept = kept + d->amount;
        }
    }
    return kept;
}

// Entity::HasFullHealth
IS_FN int is_full_health(const IsEnt* e) {
    return e->max_hp <= e->hp;
}

// Room::GetRandomPosition(margin): two draws, a lerp inside the room's clamp rectangle,
// then GetClampedPosition with the margin on all four sides. Only the flat rooms: an L or
// I room samples its area rectangle instead.
IS_FN V2 is_room_random_position(IsGame* g, float margin) {
    const IsRoom* r = &g->room;
    assert(r->shape < 9);
    float rx = is_random(&g->mt);
    float ry = is_random(&g->mt);
    ry = is_lerp(r->top, r->bottom, ry);
    rx = is_lerp(r->left, r->right, rx);
    return is_clamped_position_margin(r, v2(rx, ry), margin, margin, margin, margin);
}

// Entity_NPC::ai_globin: the globin family (24 Globin, 278 Black Globin). It walks at the
// player (fleeing when frightened) at a speed set by its type and variant; the black
// globin throws a spider at the player whenever 5 HP of damage landed on it. On death the
// globin regenerates: the plain one plays "ReGen" with 10 HP and drifts while its body
// grows back (a variant-2 globin drops a spider on the way when the room has fewer than 7
// enemies), the black one splits into its body (0x118) and its head (0x117, at a free cell
// near it).
IS_FN void is_ai_globin(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    if (n->state == 0) {
        n->state = 4;
        n->v1.x = e->hp;   // the AI keeps the HP its last regeneration started from here
        return;
    }
    if (t == 0x116 && 5.0f < n->v1.x - e->hp) {
        n->v1.x = e->hp;
        V2 pl = g->ent[is_player_target(g, e)].pos;
        V2 at = v2(is_lerp(e->pos.x, pl.x, 0.75f), is_lerp(e->pos.y, pl.y, 0.75f));
        at = is_find_free_pickup_spawn(g, at, 0.0f, 0);
        is_throw_spider(g, s, e->pos, at, 0, -30.0f);
        is_sound(g, 0xb5, 2);
    }
    if (e->dead && t == 0x18 && e->variant == 2) {
        // the dank globin's body leaves a big blood creep, 2x scale, 0xd2 frames
        uint32_t seed = is_mt_u32(&g->mt);
        int w = is_spawn(g, 1000, 0x1a, 0, e->pos, v2(0, 0), s, seed);
        IsEffect* wf = &g->ent[w].u.eff;
        g->ent[w].parent = s;
        wf->sprite_scale = v2(2.0f, 2.0f);
        wf->timeout = 0xd2;
        wf->lifespan = 0xd2;
        is_effect_update(g, w);
        is_hook(g, 'E', w);
    }
    if (n->state == 4) {
        if (is_random_n(&g->mt, 10) == 0) {
            is_make_splat(g, e->pos, is_random(&g->mt) * 0.5f + 0.2f);
        }
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        if (!(e->flags & 0x1000800)) {
            float speed = 0.6f;
            if (t != 0x116) {
                speed = 0.75f;
                if (e->variant != 2) {
                    speed = ((float)e->variant + 1.0f) * 0.35f + 0.4f;
                }
            }
            is_pf_find_grid_path(g, s, is_calc_target_position(g, e), speed, 0, 1);
        } else {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            e->friction = e->friction * 0.8f;
        }
        if (n->pf.direct && is_random_n(&g->mt, 3) == 0) {
            is_sound(g, 0xa5, 0x28);
        }
        e->friction = e->friction * 0.97f;
        e->flip_x = e->vel.x < 0.0f;
        if (e->dead) {
            if (t == 0x116) {
                uint32_t seed = is_mt_u32(&g->mt);
                is_spawn(g, 0x118, 0, 0, e->pos, v2(0, 0), s, seed);
                seed = is_mt_u32(&g->mt);
                V2 at = is_find_free_pickup_spawn(g, e->pos, 40.0f, 0);
                is_spawn(g, 0x117, 0, 0, at, v2(0, 0), s, seed);
            } else {
                e->dead = 0;
                e->hp = 10.0f;
                is_sprite_play(&e->sprite, IS_AN_ReGen, 0);
                n->state = 3;
                if (e->variant == 2 && is_alive_enemy_count(g, e) < 7) {
                    uint32_t seed = is_mt_u32(&g->mt);
                    int sp = is_spawn(g, 0x55, 0, 0, e->pos, v2(0, 0), s, seed);
                    g->ent[sp].flags &= ~4ull;
                }
            }
        }
    } else {
        V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
        float len = v2_len(d);
        if (e->variant == 1) {
            // variant 1 (the gazing globin) is pulled at the player instead of walking
            if (len < 200.0f) {
                V2 pull = v2_mul(d, 0.5f / len);
                e->vel = v2_sub(e->vel, v2_div(pull, e->friction));
            }
            e->friction = e->friction * 0.83f;
        } else {
            e->friction = e->friction * 0.7f;
        }
        if (is_sprite_finished(&e->sprite, IS_AN_ReGen)) {
            n->state = 4;
        }
    }
}

// Entity_NPC::ai_knight: the Knight (41), the Floating Knight (254) and the Bone Knight
// (283). It gives its own cell a heavy weight and walks along the room's axes (the
// floating one hops instead, turning at each grid hit), then charges along the axis that
// points at the player's predicted position when it sees him; the bone knight throws a
// bone effect every 7th frame and its charge is longer.
IS_FN void is_ai_knight(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x29 || e->type == 0xfe || e->type == 0x11b);
    if (n->state == 0) {
        n->state = 4;
        if (e->type == 0xfe) {
            e->grid_coll = IS_EGC_WALLS;
        }
        return;
    }
    int gi = is_grid_index(&g->room, e->pos);
    if ((uint32_t)gi < 0x1c0) {
        is_room_set_grid_path(&g->room, gi, 900);
    }
    is_pf_update_grid_index(g, e);
    if (n->state != 4) {
        int stop = !e->grid_hit && !(e->flags & 0x1000b00);
        if (stop && e->type == 0x11b) {
            // the bone knight only charges at what is ahead of it
            V2 at = v2_sub(e->pos, v2_resize(e->target_pos, 40.0f));
            if (v2_dot(e->vel, v2_sub(g->ent[is_player_target(g, e)].pos, at)) < 0.0f) {
                stop = 0;
            }
        }
        if (stop) {
            e->friction = e->friction * 0.8f;
            e->vel = v2_add(e->vel, v2_div(e->target_pos, e->friction));
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            if (fabsf(e->vel.x) <= fabsf(e->vel.y)) {
                e->pos.x = e->pos.x * 0.9f + cell.x * 0.1f;
            } else {
                e->pos.y = e->pos.y * 0.9f + cell.y * 0.1f;
            }
        } else {
            is_pf_reset_movement_target(n);
            n->state = 4;
            e->target_pos = v2(0, 0);
            if (e->grid_hit) {
                e->vel = v2_mul(e->vel, 0.01f);
            }
        }
    } else {
        if (e->type == 0xfe) {
            // the floating knight hops along an axis and turns at each grid hit
            int sf = n->state_frame;
            n->state_frame = sf - 1;
            if (sf == 0) {
                n->state_frame = is_random_n(&g->mt, 0xf) + 0x1e;
                n->i1 = is_random_n(&g->mt, 4);
            }
            int d = n->i1;
            if (d < 0 || 3 < d) {
                d = 0;
            }
            e->vel = v2_add(e->vel, v2_mul(is_axis_dir(d), 0.75f));
            if (e->grid_hit) {
                n->i1 = (d + 2) & 3;
                e->pos = v2_sub(e->pos, e->vel);
            }
        } else {
            is_pf_move_randomly_axis_aligned(g, s, ((float)e->variant + (float)e->variant)
                * 0.25f + 0.75f, 0);
        }
        // a charge that ends this frame (the state-4 reset above) skips the friction and
        // the sight check: the game's goto leaves the state-4 body
        e->friction = e->friction * 0.8f;
        if (is_frame(g, e, 3, e->index) && !(e->flags & 0x1000a00)) {
            float r = is_random(&g->mt) * 16.0f;
            V2 p = v2_add(g->ent[is_player_target(g, e)].pos,
                v2_mul(g->ent[is_player_target(g, e)].vel, r));
            p = is_clamped_position_margins(&g->room, p, 20, 20, 20, 20);
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            V2 d = v2_sub(cell, p);
            if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f) && v2_len(d) < 200.0f
                    && (is_check_line(&g->room, cell, p, 0, 0, 0, 0) || e->type == 0xfe)) {
                if (fabsf(d.x) <= fabsf(d.y)) {
                    e->target_pos = v2(0.0f, d.y < 0.0f ? 1.0f : -1.0f);
                } else {
                    e->target_pos = v2(d.x < 0.0f ? 1.0f : -1.0f, 0.0f);
                }
                if (e->flags & 0x1000800) {
                    e->target_pos = v2_mul(e->target_pos, -1.0f);
                }
                n->state = 8;
                // the selfless knight and the bone knight charge longer
                if (e->variant == 1 || e->type == 0x11b) {
                    e->target_pos = v2_mul(e->target_pos, 1.65f);
                }
            }
        }
    }
    int dir = n->state == 8 ? is_direction(e->target_pos) : is_direction(e->vel);
    int anim = dir == 1 ? IS_AN_Up : dir == 3 ? IS_AN_Down : IS_AN_Hori;
    if (v2_len_sq(e->vel) < 0.01f) {
        is_sprite_stop(&e->sprite);
    } else {
        is_sprite_play(&e->sprite, anim, 0);
        if (fabsf(e->vel.y) < fabsf(e->vel.x)) {
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        }
    }
    if (e->type == 0x11b && is_frame(g, e, 7, e->index)) {
        // the bone knight leaves a small, short-lived blood creep every 7th frame
        uint32_t seed = is_mt_u32(&g->mt);
        int w = is_spawn(g, 1000, 0x16, 0, e->pos, v2(0, 0), s, seed);
        IsEffect* wf = &g->ent[w].u.eff;
        wf->sprite_scale = v2(0.5f, 0.5f);
        wf->timeout = 0x14;
        wf->lifespan = 0x14;
        is_effect_update(g, w);
        is_hook(g, 'E', w);
    }
}

// Entity_NPC::ai_poky: Poky and Slide. Poky walks its axis-aligned wander; Slide is leashed
// to the cell it spawned on (its v1) and pulls back to it before it can charge. Both puff
// into effect 0xf when killed, and both go limp ("No-Spikes", no contact damage) when they
// are the room's last enemy or the room is a Sacrifice room (descriptor flag 2).
IS_FN void is_ai_poky(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x2c);
    uint32_t dflags = is_desc(g, g->room_index)->flags;
    if (n->state == 0) {
        n->state = 4;
        e->invincible = 1;
        e->flags = (e->flags & ~4ull) | 0x10001ull;
        n->v1 = is_grid_pos(&g->room, is_grid_index(&g->room, e->pos));
        // a Sacrifice room's own spawn dies at once (Room::GetFrameCount 0)
        assert(!(is_room_frame_count(g) == 0 && (dflags & 2)));
        // ColorMod::SetColorize(1,1,1,1) is cosmetic
        return;
    }
    is_pf_update_grid_index(g, e);
    uint32_t st = n->state;
    if (st == 4) {
        int ready;
        if (e->variant == 0) {
            ready = 1;
            is_pf_move_randomly_axis_aligned(g, s, 1.0f, 0);
        } else {
            // the leash: a tenth of the distance a frame, capped at 1.8; ready under 0.4
            V2 d = v2_sub(e->pos, n->v1);
            float len = v2_len(d);
            float k;
            if (len == 0.0f) {
                ready = 1;
                k = 0.0001f;
                len = 0.001f;
            } else {
                k = len / 10.0f;
                if (k <= 1.8f) {
                    ready = k < 0.4f;
                } else {
                    ready = 0;
                    k = 1.8f;
                }
            }
            k = k / len;
            e->vel = v2_sub(e->vel, v2_div(v2_mul(d, k), e->friction));
        }
        e->friction = e->friction * 0.8f;
        if (is_frame(g, e, 3, e->index) && ready && 0x1e < is_frame_count(g, e)
                && !(e->flags & 0x200) && !(e->flags & 0x1000800)) {
            float r = is_random(&g->mt) * 16.0f;
            V2 p = v2_add(g->ent[is_player_target(g, e)].pos,
                v2_mul(g->ent[is_player_target(g, e)].vel, r));
            p = is_clamped_position_margins(&g->room, p, 20, 20, 20, 20);
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            V2 d = v2_sub(cell, p);
            if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f) && v2_len(d) < 200.0f
                    && is_check_line(&g->room, cell, p, 0, 0, 0, 0)) {
                if (fabsf(d.x) <= fabsf(d.y)) {
                    e->target_pos = v2(0.0f, d.y < 0.0f ? 1.0f : -1.0f);
                } else {
                    e->target_pos = v2(d.x < 0.0f ? 1.0f : -1.0f, 0.0f);
                }
                n->state = 8;
            }
            if (e->variant == 1 && n->state == 8) {
                e->target_pos = v2_mul(e->target_pos, 2.7225f);
            }
        }
    } else if (st == 8) {
        if (!e->grid_hit && !e->ent_hit) {
            e->friction = e->friction * 0.8f;
            e->vel = v2_add(e->vel, v2_div(e->target_pos, e->friction));
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            if (fabsf(e->target_pos.x) <= fabsf(e->target_pos.y)) {
                e->vel.x = e->vel.x * 0.5f;
                e->pos.x = e->pos.x * 0.5f + cell.x * 0.5f;
            } else {
                e->vel.y = e->vel.y * 0.5f;
                e->pos.y = e->pos.y * 0.5f + cell.y * 0.5f;
            }
        } else {
            is_pf_reset_movement_target(n);
            n->state = 4;
            e->target_pos = v2(0, 0);
        }
    } else if (st == 0x10) {
        is_sprite_play(&e->sprite, IS_AN_No_Spikes, 0);
        e->coll_damage = 0.0f;
        e->friction = e->friction * 0.9f;
    }
    if ((is_alive_enemy_count(g, e) < 1 && 0x50 < is_room_frame_count(g) && e->variant != 1
            && !g->room_plates) || (dflags & 2)) {
        n->state = 0x10;
    }
    if (e->dead) {
        // the room records the cell its spawn came from (Level's Room+0xa0 set, unsaved)
        assert(e->spawn_grid < 0);
        if (e->variant == 0) {
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0xf);
        }
    }
}

// Entity_NPC::ai_baby_long_legs: Baby Long Legs (206) and Crazy Long Legs (207). The baby
// walks at the player and lays an egg: variant 0 throws a spider (a second one one time in
// twenty, the other way), variant 1 drops a black boil and a slowing creep. The crazy one
// charges the player instead. Each opens its attack with a wide shot.
IS_FN void is_ai_baby_long_legs(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0xce || e->type == 0xcf);
    int friendly = is_has_collectible(&g->player, 0x179);
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    if (n->state != 4) {
        if (n->state != 8) {
            return;
        }
        if (e->type == 0xce) {
            is_sprite_play(&e->sprite, IS_AN_Lay_Egg, 0);
            if (is_sprite_event(&e->sprite, IS_EV_Lay)) {
                is_sound(g, 0x9f, 2);
                if (e->variant == 0) {
                    V2 v = is_random_unit_vector(g);
                    uint32_t seed = is_mt_u32(&g->mt);
                    is_spawn(g, 0x55, 0, 0, e->pos, v, s, seed);
                    if (is_random_n(&g->mt, 0x14) == 0) {
                        seed = is_mt_u32(&g->mt);
                        is_spawn(g, 0x55, 0, 0, e->pos, v2(-v.x, -v.y), s, seed);
                    }
                } else if (e->variant == 1) {
                    uint32_t seed = is_mt_u32(&g->mt);
                    is_spawn(g, 0x1e, 2, 0, e->pos, v2(0, 0), s, seed);
                    seed = is_mt_u32(&g->mt);
                    is_spawn(g, 1000, 0x19, 0, e->pos, v2(0, 0), s, seed);
                }
            }
        } else {
            is_sprite_play(&e->sprite, IS_AN_Attack, 0);
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                is_sound(g, 0xb2, 2);
                IsParams q = is_params(g);
                q.height_mod = 10.0f;
                q.falling_speed_mod = -10.0f;
                q.falling_accel_mod = 0.5f;
                float r = is_random(&g->mt);
                V2 v = v2(r + r + 8.0f, 0.0f);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v, e->variant == 0 ? 8 : 7, &q, out);
            }
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
        }
        e->friction = e->friction * 0.5f;
        return;
    }
    if (e->type == 0xce) {
        int walk = 0;
        if ((e->flags & 0x200) || friendly) {
            is_pf_move_randomly(g, s, 0);
        } else {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            int limit = e->variant == 1 ? 200 : 100;
            if (5 < is_alive_enemy_count(g, e)) {
                walk = 1;
            } else if (((0 < n->pf.evade || is_random_n(&g->mt, limit >> 1) != 0)
                    && is_random_n(&g->mt, limit) != 0) || (e->flags & 0x1000800)) {
                walk = 1;
            }
        }
        if (!walk) {
            n->state = 8;
        }
    } else {
        int walk = 0;
        if (e->flags & 0x1000800) {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            walk = 1;
        } else if ((e->flags & 0x200) || friendly) {
            is_pf_move_randomly(g, s, 0);
            walk = 1;
        } else {
            is_pf_find_grid_path(g, s, g->ent[is_player_target(g, e)].pos, 0.65f, 900, 1);
            if (!n->pf.direct || is_random_n(&g->mt, 0x32) != 0) {
                walk = 1;
            }
        }
        if (!walk) {
            n->state = 8;
        }
    }
    is_anim_walkframe(n, e, IS_AN_Walk, IS_AN_Walk, 0.1f);
    e->friction = 0.8f;
}

// Entity_NPC::ai_mobile_host: the Mobile Host (0xcc) and the Flesh Mobile Host (0xf7). The
// 0xcc's shell (its overlay animation) is invincible until the "Destructible" event and soaks
// the damage queued on it into its StateFrame (ten at most, the "Bombed" shell past 20); it
// walks at the player, one time in three shoots (the 0xf7 with the wide mode), and its
// "Poof" shell event puffs an effect out.
IS_FN void is_ai_mobile_host(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0xcc || e->type == 0xf7);
    if (n->state == 0) {
        n->state = 4;
        n->state_frame = 0;
        if (e->type != 0xcc) {
            return;
        }
        e->invincible = 1;
        return;
    }
    e->invincible = 0;
    if (e->sprite.overlay.anim < 0) {
        is_sprite_play_overlay(&e->sprite, IS_AN_Idle, 0);
    }
    is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
    if (e->type == 0xcc) {
        // the shell takes the queued damage over (entries flagged 0x8000 pass through);
        // the count it keeps is half the frame's total
        float absorbed = 0.0f;
        int absorb = 1;
        if (n->state == 8) {
            // its "Destructible" shell frame lets the damage through
            absorb = !is_sprite_overlay_event_seen(&e->sprite, IS_EV_Destructible);
        } else if (n->state != 4) {
            absorb = 0;
        }
        if (absorb) {
            for (int i = 0; i < e->n_damage; i++) {
                IsDamage* d = &e->damage[i];
                if (!(d->flags & 0x8000)) {
                    if (!(d->flags & 0x400000)) {
                        absorbed = absorbed + d->amount;
                    }
                    d->amount = 0.0f;
                }
            }
        }
        if (n->state == 4 && 0.0f < absorbed) {
            int sf = (int)(e->damage_taken + 0.5f) / 2 + n->state_frame;
            if (9 < sf) {
                sf = 10;
            }
            n->state_frame = sf;
            if (20.0f < absorbed) {
                is_sprite_play_overlay(&e->sprite, IS_AN_Bombed, 0);
            }
        }
    }
    if (n->state != 4) {
        int st = n->state;
        if (st != 9 && st != 8) {
            return;
        }
        int sf = n->state_frame;
        if (sf == 6) {
            is_sound(g, 0xa6, 2);
            sf = n->state_frame;
        }
        n->state_frame = sf + 1;
        if (e->type == 0xcc) {
            e->flags &= ~0x10ull;
        }
        is_sprite_play_overlay(&e->sprite, IS_AN_Shoot, 0);
        V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
        e->flip_x = d.x < 0.0f;
        if (st == 8) {
            IsParams q = is_params(g);
            // the shell's shots: the mobile host's fan, the flesh one's wide spread
            if (!is_try_shoot(g, s, 1000.0f, 10, 0x19, 0, e->type == 0xcc ? 2 : 5, &q)) {
                // nothing to shoot at: the host stays in its shoot animation
            }
            if (is_sprite_overlay_event(&e->sprite, IS_EV_Poof)) {
                is_sound(g, 0xb2, 2);
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 2);   // at Position + the shell's PoofPos null frame
            }
        }
        if (is_sprite_overlay_finished(&e->sprite, -1)) {
            n->state = 4;
            n->state_frame = 0;
            is_sprite_play_overlay(&e->sprite, IS_AN_Idle, 0);
        }
        e->friction = e->friction * 0.5f;
        return;
    }
    if (e->type == 0xcc) {
        e->flags |= 0x10ull;
    }
    if (!(e->flags & 0x1000800)) {
        is_pf_find_grid_path(g, s, g->ent[is_player_target(g, e)].pos, 0.5f, 300, 1);
    } else {
        is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
        if (0 < n->pf.evade) {
            e->friction = e->friction * 0.8f;
        }
    }
    int done = 0;
    if (n->state_frame < 1) {
        is_sprite_play_overlay(&e->sprite, IS_AN_Idle, 0);
        if (n->state_frame < 1) {
            int wait = 0;
            if (e->flags & 0x1000a00) {
                if (is_random_n(&g->mt, 0x32) == 0) {
                    // the frightened skitter
                    n->state = 9;
                    n->state_frame = 0;
                } else if (0 < n->state_frame) {
                    wait = 1;
                }
            }
            if (!wait && is_random_n(&g->mt, 3) == 0) {
                IsParams q = is_params(g);
                if (is_try_shoot(g, s, 1000.0f, 10, 0x19, 0, 2, &q)) {
                    n->state = 8;
                    n->state_frame = 0;
                    done = 1;
                }
            }
        }
    }
    if (!done && is_frame(g, e, 7, e->index) && 0 < n->state_frame) {
        n->state_frame--;
    }
    e->friction = e->friction * 0.8f;
}

// Entity_NPC::ai_fred: Fred (59). It appears out of the ground, walks at the player, jumps
// head-first at him (state 6: the dive accelerates, then it digs itself a new spot and comes
// up), fires one big arced shot on the way up, and charges him (state 8) when he comes close.
IS_FN void is_ai_fred(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x3b);
    uint32_t old = n->state;
    if (old == 0) {
        // swap_ground_sprites only swaps the sprite sheet (no state, no draws)
        e->target_pos = e->pos;
        n->state = 0x10;
        is_sprite_play(&e->sprite, IS_AN_Appear, 1);
        return;
    }
    if (0.0f < e->damage_taken) {
        (void)is_drop_refused_damage(e);
    }
    e->friction = e->friction * 0.65f;
    if (!is_sprite_finished(&e->sprite, -1)) {
        // nothing changes the state before this point, so the dig-up never fires here
    } else {
        n->state = 3;
        if (old == 6) {
            n->state = 0x10;
            is_sprite_play(&e->sprite, IS_AN_DigUp, 0);
        }
    }
    V2 d = v2_sub(e->pos, is_calc_target_position(g, e));
    float len = v2_len(d);
    uint32_t st = n->state;
    if (st == 3) {
        if (is_random_n(&g->mt, 0x1e) == 0 && !(e->flags & 0x1000a00) && len < 200.0f) {
            is_sprite_play(&e->sprite, IS_AN_Attack, 0);
            n->state = 8;
        }
        if (is_random_n(&g->mt, 0x14) == 0) {
            // pick the cell to dive to: 100 units past it, away from the player
            float k = 100.0f / len;
            V2 at = v2_sub(e->pos, v2_mul(d, k));
            at = is_find_free_pickup_spawn(g, at, 0.0f, 0);
            e->target_pos = at;
            if (e->pos.y <= at.y) {
                is_sprite_play(&e->sprite, IS_AN_JumpDownHead, 0);
            } else {
                is_sprite_play(&e->sprite, IS_AN_JumpUpHead, 0);
            }
            n->v1.x = 0.0f;
            n->state = 6;
            return;
        }
    } else if (st == 6) {
        // the dive: accelerates until frame 0x1c, fires at 0x1d, then picks the new spot
        if (is_sprite_frame(&e->sprite) < 3) {
            return;
        }
        e->ent_coll = 4;
        if (is_sprite_frame(&e->sprite) < 0x1c) {
            float a = n->v1.x * 1.07f + 0.005f;
            if (1.0f <= a) {
                a = 1.0f;
            }
            n->v1.x = a;
            e->vel = v2_mul(v2_sub(e->target_pos, e->pos), n->v1.x);
            return;
        }
        if (is_sprite_frame(&e->sprite) == 0x1d) {
            is_sound(g, 0x48, 2);
            if (!(e->flags & 0x1000a00)) {
                is_sound(g, 0xe2, 2);
                IsParams q = is_params(g);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2(7.0f, 0.0f), 6, &q, out);
            }
        }
        V2 p = is_room_random_position(g, 20.0f);
        float d2 = v2_len_sq(v2_sub(p, g->ent[is_player_target(g, e)].pos));
        if (d2 <= 16900.0f || 1e+06f <= d2) {
            return;
        }
        int gi = is_grid_index(&g->room, p);
        if ((uint32_t)gi < 0x1c0 && 499 < is_room_grid_path(&g->room, gi)) {
            return;
        }
        e->target_pos = is_grid_pos(&g->room, gi);
        return;
    } else if (st == 0x10) {
        if (is_sprite_frame(&e->sprite) == 5) {
            is_sound(g, 0x48, 2);
        }
    } else if (st == 8) {
        if (is_sprite_frame(&e->sprite) == 7) {
            is_sound(g, 0xd5, 2);
            IsParams q = is_params(g);
            int p = is_fire_boss_projectiles(g, s, 1, g->ent[is_player_target(g, e)].pos,
                10.0f, &q);
            IsEnt* pe = &g->ent[p];
            pe->u.proj.flags |= 2;
            V2 vel = pe->vel;
            pe->u.proj.scale = 1.6f;
            pe->u.proj.falling_accel = pe->u.proj.falling_accel - 0.3f;
            pe->u.proj.falling_speed = pe->u.proj.falling_speed * 0.7f - 13.0f;
            pe->vel = v2_mul(vel, 0.55f);
        }
    }
    // under the ground the body is not collidable (state 6 past frame 0x1b, state 0x10
    // until frame 4); everywhere else it follows its target
    st = n->state;
    if (st == 6) {
        if (0x1b < is_sprite_frame(&e->sprite)) {
            e->ent_coll = 0;
            e->pos = e->target_pos;
            return;
        }
    }
    if (st != 0x10 || 4 < is_sprite_frame(&e->sprite)) {
        e->ent_coll = 4;
        e->vel = v2_sub(e->target_pos, e->pos);
        return;
    }
    e->ent_coll = 0;
    e->pos = e->target_pos;
}

// the boil family's shared Shoot frame, defined with ai_boil below
IS_FN void is_boil_shoot(IsGame* g, int s, float len, float drop);

// Entity_NPC::ai_walking_boil: the Walking Boil (88/0), Walking Gut (88/1) and Walking Sack
// (88/2). It walks at the player, and every 50th frame (when it is close, or one time in
// four) it stops and fires the boil family's shot; the sack only does so in a crowded room.
IS_FN void is_ai_walking_boil(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x58);
    if (n->state == 0) {
        n->state = 4;
        // the variants' tints are cosmetic
        return;
    }
    if (0.0f < e->damage_taken) {
        (void)is_drop_refused_damage(e);
    }
    e->friction = e->friction * 0.75f;
    float len = v2_len(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos));
    if (n->state != 4) {
        is_sprite_play(&e->sprite, IS_AN_Shoot, 0);
        int cd = n->projectile_cooldown;
        n->projectile_cooldown = cd + 1;
        if (cd == 10) {
            is_boil_shoot(g, s, len, 30.0f);
        }
        if (!is_sprite_finished(&e->sprite, -1)) {
            return;
        }
        n->state = 4;
        return;
    }
    if (!(e->flags & 0x1000800)) {
        is_pf_move_randomly(g, s, 0);
    } else {
        is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
        e->friction = e->friction * 0.8f;
    }
    is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
    if (is_random_n(&g->mt, 0x32) != 0 || (e->flags & 0x1000a00)) {
        n->projectile_cooldown = 0;
        return;
    }
    if (230.0f <= len && is_random_n(&g->mt, 4) != 0) {
        n->projectile_cooldown = 0;
        return;
    }
    if (e->variant == 2) {
        if (7 < is_alive_enemy_count(g, e)) {
            n->projectile_cooldown = 0;
            return;
        }
        if (is_random_n(&g->mt, is_alive_enemy_count(g, e)) != 0) {
            n->projectile_cooldown = 0;
            return;
        }
    }
    n->state = 8;
    n->projectile_cooldown = 0;
}

// Entity_NPC::ai_para_bite: the Para-Bite (58/0) and the Scarred Para-Bite (58/1). It walks
// at the player and every 30th frame dives into the ground ("DigIn"), comes up at a random
// free spot near him ("DigOut") and walks on; the scarred one spits a shot while it walks.
IS_FN void is_ai_para_bite(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x3a);
    uint32_t old = n->state;
    if (old == 0) {
        // swap_ground_sprites only swaps the sprite sheet (no state, no draws)
        int i = (int)is_rng_int(&e->drop_rng, 0x14);
        n->state = 4;
        n->projectile_cooldown = i + 5;
        return;
    }
    uint32_t st;
    if (!is_sprite_finished(&e->sprite, -1)) {
        st = n->state;
        if (st == 6) {
            // pick the cell to come up on: a free cell near the player
            is_sprite_play(&e->sprite, IS_AN_DigIn, 0);
            V2 p = is_room_random_position(g, 20.0f);
            V2 d = v2_sub(p, g->ent[is_player_target(g, e)].pos);
            float d2 = v2_len_sq(d);
            if (16900.0f < d2 && d2 < 1e+06f) {
                int gi = is_grid_index(&g->room, p);
                if (0x1bf < gi || is_room_grid_path(&g->room, gi) < 500) {
                    e->target_pos = is_grid_pos(&g->room, gi);
                }
            }
        }
    } else {
        st = 4;
        n->state = 4;
        if (old == 6 && !v2_is_zero(e->target_pos)) {
            // the dig ends: it appears on the cell it picked
            e->pos = e->target_pos;
            n->state = 0x10;
            is_sprite_play(&e->sprite, IS_AN_DigOut, 0);
            e->target_pos = v2(0, 0);
        }
        st = n->state;
    }
    // the collision class by the dig's animation frames (6: in the ground once past
    // frame 7; 0x10: until frame 2)
    int coll = 4;
    if (st == 0x10) {
        coll = 2 < is_sprite_frame(&e->sprite) ? 4 : 0;
    } else if (st == 6) {
        coll = 7 < is_sprite_frame(&e->sprite) ? 0 : 4;
    }
    e->ent_coll = coll;
    if ((st == 0x10 && is_sprite_frame(&e->sprite) == 3)
            || (st == 6 && is_sprite_frame(&e->sprite) == 7)) {
        is_sound(g, 0x48, 2);
    }
    st = n->state;
    if (st == 4) {
        if (is_random_n(&g->mt, 10) == 0) {
            is_make_splat(g, e->pos, is_random(&g->mt) * 0.5f + 0.2f);
        }
        if (!(e->flags & 0x200)) {
            if (!(e->flags & 0x1000800)) {
                is_pf_find_grid_path(g, s, g->ent[is_player_target(g, e)].pos, 0.8f, 0, 1);
                if (e->variant == 1) {
                    if (n->projectile_cooldown < 1) {
                        float len = v2_len(e->vel);
                        if (0.0f < len) {
                            V2 dir = v2_div(e->vel, len);
                            n->projectile_cooldown = (int)is_random_n(&g->mt, 0x14) + 0x28;
                            IsParams q = is_params(g);
                            q.height_mod = 5.0f;
                            q.falling_speed_mod = -5.0f;
                            q.falling_accel_mod = 0.3f;
                            V2 v = v2_mul(dir, 7.0f);
                            int16_t out[IS_MAX_SHOTS];
                            is_fire_projectiles(g, s, v2_add(e->pos, e->vel), v, 0, &q, out);
                            is_sound(g, 0xb2, 2);
                        }
                    } else {
                        n->projectile_cooldown--;
                    }
                }
            } else {
                is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
                e->friction = e->friction * 0.8f;
            }
            if (v2_len_sq(e->vel) <= 1.0f) {
                is_sprite_play(&e->sprite, IS_AN_Idle, 0);
            } else {
                is_sprite_play(&e->sprite, IS_AN_Walk, 0);
            }
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
            if (is_random_n(&g->mt, 0x1e) == 0 && !n->pf.direct) {
                n->state = 6;
            }
        } else {
            is_pf_move_randomly(g, s, 0);
            if (v2_len_sq(e->vel) <= 1.0f) {
                is_sprite_play(&e->sprite, IS_AN_Idle, 0);
            } else {
                is_sprite_play(&e->sprite, IS_AN_Walk, 0);
            }
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        }
    } else {
        e->friction = e->friction * 0.7f;
    }
}

// The boil family's Shoot frame (ai_boil, ai_walking_boil): the fan of 3-4 boss projectiles,
// the single big arced shot, or the thrown spider dropped `drop` below the thrower. Only a
// player within 250 minus a random 20 is aimed at.
IS_FN void is_boil_shoot(IsGame* g, int s, float len, float drop) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    float r = is_random(&g->mt);
    int near = len < 250.0f - r * 20.0f && e->spawner_type != 0x24;
    if (e->variant == 0) {
        is_sound(g, 0xb2, 2);
        // the params' +0 byte is not the projectile variant (+0x94, 0 here): the fan is a
        // plain blood tear
        IsParams q = is_params(g);
        V2 target = near ? g->ent[is_player_target(g, e)].pos : v2(0, 0);
        is_fire_boss_projectiles(g, s, is_random_n(&g->mt, 2) + 3, target, 10.0f, &q);
    } else if (e->variant == 1) {
        is_sound(g, 0xd5, 2);
        n->projectile_cooldown = -0x32;
        IsParams q = is_params(g);
        V2 target = near ? v2(0, 0) : g->ent[is_player_target(g, e)].pos;
        int p = is_fire_boss_projectiles(g, s, 1, target, 10.0f, &q);
        IsEnt* pe = &g->ent[p];
        pe->u.proj.flags |= 2;
        V2 vel = pe->vel;
        pe->u.proj.scale = 1.6f;
        vel = v2_mul(vel, 0.55f);
        if (near) {
            float m = is_random(&g->mt) + 0.6f;
            vel = v2_mul(vel, m);
        }
        pe->vel = vel;
        pe->u.proj.falling_accel = pe->u.proj.falling_accel - 0.3f;
        pe->u.proj.falling_speed = pe->u.proj.falling_speed * 0.7f - 13.0f;
        // the black variant's colour (cosmetic)
    } else {
        is_sound(g, 0xb5, 2);
        V2 at;
        if (near) {
            V2 mid = v2_mul(v2_add(e->pos, g->ent[is_player_target(g, e)].pos), 0.5f);
            at = is_find_free_pickup_spawn(g, mid, 70.0f, 0);
        } else {
            at = is_find_free_pickup_spawn(g, e->pos, 100.0f, 0);
        }
        uint32_t seed = is_mt_u32(&g->mt);
        int sp = is_spawn(g, 0x55, 0, 0, at, v2(0, 0), s, seed);
        IsEnt* se = &g->ent[sp];
        int gi = is_grid_index(&g->room, at);
        if ((uint32_t)gi < 0x1c0) {
            is_room_set_grid_path(&g->room, gi, 900);
        }
        se->target_pos = se->pos;
        se->pos = e->pos;
        se->u.npc.state = 6;
        se->pos_offset.y = se->pos_offset.y - drop;
        se->vel = v2_mul(v2_sub(se->target_pos, se->pos), 0.04f);
        se->u.npc.v1 = se->vel;
        se->u.npc.v2.y = -8.0f;
        n->projectile_cooldown = -100;
    }
}

// Entity_NPC::ai_boil: the Boil family (30): it starts at 7 HP and stays put in state 3
// while it regenerates (healing 1.2x its growth per frame, the sprite's "Shrink" frame
// showing the growth); a full one waits for the player to come close (state 8: shoot; 9:
// shake in place). Variant 0 spits a 3-4 shot fan, variant 1 a fast single shot (its
// projectile slowed and dropped for the black boil's arc), variant 2 throws a spider at
// the player. Each frame it is dragged towards its target position.
IS_FN void is_ai_boil(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x1e);
    if (n->state == 0) {
        e->hp = 7.0f;
        if (e->spawner_type == 0x24) {
            // a boil of Gurdy's kills its siblings: every boil within 20 px of it
            for (int k = 0; k < g->n_order; k++) {
                IsEnt* o = &g->ent[g->order[k]];
                if (o != e && o->type == 0x1e && v2_len_sq(v2_sub(o->pos, e->pos)) < 400.0f) {
                    is_kill(g, o);
                }
            }
        }
        n->v1 = v2(0, 0);
        e->target_pos = e->pos;
        n->state = 3;
        // variant 1's green tint and variant 2's black one are cosmetic
        return;
    }
    e->friction = e->friction * 0.8f;
    if (0.0f < e->damage_taken) {
        if (0.0f < is_drop_refused_damage(e)) {
            n->v1.x = 0.0f;
        }
    }
    float len = v2_len(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos));
    if (!is_full_health(e)) {
        // regenerate: 1.2x the growth per frame on top of the HP, the growth itself
        // accelerating (0.01 a frame for a boil's own boil, 0.02 otherwise, 0.8 for
        // variant 2, then 0.9), the "Shrink" frame from the HP ratio
        n->projectile_cooldown = 0;
        float growth = n->v1.x;
        float hp = growth * 1.2f + e->hp;
        if (e->max_hp < hp) {
            hp = e->max_hp;
        }
        e->hp = hp;
        growth = growth + (e->spawner_type == 0x24 ? 0.01f : 0.02f);
        n->v1.x = growth;
        if (e->variant == 2) {
            growth = growth * 0.8f;
        }
        float ratio = hp / e->max_hp;
        if (ratio <= 0.0f) {
            ratio = 0.0f;
        }
        n->v1.x = growth * 0.9f;
        is_sprite_set_frame_named(&e->sprite, IS_AN_Shrink, 13 - (int)(ratio * 13.0f));
        n->state = 3;
    } else if (n->state == 3) {
        if (!(e->flags & 0x1000a00)) {
            if (is_random_n(&g->mt, 0x32) == 0) {
                if (230.0f > len || is_random_n(&g->mt, 4) == 0) {
                    if (e->variant != 2) {
                        n->state = 8;
                    } else if (is_alive_enemy_count(g, e) < 8) {
                        // the black boil only starts shooting when it is crowded
                        if (is_random_n(&g->mt, is_alive_enemy_count(g, e)) == 0) {
                            n->state = 8;
                        } else {
                            n->state = 9;
                        }
                    } else {
                        n->state = 9;
                    }
                } else {
                    n->state = 9;
                }
            }
            is_sprite_set_frame_named(&e->sprite, IS_AN_Shrink, 0);
            n->projectile_cooldown = 0;
        } else {
            is_sprite_play(&e->sprite, IS_AN_Shake, 0);
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 3;
            }
        }
    } else if (n->state == 8) {
        is_sprite_play(&e->sprite, IS_AN_Shoot, 0);
        int cd = n->projectile_cooldown;
        n->projectile_cooldown = cd + 1;
        if (cd == 10) {
            is_boil_shoot(g, s, len, 10.0f);
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 3;
        }
    } else {
        is_sprite_play(&e->sprite, IS_AN_Shake, 0);
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 3;
        }
    }
    // dragged towards its target position every frame
    e->vel = v2_sub(e->target_pos, e->pos);
}

// Entity_NPC::ai_brain: the Brain (32), the black globin's head (279) and 301. It splats on
// its walk's contact frame, gives its own cell a heavy weight and walks: the head paths
// straight at the player, 301 drifts along a rotated axis it re-rolls on a grid hit, the
// brain wanders along the room's axes. On their sight frame they charge the player (state 8)
// and a periodic contact frame leaves a blood effect.
IS_FN void is_ai_brain(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->type == 0x20 || e->type == 0x117 || e->type == 0x12d);
    if (n->state == 0) {
        n->state = 4;
        // 301's green tint with the offset is cosmetic
        return;
    }
    if (is_frame(g, e, 3, 0)) {
        is_make_splat(g, e->pos, is_random(&g->mt) * 0.39f + 0.2f);
    }
    int gi = is_grid_index(&g->room, e->pos);
    if ((uint32_t)gi < 0x1c0) {
        is_room_set_grid_path(&g->room, gi, 900);
    }
    is_sprite_play(&e->sprite, IS_AN_Walk, 0);
    is_pf_update_grid_index(g, e);
    if (n->state == 4) {
        if (e->type == 0x117) {
            is_pf_find_grid_path(g, s, is_calc_target_position(g, e), 0.5f, 900, 1);
            e->flip_x = 0.0f < e->vel.x;
        } else if (e->type == 0x12d) {
            e->vel = v2_mul(e->vel, 0.8f);
            n->state_frame--;
            if (n->state_frame < 0 || e->grid_hit) {
                n->state_frame = is_random_n(&g->mt, 0x5a);
                e->target_pos = v2_rotated(is_axis_dir(is_random_n(&g->mt, 4)), 45.0f);
            }
            e->vel = v2_add(e->vel, v2_mul(e->target_pos, 0.5f));
            if (is_frame(g, e, 7, e->index) && !(e->flags & 0x1000a00)) {
                float r = is_random(&g->mt) * 16.0f;
                V2 p = v2_add(g->ent[is_player_target(g, e)].pos,
                    v2_mul(g->ent[is_player_target(g, e)].vel, r));
                p = is_clamped_position_margins(&g->room, p, 20, 20, 20, 20);
                V2 d = v2_sub(e->pos, p);
                V2 rot = v2_rotated(d, 45.0f);
                if ((fabsf(rot.x) < 20.0f || fabsf(rot.y) < 20.0f)
                        && v2_len(d) < 200.0f
                        && is_check_line(&g->room, e->pos, p, 0, 0, 0, 0)) {
                    e->target_pos = v2_mul(v2_norm(d), -1.0f);
                    n->state = 8;
                }
            }
        } else {
            is_pf_move_randomly_axis_aligned(g, s, 0.75f, 0);
            e->vel.x = e->vel.x * 0.85f;
            e->vel.y = e->vel.y * 0.8f;
            if (is_frame(g, e, 7, e->index) && !(e->flags & 0x1000a00)) {
                float r = is_random(&g->mt) * 16.0f;
                V2 p = v2_add(g->ent[is_player_target(g, e)].pos,
                    v2_mul(g->ent[is_player_target(g, e)].vel, r));
                p = is_clamped_position_margins(&g->room, p, 20, 20, 20, 20);
                V2 cell = is_grid_pos(&g->room, n->pf.grid);
                V2 d = v2_sub(cell, p);
                if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f) && v2_len(d) < 200.0f
                        && is_check_line(&g->room, cell, p, 0, 0, 0, 0)) {
                    if (fabsf(d.x) <= fabsf(d.y)) {
                        e->target_pos = v2(0.0f, d.y < 0.0f ? 1.0f : -1.0f);
                    } else {
                        e->target_pos = v2(d.x < 0.0f ? 1.0f : -1.0f, 0.0f);
                    }
                    n->state = 8;
                }
            }
        }
    } else if (!e->grid_hit && !(e->flags & 0x1000b00)) {
        e->friction = e->friction * 0.8f;
        e->vel = v2_add(e->vel, v2_div(e->target_pos, e->friction));
        if (e->type != 0x12d) {
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            if (fabsf(e->vel.x) <= fabsf(e->vel.y)) {
                e->pos.x = e->pos.x * 0.9f + cell.x * 0.1f;
            } else {
                e->pos.y = e->pos.y * 0.9f + cell.y * 0.1f;
            }
        }
    } else {
        is_pf_reset_movement_target(n);
        n->state = 4;
        e->target_pos = v2(0, 0);
    }
    // the contact frame leaves a blood effect at its position (scale 1.23): a 12-frame
    // cycle while few enemies are alive, 24 otherwise, and a moving NPC also every
    // 12/24 frames six/twelve frames later
    int c1, c2;
    if (is_alive_enemy_count(g, e) < 5) {
        c1 = is_frame(g, e, 0xc, e->index);
        c2 = is_frame(g, e, 0xc, e->index + 6);
    } else {
        c1 = is_frame(g, e, 0x18, e->index);
        c2 = is_frame(g, e, 0x18, e->index + 0xc);
    }
    if (c1 || (9.0f < v2_len_sq(e->vel) && c2)) {
        // the trail's creep: a real Entity_Effect (it damages a player standing on it),
        // scaled 1.23 and updated at once
        uint32_t seed = is_mt_u32(&g->mt);
        int v = (e->type == 0x12d) + 0x16;
        int w = is_spawn(g, 1000, v, 0, e->pos, v2(0, 0), s, seed);
        IsEffect* wf = &g->ent[w].u.eff;
        wf->sprite_scale = v2(1.23f, 1.23f);
        wf->rotation = 0.0f;
        is_effect_update(g, w);
        is_hook(g, 'E', w);
    }
}

// Entity_NPC::ai_spider: spiders and the big spider that splits on death.
IS_FN IS_NOINLINE void is_ai_spider(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(!is_has_collectible(&g->player, 0x179));
    if (n->state == 0) {
        n->state = 4;
        n->state_frame = 0;
        return;
    }
    e->pos = is_clamped_position_margins(&g->room, e->pos, 0, 20, 0, 10);
    if (n->state == 6) {
        // airborne: V1 holds the launch velocity, V2.y the fall's speed; the jumping
        // spiders (0xfa, 0xd7) drive it from their animation's Jump/Land events and fall
        // out of the air on their own, the thrown ones (ThrowSpider) from V2 straight down
        e->ent_coll = 0;
        if (e->type == 0xfa || e->type == 0xd7) {
            if (is_sprite_event(&e->sprite, IS_EV_Jump)) {
                n->v1 = v2_mul(v2_sub(e->target_pos, e->pos), 0.08f);
                e->vel = n->v1;
                n->v2.y = -4.0f;
                n->state_frame = 0;
            }
            if (!is_sprite_event_seen(&e->sprite, IS_EV_Jump)
                    || is_sprite_event_seen(&e->sprite, IS_EV_Land)) {
                e->ent_coll = 4;
                e->grid_coll = 5;
            } else {
                e->vel = n->v1;
                n->v2.y = n->v2.y + 0.7f;
                // Room::GetBrokenWatchState: the Broken Watch's slow motion
                assert(!is_has_collectible(&g->player, 0xd) && g->challenge != 0x16);
                e->pos_offset.y = e->pos_offset.y + n->v2.y;
                e->ent_coll = 0;
                e->grid_coll = 3;
            }
            if (is_sprite_event_seen(&e->sprite, IS_EV_Land) && -n->v2.y < e->pos_offset.y) {
                e->pos_offset.y = 0.0f;
                e->target_pos = v2(0, 0);
                n->state_frame++;
            }
            if (v2_is_zero(e->target_pos)) {
                e->friction = e->friction * 0.8f;
                if (is_sprite_finished(&e->sprite, IS_AN_Jump)) {
                    n->state = 4;
                }
            }
        } else {
            if (is_sprite_finished(&e->sprite, IS_AN_Jump)) {
                is_sprite_play(&e->sprite, IS_AN_InAir, 0);
            }
            e->vel = n->v1;
            n->v2.y = n->v2.y + 0.7f;
            assert(!is_has_collectible(&g->player, 0xd) && g->challenge != 0x16);
            e->pos_offset.y = e->pos_offset.y + n->v2.y;
            if (-n->v2.y < e->pos_offset.y) {
                e->pos_offset.y = 0.0f;
                e->target_pos = v2(0, 0);
                n->state = 4;
                n->state_frame++;
            }
        }
    } else {
        e->ent_coll = 4;
        if (e->dead && e->type == 0x5e && -20.0f < e->hp) {
            V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
            float len = v2_len(d);
            V2 v;
            if (len <= 0.0f) {
                v = v2_mul(is_random_unit_vector(g), 10.0f);
            } else {
                v = v2_mul(v2_div(d, len), 10.0f);
                float x = -v.y;
                v.y = v.x;
                v.x = x;
            }
            uint32_t seed = is_mt_u32(&g->mt);
            int a = is_spawn(g, 0x55, 0, 0, v2_add(e->pos, v), v, s, seed);
            seed = is_mt_u32(&g->mt);
            int b = is_spawn(g, 0x55, 0, 0, v2_sub(e->pos, v), v2(-v.x, -v.y), s, seed);
            g->ent[a].flags &= ~4ull;
            g->ent[b].flags &= ~4ull;
        } else if (n->state == 4) {
            V2 target = is_calc_target_position(g, e);
            V2 d = v2_sub(target, e->pos);
            if (!v2_is_zero(e->target_pos)) {
                n->state_frame--;
                is_sprite_play(&e->sprite, IS_AN_Walk, 0);
                V2 delta = v2_sub(e->target_pos, e->pos);
                float len = v2_len(delta);
                if (len < 14.0f || (v2_len(e->vel) < 3.0f && n->state_frame < 0)) {
                    e->target_pos = v2(0, 0);
                    n->state_frame = 0;
                }
                e->vel = v2_add(e->vel, v2_div(v2_mul(v2_norm(delta), 6.0f), e->friction));
                e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
            } else {
                is_sprite_play(&e->sprite, IS_AN_Idle, 0);
                int sf = n->state_frame++;
                if (13 < sf) {
                    // the candidate the spider heads for (the jump check below uses it even
                    // when the line test rejected it)
                    V2 p;
                    float len = v2_len(d);
                    float r = is_random(&g->mt);
                    if (len < r * 100.0f + 100.0f
                            && (is_check_line(&g->room, e->pos, target, 1, 0, 0, 0)
                                || e->grid_coll == IS_EGC_WALLS)) {
                        p = v2_add(target, v2_mul(g->ent[is_player_target(g, e)].vel, 10.0f));
                        p = is_clamped_position_margins(&g->room, p, e->size, e->size, e->size,
                            e->size);
                        e->target_pos = p;
                    } else {
                        float radius = is_random(&g->mt) * 40.0f + 70.0f;
                        p = v2_add(e->pos, v2_mul(is_random_unit_vector(g), radius));
                        p = is_clamped_position_margins(&g->room, p, 60, 70, 40, 60);
                        if (is_grid_collision_at(&g->room, p) == IS_GC_NONE) {
                            int clear = is_check_line(&g->room, p, e->pos, 0, 0, 0, 0);
                            if (!clear && is_random_n(&g->mt, 20) == 0) {
                                V2 a = v2_add(v2_mul(p, 0.9f), v2_mul(e->pos, 0.1f));
                                V2 b = v2_add(v2_mul(e->pos, 0.9f), v2_mul(p, 0.1f));
                                clear = is_check_line(&g->room, a, b, 1, 0, 0, 0);
                            }
                            if (clear) {
                                e->target_pos = p;
                                n->state_frame = 15;
                            }
                        }
                    }
                    if ((e->type == 0xfa || e->type == 0xd7) && is_random_n(&g->mt, 3) == 0
                            && is_grid_collision_at(&g->room, p) == IS_GC_NONE) {
                        e->target_pos = p;
                        n->state = 6;
                        is_sprite_play(&e->sprite, IS_AN_Jump, 1);
                    }
                }
            }
        }
        e->friction = e->friction * 0.6f;
    }
    // the big spider's death blast: a 40/60 BombDamage, then its crater and explosion
    if (e->dead && e->type == 0xfa) {
        is_bomb_damage(g, e->pos, 40.0f, 60.0f, 1, s, 0, 4, 0);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x12);
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 1);
    }
}

// Entity_NPC::ai_wall_creeps: the wall creep (0xf0) and the wall hugger (0xf2) glue
// themselves to the nearest of the four walls (I1: 1 top, 2 bottom, 3 left, 4 right) with
// a 1.8x SizeMulti and slide along it toward the player with V1, spitting from the Attack
// animation (the hugger also moves at both walls). 0xf1 (the laser creep) and 0x130
// (Dingle's fly) stay unported: they need Entity_Laser and the AttackLoop states.
IS_FN IS_NOINLINE void is_ai_wall_creeps(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    assert(t == 0xf0 || t == 0xf2);
    e->vel = v2(0, 0);
    float left = g->room.left + 5.0f, top = g->room.top + 5.0f;
    float right = g->room.right - 5.0f, bottom = g->room.bottom - 5.0f;
    if (n->state == 0) {
        float best = fabsf(left - e->pos.x);
        if (best < 10000.0f) {
            e->target_pos = v2(left, e->pos.y);
            n->i1 = 3;
            e->grid_coll = 2;
            e->sprite_rotation = -90.0f;
            e->pos_offset = v2(0, -25.0f);
            e->size_multi.x = 1.8f;
            n->v1 = v2(0, 5.0f);
        } else {
            best = 10000.0f;
        }
        if (fabsf(right - e->pos.x) < best) {
            e->target_pos = v2(right, e->pos.y);
            n->i1 = 4;
            e->grid_coll = 2;
            e->sprite_rotation = 90.0f;
            e->pos_offset = v2(0, -25.0f);
            e->size_multi.x = 1.8f;
            n->v1 = v2(0, 5.0f);
            best = fabsf(right - e->pos.x);
        }
        float dy = top - e->pos.y;
        if (fabsf(dy) < best) {
            e->target_pos = v2(e->pos.x, top);
            n->i1 = 1;
            e->grid_coll = 1;
            e->sprite_rotation = 0.0f;
            e->pos_offset = v2(0, 0);
            e->size_multi.x = 1.8f;
            n->v1 = v2(5.0f, 0);
            best = fabsf(dy);
        }
        if (fabsf(bottom - e->pos.y) < best) {
            e->target_pos = v2(e->pos.x, bottom);
            n->i1 = 2;
            e->grid_coll = 1;
            e->sprite_rotation = 180.0f;
            e->pos_offset = v2(0, 0);
            e->size_multi.x = 1.8f;
            n->v1 = v2(5.0f, 0);
        }
        e->pos = e->target_pos;
        is_sprite_play(&e->sprite, IS_AN_Walk, 0);
        n->state = 4;
        return;
    }
    if (n->state == 4) {
        if (e->sprite.base.anim < 0) {
            is_sprite_play(&e->sprite, IS_AN_Walk, 0);
        }
        V2 d = v2_sub(e->pos, g->ent[is_player_target(g, e)].pos);
        if (n->i1 == 2) {
            e->pos.y = bottom;
        } else if (n->i1 == 1) {
            e->pos.y = top;
        } else if (n->i1 == 3) {
            e->pos.x = left;
        } else if (n->i1 == 4) {
            e->pos.x = right;
        }
        if (!(e->flags & 0x1000800)) {
            e->target_pos = is_calc_target_position(g, e);
        } else {
            if (v2_len_sq(d) != 0.0f) {
                d = v2_resize(d, 50.0f);
            }
            e->target_pos = v2_add(e->pos, d);
        }
        if (n->i1 < 3) {
            if (t == 0xf2) {
                float f = is_clamp(left + e->size, right - e->size, e->pos.x);
                if (f != e->pos.x) {
                    e->pos.x = f;
                    n->v1.x = -n->v1.x;
                }
                e->vel = v2_div(n->v1, 4.0f);
            } else {
                float tx = e->target_pos.x, px = e->pos.x;
                if ((tx < px && 0.0f < n->v1.x) || (px < tx && n->v1.x < 0.0f)) {
                    n->v1.x = -n->v1.x;
                }
                if (10.0f < fabsf(tx - px)) {
                    e->vel = n->v1;
                }
            }
            if (n->i1 == 1) {
                e->flip_x = 0.0f < n->v1.x;
            } else {
                e->flip_x = n->v1.x <= 0.0f && n->v1.x != 0.0f;
            }
        } else {
            if (t == 0xf2) {
                float f = is_clamp(top + e->size, bottom - e->size, e->pos.y);
                if (f != e->pos.y) {
                    e->pos.y = f;
                    n->v1.y = -n->v1.y;
                }
                e->vel = v2_div(n->v1, 4.0f);
            } else {
                float ty = 5.0f + e->target_pos.y, py = e->pos.y;
                if ((ty < py && 0.0f < n->v1.y) || (py < ty && n->v1.y < 0.0f)) {
                    n->v1.y = -n->v1.y;
                }
                if (10.0f < fabsf(ty - py)) {
                    e->vel = n->v1;
                }
            }
            if (n->i1 == 3) {
                e->flip_y = 0.0f < n->v1.y;
            } else {
                e->flip_y = n->v1.y <= 0.0f && n->v1.y != 0.0f;
            }
        }
        if (v2_len_sq(e->vel) <= 0.0001f) {
            is_sprite_set_frame_named(&e->sprite, IS_AN_Walk, 0);
        } else {
            is_sprite_play(&e->sprite, IS_AN_Walk, 0);
        }
        int f = n->state_frame;
        n->state_frame = f - 1;
        if (-1 < f) {
            return;
        }
        if ((e->flags & 0x200) != 0 && is_random_n(&g->mt, 100) != 0) {
            return;
        }
        if (e->flags & 0x1000800) {
            return;
        }
        if (!is_pos_visible(g, e->pos) && t != 0xf2) {
            return;
        }
        n->state = 8;
        is_sprite_play(&e->sprite, IS_AN_Attack, 0);
        n->state_frame = (int)is_random_n(&g->mt, 0x2d) + 0xf;
        return;
    }
    if (n->state != 8) {
        return;
    }
    int frame = is_sprite_frame(&e->sprite);
    if (t == 0xf2) {
        if (frame == 10) {
            // the hugger spits into the room from the wall it hugs
            IsParams q = is_params(g);
            V2 at, v;
            if (n->i1 == 2) {
                at = v2(0, -12.0f); v = v2(0, -8.0f);
            } else if (n->i1 == 1) {
                at = v2(0, 4.0f); v = v2(0, 8.0f);
            } else if (n->i1 == 3) {
                at = v2(0, 0); v = v2(8.0f, 0);
            } else {
                at = v2(4.0f, 0); v = v2(-8.0f, 0);
            }
            V2 p = is_clamped_position_margins(&g->room, v2_add(e->pos, at), 5, 5, 5, 5);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, p, v, 2, &q, out);
            is_sound(g, 0x13d, 2);
        }
        if (is_random_n(&g->mt, 2) == 0) {
            if (n->i1 < 3) {
                n->v1.x = -n->v1.x;
            } else {
                n->v1.y = -n->v1.y;
            }
        }
    } else if (frame == 10 || frame == 0xd || frame == 0x10) {
        // the creep's three-frame spit: out of its wall or along it
        IsParams q = is_params(g);
        V2 at, v;
        if (n->i1 == 2) {
            at = v2(0, -12.0f); v = v2(0, -8.0f);
        } else if (n->i1 == 1) {
            at = v2(0, 4.0f); v = v2(0, 8.0f);
        } else if (n->i1 == 3) {
            at = v2(0, -5.0f); v = v2(8.0f, 0);
        } else {
            at = v2(4.0f, -5.0f); v = v2(-8.0f, 0);
        }
        V2 p = is_clamped_position_margins(&g->room, v2_add(e->pos, at), 5, 5, 5, 5);
        int16_t out[IS_MAX_SHOTS];
        is_fire_projectiles(g, s, p, v, 0, &q, out);
        if (frame == 10) {
            is_sound(g, 0x13d, 2);
        }
    }
    if (is_sprite_finished(&e->sprite, -1)) {
        n->state = 4;
    }
}

// Entity_NPC::ai_mushroom: the mushroom (300) blocks in state 3 (its queued damage is
// cut to a quarter while it is hit), raises "Reveal" (states 8 and 9, shots 6 and 7) when
// its timer runs out, and hides again after "Revealed" for a random while
IS_FN IS_NOINLINE void is_ai_mushroom(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    uint32_t st = n->state;
    if (st == 0) {
        n->state = 3;
        n->state_frame = (is_random_n(&g->mt, 5) + 1) * 0x1e;
        e->target_pos = e->pos;
        return;
    }
    if (st == 3) {
        // blocking: a quarter of the damage queued last frame, the hide/blocking cycle
        if (0.0f < e->damage_taken) {
            for (int i = 0; i < e->n_damage; i++) {
                e->damage[i].amount = e->damage[i].amount * 0.25f;
            }
        }
        if (n->i1 == 0) {
            is_sprite_play(&e->sprite, IS_AN_Hide, 0);
            if (is_sprite_finished(&e->sprite, -1)) {
                n->i1 = n->i1 + 1;
            }
        } else {
            is_sprite_play(&e->sprite, IS_AN_Blocking, 0);
            int sf = n->state_frame - 1;
            n->state_frame = sf;
            if (sf < 1) {
                int r = is_random_n(&g->mt, 2);
                n->state = 9 - (r == 0);
            }
        }
    } else {
        if (st == 8 || st == 9) {
            is_sprite_play(&e->sprite, IS_AN_Reveal, 0);
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                is_sound(g, 0x48, 2);
                IsParams q = is_params(g);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2(7.0f, 0), st == 8 ? 6 : 7, &q, out);
            }
        } else if (st == 0x10) {
            if (n->state_frame < 1) {
                is_sprite_play(&e->sprite, IS_AN_Hide, 0);
                if (is_sprite_finished(&e->sprite, -1)) {
                    n->state = 3;
                    n->state_frame = (is_random_n(&g->mt, 5) + 1) * 0x1e;
                }
            } else {
                is_sprite_play(&e->sprite, IS_AN_Revealed, 0);
                int sf = n->state_frame - 1;
                n->state_frame = sf;
                if (sf == 0) {
                    is_sound(g, 0x26, 2);
                }
            }
        }
        if (st == 8 || st == 9) {
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 0x10;
                n->state_frame = (is_random_n(&g->mt, 3) + 1) * 0x1e;
            }
        }
    }
    e->friction = e->friction * 0.8f;
    e->vel = v2_sub(e->target_pos, e->pos);
}

// Entity_NPC::ai_one_tooth: the one tooth (232/234) hops around the room: a random V1
// every 20 frames that it follows, a dash (state 8) along V2 when the player is 80..160
// away and the steering direction matches one of its four diagonals
IS_FN IS_NOINLINE void is_ai_one_tooth(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int r = is_random_n(&g->mt, 0x1e);
    if (n->state == 0) {
        n->state = 4;
        e->grid_coll = 0;
        e->pos_offset = v2(0, -20.0f);
        n->v1 = is_random_unit_vector(g);
        n->state_frame = r;
        return;
    }
    V2 clamped = is_clamped_position(&g->room, e->pos);
    if (clamped.x != e->pos.x || clamped.y != e->pos.y) {
        n->state_frame = r;
        n->v1 = is_random_unit_vector(g);
        n->state = 4;
    }
    e->pos = is_clamped_position(&g->room, e->pos);
    if (n->state == 8) {
        is_sprite_play(&e->sprite, IS_AN_Dash, 0);
        e->friction = e->friction * 0.6f;
        V2 add = v2_mul(n->v2, 3.5f);
        if (e->friction != 0.0f) {
            e->vel = v2_add(e->vel, v2_div(add, e->friction));
        }
        int sf = n->state_frame - 1;
        n->state_frame = sf;
        if (0 < sf) {
            return;
        }
        n->state = 4;
        n->state_frame = r;
        return;
    }
    if (n->state != 4) {
        return;
    }
    is_sprite_play(&e->sprite, IS_AN_Idle, 0);
    int sf = n->state_frame;
    if (sf == (sf / 0x14) * 0x14) {
        n->v1 = is_random_unit_vector(g);
        sf = n->state_frame;
    }
    n->state_frame = sf + 1;
    V2 pp = g->ent[is_player_target(g, e)].pos;
    float dist = v2_dist(pp, e->pos) * 0.85f;
    V2 tp = is_calc_target_position(g, e);
    V2 d1 = v2_norm(v2(100.0f, 50.0f)), d2 = v2_norm(v2(100.0f, -50.0f));
    V2 lead = v2_add(tp, v2_mul(g->ent[is_player_target(g, e)].vel, 20.0f));
    V2 dir = v2_norm(v2_sub(lead, e->pos));
    if (100 < n->state_frame) {
        float d = v2_dist(tp, e->pos);
        if (80.0f < d && d < 160.0f && n->state_frame % 3 == 0 && is_random_n(&g->mt, 2) != 0
                && (0.98f < v2_dot(dir, d1) || 0.98f < v2_dot(dir, d2)
                    || 0.98f < v2_dot(dir, v2(-d1.x, -d1.y))
                    || 0.98f < v2_dot(dir, v2(-d2.x, -d2.y)))) {
            is_sound(g, 0x92, 2);
            n->state = 8;
            n->state_frame = 0x14;
            n->v2 = dir;
        }
    }
    V2 want = v2_sub(v2_add(lead, v2_mul(n->v1, dist)), e->pos);
    V2 nd = v2_norm(want);
    float fx;
    if (!e->flip_x) {
        if (want.x >= -40.0f) {
            fx = 1.0f;
        } else {
            e->flip_x = 1;
            fx = -1.0f;
        }
    } else if (want.x <= 40.0f) {
        fx = -1.0f;
    } else {
        e->flip_x = 0;
        fx = 1.0f;
    }
    V2 v = v2_mul(v2(fx, nd.y), 3.0f);
    e->vel = v2(is_lerp(e->vel.x, v.x, 0.1f), is_lerp(e->vel.y, v.y, 0.1f));
}

// Entity_NPC::ai_embryo: a passive walker (state 3) that wanders or flees, keeps the
// "Walk Sad" loop and is slowed down whenever its Landing animation fires
IS_FN IS_NOINLINE void is_ai_embryo(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    if (e->u.npc.state == 0) {
        e->u.npc.state = 3;
        return;
    }
    e->friction = e->friction * 0.8f;
    if (!is_sprite_event_seen(&e->sprite, IS_EV_Landed)) {
        if (!(e->flags & 0x1000800)) {
            is_pf_move_randomly(g, s, 0);
        } else {
            is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
            e->friction = e->friction * 0.8f;
        }
    }
    if (is_sprite_event(&e->sprite, IS_EV_Landed)) {
        // the landing sound's volume draw (0.4 + 0.3 * Random())
        is_random(&g->mt);
        is_sound(g, 0xcd, 2);
    }
    if (is_sprite_event_seen(&e->sprite, IS_EV_Landed)) {
        e->friction = e->friction * 0.7f;
    }
    is_sprite_play(&e->sprite, IS_AN_Walk_Sad, 0);
    e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
}

// Entity_NPC::ai_dukie: Dukie drifts with a 0.9 friction and coughs out attack flies
// (0x100) when its cooldown runs out and the room holds fewer than eight enemies
IS_FN IS_NOINLINE void is_ai_dukie(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    uint32_t st = n->state;
    if (st == 0) {
        n->state = 4;
        e->grid_coll = 3;
        e->vel = is_random_unit_vector(g);
        n->projectile_cooldown = 0x3c;
        return;
    }
    e->friction = e->friction * 0.9f;
    if (st == 4) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        if (!(0 < n->projectile_cooldown) && is_random_n(&g->mt, 10) == 0
                && is_alive_enemy_count(g, e) < 8) {
            if (!(e->flags & 0x200)) {
                n->state = 8;
            }
        }
    } else if (st == 8) {
        is_sprite_play(&e->sprite, IS_AN_Cough, 0);
        if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
            is_sound(g, 0x13e, 2);
            uint32_t seed = is_mt_u32(&g->mt);
            V2 v = v2_add(e->vel, v2_mul(is_random_unit_vector(g), 3.5f));
            int a = is_spawn(g, 0x100, 0, 0, v2_add(e->pos, v2(0, 40.0f)), v, s, seed);
            g->ent[a].flags &= ~4ull;
            if (is_random_n(&g->mt, 3) == 0) {
                seed = is_mt_u32(&g->mt);
                v = v2_add(e->vel, v2_mul(is_random_unit_vector(g), 3.5f));
                int b = is_spawn(g, 0x100, 0, 0, v2_add(e->pos, v2(0, 40.0f)), v, s, seed);
                g->ent[b].flags &= ~4ull;
            }
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
            n->projectile_cooldown = is_random_n(&g->mt, 0x1e) + 0x5a;
        }
    }
    int cd = n->projectile_cooldown;
    if (0 < cd) {
        n->projectile_cooldown = cd - 1;
    }
    if (!(e->flags & 0x200)) {
        V2 d = v2(0.3f, 0.3f);
        if (e->vel.x <= 0.0f && e->vel.x != 0.0f) {
            d.x = -d.x;
        }
        if (e->vel.y <= 0.0f && e->vel.y != 0.0f) {
            d.y = -d.y;
        }
        e->vel = v2_add(e->vel, v2_div(d, e->friction));
    } else {
        is_pf_move_randomly(g, s, 0);
    }
}

// ---- NPC AI: flying, stationary and other enemies ----
// The fireplace's animation names are three per subtype, in the game's PTR_s_Flickering,
// PTR_s_NoFire and PTR_s_Dissapear tables (NoFire, NoFire2, NoFire3 for subtypes 0..2)
IS_FN int is_fireplace_anim(int name, int subtype) {
    assert((uint32_t)subtype < 3);
    return name + subtype;
}

// Entity_NPC::ai_fireplace: the fireplaces (33). An unlit one (HitPoints <= 1.5) sits in
// State 3 with the "NoFire" animation and a 900 path weight, a lit one in State 8 (950)
// and "Flickering"; the subtype (0..2) picks the animation variant and is rolled at the
// room's first frame, where a blue fireplace (2) lights up into the purple one (3) one
// time in a hundred. Damage never lands: the queued entries burn 1-3 HP each and are
// dropped. A drained pool or fire damage extinguishes it (2/3 poof with a trinket roll).
// The red (1) and purple (3) ones shoot a fire ball every ProjectileCooldown frames when
// the player is within 160 units in plain sight, and a lit one puffs embers.
IS_FN IS_NOINLINE void is_ai_fireplace(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        e->flags |= 0x40000;
        IsRng rng = is_rng(e->init_seed, 0x23);
        if (is_room_frame_count(g) == 0) {
            if (e->variant == 2 && is_rng_int(&rng, 100) == 0) {
                is_npc_morph(g, s, e->type, 3, e->subtype, -1);
            }
            e->subtype = (int)is_rng_int(&rng, 3);
        }
        e->target_pos = e->pos;
        n->projectile_cooldown = (int)is_random_n(&g->mt, 0x1e) + 0x3c;
        e->flags = (e->flags & ~4ull) | 0x42050011ull;
        int gi = is_grid_index(&g->room, e->pos);
        if (e->hp <= 1.5f) {
            is_room_set_grid_path(&g->room, gi, 900);
            n->state = 3;
            e->ent_coll = 0;
            e->grid_coll = 0;
            is_sprite_play(&e->sprite, is_fireplace_anim(IS_AN_NoFire, e->subtype), 0);
        } else {
            is_room_set_grid_path(&g->room, gi, 0x3b6);
            n->state = 8;
            is_sprite_play(&e->sprite, is_fireplace_anim(IS_AN_Flickering, e->subtype), 0);
        }
        return;
    }
    e->vel = v2_sub(e->target_pos, e->pos);
    if (0.0f < e->damage_taken || e->dead) {
        // the game's LAB_005a48a5: a dead-but-unremoved fireplace comes back with 1 HP
        int reset = 1;
        int fire = (e->damage_flags & 4) != 0;
        if ((uint32_t)e->variant < 2) {
            if (n->state == 8) {
                float hp = e->hp;
                int nd = e->n_damage;
                for (int i = 0; i < nd; i++) {
                    float a = e->damage[i].amount;
                    if (10.0f < a) {
                        hp = hp - (is_random_n(&g->mt, 3) == 0 ? 3.0f : 2.0f);
                        e->hp = hp;
                    } else if (0.0f < a) {
                        hp = hp - (is_random_n(&g->mt, 3) == 0 ? 2.0f : 1.0f);
                        e->hp = hp;
                    }
                }
                e->hp = hp <= 1.0f ? 1.0f : hp;
                if (e->hp < 1.5f || e->dead || fire) {
                    is_room_set_grid_path(&g->room, is_grid_index(&g->room, e->pos), 900);
                    e->hp = 1.0f;
                    n->state = 3;
                    e->ent_coll = 0;
                    e->grid_coll = 0;
                    is_sprite_play(&e->sprite, is_fireplace_anim(IS_AN_NoFire, e->subtype), 0);
                    is_sound(g, 0x105, 2);
                    is_sprite_play(&e->sprite,
                        is_fireplace_anim(IS_AN_Dissapear, e->subtype), 0);
                    // DropSeed: one time in ten a pickup, one in four of those a trinket
                    if (is_rng_float(&e->drop_rng) < 0.1f) {
                        int variant = 0x14;
                        if (is_rng_float(&e->drop_rng) < 0.25f) {
                            assert(!is_has_trinket(g, &g->player, 0x16));
                            variant = 10;
                        }
                        uint32_t seed = is_rng_next(&e->drop_rng);
                        (void)is_spawn(g, 5, variant, 0, e->pos, v2(0, 0), s, seed);
                    }
                }
            }
        } else if ((uint32_t)(e->variant - 2) < 2) {
            int hit = e->dead || fire;
            if (n->state == 8) {
                if (hit) {
                    // 2 and 3 extinguish with a poof and their own trinket roll
                    is_room_set_grid_path(&g->room, is_grid_index(&g->room, e->pos), 900);
                    e->hp = 1.0f;
                    n->state = 3;
                    e->ent_coll = 0;
                    e->grid_coll = 0;
                    is_sprite_play(&e->sprite, is_fireplace_anim(IS_AN_NoFire, e->subtype), 0);
                    is_sound(g, 0x105, 2);
                    uint32_t seed = is_mt_u32(&g->mt);
                    is_cosmetic_effect(g, 0xf);
                    if (is_rng_int(&e->drop_rng, 4) == 0) {
                        assert(!is_has_trinket(g, &g->player, 0x16));
                        seed = is_rng_next(&e->drop_rng);
                        (void)is_spawn(g, 5, 10, 3, e->pos, v2(0, 0), s, seed);
                    }
                } else {
                    reset = 0;   // straight to the tail, no Dead reset
                }
            }
        }
        if (reset && e->dead) {
            e->hp = 1.0f;
            e->dead = 0;
        }
    }
    e->damage_taken = 0.0f;
    e->damage_flags = 0;
    e->n_damage = 0;
    if (e->variant == 1 || e->variant == 3) {
        if (0 < n->projectile_cooldown) {
            n->projectile_cooldown--;
        } else if (n->state == 8 && is_random_n(&g->mt, 5) == 0) {
            V2 d8 = v2_add(e->pos, v2(0.0f, -15.0f));
            V2 pl = g->ent[0].pos;
            V2 a = v2_sub(pl, d8);
            d8 = v2_add(d8, v2_mul(v2_norm(a), 25.0f));
            if (v2_len(a) < 160.0f && is_check_line(&g->room, d8, pl, 3, 0, 0, 0)
                    && is_random_n(&g->mt, 0xf) == 0) {
                uint32_t seed = is_mt_u32(&g->mt);
                int p = is_spawn(g, 9, 0, 0, d8, v2_mul(v2_norm(a), 5.0f), s, seed);
                IsProj* pr = &g->ent[p].u.proj;
                uint64_t f = pr->flags | 0x8000ull;   // ProjectileFlags::FIRE
                pr->flags = f;
                if (e->variant == 3) {
                    pr->scale = 1.5f;
                    pr->flags = f | 1ull;             // ProjectileFlags::SMART
                }
                n->projectile_cooldown = 0x54;
            }
        }
    } else if (0 < n->projectile_cooldown) {
        n->projectile_cooldown--;
    }
    if (n->state == 8 && is_random_n(&g->mt, 7) == 0) {
        float py = is_random(&g->mt);
        float px = is_random(&g->mt);
        V2 pos = v2_add(e->pos, v2(px * 16.0f - 8.0f,
            (-15.0f - (e->hp * 15.0f) / 6.0f) - py * 15.0f));
        float vy = is_random(&g->mt);
        float vx = is_random(&g->mt);
        V2 vel = v2(vx * 0.4f - 0.2f, vy * -1.6f - 0.8f);
        uint32_t seed = is_mt_u32(&g->mt);
        (void)is_spawn(g, 1000, 0x42, 0, pos, vel, s, seed);
    }
    if (n->state == 3 && is_grid_collision_at(&g->room, e->pos) != 0) {
        is_remove(e);
    }
}

// Entity_NPC::ai_crispy: the burning bony sheds embers as its HP falls.
IS_FN void is_ai_crispy(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        is_sprite_play_overlay(&e->sprite, IS_AN_Head, 0);
        return;
    }
    float burn = is_map_to_range(e->hp, e->max_hp * 0.4f, e->max_hp * 0.9f, 1.0f, 0.0f, 1);
    if (n->state == 4) {
        if (is_frame(g, e, 20, e->index) && is_random_n(&g->mt, 3) == 0) {
            is_sound(g, 0xa7, 0x78);
        }
        V2 target = is_calc_target_position(g, e);
        V2 d = v2_sub(v2_add(target, v2_mul(g->ent[is_player_target(g, e)].vel, 10.0f)),
            e->pos);
        if (!is_check_line(&g->room, e->pos, target, 0, 0, 0, 0)) {
            is_pf_find_grid_path(g, s, is_calc_target_position(g, e), burn * 0.5f + 0.6f,
                900, 1);
        } else {
            e->vel = v2_add(e->vel, v2_mul(v2_norm(d), 0.65f));
        }
        if (is_random(&g->mt) < burn * 0.2f) {
            float py = is_random(&g->mt);
            float px = is_random(&g->mt);
            V2 pos = v2_add(e->pos, v2(px * 16.0f - 8.0f, -15.0f - py * 15.0f));
            float vy = is_random(&g->mt);
            float vx = is_random(&g->mt);
            V2 vel = v2(vx * 0.4f - 0.2f, vy * -1.6f - 0.8f);
            uint32_t seed = is_mt_u32(&g->mt);
            (void)is_spawn(g, 1000, 0x42, 0, pos, vel, s, seed);
        }
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        if (is_frame(g, e, 2, e->index) && is_random_n(&g->mt, 5) == 0) {
            is_make_splat(g, e->pos, is_random(&g->mt) * 0.4f + 0.4f);
        }
    }
    if (is_frame(g, e, 30, e->init_seed % 30)) {
        (void)is_take_damage(g, e, 1.0f, 0, 30, -1);
    }
    if (burn > 0.3f && e->grid_hit) {
        e->vel = v2_mul(v2_norm(e->vel), v2_len(e->pre_grid_vel));
    }
    e->friction = (burn * 0.15f + 0.8f) * e->friction;
}

// Entity_NPC::ai_bony_skinny: Bony (0xe2: the walking bones that shoot) and Bony2 (0xe3,
// which plays the same walk), the Drowned/Burning Bony variants. The 0xe2 walks at the
// player, fires a variant-1 bone when its Attack animation's Shoot event fires and, on
// death, either morphs into 0xe3 or bursts into attack flies. The Crispy (0xe2 variant 2)
// is ai_crispy. 0x115 (the scarred bony) is not on floors 1-6 and stays asserted.
IS_FN void is_ai_bony_skinny(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int t = e->type;
    assert(t == 0xe2 || t == 0xe3);
    assert(!(t == 0xe2 && e->variant == 2));   // ai_crispy's dark fire: the effects slice
    if (n->state == 0) {
        n->state = 4;
        if (t == 0xe2) {
            is_sprite_play_overlay(&e->sprite, IS_AN_Head, 0);
        }
        if (t == 0xe3) {
            e->flags |= 0x10000;
        }
        return;
    }
    if (n->state == 4) {
        if (t == 0xe2) {
            if (is_frame(g, e, 0x14, e->index) && is_random_n(&g->mt, 3) == 0) {
                is_sound(g, (e->variant == 0 ? 2 : 0) + 0xa5, 0x78);
            }
            if (!(e->flags & 0x1000800)) {
                is_pf_find_grid_path(g, s, is_calc_target_position(g, e), 0.5f, 900, 1);
            } else {
                is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
                if (0 < n->pf.evade) {
                    e->friction = e->friction * 0.8f;
                }
            }
            is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
            if (is_frame(g, e, 7, e->index)) {
                // a small blood creep, 0.1 sprite scale, 0.5 scale, 0x1e frames
                uint32_t seed = is_mt_u32(&g->mt);
                int w = is_spawn(g, 1000, 0x16, 0, e->pos, v2(0, 0), s, seed);
                IsEffect* wf = &g->ent[w].u.eff;
                wf->sprite_scale = v2(0.1f, 0.1f);
                wf->scale = 0.5f;
                wf->timeout = 0x1e;
                wf->lifespan = 0x1e;
            }
        } else if (t == 0xe3) {
            if (is_frame(g, e, 0x1e, e->index) && is_random_n(&g->mt, 3) == 0) {
                is_sound(g, 0x74, 0x78);
            }
            int gi = is_grid_index(&g->room, e->pos);
            if ((uint32_t)gi < 0x1c0) {
                is_room_set_grid_path(&g->room, gi, 900);
            }
            is_pf_update_grid_index(g, e);
            is_pf_move_randomly_axis_aligned(g, s, 1.25f, 0);
            if (v2_len_sq(e->vel) < 1.0f) {
                is_sprite_set_frame_named(&e->sprite, IS_AN_WalkDown, 0);
            } else if (fabsf(e->vel.y) < fabsf(e->vel.x)) {
                is_sprite_play(&e->sprite, IS_AN_WalkHori, 0);
                e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
            } else if (e->vel.y <= 0.0f) {
                is_sprite_play(&e->sprite, IS_AN_WalkUp, 0);
            } else {
                is_sprite_play(&e->sprite, IS_AN_WalkDown, 0);
            }
            if (is_frame(g, e, 3, e->index) && !(e->flags & 0x200)
                    && !(e->flags & 0x1000800)
                    && (!(e->flags & 0x20000000)
                        || g->ent[is_player_target(g, e)].type != 1)) {
                float r = is_random(&g->mt) * 16.0f;
                int player = is_player_target(g, e);
                V2 target = v2_add(g->ent[player].pos, v2_mul(g->ent[player].vel, r));
                target = is_clamped_position_margins(&g->room, target, 20, 20, 20, 20);
                V2 cell = is_grid_pos(&g->room, n->pf.grid);
                V2 d = v2_sub(cell, target);
                if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f)
                        && v2_len(d) < 200.0f
                        && is_check_line(&g->room, cell, target, 3, 0, 0, 0)) {
                    n->state = 8;
                    n->state_frame = 0;
                    V2 to = v2_sub(target, e->pos);
                    if (fabsf(to.y) < fabsf(to.x)) {
                        is_sprite_play(&e->sprite, IS_AN_AttackHori, 0);
                        e->flip_x = to.x < 0.0f;
                    } else if (to.y <= 0.0f) {
                        is_sprite_play(&e->sprite, IS_AN_AttackUp, 0);
                    } else {
                        is_sprite_play(&e->sprite, IS_AN_AttackDown, 0);
                    }
                }
            }
        }
    } else if (n->state == 8) {
        if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
            IsParams q = is_params(g);
            q.variant = 1;   // the bone
            is_sound(g, 0xf9, 2);
            V2 shot = v2_mul(v2_norm(v2_sub(g->ent[is_player_target(g, e)].pos, e->pos)),
                10.0f);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, shot, 0, &q, out);
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            if (t == 0x115 && n->state_frame < 2) {
                assert(0);   // the scarred bony replays its animation twice
            } else {
                n->state = 4;
            }
        }
        e->friction = e->friction * 0.3f;
    }
    if (e->dead && t == 0xe2 && e->variant == 1) {
        // the drowned bony morphs into Bony2 or bursts into attack flies
        if (is_random_n(&g->mt, 2) == 0) {
            is_sound(g, 0x73, 2);
            is_npc_morph(g, s, 0xe3, 0, 0, -1);
            e->dead = 0;
            e->hp = e->max_hp;
        } else {
            V2 v = v2_mul(is_random_unit_vector(g), 2.0f);
            uint32_t seed = is_mt_u32(&g->mt);
            int fly = is_spawn(g, 0x12, 0, 0, e->pos, v, s, seed);
            g->ent[fly].flags &= ~4ull;
            if (is_random_n(&g->mt, 2) == 0) {
                seed = is_mt_u32(&g->mt);
                fly = is_spawn(g, 0x12, 0, 0, e->pos, v2(-v.x, -v.y), s, seed);
                g->ent[fly].flags &= ~4ull;
            }
        }
    }
    e->friction = e->friction * 0.8f;
}


// Entity_NPC::ai_guts: the four directions in DAT_009613e0.
IS_TABLE(int8_t, IS_GUTS_DIR, [4][2], {{0, 1}, {1, 0}, {0, -1}, {-1, 0}})

IS_FN int is_guts_fireplace_cell(const IsGame* g, const int16_t* q, int nq, int cell) {
    for (int i = 0; i < nq; i++) {
        const IsEnt* o = &g->ent[q[i]];
        if (o->type == 0x21 && is_grid_index(&g->room, o->pos) == cell) {
            return 1;
        }
    }
    return 0;
}

IS_FN IS_NOINLINE void is_ai_guts(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int enabled = !(is_desc(g, g->room_index)->flags & 2);
    int active = e->type == 0xda ? enabled : 1;
    if (e->type == 0xda && e->dead && e->spawn_grid >= 0) {
        assert(e->spawn_grid < IS_GRID_MAX);
        is_desc(g, g->room_index)->saved_tile[e->spawn_grid] = 1;
    }
    if (n->state == 0) {
        n->i1 = -1;
        n->i2 = 0;
        e->target_pos = v2(0, 0);
        e->flip_x = 1;
        n->state = 4;
        if (e->type == 0xda) {
            e->invincible = 1;
            e->flags = (e->flags & ~4ull) | 1;
        }
        if (e->subtype != 0) {
            n->i1 = 4 - (e->subtype < 4 ? e->subtype : 4);
        }
        n->v1 = v2(0, 0);
        return;
    }
    if (e->type == 0x28) {
        is_sprite_play(&e->sprite, IS_AN_Roll, 0);
    } else if (e->type == 0xda) {
        int fc = is_frame_count(g, e);
        if (fc < 30 || !enabled) {
            is_sprite_play(&e->sprite, IS_AN_No_Spikes, 0);
            e->coll_damage = 0.0f;
        } else {
            if (fc == 30) {
                is_sound(g, 0xcd, 2);
                e->coll_damage = IS_TAB(IS_CONFIGS)[e->config].coll_damage;
            }
            is_sprite_play(&e->sprite, IS_AN_Spikes, 0);
        }
    }
    int16_t q[IS_MAX_ENT];
    int nq = is_query_radius(g, e->pos, 80.0f, 8, q);
    if (n->i1 < 0 && active) {
        n->i1 = 0;
        while (n->i1 < 4) {
            int dx = IS_TAB(IS_GUTS_DIR)[n->i1][0];
            int dy = IS_TAB(IS_GUTS_DIR)[n->i1][1];
            V2 p = v2(e->pos.x + (float)(dx * 40), e->pos.y + (float)(dy * 40));
            if (is_grid_collision_at(&g->room, p) != 0
                    || is_guts_fireplace_cell(g, q, nq, is_grid_index(&g->room, p))) {
                break;
            }
            n->i1++;
        }
        if (n->i1 == 4) {
            n->i1 = is_random_n(&g->mt, 4);
        }
    }
    if (n->i1 < 0 || !active) {
        e->grid_coll = 5;
        e->friction *= 0.9f;
    } else {
        e->friction *= 0.6f;
    }
    if (v2_is_zero(e->target_pos) && active) {
        int dx = IS_TAB(IS_GUTS_DIR)[n->i1][0];
        int dy = IS_TAB(IS_GUTS_DIR)[n->i1][1];
        V2 diag = v2(e->pos.x + (float)((-dy - dx) * 40),
            e->pos.y + (float)((dx - dy) * 40));
        V2 side = v2(e->pos.x - (float)(dy * 40), e->pos.y + (float)(dx * 40));
        int dc = is_grid_collision_at(&g->room, diag);
        int sc = is_grid_collision_at(&g->room, side);
        int di = is_grid_index(&g->room, diag), si = is_grid_index(&g->room, side);
        if (is_guts_fireplace_cell(g, q, nq, di)) {
            dc = 3;
        }
        if (is_guts_fireplace_cell(g, q, nq, si)) {
            sc = 3;
        }
        if (sc == 0 && dc != 0 && n->i2 == 0) {
            n->i2 = 1;
            n->i1--;
        } else {
            V2 next = v2(e->pos.x + (float)(dx * 40), e->pos.y + (float)(dy * 40));
            int i = is_grid_index(&g->room, next);
            if (is_grid_collision(&g->room, i) == 0
                    && !is_guts_fireplace_cell(g, q, nq, i)) {
                e->target_pos = is_grid_pos(&g->room, i);
                n->i2 = 0;
            } else {
                n->i1++;
            }
        }
    }
    if (n->i1 >= 4) {
        n->i1 -= 4;
    } else if (n->i1 < 0) {
        n->i1 += 4;
    }
    if (!v2_is_zero(e->target_pos) && active) {
        V2 d = v2_sub(e->pos, e->target_pos);
        float len = v2_len(d);
        if (len < 10.0f) {
            e->target_pos = v2(0, 0);
        } else if (len - n->v1.x >= 2.0f || len - n->v1.x <= -2.0f) {
            n->v1.y = 0.0f;
            n->v1.x = len;
        } else {
            n->v1.y += 0.033333335f;
            if (n->v1.y >= 0.25f) {
                e->target_pos = v2(0, 0);
            }
        }
        float speed = e->type == 0x28 && e->variant == 1 ? 3.3f : 3.0f;
        e->vel = v2_sub(e->vel, v2_div(v2_mul(d, speed / len), e->friction));
        if (!v2_is_zero(e->target_pos)) {
            if (fabsf(d.y) <= fabsf(d.x)) {
                e->vel.y = e->vel.y * 0.6f + (e->target_pos.y - e->pos.y) * 0.4f;
            } else {
                e->vel.x = e->vel.x * 0.6f + (e->target_pos.x - e->pos.x) * 0.4f;
            }
        }
    }
    if (e->type == 0x28 && is_frame(g, e, e->variant == 1 ? 2 : 5, e->index)) {
        if (e->variant == 1) {
            uint32_t seed = is_mt_u32(&g->mt);
            int effect = is_spawn(g, 1000, 0x16, 0, e->pos, v2(0, 0), s, seed);
            g->ent[effect].u.eff.sprite_scale = v2(0.1f, 0.1f);
            g->ent[effect].u.eff.scale = 0.75f;
            g->ent[effect].u.eff.timeout = 20;
            g->ent[effect].u.eff.lifespan = 20;
        } else {
            is_make_splat(g, e->pos, is_random(&g->mt) * 0.7f);
        }
    }
}

IS_FN int is_cfg_stage(int cfg);

// Entity_NPC::ai_portal's stage and monster tables.
IS_TABLE(uint8_t, IS_PORTAL_STAGE, [8], {0, 0, 1, 1, 2, 2, 3, 3})
IS_TABLE(uint8_t, IS_PORTAL_GREED_STAGE, [6], {0, 1, 2, 3, 5, 4})
IS_TABLE(uint16_t, IS_PORTAL_MONSTERS, [6][7], {
    {10, 217, 85, 244, 16, 29, 18},
    {25, 61, 26, 234, 258, 208, 23},
    {24, 41, 34, 227, 212, 229, 32},
    {32, 15, 58, 56, 59, 55, 204},
    {38, 55, 86, 90, 260, 219, 86},
    {259, 252, 225, 55, 278, 258, 55},
})

IS_FN IS_NOINLINE void is_ai_portal(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 3;
        e->ent_coll = 2;
        e->target_pos = e->pos;
        e->pos_offset = v2(0, -30);
        n->i1 = (int)is_rng_int(&e->drop_rng, 5) + 1;
        n->i2 = 0;
        return;
    }
    if ((g->stage > 10 && g->stage != 12) || g->stage == 9) {
        is_remove(e);
    }
    is_sprite_play(&e->sprite, IS_AN_Idle, 0);
    if (n->state == 3) {
        int count = 0;
        for (int i = 0; i < g->n_order; i++) {
            const IsEnt* o = &g->ent[g->order[i]];
            count += is_enemy(o) && o->spawner_ent == s;
        }
        if (n->i2 < 1) {
            if (count < 3) {
                n->state = 8;
                n->i2 = is_random_n(&g->mt, 60) + 90;
            } else {
                n->i2 = is_random_n(&g->mt, 30) + 60;
            }
        }
    } else if (n->state == 8) {
        int stage = g->stage - 1;
        if (g->stage == 12) {
            int cfg = is_desc(g, g->room_index)->data;
            int st = cfg < 0 ? 0 : is_cfg_stage(cfg);
            stage = (uint32_t)(st - 1) < 3 ? 0 : (uint32_t)(st - 4) < 3 ? 2
                : (uint32_t)(st - 7) < 3 ? 4 : (uint32_t)(st - 10) < 3 ? 6
                : st == 15 ? 9 : 0;
        }
        int row = 4;
        if ((uint32_t)(g->difficulty - 2) >= 2) {   // !Game::IsGreedMode
            if ((uint32_t)stage < 8) {
                row = IS_TAB(IS_PORTAL_STAGE)[stage];
            }
        } else if ((uint32_t)stage < 6) {
            row = IS_TAB(IS_PORTAL_GREED_STAGE)[stage];
        }
        int type = IS_TAB(IS_PORTAL_MONSTERS)[row][is_rng_int(&e->drop_rng, 7)];
        int variant = type == 0x37 ? (row == 4 ? 2 : row == 5)
            : type == 0xd0 ? 1 : type == 0x104 ? 10 : 0;
        uint32_t seed = is_rng_next(&e->drop_rng);
        int child = is_spawn(g, type, variant, 0, e->pos, v2(0, 0), s, seed);
        assert(child >= 0);
        IsEnt* o = &g->ent[child];
        assert(!n->champion && !(e->flags & 0x100));
        if (o->hp > o->max_hp) {
            o->hp = o->max_hp;
        }
        o->spawner_ent = s;
        is_npc_update(g, child);
        is_sound(g, 0x1c, 2);
        n->i1--;
        int wave = is_room_next_shockwave_id(&g->room);
        is_room_set_shockwave(&g->room, wave, v2_add(e->pos, e->pos_offset),
            0.0f, 0.03f, 0.015f, 0, 10);
        n->state = 3;
    }
    if (n->i2 > 0) {
        n->i2--;
    }
    if (n->i1 < 1) {
        is_remove(e);
    }
    e->pos = e->target_pos;
    e->friction *= 0.7f;
}

// Entity_NPC::ai_gurgle.
IS_FN IS_NOINLINE void is_ai_gurgle(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    if (e->dead) {
        if (e->hp > -25.0f && is_random_n(&g->mt, 100) < 15) {
            is_npc_morph(g, s, 0xee, 0, 0, -1);
            e->dead = 0;
            e->hp = e->max_hp;
            n->projectile_cooldown = is_random_n(&g->mt, 20) + 20;
        }
        return;
    }
    if (e->damage_taken > 0.0f) {
        (void)is_drop_refused_damage(e);
    }
    if (n->state != 4) {
        if (n->state_frame == 5) {
            is_sound(g, 0xd5, 2);
            IsParams q = is_params(g);
            int p = is_fire_boss_projectiles(g, s, 1, g->ent[is_player_target(g, e)].pos,
                10.0f, &q);
            IsEnt* shot = &g->ent[p];
            shot->u.proj.flags |= 2;
            V2 vel = shot->vel;
            shot->u.proj.scale = 1.6f;
            shot->vel = v2_mul(vel, 0.55f);
            shot->u.proj.falling_accel -= 0.6f;
            shot->u.proj.falling_speed = shot->u.proj.falling_speed * 0.7f - 3.0f;
        }
        e->friction *= 0.7f;
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        }
        n->state_frame++;
        return;
    }
    if (is_random_n(&g->mt, 10) == 0) {
        float scale = is_random(&g->mt) * 0.5f + 0.2f;
        is_make_splat(g, v2_add(e->pos, v2(0, 1)), scale);
    }
    is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
    if (!(e->flags & 0x1000800)) {
        is_pf_find_grid_path(g, s, is_calc_target_position(g, e), 0.6f, 0, 1);
    } else {
        is_pf_evade_target(g, s, g->ent[is_player_target(g, e)].pos);
        e->friction *= 0.8f;
    }
    if (n->pf.direct && is_random_n(&g->mt, 3) == 0) {
        is_sound(g, 0xa5, 0x28);
    }
    e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
    if (is_random_n(&g->mt, 60) == 0 && !(e->flags & 0x1000a00)) {
        V2 d = v2_sub(e->pos, g->ent[is_player_target(g, e)].pos);
        if (v2_len_sq(d) < 16900.0f) {
            n->state_frame = 0;
            n->state = 8;
            is_sprite_play(&e->sprite, IS_AN_Attack, 1);
        }
    }
}

// Entity_NPC::ai_constant_stonehead.
IS_TABLE(int16_t, IS_STONE_IDLE, [4],
    {IS_AN_IdleLeft, IS_AN_IdleUp, IS_AN_IdleRight, IS_AN_IdleDown})
IS_TABLE(int16_t, IS_STONE_SHOOT, [4],
    {IS_AN_ShootLeft, IS_AN_ShootUp, IS_AN_ShootRight, IS_AN_ShootDown})
IS_TABLE(int16_t, IS_STONE_AFTER, [4],
    {IS_AN_IdleDown, IS_AN_IdleUp, IS_AN_IdleLeft, IS_AN_IdleRight})

IS_FN IS_NOINLINE void is_ai_constant_stonehead(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int cross = (uint32_t)(e->variant - 10) < 2;
    int clear = (is_desc(g, g->room_index)->flags & 2) != 0;
    if (cross && e->variant == 10 && is_alive_enemy_count(g, e) < 1
            && g->room.clear_countdown < 1) {
        clear = 1;
    }
    if (n->state == 0) {
        is_pf_update_grid_index(g, e);
        e->target_pos = is_grid_pos(&g->room, n->pf.grid);
        e->flags |= 0x40000001ull;
        e->invincible = 1;
        if (e->subtype == 0) n->v1 = v2(-1, 0);
        if (e->subtype == 1) n->v1 = v2(0, -1);
        if (e->subtype == 2) n->v1 = v2(1, 0);
        if (e->subtype == 3) n->v1 = v2(0, 1);
        n->state = 3;
        if (cross) {
            n->i1 = 22;
        }
        if (clear) {
            int anim = cross ? (e->subtype == 0 ? IS_AN_ClosedEyes1 : IS_AN_ClosedEyes2)
                : IS_AN_ClosedEyes;
            is_sprite_play(&e->sprite, anim, cross);
            n->state = 0x10;
            e->flags &= ~4ull;
        }
    } else if (n->state == 3) {
        if (cross) {
            is_sprite_play(&e->sprite, e->subtype == 0 ? IS_AN_Idle1 : IS_AN_Idle2, 0);
            if (n->i1 > 0) {
                n->i1--;
            } else {
                n->state = 8;
                is_sprite_play(&e->sprite,
                    e->subtype == 0 ? IS_AN_ShootAndRotate1 : IS_AN_ShootAndRotate2, 1);
            }
        } else {
            if (is_sprite_finished(&e->sprite, -1) && (uint32_t)e->subtype < 4) {
                is_sprite_play(&e->sprite, IS_TAB(IS_STONE_IDLE)[e->subtype], 0);
            }
            if (is_frame(g, e, 20, 0)) {
                n->state = 8;
                if ((uint32_t)e->subtype < 4) {
                    is_sprite_play(&e->sprite, IS_TAB(IS_STONE_SHOOT)[e->subtype], 0);
                }
            }
        }
    } else if (n->state == 8) {
        if (cross) {
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                is_sound(g, 0x106, 0);
                IsParams p = is_params(g);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2(10, 0), e->subtype == 0 ? 6 : 7,
                    &p, out);
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 3;
                n->i1 = 0;
                e->subtype = e->subtype == 0;
            }
            if (clear) {
                is_sprite_play(&e->sprite,
                    e->subtype == 0 ? IS_AN_CloseEyes1 : IS_AN_CloseEyes2, 1);
                n->state = 0x10;
            }
        } else {
            IsParams p = is_params(g);
            p.height_mod = 13.0f;
            p.falling_speed_mod -= 4.0f;
            p.falling_accel_mod -= 0.05f;
            p.velocity_multi *= 1.07f;
            if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
                // The Bullet null in 202.000_constant stone shooter.anm2 is fixed per shot.
                assert(e->variant == 0);
                V2 off = v2(e->subtype == 0 ? -13.0f / 0.65f
                    : e->subtype == 2 ? 13.0f / 0.65f : 0.0f, 0);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, v2_add(e->pos, off), v2_mul(n->v1, 7.0f),
                    0, &p, out);
                is_sound(g, 0x106, 2);
            }
            if (is_sprite_finished(&e->sprite, -1)) {
                n->state = 3;
                if ((uint32_t)e->subtype < 4) {
                    is_sprite_play(&e->sprite, IS_TAB(IS_STONE_AFTER)[e->subtype], 0);
                }
            }
            if (clear) {
                is_sprite_play(&e->sprite, IS_AN_CloseEyes, 0);
                n->state = 0x10;
            }
        }
    } else if (n->state == 0x10 && is_sprite_finished(&e->sprite, -1)) {
        int anim = cross ? (e->subtype == 0 ? IS_AN_ClosedEyes1 : IS_AN_ClosedEyes2)
            : IS_AN_ClosedEyes;
        is_sprite_play(&e->sprite, anim, cross);
    }
    if (e->dead && e->spawn_grid >= 0) {
        assert(e->spawn_grid < IS_GRID_MAX);
        is_desc(g, g->room_index)->saved_tile[e->spawn_grid] = 1;
    }
    e->vel = v2_sub(e->target_pos, e->pos);
    is_room_set_grid_path(&g->room, n->pf.grid, e->dead ? 900 : 3000);
}

// Entity_NPC::ai_wrath.
IS_FN IS_NOINLINE void is_ai_wrath(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    for (int i = 0; i < e->n_damage; i++) {
        IsDamage* d = &e->damage[i];
        if (d->flags & 4) {
            if (d->src_spawner == e->type) {
                d->amount = 20.0f;
            } else if (d->src_spawner == 1) {
                d->amount = 200.0f;
            }
        }
    }
    e->friction *= 0.85f;
    if (n->state == 8) {
        if (e->grid_hit || e->ent_hit) {
            n->state = 4;
        } else {
            e->friction *= 0.8f;
            e->vel = v2_add(e->vel, v2_div(v2_mul(n->v2, 1.5f), e->friction));
            V2 cell = is_grid_pos(&g->room, n->pf.grid);
            if (fabsf(e->vel.x) <= fabsf(e->vel.y)) {
                e->pos.x = e->pos.x * 0.9f + cell.x * 0.1f;
            } else {
                e->pos.y = e->pos.y * 0.9f + cell.y * 0.1f;
            }
        }
    } else if (n->state == 4) {
        if (!v2_is_zero(n->v1) && n->state_frame >= 1) {
            n->state_frame--;
            if (v2_len(v2_sub(n->v1, e->pos)) < 130.0f) {
                is_pf_move_randomly_axis_aligned(g, s, 1.0f, 0);
                if (!v2_is_zero(e->target_pos)) {
                    V2 a = v2_sub(e->target_pos, e->pos);
                    V2 b = v2_sub(n->v1, e->pos);
                    if (a.x * b.x > 50.0f || a.y * b.y > 50.0f) {
                        e->friction *= 0.5f;
                        e->target_pos = v2(0, 0);
                    }
                }
            }
        } else {
            is_pf_move_randomly_axis_aligned(g, s, 1.0f, 0);
            V2 target = is_calc_target_position(g, e);
            int dist = (int)v2_len(v2_sub(target, e->pos));
            if (dist < 60) {
                dist = 60;
            }
            if (is_random_n(&g->mt, dist) == 0) {
                n->state = 9;
                is_sprite_play(&e->sprite, IS_AN_Attack, 1);
                n->v2 = v2(0, 0);
            } else {
                is_pf_update_grid_index(g, e);
                float r = is_random(&g->mt);
                V2 player_vel = g->ent[is_player_target(g, e)].vel;
                V2 projected = v2_add(target, v2_mul(v2_mul(player_vel, r), 16.0f));
                V2 cell = is_grid_pos(&g->room, n->pf.grid);
                V2 d = v2_sub(projected, cell);
                if ((fabsf(d.x) < 20.0f || fabsf(d.y) < 20.0f)
                        && v2_len(d) < 200.0f
                        && is_check_line(&g->room, cell, projected, 0, 0, 0, 0)) {
                    n->v2 = fabsf(d.x) <= fabsf(d.y)
                        ? v2(0, d.y < 0.0f ? -1.0f : 1.0f)
                        : v2(d.x < 0.0f ? -1.0f : 1.0f, 0);
                    n->state_frame = 0;
                    if (is_random_n(&g->mt, 2) != 0) {
                        n->state = 8;
                    } else {
                        n->state = 9;
                        is_sprite_play(&e->sprite, IS_AN_Attack, 1);
                    }
                }
            }
        }
    } else if (n->state == 9) {
        if (n->state_frame > 4) {
            int index = is_grid_index(&g->room, e->pos);
            n->v1 = is_grid_pos(&g->room, index);
            uint32_t seed = is_mt_u32(&g->mt);
            int bomb = is_spawn(g, 4, e->variant == 1 ? 4 : 0, 0,
                n->v1, v2_mul(n->v2, 10.0f), s, seed);
            g->ent[bomb].ent_coll = !v2_is_zero(n->v2);
            n->state = 4;
            n->state_frame = 0x3d;
        } else {
            n->state_frame++;
            return;
        }
    }
    if (n->state == 4 || n->state == 8) {
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
    }
}

// Entity_NPC::ai_pride (0x34, the sin miniboss like Wrath).
IS_FN IS_NOINLINE void is_ai_pride(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    // the AI drops every queued hit whose source was spawned by a Pride (its own beams)
    int keep = 0;
    for (int i = 0; i < e->n_damage; i++) {
        if (e->damage[i].src_spawner != e->type) {
            e->damage[keep++] = e->damage[i];
        }
    }
    e->n_damage = keep;
    e->friction *= 0.75f;
    if (n->state == 4) {
        if (v2_len(e->vel) < 1.0f) {
            is_sprite_set_frame_named(&e->sprite, IS_AN_WalkDown, 0);
        } else if (fabsf(e->vel.y) < fabsf(e->vel.x)) {
            is_sprite_play(&e->sprite, IS_AN_WalkHori, 0);
            e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        } else if (0.0f < e->vel.y) {
            is_sprite_play(&e->sprite, IS_AN_WalkDown, 0);
        } else {
            is_sprite_play(&e->sprite, IS_AN_WalkUp, 0);
        }
        is_pf_move_randomly_axis_aligned(g, s, 1.0f, 0);
        if (is_random_n(&g->mt, 0x32) == 0) {
            n->state_frame = 0;
            if (is_random_n(&g->mt, 2) != 0) {
                n->state = 9;
                is_sprite_play(&e->sprite, IS_AN_Attack02, 1);
            } else {
                n->state = 8;
                is_sprite_play(&e->sprite, IS_AN_Attack01, 1);
            }
        }
    } else if (n->state == 8) {
        if (e->variant == 1 && n->state_frame == 0x14) {
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, v2_sub(e->pos, v2(0, -20.0f)), v2(8.0f, 6.0f), 9, &q, out);
        }
        if (n->state_frame == 0xc) {
            is_sound(g, 0xd, 2);
        }
        if (n->state_frame == 0x14) {
            for (int i = 0; i < 4; i++) {
                int ls = is_laser_shoot_angle(g, 4, v2_add(e->pos, v2(0, -10.0f)),
                    (float)i * 90.0f + 45.0f, 0x11, v2(0, -20.0f), s);
                is_laser_update(g, ls);
            }
        }
    } else if (n->state == 9) {
        int t = (int)n->state_frame - 6;
        if (t == 1) {
            is_sound(g, 0x134, 2);
        } else if (0 <= t && t == (t / 5) * 5) {
            int var = t / 5;
            int bvar = -1;
            if (e->variant == 1) {
                if (var < 2) {
                    bvar = 4;
                }
            } else if (var < 4 && e->variant == 0) {
                bvar = 3;
            }
            if (bvar >= 0) {
                // Room::FindFreePickupSpawnPosition(): a random point of the room's bounds
                float r = is_random(&g->mt);
                V2 d = v2_sub(v2(g->room.right, g->room.bottom),
                    v2(g->room.left, g->room.top));
                float m = d.y <= d.x ? d.x : d.y;
                V2 c = v2_add(v2(g->room.left, g->room.top), v2_mul(d, 0.5f));
                V2 at = is_find_free_pickup_spawn(g, c, r * m, 0);
                int cell = is_grid_index(&g->room, at);
                if ((uint32_t)cell < 0x1c0) {
                    g->room.grid[cell].path = 900;
                }
                uint32_t seed = is_mt_u32(&g->mt);
                is_spawn(g, 4, bvar, 0, at, v2(0, 0), s, seed);
            }
        }
    }
    if ((n->state == 8 || n->state == 9) && 0x2d < n->state_frame) {
        n->state = 4;
    }
    n->state_frame++;
}

// Entity_Pickup::get_random_pickup_velocity, airborne pickup type.
IS_FN V2 is_airborne_pickup_velocity(IsGame* g, V2 pos) {
    V2 v = v2(0, 0);
    for (int i = 0; i < 10; i++) {
        v = v2_mul(is_random_unit_vector(g), 5.0f);
        v.y = v.y * 0.2f + 3.0f;
        if (is_check_line(&g->room, pos, v2_add(pos, v2_mul(v, 7.0f)), 1, 0, 0, 0)) {
            break;
        }
    }
    return v;
}

// ItemPool::RemoveTrinket.
IS_FN int is_item_pool_remove_trinket(IsGame* g, int id) {
    if (g->trinket_state[id] != 2) {
        return 0;
    }
    g->trinket_state[id] = 1;
    g->trinket_n--;
    return 1;
}

// Entity_NPC::ai_movable_tnt.
IS_FN IS_NOINLINE void is_ai_movable_tnt(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        e->flags = (e->flags & ~4ull) | 0x20d0011ull;
        n->state = e->hp > 1.0f ? 3 : 0x10;
        return;
    }
    if (0.0f < e->damage_taken) {
        float damage = is_random_n(&g->mt, 3) == 0 ? 2.0f : 1.0f;
        if (e->damage_flags & 4) {
            damage = 4.0f;
        }
        e->hp -= damage;
        if (e->hp <= 1.0f) {
            e->hp = 1.0f;
        }
        e->damage_taken = 0.0f;
        e->damage_flags = 0;
        e->n_damage = 0;
    }
    if (!e->dead && e->hp > 1.0f) {
        if (n->state == 3) {
            int anim = e->hp > 3.0f ? IS_AN_Idle
                : e->hp > 2.0f ? IS_AN_IdleMedium : IS_AN_ReadyToExplode;
            is_sprite_play(&e->sprite, anim, 0);
            e->friction *= 0.8f;
            if (n->i1 > -4) {
                n->i1--;
            }
            return;
        }
        if (n->state != 0x10) {
            return;
        }
    } else {
        if (n->state != 0x10) {
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 1);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x12);
            is_bomb_damage(g, e->pos, 60.0f, 75.0f, 0, -1, 0, 0x1004, 0);
            (void)is_random(&g->mt);
            int count = is_random_n(&g->mt, 3) + 2;
            is_spawn_particles(g, e->pos, 0x1b, count);
            (void)is_airborne_pickup_velocity(g, e->pos);
            if (is_rng_int(&e->drop_rng, 100) == 0) {
                int id = 0;
                if (is_rng_int(&e->drop_rng, 2) == 0
                        && is_item_pool_remove_trinket(g, 0x32)) {
                    id = 0x32;
                } else if (is_item_pool_remove_trinket(g, 0x29)) {
                    id = 0x29;
                }
                if (id != 0) {
                    V2 vel = is_airborne_pickup_velocity(g, e->pos);
                    uint32_t seed = is_mt_u32(&g->mt);
                    (void)is_spawn(g, 5, 0x15e, id, e->pos, vel, -1, seed);
                }
            }
        }
        e->dead = 0;
        n->state = 0x10;
        e->hp = 0.5f;
    }
    e->ent_coll = 0;
    is_sprite_play(&e->sprite, IS_AN_Blown, 0);
    e->friction *= 0.3f;
}

// Entity_NPC::update_ai, between Lua's MC_PRE_NPC_UPDATE and MC_NPC_UPDATE
IS_FN IS_NOINLINE void is_npc_ai(IsGame* g, int s) {
    is_hook(g, 'B', s);

    switch (g->ent[s].type) {
    case 12:
    case 248:
        is_ai_horf(g, s);
        break;
    case 0xd9:
        is_ai_dip(g, s);
        break;
    case 0x1a:
        is_ai_maw(g, s);
        break;
    case 0xdc:
        is_ai_squirt(g, s);
        break;
    case 0x100:
        is_ai_dart_fly(g, s);
        break;
    case 10:
    case 0xd0:
    case 0xfc:
    case 0x101:
    case 0x11c:
    case 0x12e:
        is_ai_gaper(g, s);
        break;
    case 0x15:
    case 0x17:
    case 0x37:
    case 0x1f:
    case 0xf3:
        is_ai_maggot_leech(g, s);
        break;
    case 0x55:
    case 0x5e:
    case 0xd7:
    case 0xfa:
        is_ai_spider(g, s);
        break;
    case 0x16:
    case 0xcd:
        is_ai_hive(g, s);
        break;
    case 0xb:
    case 0xd2:
    case 0xd3:
    case 0xee:
    case 0x118:
        is_ai_gusher(g, s);
        break;
    case 0xf:
    case 0x11a:
        is_ai_clotty(g, s);
        break;
    case 0x124:
        is_ai_movable_tnt(g, s);
        break;
    case 16:
        is_ai_mulligan(g, s);
        break;
    case 13:
    case 14:
    case 18:
    case 61:
    case 80:
    case 214:
    case 249:
        is_ai_fly(g, s);
        break;
    case 0xf4:
    case 0xff:
    case 0x114:
    case 0x121:
        is_ai_round_worm(g, s);
        break;
    case 0x119:
        is_ai_swarm(g, s);
        break;
    case 0xde:
        is_ai_ring_of_flies(g, s);
        break;
    case 0x19:
        is_ai_boomfly(g, s);
        break;
    case 0x18:
    case 0x116:
        is_ai_globin(g, s);
        break;
    case 0x1e:
        is_ai_boil(g, s);
        break;
    case 0x2c:
        is_ai_poky(g, s);
        break;
    case 0x3a:
        is_ai_para_bite(g, s);
        break;
    case 0x58:
        is_ai_walking_boil(g, s);
        break;
    case 0x28:
    case 0xda:
        is_ai_guts(g, s);
        break;
    case 0xca:
        is_ai_constant_stonehead(g, s);
        break;
    case 0x57:
        is_ai_gurgle(g, s);
        break;
    case 0x132:
        is_ai_portal(g, s);
        break;
    case 0xce:
    case 0xcf:
        is_ai_baby_long_legs(g, s);
        break;
    case 0xcc:
    case 0xf7:
        is_ai_mobile_host(g, s);
        break;
    case 0x3b:
        is_ai_fred(g, s);
        break;
    case 0x20:
    case 0x117:
    case 0x12d:
        is_ai_brain(g, s);
        break;
    case 0x29:
    case 0xfe:
    case 0x11b:
        is_ai_knight(g, s);
        break;
    case 0x1b:
        is_ai_host(g, s);
        break;
    case 0x30:
        is_ai_wrath(g, s);
        break;
    case 0x34:
        is_ai_pride(g, s);
        break;
    case 0x102:
        is_ai_fat_bat(g, s);
        break;
    case 0xe1:
        is_ai_black_maw(g, s);
        break;
    case 0xe2:
    case 0xe3:
        if (g->ent[s].type == 0xe2 && g->ent[s].variant == 2) {
            is_ai_crispy(g, s);
        } else {
            is_ai_bony_skinny(g, s);
        }
        break;
    case 0xf0:
    case 0xf2:
        is_ai_wall_creeps(g, s);
        break;
    case 0x4d:
        is_ai_embryo(g, s);
        break;
    case 0xe8:
    case 0xea:
        is_ai_one_tooth(g, s);
        break;
    case 0x12c:
        is_ai_mushroom(g, s);
        break;
    case 0x120:
        is_ai_dukie(g, s);
        break;
    case 0x1d:
    case 0x22:
    case 0x36:
    case 0x56:
    case 0xf6:
    case 0x131:
        is_ai_hopper(g, s);
        break;
    case 0x47:
    case 0x48:
    case 0x49:
        is_ai_fistula(g, s);
        break;
    case 0x63:
        is_ai_gurdy_jr(g, s);
        break;
    case 0x24:
        is_ai_gurdy(g, s);
        break;
    case 0x64:
        is_ai_widow(g, s);
        break;
    case 0x14:
    case 0x2b:
        is_ai_monstro(g, s);
        break;
    case 0x60:
        is_ai_eternalfly(g, s);
        break;
    case 0x3f:
        is_ai_famine(g, s);
        break;
    case 0x4f:
        is_ai_gemini(g, s);
        break;
    case 0x13:
    case 0x59:
    case 0xef:
        is_ai_larryjr(g, s);
        break;
    case 0x105:
        // is_ai_dingle is ported in full, but dingle-bosses9 (the bosses worktree) still
        // differs at 7 frames: the game drops a queued 16-damage poop hit (flags 0x200)
        // unapplied where the sim applies it, though Invincible is never set and forced
        // hits apply exactly; it stays off here until that trace is at 0
        assert(0);
        is_ai_dingle(g, s);
        break;
    case 0x21:
        is_ai_fireplace(g, s);
        break;
    case 0xed:
        assert(0);  // ai_maggot_leech and gameplay creep belong to walkers and effects slices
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

// Entity_NPC::trigger_death_remove: bosses announce their death to the room first
IS_FN void is_npc_trigger_death_remove(IsGame* g, int s) {
    if (g->ent[s].u.npc.boss) {
        is_boss_death_remove(g, s);
    } else {
        is_npc_death_remove(g, &g->ent[s]);
    }
}

// Entity_NPC::Update for a plain (non-boss, non-champion) enemy: appearing, the AI, the
// death of a killed enemy, then Entity::Update
IS_FN IS_NOINLINE void is_npc_update(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(!n->champion);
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
        } else if ((uint32_t)(n->state - 0x11) < 2) {
            is_npc_death_anim(g, s);   // a boss's death animation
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
        // stuck check: every 60 room frames after 30 s, a ground enemy in an uncleared
        // normal room with a non-flying player is marked stuck (then loses the doors) when
        // no path to the player exists
        if (!e->dead) {
            assert(is_flying(e) || g->room.type != 0x10);  // crawlspace ladders
        }
        int rf = g->room_loaded ? g->frame - g->room_start : -1;
        if ((uint32_t)(e->index + rf) % 60 == 0 && !(rf < 0x385) && !e->dead && !n->boss) {
            if (!is_flying(e) && g->room.type == 1 && !(is_desc(g, g->room_index)->flags & 1)
                    && !is_flying(&g->ent[0])) {
                if (!is_pf_has_path_to_pos(g, s, g->ent[0].pos, 1)) {
                    if (!n->stuck) {
                        n->stuck = 1;
                    } else {
                        n->can_shut_doors = 0;
                    }
                }
            }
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
            if (n->boss || e->type == 0x1c) {
                // bosses play a death animation first (state 0x12)
                n->state = 0x12;
                n->state_frame = 0;
            } else {
                is_npc_death_remove(g, e);
            }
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

// Room::update_ambient_sounds' fly-like enemies, which feed the insect swarm loop (4)
IS_FN int is_ambient_fly(int type) {
    switch (type) {
    case 0x12: case 0xd: case 0xe: case 0x19: case 0x3d: case 0x50: case 0x60:
    case 0xd6: case 0xde: case 0xf9: case 0x100: case 0x119: case 0x128:
        return 1;
    default:
        return 0;
    }
}

// Entity_Effect::Update's first pass for an explosion effect (variant 1): its blast sound
// (state 0), then the sprite rotation and removal of the following passes. Only the sound
// is gameplay-visible, so an effect spawned on the previous frame is kept with the list
// position it was appended at (the frame's `ord`th list entity) and drops out when the
// pass reaches it. The machines (spawners 0x199 and 0x43) spawn it silently; no modelled
// spawner is one of them
IS_FN void is_cosmetic_effect_update(IsGame* g, int ord) {
    for (int i = 0; i < g->n_effect; i++) {
        int due = g->effect[i].frame;
        if (g->frame < due || (g->frame == due && ord < g->effect[i].ord)) {
            continue;
        }
        if (g->frame == due) {
            is_sound(g, g->effect[i].sound, 2);
        }
        for (int j = i; j + 1 < g->n_effect; j++) {
            g->effect[j] = g->effect[j + 1];
        }
        g->n_effect--;
        i--;
    }
}

// ---- NPC AI: bosses ----

// Entity_NPC::ai_fistula: the large mass splits into four, the medium masses into two.
IS_FN void is_ai_fistula(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        e->grid_coll = IS_EGC_WALLS;
        return;
    }
    if (e->subtype == 1) {
        e->friction = e->friction * 0.9f;
    }
    e->friction = e->friction * 0.9f;
    if (e->flags & 0x200) {
        is_pf_move_randomly(g, s, 0);
    } else {
        float speed = e->type == 0x48 ? 0.38f : e->type == 0x49 ? 0.56f : 0.2f;
        speed = speed / e->friction;
        e->vel.x = e->vel.x > 0.0f ? e->vel.x + speed : e->vel.x - speed;
        e->vel.y = e->vel.y > 0.0f ? e->vel.y + speed : e->vel.y - speed;
        assert(!(e->flags & 0x1000800));  // status-effect evasion
    }
    if (!e->dead) {
        return;
    }
    V2 d = v2_mul(is_random_unit_vector(g), 20.0f);
    if (e->type == 0x49) {
        is_sound(g, 0x109, 2);
        is_pf_update_grid_index(g, e);
        int idx = n->pf.grid;
        if ((uint32_t)idx < 0x1c0 && g->room.grid[idx].path == 3000 && e->variant != 1) {
            return;
        }
        assert(e->variant != 1);  // variant 1 spawns two walkers
        int type = e->subtype == 1 ? 25 : 23;
        if (type != 25 && is_grid_collision_at(&g->room, e->pos) != 0) {
            return;
        }
        int child = is_spawn(g, type, 0, 0, e->pos, v2(0, 0), s, is_mt_u32(&g->mt));
        g->ent[child].flags &= ~4ull;
        g->ent[child].hp *= 0.75f;
        return;
    }
    int type = e->type == 0x47 ? 0x48 : 0x49;
    int count = e->type == 0x47 ? (e->subtype == 1 || e->variant == 1 ? 3 : 4) : 2;
    for (int i = 0; i < count; i++) {
        V2 off = i == 0 ? d : i == 1 ? v2(-d.x, -d.y)
            : i == 2 ? v2(d.x, -d.y) : v2(-d.x, d.y);
        V2 vel = i == 2 && count == 3 ? v2(0, 0) : v2_mul(off, 0.2f);
        int child = is_spawn(g, type, e->variant, e->subtype, v2_add(e->pos, off), vel, s,
            is_mt_u32(&g->mt));
        g->ent[child].flags = (g->ent[child].flags & ~4ull) | (e->flags & 0x80000000ull);
    }
}

// Entity_Player item/has queries, defined with the pickups below (the deathspawn)
IS_FN int is_has_collectible(const IsPlayer* p, int id);
IS_FN int is_has_trinket(const IsGame* g, const IsPlayer* p, int id);

// RandomUnitVector(uint): an angle from one RNG step of the seed's own class (shift 0x12),
// in double: r * pi, doubled
IS_FN V2 is_unit_vector_seed(uint32_t seed) {
    IsRng r = is_rng(seed, 0x12);
    double a = (double)is_rng_float(&r) * 3.141592653589793;
    float s, c;
    is_sincosf((float)(a + a), &s, &c);
    return v2(c, s);
}


// SoundEffects::SetAmbientSound for one of Room::update_ambient_sounds' loops: the volume
// eases toward the target with Lerp(stored, target, 0.5) and is stored back in the Room
// (+0x3c28, +0x3c2c); above 0.01 a loop that is not playing starts (Manager::PlaySound,
// looped), at 0.01 or below a playing one stops. The volume and pitch adjustments of a
// running loop only reach the SoundActors
IS_FN void is_set_ambient(IsGame* g, int i, int id, float target) {
    float vol = is_lerp(g->room.amb_sfx[i], target, 0.5f);
    if (0.01f < vol) {
        if (!g->amb_playing[i]) {
            is_sound(g, id, 2);
            g->amb_playing[i] = 1;
        }
    } else if (g->amb_playing[i]) {
        g->amb_playing[i] = 0;
    }
    g->room.amb_sfx[i] = vol;
}

// Room::update_ambient_sounds: EntityList::QueryRadius(450) around the first player, in
// the query's order; the fireplaces (0x21) feed the fire loop (0x10d), the fly-like
// enemies the insect swarm (4), each with (1 - Distance / 450) squared. The swarm's pitch
// (direction dots, a sine of the frame) only reaches the mixer
IS_FN void is_room_ambient_sounds(IsGame* g, int paused) {
    V2 pp = g->ent[0].pos;
    int16_t q[IS_MAX_ENT];
    int nq = is_query_radius(g, pp, 450.0f, 8, q);
    float fly = 0.0f, fire = 0.0f;
    for (int k = 0; k < nq; k++) {
        const IsEnt* e = &g->ent[q[k]];
        int t = e->type;
        if (e->dead || (!is_ambient_fly(t) && t != 0x21)) {
            continue;
        }
        float f = 1.0f - v2_dist(e->pos, pp) / 450.0f;
        if (t == 0x21) {
            fire = f * f * 0.6f + fire;
        } else {
            f = f * f;
            fly = (t == 0x128 ? f * 0.05f : f * 0.35f) + fly;
        }
    }
    if (paused) {
        // Game::IsPaused (a room transition, an overlay, the pause screen): both targets 0
        fire = 0.0f;
        fly = 0.0f;
    }
    is_set_ambient(g, 0, 0x10d, fire);
    is_set_ambient(g, 1, 4, fly);
}

// Room::TriggerBossDeath: the last boss left in the room drops its deathspawn. Outside a
// boss room that is the one heart a non-zero SubType asks for (black for the skeleton
// colors); the boss room's own two-heart drop, the subtype-0 collectible pedestal and the
// 0x10f/0x110 (The Lamb / ???) spawns are still asserted. PersistentGameData::AddBoss only
// writes unlock bytes.
IS_FN void is_boss_deathspawn(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->type == 0x19b && (e->variant == 1 || e->variant == 2)) {
        return;
    }
    uint64_t f = e->flags;
    e->flags = f | 0x100000;
    if (f & 0x20000000) {
        return;
    }
    if (0 < --g->room_bosses) {
        return;
    }
    int type = e->type, variant = e->variant;
    assert(g->difficulty < 2);  // greed mode seeds the drop from Game+0x21609c
    IsRng rng = is_rng(g->room.spawn_seed, 0x1e);
    if ((uint32_t)(type - 0x2e) < 7 || (variant == 1 && type == 0x51)
            || (variant == 2 && type == 0x26)) {
        assert(0);  // the deadly sins' own deathspawn
    }
    assert(g->room.type != 0x11 && g->room.type != 5);  // the boss room's heart drop
    if (e->subtype != 0) {
        assert(!is_has_trinket(g, &g->player, 0x16));
        int sub = n->boss_color == 6 || n->boss_color == 3 ? 3 : 0;
        IsRng drng = is_rng(e->init_seed, 0x17);
        uint32_t seed = is_rng_next(&rng);
        V2 vel = v2_mul(is_unit_vector_seed(is_rng_next(&drng)), 7.0f);
        V2 at = is_find_free_pickup_spawn(g, e->pos, 0.0f, 0);
        is_spawn(g, 5, 10, sub, at, vel, s, seed);
    }
    assert(g->room.type != 0xf && g->room.type != 0xd && g->room.type != 8);
}

// Entity_NPC::trigger_death_remove for a boss: its deathspawn, then the plain removal (the
// item-granted spider/pickup drops and the Hush exceptions stay asserted)
IS_FN void is_boss_death_remove(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    is_boss_deathspawn(g, s);
    assert(!(e->flags & 0x400000) && !(e->flags & 0x800000));
    assert(!is_has_collectible(&g->player, 0x1b2) && !is_has_collectible(&g->player, 0x1d2));
    assert(e->type != 0x197);
    is_remove(e);
}

// Entity_NPC::Update's death animation (state 0x11/0x12, which only bosses enter): the
// sprite plays its death animation while the BloodGuide block sprays blood and fires the
// final explosion, then the finished animation removes the boss. The Flush states and the
// per-type animated deaths are asserted.
IS_FN void is_npc_death_anim(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    IsSprite* sp = &e->sprite;
    int sf = n->state_frame;
    e->friction = e->friction * 0.01f;
    assert(n->state != 0x11);  // the Flush states of the fly/sucker family
    if (sf == 0) {
        if (is_sprite_find(sp, IS_AN_Death) < 0) {
            // the per-type deaths: Larry Jr.'s segments and Pin's body parts have no
            // "Death" animation (their head and body corpses do), the Hanger's variant
            // picks its corpse from I1, anything else explodes and is removed at once
            if (e->type == 0x1c) {
                is_sprite_play(sp, n->i1 == 1 ? IS_AN_DeathBody01
                    : n->i1 == 2 ? IS_AN_DeathBody02 : IS_AN_DeathHead, 0);
                if (is_sprite_frame(sp) == 3) {
                    is_sound(g, 0x74, 2);
                }
            } else if (e->type == 0x13 || e->type == 0x3e) {
                is_sprite_play(sp, e->parent < 0 ? IS_AN_DeathHead : IS_AN_DeathBody01, 0);
            } else if ((uint32_t)(e->type - 0x4a) > 2) {
                is_blood_explode(g, e);
                is_npc_trigger_death_remove(g, s);
            } else {
                n->state_frame = sf + 1;   // 0x4a..0x4c: no animation, no removal
            }
        } else if (e->type == 0x19b && e->variant == 2) {
            e->visible = 0;
        } else if (e->type == 0x19b) {
            assert(0);   // Great Gideon's "HandDeath"/"SmallHoleClose" by the Bomb layer
        } else {
            is_sprite_play(sp, IS_AN_Death, 0);
        }
    }
    n->state_frame = sf + 1;
    if (e->type == 0x66 && e->variant != 2 && sf + 1 == 0x11) {
        is_sound(g, 0x10a, 2);
    }
    // the blood guide: no animation has a BloodStop event, so the spray runs from BloodStart
    // until Explosion
    if (is_sprite_null(sp, IS_NU_BloodGuide)) {
        if (is_sprite_event_seen(sp, IS_EV_BloodStart) && !is_sprite_event_seen(sp, IS_EV_Explosion)) {
            if (is_random_n(&g->mt, 2) == 0) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0x11);
                is_random(&g->mt);
                is_random(&g->mt);      // RandomUnitVector's angle
                is_random_n(&g->mt, 4);
                is_random_n(&g->mt, 2);
                is_random_n(&g->mt, 2);
                is_random(&g->mt);
                is_random(&g->mt);
                is_sound(g, 0x48, 2);
            }
            if (is_random_n(&g->mt, 5) == 0 && (e->type == 0x2b || e->type == 0x14)) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0x2a);
                is_random(&g->mt);
                is_random(&g->mt);
                is_random_n(&g->mt, 2);
                is_random(&g->mt);
            }
        }
        if (is_sprite_event(sp, IS_EV_Explosion) && !(e->flags & 0x10000)) {
            assert(e->type != 0x4e);  // Mom's Heart's shots
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 2);
            if (is_boss(e) && (IS_TAB(IS_CONFIGS)[e->config].gib_flags & 0x10)) {
                is_mt_u32(&g->mt);
                is_cosmetic_effect(g, 0x4d);
            }
            is_blood_explode(g, e);
        }
    }
    assert(e->type != 0x197);  // Hush's ash
    if (is_sprite_finished(sp, -1) && e->exists) {
        is_boss_death_remove(g, s);
    }
}

// Entity_NPC::ai_gurdy_jr: Gurdy Jr. bounces around the room and picks one of three
// attacks: a slide at the player, a ring of eight shots, or two pooters out of its back.
// SubType 1 (the babies) also spawns a partner on its first update.
IS_FN IS_NOINLINE void is_ai_gurdy_jr(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 3;
        n->state_frame = 0;
        if (e->subtype != 1 || e->spawner_type == e->type) {
            return;
        }
        V2 at = e->pos;
        for (int k = 0x14; k != 0; k--) {
            at = v2_add(e->pos, v2_mul(v2_mul(is_random_unit_vector(g), e->size), 2.0f));
            if (6400.0f < v2_len_sq(v2_sub(g->ent[0].pos, at))) {
                break;
            }
        }
        uint32_t seed = is_mt_u32(&g->mt);
        is_spawn(g, e->type, e->variant, e->subtype, at, e->vel, s, seed);
        return;
    }
    if (e->dead) {
        is_sound(g, 0x75, 2);
    }
    n->state_frame++;
    if (10 < n->state_frame && is_frame(g, e, 5, e->index)) {
        // a squashed Gurdy leaves three splats of creeping blood
        float sz = is_random(&g->mt);
        is_random(&g->mt);
        is_random(&g->mt);
        is_make_splat(g, e->pos, sz + sz + 0.4f);
    }
    if (n->state == 8) {
        if (is_frame(g, e, 5, 0)) {
            e->friction = e->friction * 0.97f;
        }
    } else {
        e->friction = e->friction * 0.8f;
    }
    switch (n->state) {
    case 3: {
        n->projectile_cooldown++;
        if (n->projectile_cooldown < 3 && (100.0f < e->hp || e->hp == 100.0f)) {
            if (e->subtype == 1) {
                n->state = 3;
            } else {
                // one of the attacks not against the flag: 6 (idle) and, except for
                // subtype 2, 9 (ring) and, while fewer than six enemies are alive, 10
                int k[3], m = 0;
                k[m++] = 6;
                if (e->subtype != 2) {
                    k[m++] = 9;
                }
                if (is_alive_enemy_count(g, e) < 6) {
                    k[m++] = 10;
                }
                n->state = (uint32_t)k[is_random_n(&g->mt, (uint32_t)m)];
            }
            n->state_frame = 0;
            return;
        }
        if (e->flags & 0x1000a00) {
            return;
        }
        n->state = 8;
        n->i2 = 0;
        n->projectile_cooldown = 0;
        V2 d = v2_sub(e->pos, is_calc_target_position(g, e));
        float sp = 4.0f / v2_len(d);
        e->friction = e->friction * 0.7f;
        is_sprite_play(&e->sprite, IS_AN_Attack03Start, 0);
        if (e->subtype == 1) {
            sp = sp * 0.7f;
        }
        float k = -sp;
        e->target_pos = v2_mul(d, k);
        n->i1 = 0;
        return;
    }
    case 6:
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        break;
    case 8:
        if (is_sprite_finished(&e->sprite, -1) || (e->flags & 0x1000a00)) {
            if (n->i2 == 0) {
                n->i2 = 1;
                return;
            }
            if (n->i2 == 1) {
                // the slide count only counts a slide that still moves
                int i1 = n->i1;
                if (v2_len_sq(e->vel) <= 4.0f) {
                    n->i2 = 2;
                    is_sprite_play(&e->sprite, IS_AN_Attack03End, 0);
                } else {
                    n->i1 = i1 + 1;
                    if (9 < i1) {
                        n->i2 = 2;
                        is_sprite_play(&e->sprite, IS_AN_Attack03End, 0);
                    } else {
                        is_sprite_play(&e->sprite, IS_AN_Slide, 1);
                    }
                }
                return;
            }
            n->state = 3;
            return;
        }
        if (n->i2 != 0) {
            return;
        }
        e->friction = e->friction * 0.8f;
        e->vel = v2_add(e->vel, v2_div(e->target_pos, e->friction));
        return;
    case 9:
        is_sprite_play(&e->sprite, IS_AN_Attack02, 0);
        if (n->state_frame == 7) {
            is_sound(g, 0xe, 2);
        } else if (n->state_frame == 0x12) {
            is_sound(g, 0x30, 2);
            is_sound(g, 0xb2, 2);
            IsParams q = is_params(g);
            int16_t out[IS_MAX_SHOTS];
            is_fire_projectiles(g, s, e->pos, v2(10.0f, 0.0f), 8, &q, out);
        }
        break;
    case 10:
        is_sprite_play(&e->sprite, IS_AN_Attack01, 0);
        if (n->state_frame == 0xd) {
            is_sound(g, 0x109, 2);
            uint32_t seed = is_mt_u32(&g->mt);
            is_spawn(g, 0xe, e->subtype == 2, 0, v2_add(e->pos, v2(-30.0f, -30.0f)), v2(0, -10.0f),
                s, seed);
        }
        break;
    default:
        return;
    }
    if (is_sprite_finished(&e->sprite, -1)) {
        n->state = 3;
    }
}

// The attack animations ai_gurdy's "Attack%d" name selects
IS_TABLE(int, IS_GURDY_ATTACK, [7], {0, IS_AN_Attack1, IS_AN_Attack2, IS_AN_Attack3,
    IS_AN_Attack4, IS_AN_Attack5, IS_AN_Attack6});
// ai_gurdy's three cheap attacks, picked by Random(3)
IS_TABLE(int, IS_GURDY_PICKS, [3], {3, 1, 6});

// Entity_NPC::ai_gurdy: Gurdy (0x24) slides onto her TargetPosition (her state-0 spot) and
// pushes the children she spawned out of her body (within 80 px). State 3 rolls one of the
// Idle animations (Idle2 when the player's HP just dropped) and, once it has finished, picks
// an attack: two boils (0x1e), two pooters (0x12, 2 HP each), an attack fly (0xe), or the
// two-shot spit whose origin and velocity are two Random() draws, aimed by which side of
// the player she is on. No attack is picked while she has more than 13 enemies alive.
IS_FN IS_NOINLINE void is_ai_gurdy(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int target = is_player_target(g, e);
    if (n->state == 0) {
        // the boss room's entry moves the players out of her cell; a spawn without a cell
        // (SpawnGridIndex -1, e.g. from Lua) has nothing to clear
        assert(e->spawn_grid < 0);
        e->pos.y = e->pos.y + 25.0f;
        e->target_pos = e->pos;
        n->state = 3;
        return;
    }
    e->vel = v2_sub(e->target_pos, e->pos);
    e->friction = e->friction * 0.8f;
    // query_npcs_spawnertype(this->Type): the children whose spawner is a Gurdy are pushed
    // away from her (the boils are left alone, the cast skips every non-NPC)
    for (int k = 0; k < g->n_order; k++) {
        IsEnt* c = &g->ent[g->order[k]];
        if (!is_enemy(c) || c->spawner_type != e->type) {
            continue;
        }
        if (c == e || c->type == 0x1e) {
            continue;
        }
        V2 d = v2_sub(c->pos, e->pos);
        float len = v2_len(d);
        if (len <= 0.01f || 80.0f <= len) {
            continue;
        }
        float m = (80.0f - len) * 0.03f / len;
        c->vel = v2_add(c->vel, v2_div(v2_mul(d, m), e->friction));
    }
    if (n->state != 3) {
        if (n->state == 8) {
            if (!is_sprite_finished(&e->sprite, -1)) {
                n->state_frame++;
                IsParams q = is_params(g);   // its Random() is the shots' circle angle
                int f = n->state_frame;
                if (n->i1 == 3) {
                    if (f == 9) {
                        is_sound(g, 0x109, 2);
                        is_sound(g, 9, 2);
                        uint32_t seed = is_mt_u32(&g->mt);
                        is_spawn(g, 0xe, 0, 0, v2_add(e->pos, v2(60.0f, -25.0f)),
                            v2(10.0f, 0.0f), s, seed);
                    }
                } else if (n->i1 == 1) {
                    if (f == 0x10) {
                        is_sound(g, 0x109, 2);
                        is_sound(g, 0xd, 2);
                        uint32_t seed = is_mt_u32(&g->mt);
                        int a = is_spawn(g, 0x12, 0, 0, v2_add(e->pos, v2(40.0f, -65.0f)),
                            v2(0.0f, -20.0f), s, seed);
                        seed = is_mt_u32(&g->mt);
                        int b = is_spawn(g, 0x12, 0, 0, v2_add(e->pos, v2(-40.0f, -65.0f)),
                            v2(0.0f, -20.0f), s, seed);
                        g->ent[a].x54c = 1;
                        g->ent[b].x54c = 1;
                        g->ent[a].hp = g->ent[a].hp - 2.0f;
                        g->ent[b].hp = g->ent[b].hp - 2.0f;
                    }
                } else if (n->i1 == 6) {
                    if (f == 0x10) {
                        is_sound(g, 0x109, 2);
                        uint32_t seed = is_mt_u32(&g->mt);
                        is_spawn(g, 0x1e, 0, 0, v2_add(e->pos, v2(42.0f, 45.0f)), v2(0, 0),
                            s, seed);
                        seed = is_mt_u32(&g->mt);
                        is_spawn(g, 0x1e, 0, 0, v2_add(e->pos, v2(-42.0f, 45.0f)), v2(0, 0),
                            s, seed);
                    }
                } else if (n->i1 == 2) {
                    if (f == 0xf) {
                        is_sound(g, 0xc, 2);
                        float r = is_random(&g->mt);
                        V2 at = v2_add(e->pos, v2(r * 30.0f - 15.0f, -20.0f));
                        r = is_random(&g->mt);
                        V2 vel = v2(r * 3.0f - 1.5f, 10.0f);
                        int16_t out[IS_MAX_SHOTS];
                        is_fire_projectiles(g, s, at, vel, 5, &q, out);
                    }
                } else if (n->i1 == 4) {
                    if (f == 0xf) {
                        is_sound(g, 0xb, 2);
                        float r = is_random(&g->mt);
                        V2 at = v2_add(e->pos, v2(13.0f, -18.0f - (r * 30.0f - 15.0f)));
                        r = is_random(&g->mt);
                        V2 vel = v2(-10.0f, r * 3.0f + 1.0f - 1.5f);
                        int16_t out[IS_MAX_SHOTS];
                        is_fire_projectiles(g, s, at, vel, 5, &q, out);
                    }
                } else if (n->i1 == 5) {
                    if (f == 0x10) {
                        is_sound(g, 0xb, 2);
                        float r = is_random(&g->mt);
                        V2 at = v2_add(e->pos, v2(-13.0f, -18.0f - (r * 30.0f - 15.0f)));
                        r = is_random(&g->mt);
                        V2 vel = v2(10.0f, r * 3.0f + 1.0f - 1.5f);
                        int16_t out[IS_MAX_SHOTS];
                        is_fire_projectiles(g, s, at, vel, 5, &q, out);
                    }
                }
            } else {
                n->state_frame = 0;
                n->state = 3;
            }
        }
        return;
    }
    if (n->state_frame == 0) {
        int idle = is_random_n(&g->mt, 2) == 0 ? 1 : 3;
        float hp = g->ent[target].hp;
        if (hp <= n->v1.x && n->v1.x != hp) {
            idle = 2;
            n->v1.x = hp;
        }
        is_sprite_play(&e->sprite, idle == 1 ? IS_AN_Idle1
            : idle == 2 ? IS_AN_Idle2 : IS_AN_Idle3, 1);
        n->state_frame++;
        return;
    }
    if (!is_sprite_finished(&e->sprite, -1)) {
        return;
    }
    int enemies = g->room_enemies + g->room_enemies_new;
    int k = is_random_n(&g->mt, 3);
    int atk;
    if (k == 0 || g->ent[target].pos.y <= 200.0f || e->subtype == 1
            || (0 < enemies && 7 < enemies)) {
        // the room's alive-enemy count gates the cheap attacks (13 or more: nothing)
        if (0 < enemies && 0xd < enemies) {
            n->state_frame = 0;
            return;
        }
        atk = IS_TAB(IS_GURDY_PICKS)[is_random_n(&g->mt, 3)];
    } else {
        V2 d = v2_sub(e->pos, g->ent[target].pos);
        atk = (fabsf(d.y) < fabsf(d.x) || 0.0f < d.y) ? (d.x <= 0.0f) + 4 : 2;
    }
    n->state_frame = 0;
    n->state = 8;
    is_sprite_play(&e->sprite, IS_TAB(IS_GURDY_ATTACK)[atk], 0);
    n->i1 = atk;
}

// Entity_NPC::ai_widow: Widow (0x64) keeps her own EntityCollisionClass at 2 and picks
// between three attacks once her Idle has finished: state 6 is the hop (the velocity in
// V1 for 17 frames, then a 100-damage landing blast on every enemy within 60 px), state 8
// is the web (eight 0x19/0x1a effects thrown out from her with a growing scale, then a
// spider: 0x1e for the plain subtypes, 0x5e for subtype 1, never more than two children)
// and state 9 the second attack: a thrown-away 0x1d hopper, two or one thrown spiders, two
// 0x12 pooters for subtype 2, or a single 9-mode shot for subtype 1. Variant 1 has its own
// ring shot in state 8.
IS_FN IS_NOINLINE void is_ai_widow(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state != 0) {
        e->friction = e->friction * 0.8f;
        V2 to = v2_sub(is_calc_target_position(g, e), e->pos);
        int target = is_player_target(g, e);
        V2 pv = v2_sub(g->ent[target].pos, e->pos);
        uint32_t state = n->state;
        e->ent_coll = 2;
        if (state == 4) {
            is_sprite_play(&e->sprite, IS_AN_Idle, 0);
            int r = is_random_n(&g->mt, 3);
            int enemies = g->room_enemies + g->room_enemies_new;
            if ((r == 0 && 100.0f < v2_len(to))
                    || (e->variant == 0 && 0 < enemies && 5 < enemies) || 0 < n->i1) {
                n->i1 = 0;
                n->state_frame = 0;
                n->state = 6;
                e->friction = e->friction * 0.7f;
                n->v1 = v2_mul(v2_norm(to), 4.0f);
                return;
            }
            // the candidates are always the idle and the hop, the web only until she has
            // six enemies alive (or always for variant 0)
            int cand[3] = {4, 8, 9};
            int nc = (enemies < 6 || e->variant == 0) ? 3 : 2;
            n->state_frame = 0;
            n->state = (uint32_t)cand[is_random_n(&g->mt, nc)];
            return;
        }
        if (state == 6) {
            is_sprite_play(&e->sprite, IS_AN_Jump, 0);
            int f = ++n->state_frame;
            if (f == 7) {
                is_sound(g, 0xe, 2);
            } else if (f == 0x17) {
                is_sound(g, 0x30, 2);
            }
            if ((uint32_t)(f - 6) < 0x11) {
                e->ent_coll = 0;
                e->vel = v2_add(e->vel, v2_div(n->v1, e->friction));
            } else if (f == 0x17) {
                // the landing blast (EntityList::QueryRadius(60)): 100 damage to every
                // enemy but another Widow
                for (int k = 0; k < g->n_order; k++) {
                    IsEnt* o = &g->ent[g->order[k]];
                    if (o->type <= 9 || o->type == e->type) {
                        continue;
                    }
                    float rr = 60.0f + o->size;
                    if (v2_len_sq(v2_sub(o->pos, e->pos)) < rr * rr) {
                        is_take_damage(g, o, 100.0f, 0, 0x1e, s);
                    }
                }
            } else if (0x29 < f) {
                n->state = 4;
            }
            e->friction = e->friction * 0.9f;
            return;
        }
        if (state == 8) {
            is_sprite_play(&e->sprite, IS_AN_Attack01, 0);
            int f0 = n->state_frame;
            int f = ++n->state_frame;
            if ((uint32_t)(f0 - 0x12) < 8 && (f0 - 0x11 < 8 || e->variant == 1)) {
                // the web is a real creep (0x19, 0x1a for subtype 1), scaled by its
                // index in the throw and updated at once by the spawner
                float k = (float)(f0 - 0x11);
                V2 at = v2_add(e->pos, v2_mul(is_random_unit_vector(g), k * 3.0f));
                uint32_t seed = is_mt_u32(&g->mt);
                int w = is_spawn(g, 1000, 0x19 + (e->subtype == 1), 0, at, v2(0, 0), s, seed);
                float sc = k * 0.2f + 1.0f;
                g->ent[w].u.eff.sprite_scale = v2(sc, sc);
                is_effect_update(g, w);
                is_hook(g, 'E', w);               // its update, run at once
                is_sound(g, 0xb9, 2);
                f = n->state_frame;
            }
            if (f == 0x12) {
                if (e->variant == 1) {
                    IsParams q = is_params(g);
                    int16_t out[IS_MAX_SHOTS];
                    is_fire_projectiles(g, s, e->pos, v2(10.0f, 0.0f), 8, &q, out);
                    return;
                }
                int typ = 0x1e, var = 0;
                if (e->subtype != 2) {
                    var = (e->subtype != 1) * 2;
                    if (e->subtype == 1) {
                        typ = 0x5e;
                    }
                }
                // query_npcs_spawnertype(this->Type) without a type filter: every entity
                // she spawned, creeps included, keeps the spider away
                int kids = 0;
                for (int k = 0; k < g->n_order; k++) {
                    if (g->ent[g->order[k]].spawner_type == e->type) {
                        kids++;
                    }
                }
                if (kids < 2) {
                    uint32_t seed = is_mt_u32(&g->mt);
                    int sp = is_spawn(g, typ, var, 0, v2_add(e->pos, v2(0.0f, 30.0f)),
                        v2(0, 0), s, seed);
                    g->ent[sp].hp = 10.0f;
                    n->i1 = n->i1 + 1;
                }
                return;
            }
            if (f < 0x2e) {
                return;
            }
        } else if (state == 9) {
            is_sprite_play(&e->sprite, IS_AN_Attack02, 0);
            int f = ++n->state_frame;
            if (f == 3) {
                is_sound(g, 0x9e, 2);
            }
            if (f == 9) {
                int enemies = g->room_enemies + g->room_enemies_new;
                if (e->variant == 1) {
                    if (is_random_n(&g->mt, 3) == 0) {
                        uint32_t seed = is_mt_u32(&g->mt);
                        int sp = is_spawn(g, 0x1d, 1, 0, e->pos, v2(0, 0), s, seed);
                        IsEnt* o = &g->ent[sp];
                        o->target_pos = is_find_free_pickup_spawn(g, g->ent[target].pos,
                            50.0f, 0);
                        o->u.npc.state = 4;
                        o->u.npc.state_frame = 5;
                        is_sprite_play(&o->sprite, IS_AN_Hop, 1);
                        is_sprite_set_frame_named(&o->sprite, IS_AN_Hop, 5);
                        return;
                    }
                    if (is_random_n(&g->mt, 2) == 0 && enemies < 5) {
                        for (int i = 0; i < 2; i++) {
                            V2 at = is_find_free_pickup_spawn(g, e->pos, 100.0f, 0);
                            is_throw_spider(g, s, e->pos, at, 0, -30.0f);
                        }
                        return;
                    }
                    V2 at = is_find_free_pickup_spawn(g, e->pos, 100.0f, 0);
                    is_throw_spider(g, s, e->pos, at, 1, -30.0f);
                    return;
                }
                if (e->subtype == 2) {
                    // two pooters thrown out in the player's direction at +-37 degrees
                    V2 d = v2_mul(v2_norm(pv), 13.0f);
                    uint32_t seed = is_mt_u32(&g->mt);
                    int a = is_spawn(g, 0x12, 0, 0, e->pos,
                        v2(d.y * 0.4f + d.x, d.x * 0.4f + d.y), s, seed);
                    g->ent[a].flags = g->ent[a].flags & ~4ull;
                    g->ent[a].x54c = 1;
                    seed = is_mt_u32(&g->mt);
                    int b = is_spawn(g, 0x12, 0, 0, e->pos,
                        v2(d.x - d.y * 0.4f, d.x * -0.4f + d.y), s, seed);
                    g->ent[b].x54c = 1;
                    g->ent[b].flags = g->ent[b].flags & ~4ull;
                    return;
                }
                if (e->subtype != 1) {
                    V2 at = is_find_free_pickup_spawn(g, e->pos, 100.0f, 0);
                    is_throw_spider(g, s, e->pos, at, 0, -30.0f);
                    return;
                }
                is_sound(g, 0xb2, 2);
                IsParams q = is_params(g);
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, v2_add(e->pos, v2(0.0f, -15.0f)), v2(8.0f, 6.0f), 9,
                    &q, out);
                return;
            }
            if (f < 0x1f) {
                return;
            }
        } else {
            return;
        }
    }
    n->state = 4;
}

// Entity_NPC::ai_monstro for Monstro (0x14) and Monstro II (0x2b): the walk toward
// CalcTargetPosition, the taunt's aimed shot and the jump (jump up, then down onto a grid
// tile near the player, the landing shockwave being render-only). Monstro II picks its
// attack by the vertical distance to the player and never repeats the last one, re-rolls
// the walk's speed for its subtype 1, alternates shot/spawn landings through I1 (shooting
// an eight-way spread or spawning two/four hoppers that it pokes while they are near), and
// taunts with a brimstone beam instead of Monstro's shot. Monstro's subtype-1 partner spawn
// is asserted.
IS_FN IS_NOINLINE void is_ai_monstro(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    int16_t out[IS_MAX_SHOTS];
    e->friction = e->friction * 0.9f;
    V2 target = is_calc_target_position(g, e);
    assert(e->type == 0x14 || e->type == 0x2b);
    // Room::GetBrokenWatchState: the Broken Watch item's slow-motion state
    assert(!is_has_collectible(&g->player, 0xd) && g->challenge != 0x16);
    if (e->type == 0x2b && (n->state == 4 || n->state == 7)
            && n->state_frame == (n->state == 4 ? 0x17 : 0x21)) {
        // the hopper sweep: every 0x3d-variant-0 hopper within 70 px takes 30 damage
        // (one hit kills a freshly spawned one; `src` is this EntityRef)
        int16_t q[IS_MAX_ENT];
        int nq = is_query_radius(g, e->pos, 70.0f, 8, q);
        for (int k = 0; k < nq; k++) {
            IsEnt* o = &g->ent[q[k]];
            if (o->type == 0x3d && o->variant == 0) {
                is_take_damage(g, o, 30.0f, 0, 0x1e, s);
            }
        }
    }
    if (n->state == 0) {
        n->state = 3;
        n->i1 = 0;
        if (e->subtype == 1 && e->spawner_type != 0x14) {
            assert(0);  // Monstro's subtype-1 partner spawn
        }
        assert(!(g->stage == 7 && g->stage_type == 3));   // the greed-mode jump-down
        n->state_frame = n->state_frame + 1;
        return;
    }
    if (n->state == 3) {
        is_sprite_set_frame_named(&e->sprite, IS_AN_Walk, 0);
        e->ent_coll = 4;
        int k;
        if (e->type == 0x2b) {
            // far above/below the player he never taunts (1), otherwise only 1
            float dy = e->pos.y - g->ent[is_player_target(g, e)].pos.y;
            float r = is_random(&g->mt) * 50.0f + 20.0f;
            if (!(r > fabsf(dy))) {
                k = is_random_n(&g->mt, 2) == 0 ? 2 : 0;
            } else {
                k = 1;
            }
            if (n->i2 == k && is_random(&g->mt) < 0.9f) {
                k = (k + 1 + is_random_n(&g->mt, 2)) % 3;
            }
        } else {
            k = is_random_n(&g->mt, 3);
            if (k == 2 && e->subtype == 2) {
                k = 1;
            }
        }
        n->i2 = k;
        if (k == 2) {
            n->state = 6;
            is_sound(g, 0xe, 2);
            is_sprite_play(&e->sprite, IS_AN_JumpUp, 1);
        } else if (k == 1) {
            n->state = 8;
            is_sprite_play(&e->sprite, IS_AN_Taunt, 1);
        } else {
            n->state = 4;
            is_sound(g, 0xe, 2);
            is_sprite_play(&e->sprite, IS_AN_Walk, 1);
        }
        if (n->state == 8) {
            e->flip_x = e->pos.x - g->ent[is_player_target(g, e)].pos.x < 0.0f;
        }
        n->state_frame = 1;
        return;
    }
    if (n->state == 4) {
        // the walk: the TargetPosition snap, then the frames the sprite advanced by
        int frame = is_sprite_frame(&e->sprite);
        int f;
        do {
            if (v2_is_zero(e->target_pos) && is_grid_collision(&g->room,
                    is_grid_index(&g->room, target)) == IS_GC_NONE) {
                e->target_pos = is_grid_pos(&g->room, is_grid_index(&g->room, target));
            }
            if (v2_is_zero(e->target_pos)) {
                f = n->state_frame;
                e->friction = e->friction * 0.8f;
            } else {
                e->ent_coll = (uint32_t)(n->state_frame - 8) < 0x10 ? 0 : 4;
                if (is_sprite_frame(&e->sprite) == 0x17) {
                    is_sound(g, 0x30, 2);
                }
                f = n->state_frame;
                if (f < 0x18) {
                    V2 d = v2_sub(e->target_pos, e->pos);
                    float len = v2_len(d);
                    float m = 1200.0f;
                    if (len != 0.0f) {
                        m = 1.2f / len;
                    }
                    if (e->type == 0x2b && e->subtype == 1) {
                        m = m * 1.5f;
                    }
                    e->vel = v2_add(e->vel, v2_div(v2_mul(d, m), e->friction));
                    e->friction = e->friction * 0.9f;
                    e->flip_x = 0.0f < e->vel.x;
                } else if (f < 0x2d) {
                    e->friction = e->friction * 0.8f;
                } else {
                    e->target_pos = v2(0, 0);
                    n->state_frame = 0;
                    if (is_random_n(&g->mt, 2) == 0) {
                        n->state = 3;
                        f = n->state_frame;
                    } else {
                        is_sound(g, 0xe, 2);
                        is_sprite_play(&e->sprite, IS_AN_Walk, 1);
                        f = n->state_frame;
                    }
                }
            }
            f = f + 1;
            n->state_frame = f;
        } while (f < frame);
        return;
    }
    if (n->state == 6) {
        // the jump up: ten frames, then the target is picked on the way down
        e->ent_coll = 4;
        if (10 < n->state_frame) {
            e->ent_coll = 0;
            n->state_frame = 0;
            n->state = 7;
            e->target_pos = v2(0, 0);
            is_sprite_play(&e->sprite, IS_AN_JumpDown, 1);
            n->state_frame = n->state_frame + 1;
        } else {
            n->state_frame = n->state_frame + 1;
        }
        return;
    }
    if (n->state == 7) {
        if (v2_is_zero(e->target_pos)) {
            V2 at = target;
            if (is_grid_collision(&g->room, is_grid_index(&g->room, at)) == IS_GC_NONE) {
                e->target_pos = is_grid_pos(&g->room, is_grid_index(&g->room, at));
            }
        }
        int f = n->state_frame;
        if (v2_is_zero(e->target_pos) || 0x1f < f) {
            e->friction = e->friction * 0.8f;
        } else {
            e->ent_coll = 0;
            V2 d = v2_sub(e->target_pos, e->pos);
            e->vel = v2_add(e->vel, v2_div(v2_add(v2_mul(v2_norm(d), 0.3f),
                v2_mul(d, 0.006f)), e->friction));
        }
        if (0x49 < f) {
            e->target_pos = v2(0, 0);
            int i1 = n->i1;
            if (n->i1 == 2) {
                n->i1 = 0;
                i1 = 0;
            }
            if (e->type == 0x2b) {
                // Monstro II alternates the two landings
                i1 = i1 ^ 1;
                n->i1 = i1;
            }
            n->state_frame = 0;
            if (i1 == 0) {
                n->state = 3;
                n->state_frame = n->state_frame + 1;
            } else {
                n->state = 6;
                is_sprite_play(&e->sprite, IS_AN_JumpUp, 0);
                n->state_frame = n->state_frame + 1;
            }
            return;
        }
        if (0x20 < f) {
            e->ent_coll = 4;
            if (f == 0x22) {
                is_sound(g, 0x30, 2);
                int wave = is_room_next_shockwave_id(&g->room);
                is_room_set_shockwave(&g->room, wave, e->pos, 0.0f, 0.035f, 0.025f, 0, 10);
                if (e->type == 0x14) {
                    IsParams q = is_params(g);
                    is_fire_boss_projectiles(g, s, 0x12, v2(0, 0), 0.0f, &q);
                    n->state_frame = n->state_frame + 1;
                    return;
                }
                if (n->i1 == 0) {
                    // the shot landing: an eight-way spread of 10-speed shots
                    if (e->variant == 1) {
                        assert(0);   // Monstro II's 0x1a effect is the effects slice's
                    } else if (e->variant == 0) {
                        IsParams q = is_params(g);
                        q.scale = 1.4f;
                        is_fire_projectiles(g, s, e->pos, v2(10.0f, 0.0f), 8, &q, out);
                        n->state_frame = n->state_frame + 1;
                    }
                    return;
                }
                if (n->i1 != 1) {
                    return;
                }
                // the spawn landing: two or four hoppers at the body's edge, thrown out
                // along the four axes; they lose 5 HP and carry the 0x54c flag the hopper
                // AI reads (only two at subtype 1, and only while few are alive)
                if (e->variant == 1) {
                    int alive = g->room_enemies + g->room_enemies_new;
                    if (alive < 3) {
                        int c = is_spawn(g, 0xf, 1, 0, e->pos, v2(5.0f, 0.0f), s,
                            is_mt_u32(&g->mt));
                        g->ent[c].hp = g->ent[c].hp - 5.0f;
                        alive = g->room_enemies + g->room_enemies_new;
                        is_sound(g, 0x109, 2);
                        if (alive < 3) {
                            c = is_spawn(g, 0xf, 1, 0, e->pos, v2(-5.0f, 0.0f), s,
                                is_mt_u32(&g->mt));
                            g->ent[c].hp = g->ent[c].hp - 5.0f;
                        }
                    }
                    n->state_frame = 0x23;
                    return;
                }
                if (e->variant == 0) {
                    int alive = g->room_enemies + g->room_enemies_new;
                    if (!(0 < alive && 4 < alive)) {
                        static const float hv[4][2] = {{5.0f, 0.0f}, {-5.0f, 0.0f},
                            {0.0f, 5.0f}, {0.0f, -5.0f}};
                        is_sound(g, 0x109, 2);
                        int count = e->subtype == 1 ? 2 : 4;
                        for (int i = 0; i < count; i++) {
                            uint32_t seed = is_mt_u32(&g->mt);
                            V2 at = v2_add(e->pos, v2_mul(is_random_unit_vector(g), e->size));
                            int h = is_spawn(g, 0x3d, 0, 0, at,
                                v2(hv[i][0], hv[i][1]), s, seed);
                            g->ent[h].x54c = 1;
                        }
                    }
                }
                n->state_frame = 0x23;
                return;
            }
        }
        n->state_frame = n->state_frame + 1;
        return;
    }
    if (n->state == 8) {
        // the taunt: one aimed shot halfway through, then back to the walk
        if (e->type == 0x14) {
            if (n->state_frame == 0x18) {
                is_sound(g, 0x10, 2);
                IsParams q = is_params(g);
                is_fire_boss_projectiles(g, s, 0xd, g->ent[is_player_target(g, e)].pos,
                    0.0f, &q);
            }
            if (0x43 < n->state_frame) {
                n->state = 3;
                n->state_frame = 1;
                return;
            }
        } else {
            // Monstro II's taunt is a brimstone beam (variant 0) or a homing spread of
            // 10-speed shots that explode (variant 1)
            if (e->variant == 0) {
                if (n->state_frame == 0x14) {
                    int ls = is_laser_shoot_angle(g, 1, e->pos,
                        e->flip_x ? 0.0f : 180.0f, 0x1e, v2(0, -20), s);
                    g->ent[ls].u.laser.depth = 3000.0f;   // DepthOffset (render only)
                    is_laser_update(g, ls);
                }
            } else if (n->state_frame == 0x1d) {
                assert(0);   // the variant-1 explosive spread (no trace reaches it)
            }
            if (0x4b <= n->state_frame) {
                n->state = 3;
                n->state_frame = 1;
                return;
            }
        }
        n->state_frame = n->state_frame + 1;
        return;
    }
    n->state_frame = n->state_frame + 1;
}

// Entity_NPC::ai_famine: Famine (0x3f) hovers in the room's upper half (his Y is clamped
// to 170), drifts randomly and picks between the dash (which wraps him around the room
// and only ends after a wrap: the state frame only grows in the wrap), the attack that
// drops a fly and the three-shot spread. Below a third of his health he leaves the dash
// alone, drops a blood splat every update and keeps shooting (state 9); SubType 1 has its
// own shots and a dash that corrects its Y. The alive-enemy count Famine reads is the
// room's, not a boss list's, so it is inlined.
IS_FN IS_NOINLINE void is_ai_famine(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    e->grid_coll = IS_EGC_WALLS_Y;
    if (!(170.0f < e->pos.y)) {
        e->pos.y = 170.0f;   // the bit trick keeps him below y = 170
    }
    if (n->state == 0) {
        n->state = 4;
        return;
    }
    e->friction = e->friction * 0.8f;
    V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
    if (0.33f <= e->hp / e->max_hp) {
        // healthy: nothing to change before the state
    } else if (n->state != 9) {
        n->state = 9;
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 2);   // the blood poof that marks the phase
        is_blood_explode(g, e);
        is_sprite_play(&e->sprite, IS_AN_HeadWalk, 0);
    }
    if (n->state == 8) {
        // the dash: the start animation keeps the velocity for its first 0x18 frames, then
        // the velocity is the facing's ±18 until he has wrapped around the room
        if (is_sprite_finished(&e->sprite, -1)) {
            is_sprite_play(&e->sprite, IS_AN_AttackDash, 0);
        }
        float vx;
        int right;
        if (!is_sprite_playing(&e->sprite, IS_AN_AttackDash)
                && (!is_sprite_playing(&e->sprite, IS_AN_AttackDashStart)
                    || is_sprite_frame(&e->sprite) < 0x18)) {
            vx = e->vel.x;
            right = 0.0f < vx;
        } else {
            right = e->flip_x == 0;
            vx = right ? 18.0f : -18.0f;
            e->vel.x = vx;
            if (e->subtype == 1) {
                float k = -d.y / 100.0f;
                if (k <= 0.4f) {
                    if (-0.4f <= k) {
                        e->vel.y = e->vel.y - k / e->friction;
                    } else {
                        e->vel.y = 0.4f / e->friction + e->vel.y;
                    }
                } else {
                    e->vel.y = e->vel.y - 0.4f / e->friction;
                }
            }
        }
        int f = n->state_frame;
        if (!right || e->pos.x <= g->room.right + 200.0f) {
            if (0.0f <= vx || (vx = g->room.left - 200.0f, vx < e->pos.x
                    || vx == e->pos.x)) {
                f = n->state_frame;
            } else {
                // off the left edge: back in from the right one
                e->pos.x = g->room.right + 80.0f;
                f = ++n->state_frame;
            }
        } else {
            e->pos.x = g->room.left - 80.0f;
            f = ++n->state_frame;
        }
        if (f < 1) {
            return;
        }
        if (0.0f <= e->vel.x || (e->target_pos.x < e->pos.x
                || e->target_pos.x == e->pos.x)) {
            if (e->vel.x <= 0.0f) {
                return;
            }
            if (e->pos.x < e->target_pos.x || e->pos.x == e->target_pos.x) {
                return;
            }
        }
        n->state = 4;
        return;
    }
    e->pos = is_clamped_position_margins(&g->room, e->pos, e->size, e->size, e->size,
        e->size);
    if (n->state == 9) {
        e->grid_coll = IS_EGC_WALLS;
        float size = is_random(&g->mt);
        is_make_splat(g, e->pos, size * 0.6f + 0.6f);
        if (e->subtype == 1) {
            if (is_frame(g, e, 7, e->index)) {
                if (n->projectile_cooldown < 1) {
                    if (v2_len_sq(d) < 90000.0f
                            && is_check_line(&g->room, e->pos, is_calc_target_position(g, e),
                                3, 0, 0, 0)) {
                        n->projectile_cooldown = 8;
                        n->projectile_delay = 0x13;
                        is_sprite_play(&e->sprite, IS_AN_HeadAttack, 1);
                    }
                } else {
                    n->projectile_cooldown--;
                }
            }
            if (n->projectile_delay < 1) {
                if (n->projectile_delay == 0) {
                    is_sound(g, 0x68, 2);
                    n->projectile_delay = -1;
                    IsParams q = is_params(g);   // the constructor's circle angle
                    q.variant = 1;
                    is_fire_boss_projectiles(g, s, 10, is_calc_target_position(g, e), 0.0f,
                        &q);
                }
            } else {
                n->projectile_delay--;
            }
        } else {
            IsParams q = is_params(g);   // its Random() is the shots' circle angle
            q.velocity_multi = 1.3f;
            q.variant = 1;
            if (!is_try_shoot(g, s, 300.0f, 8, 0x13, 0, 2, &q)) {
                if (n->projectile_delay == 0) {
                    is_sound(g, 0x68, 2);
                }
            } else {
                is_sprite_play(&e->sprite, IS_AN_HeadAttack, 1);
            }
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            is_sprite_play(&e->sprite, IS_AN_HeadWalk, 0);
        }
        if (0 < n->projectile_cooldown) {
            return;
        }
        e->vel = v2_add(e->vel, v2_div(v2_mul(v2_norm(d), 0.5f), e->friction));
        return;
    }
    if (n->state == 4) {
        is_pf_move_randomly_boss(g, s, 0);
        is_anim_walkframe(n, e, IS_AN_FullFloat, IS_AN_FullFloat, 1.0f);
        int enemies = g->room_enemies + g->room_enemies_new;
        if (is_random_n(&g->mt, 0x28) == 0 && enemies < 3) {
            n->state = 0xd;
            is_sprite_play(&e->sprite, IS_AN_Attack1, 1);
            n->state_frame = 0;
            return;
        }
        if (20.0f <= fabsf(d.y)) {
            if (e->subtype != 1) {
                return;
            }
            if (is_random_n(&g->mt, 4) != 0) {
                return;
            }
        }
        if (is_random_n(&g->mt, 5) != 0) {
            return;
        }
        if (e->flags & 0x1000a00) {
            return;
        }
        is_sound(g, 0x77, 2);
        e->flip_x = d.x < 0.0f;
        is_sprite_play(&e->sprite, IS_AN_AttackDashStart, 1);
        e->target_pos = e->pos;
        n->state = 8;
        n->state_frame = 0;
        return;
    }
    if (n->state == 0xd) {
        if (n->state_frame == 0x19) {
            is_sound(g, 0x72, 2);
            if (e->subtype == 1) {
                IsParams q = is_params(g);
                q.variant = 1;
                int16_t out[IS_MAX_SHOTS];
                is_fire_projectiles(g, s, e->pos, v2(8.0f, 6.0f), 9, &q, out);
            } else {
                is_sound(g, 0x109, 2);
                uint32_t seed = is_mt_u32(&g->mt);
                V2 at = v2_add(e->pos, v2_mul(is_random_unit_vector(g), 50.0f));
                is_spawn(g, 0xe, 0, 0, at, v2(0, 0), s, seed);
            }
        } else if (0x23 < n->state_frame) {
            n->state = 4;
        }
        n->state_frame = n->state_frame + 1;
        return;
    }
}

// Entity_NPC::ai_gemini for the Gemini family (79). Variants 0..2 are the big forms (the
// main AI), 10..19 their babies and 20 the umbilical cord, which only drops its dead flag.
IS_FN void is_ai_gemini_main(IsGame* g, int s);
IS_FN void is_ai_gemini_baby(IsGame* g, int s);

IS_FN void is_ai_gemini(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    float f = e->friction * 0.8f;
    e->friction = f;
    if (e->subtype != 0) {
        e->friction = f * 0.92f;
    }
    int v = e->variant;
    if (e->dead && (v == 1 || v == 0xb)) {
        // a dying Steven or Steven baby bursts into eight shots out of its side
        IsParams q = is_params(g);
        int16_t out[IS_MAX_SHOTS];
        is_fire_projectiles(g, s, e->pos, v2(10.0f, 0.0f), 8, &q, out);
        v = e->variant;
    }
    if (9 < v) {
        if (v < 0x14) {
            is_ai_gemini_baby(g, s);
            return;
        }
        e->flags = (e->flags & ~4ull) | 0x40000;
        return;
    }
    is_ai_gemini_main(g, s);
}

// Entity_NPC::ai_gemini_main: Gemini (variant 0), Steven (1) and the Blighted Ovum (2) walk
// at the player; its first update spawns the baby at its side (variant + 10) and, for
// Gemini, the eighteen umbilical cords of variant 20 that trail behind it. State 8 is the
// rage that follows the baby's death.
IS_FN IS_NOINLINE void is_ai_gemini_main(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->variant == 2 && is_frame(g, e, 7, 0)) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x16);
    }
    if (n->state == 3) {
        is_sprite_remove_overlay(&e->sprite);
        is_sprite_play(&e->sprite, IS_AN_Pant, 0);
        n->ai_speed = 0.0f;
        n->state_frame = n->state_frame + 1;
        if (100 < n->state_frame) {
            n->state = 4;
            is_sprite_set_frame_named(&e->sprite, IS_AN_WalkVert, 0);
            is_sprite_set_overlay_frame(&e->sprite, IS_AN_IdleHead, 0);
        }
    } else if (n->state < 4) {
        if (n->state == 0) {
            int c = is_spawn(g, e->type, e->variant + 10, 0, v2_add(e->pos, v2(0.0f, -8.0f)),
                v2(0, 0), s, is_mt_u32(&g->mt));
            g->ent[c].parent = s;
            e->child = c;
            is_npc_update(g, c);
            if (e->variant != 0) {
                n->state = 4;   // its own colour is render-only
            } else {
                if (e->subtype != 1) {
                    for (int i = 1;; i++) {
                        int q = is_spawn(g, e->type, 0x14, 0, e->pos, v2(0, 0), s,
                            is_mt_u32(&g->mt));
                        if (i != 10) {
                            g->ent[q].flags &= ~4ull;
                        }
                        g->ent[q].parent = s;
                        g->ent[q].ent_coll = 0;
                        g->ent[q].visible = 0;
                        if (i != 10 && i == 0x12) {
                            break;
                        }
                    }
                }
                n->state = 4;
            }
        }
    } else if (n->state == 4) {
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        float speed = e->variant == 2 ? 1.6f : 1.4f;
        n->ai_speed = speed;
        is_pf_find_grid_path(g, s, is_calc_target_position(g, e), speed * 0.83f, 900, 1);
        is_sprite_set_overlay_frame(&e->sprite, IS_AN_IdleHead, 0);
        if (is_random_n(&g->mt, 0x3c) == 0
                && (e->variant != 2 || is_random_n(&g->mt, 4) == 0)) {
            is_sound(g, 0x7a, 2);
            n->state_frame = 0;
            n->state = 8;
        }
    } else if (n->state == 8) {
        float speed = (n->ai_speed + 0.04f) * 0.98f;
        n->ai_speed = speed;
        if (e->variant == 2) {
            speed = speed + 0.2f;
        }
        is_pf_find_grid_path(g, s, is_calc_target_position(g, e), speed * 0.83f, 900, 1);
        is_anim_walkframe(n, e, IS_AN_WalkHori, IS_AN_WalkVert, 0.1f);
        is_sprite_play_overlay(&e->sprite, IS_AN_RageBody, 0);
        n->state_frame = n->state_frame + 1;
        if (100 < n->state_frame) {
            n->state_frame = 0;
            n->state = (e->variant == 2) + 3;
        }
    }
    // a child that lost its parent link is forgotten
    if (e->child >= 0 && g->ent[e->child].parent < 0) {
        e->child = -1;
    }
    if (e->subtype == 1) {
        return;
    }
    int16_t q[IS_MAX_ENT];
    int nq = e->variant == 0 ? is_query_type(g, 0x4f, -1, q) : 0;
    if (e->child < 0 || e->dead) {
        // the cords go with the baby
        if (e->variant == 0) {
            for (int i = 0; i < nq; i++) {
                IsEnt* o = &g->ent[q[i]];
                if (o->variant == 0x14 && o->parent == s) {
                    is_remove(o);
                }
            }
        }
        return;
    }
    IsEnt* c = &g->ent[e->child];
    V2 d = v2_sub(e->pos, c->pos);
    float len = v2_len(d);
    if (e->variant == 1) {
        if (len <= 0.0f) {
            return;
        }
        if (c->parent == s && c->friction != 0.0f) {
            V2 v = v2_div(v2_mul(v2_mul(d, len - 26.0f), 0.1f), len);
            c->vel = v2_add(c->vel, v2_div(v, c->friction));
        }
    } else if (76.0f < len) {
        if (c->friction != 0.0f) {
            V2 v = v2_div(v2_mul(v2_mul(d, len - 76.0f), 0.01f), len);
            c->vel = v2_add(c->vel, v2_div(v, c->friction));
        }
    }
    if (e->variant == 0) {
        // the cords hang behind Gemini in a row that sags with its distance to the baby
        float i = 0.0f;
        for (int k = 0; k < nq; k++) {
            IsEnt* o = &g->ent[q[k]];
            if (o->variant != 0x14 || o->parent != s) {
                continue;
            }
            float a = (16.0f - i) / 18.0f;
            float b = fabsf(i - 9.0f) * 0.5f;
            float t = 196.0f - len <= 0.0f ? 0.0f : (196.0f - len) / 196.0f;
            o->pos.x = (e->pos.x - d.x * a) - 6.0f;
            o->pos.y = ((e->pos.y - a * d.y) - 20.0f) + (16.0f - b * b) * t * 1.5f + i * 0.8f;
            o->visible = 1;
            i = i + 1.0f;
        }
    }
}

// Entity_NPC::ai_gemini_baby: the babies follow their main form and shoot; a baby without
// its parent rages (and a Steven baby turns at a third of its parent's health). The
// Blighted Ovum's baby (variant 0xc) is not a boss and fires a laser line once it has
// lined itself up with the player.
IS_FN IS_NOINLINE void is_ai_gemini_baby(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (n->state == 0) {
        n->state = 4;
        if (e->variant == 0xc) {
            e->flags |= 1;
            e->invincible = 1;
            n->boss = 0;
            if (e->parent >= 0) {
                g->ent[e->parent].child = -1;
            }
            return;
        }
        return;
    }
    e->grid_coll = IS_EGC_WALLS;
    V2 d = v2_sub(is_calc_target_position(g, e), e->pos);
    V2 dtp = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
    if (e->variant != 0xc) {
        int rage = e->parent < 0;
        if (!rage && e->variant == 0xb) {
            float hp = g->ent[e->parent].hp;
            rage = hp <= 60.0f && hp != 60.0f;
        }
        if (!rage) {
            e->vel = v2_add(e->vel, v2_div(v2_mul(v2_norm(d), 0.25f), e->friction));
            IsParams q = is_params(g);
            if (n->projectile_delay == 0) {
                is_sound(g, 0x13e, 2);
                is_sound(g, 0xb2, 2);
            }
            q.height_mod = -15.0f;
            q.falling_speed_mod = 3.0f;
            q.velocity_multi = 1.2f;
            if (is_try_shoot(g, s, 300.0f, 5, 0x11, 1, 0, &q)) {
                is_sprite_play(&e->sprite, IS_AN_Attack01, 1);
            } else if (is_sprite_finished(&e->sprite, -1)) {
                is_sprite_play(&e->sprite, IS_AN_Walk01, 0);
            }
            if (fabsf(d.x) <= fabsf(d.y)) {
                return;
            }
            e->flip_x = d.x < 0.0f;
            return;
        }
        if (!is_sprite_finished(&e->sprite, IS_AN_Rage)) {
            if (!is_sprite_playing(&e->sprite, IS_AN_Walk02)
                    && !is_sprite_playing(&e->sprite, IS_AN_Rage)) {
                is_sound(g, 0x19, 2);
                is_sprite_play(&e->sprite, IS_AN_Rage, 1);
            }
        } else {
            is_sprite_play(&e->sprite, IS_AN_Walk02, 0);
        }
        e->pos = is_clamped_position_margins(&g->room, e->pos, 0.0f, 30.0f, 0.0f, 10.0f);
        e->parent = -1;
        e->vel = v2_div(e->vel, 0.85f);
        e->vel = v2_add(e->vel, v2_div(v2_mul(v2_norm(d), 0.5f), e->friction));
        e->mass = 8.0f;
        if (fabsf(d.x) <= fabsf(d.y)) {
            return;
        }
        e->flip_x = d.x < 0.0f;
        return;
    }
    if (e->parent < 0 || g->ent[e->parent].dead) {
        is_kill(g, e);
    }
    e->pos = is_clamped_position_margins(&g->room, e->pos, 0.0f, 30.0f, 0.0f, 10.0f);
    int sf = n->state_frame;
    if (n->state == 4) {
        if (sf < 0xa0) {
            if (v2_len(d) < 300.0f) {
                V2 v = v2_mul(v2_norm(d), 0.65f);
                v.y = v.y * 0.9f;
                e->vel = v2_add(e->vel, v2_div(v, e->friction));
            }
        } else {
            float k = d.y * 0.01f;
            float c = 0.2f <= k ? 0.2f : (-0.2f < k ? k : -0.2f);
            e->vel.y = c / e->friction + e->vel.y;
        }
        if (is_random_n(&g->mt, 0x1e) == 0 && 0x3c < sf && sf < 0xa0) {
            sf = 0xa0;
        } else if (is_random_n(&g->mt, 0x28) == 0 && 0xf0 < sf) {
            sf = 0;
        }
        is_sprite_play(&e->sprite, IS_AN_Walk01, 0);
        e->flip_x = e->vel.x <= 0.0f && e->vel.x != 0.0f;
        int lined = 0;
        if (0x28 < sf && (fabsf(dtp.x) < 20.0f || fabsf(dtp.y) < 20.0f)
                && v2_len(dtp) < 300.0f && is_pos_visible(g, e->pos)) {
            n->v1 = is_axis_unit(dtp);
            lined = 1;
            if (fabsf(n->v1.x) <= 0.0f) {
                n->v1 = v2(0, 0);
            } else {
                n->state = 8;
                n->state_frame = 0;
                is_sprite_play(&e->sprite, IS_AN_Attack01, 1);
                e->flip_x = n->v1.x <= 0.0f && n->v1.x != 0.0f;
            }
        }
        n->state_frame = lined ? n->state_frame + 1 : sf + 1;
        return;
    }
    if (n->state == 8) {
        if (sf == 0xf) {
            assert(0);   // Entity_Laser::ShootAngle along the aim (the fliers slice)
        }
        if (0x37 < sf) {
            n->state = 4;
            n->state_frame = 1;
            return;
        }
    }
    n->state_frame = sf + 1;
}

// ---- NPC AI: Larry Jr. ----

// The two Vector2 trails ai_larryjr pushes its position and velocity into (the game's
// std::deque at NPC+0xf30 and NPC+0xf80). The deepest segment reads entry 6 back, so
// keeping IS_TRAIL entries is enough; n_trail is still the deque's real size, which
// decides whether a segment follows at all.
#define IS_TRAIL 8

// Entity::AddHealth
IS_FN void is_add_health(IsEnt* e, float amount) {
    float hp = amount + e->hp;
    e->hp = e->max_hp <= hp ? e->max_hp : hp;
}

// Entity_NPC::check_circular_dependency_parent: whether linking a to b would close a loop
IS_FN int is_circular_parent(const IsGame* g, int a, int b) {
    if (a != b) {
        int p = g->ent[b].parent;
        for (;;) {
            if (b == p || p < 0) {
                return 0;
            }
            if (a == p) {
                break;
            }
            p = g->ent[p].parent;
        }
    }
    return 1;
}

// Entity_NPC::query_npcs_group: the room's enemies with one GroupIdx, in spawn order
IS_FN int is_query_group(const IsGame* g, int group, int16_t* out) {
    int n = 0;
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (is_enemy((IsEnt*)e) && e->u.npc.group == group) {
            out[n++] = (int16_t)g->order[k];
        }
    }
    return n;
}

// ai_larryjr's trail push_front (both trails are pushed at the same sites)
IS_FN void is_larryjr_trail_push(IsNpc* n, V2 pos, V2 vel) {
    for (int i = IS_TRAIL - 1; i > 0; i--) {
        n->trail_pos[i] = n->trail_pos[i - 1];
        n->trail_vel[i] = n->trail_vel[i - 1];
    }
    n->trail_pos[0] = pos;
    n->trail_vel[0] = vel;
    n->n_trail++;
}

// ai_larryjr's last block (LAB_005f3054): The Hollow's subtypes leave their own spawn
IS_FN void is_larryjr_death_spawn(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    if (!(e->type == 0x13 && e->variant == 1)) {
        return;
    }
    if (e->subtype == 1) {
        if (is_grid_collision_at(&g->room, e->pos) != 0) {
            return;
        }
    }
    if (e->subtype == 2) {
        is_spawn(g, 0x19, 0, 0, e->pos, v2(0, 0), s, is_mt_u32(&g->mt));
    } else if (e->subtype == 3) {
        is_spawn(g, 5, 0x14, 0, e->pos, v2(0, 0), s, is_mt_u32(&g->mt));
    } else if (e->subtype == 1) {
        is_spawn(g, 0x17, 0, 0, e->pos, v2(0, 0), s, is_mt_u32(&g->mt));
    }
}

// ai_larryjr's head: the walk, the stairs' steering for The Hollow and the Grub, the spit
// of The Hollow's subtype 1, the walk animation and the grid damage 40 px ahead. Returns
// the velocity its trail entry takes.
IS_FN IS_NOINLINE V2 is_larryjr_head(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->type == 0xef) {
        // the Grub's segments take the chain's lowest remaining health as damage
        float low = e->hp - e->damage_taken;
        for (int c = e->child; c >= 0; c = g->ent[c].child) {
            float v = g->ent[c].hp - g->ent[c].damage_taken;
            low = v < low ? v : low;
        }
        for (int c = s; c >= 0; c = g->ent[c].child) {
            IsEnt* o = &g->ent[c];
            if (low < o->hp - o->damage_taken) {
                is_take_damage(g, o, o->hp - low, 0, 0x1e, s);
            }
        }
    }
    int spit = 1;
    if (0x1e < n->projectile_cooldown) {
        n->projectile_cooldown--;
        spit = 0;   // the game jumps to the animation
    } else if (e->variant == 0) {
        is_pf_move_randomly_axis_aligned(g, s, 2.0f, 0);
        if (e->type == 0xef && !(e->flags & 0x1000a00)) {
            if (0x32 < n->state_frame) {
                const IsEnt* t = &g->ent[is_player_target(g, e)];
                float f = is_random(&g->mt);
                V2 at = v2_add(t->pos, v2_mul(v2_mul(t->vel, f), 16.0f));
                V2 d = v2_sub(at, e->pos);
                if ((fabsf(d.y) < 20.0f || fabsf(d.x) < 20.0f)
                        && is_check_line(&g->room, e->pos, v2_add(e->pos, d), 0, 0, 0, 0)) {
                    is_sound(g, 0x73, 2);
                    e->target_pos = is_axis_unit(d);
                    n->state_frame = 0;
                    n->i1 = 1;
                    assert(0);   // NPCAI_Pathfinder::ResetMovementTarget
                }
            } else {
                n->state_frame = n->state_frame + 1;
            }
        }
    } else if (e->type == 0xef) {
        if (n->i1 == 0) {
            is_pf_move_randomly_axis_aligned(g, s, 2.0f, 0);
        } else if (!e->grid_hit && !(e->flags & 0x1000b00)) {
            e->friction = e->friction * 0.9f;
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2_mul(e->target_pos, 3.7f), e->friction));
            }
        } else {
            n->i1 = 0;
            e->target_pos = v2(0, 0);
        }
    } else {
        // the other heads steer by a random speed vector that bounces off the room's edges
        if (v2_len_sq(e->vel) < 0.16000001f) {
            if (e->friction != 0.0f) {
                e->vel = v2_add(e->vel, v2_div(v2_mul(is_random_unit_vector(g), 0.1f),
                    e->friction));
            }
        }
        V2 dir = v2(0.0f < e->vel.x ? 1.0f : -1.0f, 0.0f < e->vel.y ? 1.0f : -1.0f);
        e->friction = e->friction * 0.85f;
        float x0 = g->room.left + 1.0f, x1 = g->room.right - 1.0f;
        float y0 = g->room.music_id != 0x37 ? g->room.top + 20.0f : 320.0f;
        float y1 = g->room.bottom - 10.0f;
        V2 was = e->pos;
        e->pos.x = e->pos.x < x0 ? x0 : e->pos.x > x1 ? x1 : e->pos.x;
        e->pos.y = e->pos.y < y0 ? y0 : e->pos.y > y1 ? y1 : e->pos.y;
        int moved = e->pos.x != was.x || e->pos.y != was.y;
        if (moved) {
            if ((e->pos.x == x0 && e->vel.x < 0.0f) || (x1 == e->pos.x && 0.0f < e->vel.x)) {
                e->vel.x = -e->vel.x;
            }
            int up = 0.0f < e->vel.y;
            if (((e->pos.y == y0) || (y1 == e->pos.y)) && 0.0f < e->vel.y) {
                e->vel.y = -e->vel.y;
                up = 0.0f < e->vel.y;
            }
            dir = v2(0.0f < e->vel.x ? 1.0f : -1.0f, up ? 1.0f : -1.0f);
        }
        int reroll = v2_is_zero(n->v1) || (moved && is_random_n(&g->mt, 10) == 0);
        if (v2_is_zero(n->v1)) {
            reroll = 1;
        }
        if (reroll) {
            n->v1 = is_random_n(&g->mt, 2) == 0 ? v2(3.0f, 1.6f) : v2(1.8f, 3.0f);
        }
        assert(!(e->flags & 0x200));       // confused: its own steering
        assert(!(e->flags & 0x1000800));   // fleeing
        if (e->friction != 0.0f) {
            V2 m = v2(n->v1.x * dir.x, n->v1.y * dir.y);
            e->vel = v2_add(e->vel, v2_div(m, e->friction));
        }
    }
    if (spit && e->type == 0x13 && e->subtype == 1 && is_random_n(&g->mt, 3) == 0) {
        if (n->projectile_cooldown < 1) {
            is_sound(g, 0xb2, 2);
            n->projectile_cooldown = is_random_n(&g->mt, 0x14) + 0x28;
            IsParams q = is_params(g);
            q.falling_accel_mod = 0.3f;
            int16_t out[IS_MAX_SHOTS];
            if (e->variant == 0) {
                q.falling_speed_mod = -5.0f;
                is_fire_projectiles(g, s, e->pos, v2_mul(v2_norm(e->vel), 7.5f), 0, &q, out);
            } else {
                is_fire_projectiles(g, s, e->pos, v2_mul(v2_norm(e->vel), 7.5f), 2, &q, out);
            }
        } else {
            n->projectile_cooldown--;
        }
    }
    int dir = is_direction(e->vel);
    if (e->type == 0xef || e->type == 0x13) {
        static const int heads[4] = {IS_AN_WalkHeadHori, IS_AN_WalkHeadUp, IS_AN_WalkHeadHori,
            IS_AN_WalkHeadDown};
        static const int attacks[4] = {IS_AN_AttackHeadHori, IS_AN_AttackHeadUp,
            IS_AN_AttackHeadHori, IS_AN_AttackHeadDown};
        if (e->type == 0xef && n->i1 != 0) {
            is_sprite_play(&e->sprite, attacks[dir], 0);
        } else {
            is_sprite_play(&e->sprite, heads[dir], 0);
        }
        e->flip_x = dir == 0;
    } else if (e->type == 0x59) {
        static const int walks[4] = {IS_AN_WalkHori, IS_AN_WalkUp, IS_AN_WalkHori,
            IS_AN_WalkDown};
        is_sprite_play(&e->sprite, walks[dir], 0);
        e->flip_x = dir == 0;
    }
    V2 vel = e->vel;
    if (e->type == 0x13 && (e->child < 0 || g->ent[e->child].dead)) {
        // the chain behind the head is gone: the head dies, and the last segment of a
        // fully dead group drops the boss flag
        is_kill(g, e);
        int16_t q[IS_MAX_ENT];
        int nq = is_query_group(g, n->group, q);
        if (nq != 0 && g->ent[q[0]].dead) {
            for (int i = 0; i < nq; i++) {
                if (i == nq - 1) {
                    if (g->ent[q[0]].index == e->index) {
                        e->flags &= ~0x40000ull;
                    }
                    break;
                }
                if (!g->ent[q[i + 1]].dead) {
                    break;
                }
            }
        }
    }
    V2 ahead = v2_add(e->pos, v2_mul(v2_norm(e->vel), 40.0f));
    is_room_damage_grid(g, is_grid_index(&g->room, ahead), 1);
    return vel;
}

// ai_larryjr's body segment: it copies its parent's trail entry a fixed depth back (three
// or four behind, five or six for Larry Jr.'s subtype 2) and drops poop while it has no
// child. Returns the velocity its own trail entry takes.
IS_FN IS_NOINLINE V2 is_larryjr_body(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    if (e->type == 0x13 && e->subtype == 2 && e->parent >= 0) {
        // subtype 2 shares its health with its parent
        IsEnt* p = &g->ent[e->parent];
        if (1.0f < fabsf(e->hp - p->hp)) {
            float f = (p->hp - e->hp) * 0.5f;
            e->hp = e->hp + f;
            p->hp = p->hp - f;
        }
    }
    int depth = 3 + (e->variant != 1);
    if (e->subtype == 2 && e->type == 0x13) {
        depth = 5 + (e->variant != 1);
    } else if (e->type == 0x59) {
        depth = 3;
    }
    if (e->parent < 0) {
        return v2(0, 0);
    }
    const IsNpc* pn = &g->ent[e->parent].u.npc;
    assert(depth < IS_TRAIL);
    if (pn->n_trail <= depth) {
        return v2(0, 0);
    }
    V2 tp = pn->trail_pos[depth];
    V2 tv = pn->trail_vel[depth];
    V2 d = v2_sub(tp, e->pos);
    float len = v2_len(d);
    if (10.0f <= len) {
        e->pos = v2_add(e->pos, v2_mul(v2_norm(d), 15.0f));
    } else {
        assert(!(e->variant == 1 && (e->pos.x != tp.x || e->pos.y != tp.y)));
        e->pos = tp;
        e->vel = tv;
    }
    static const int bodies[4] = {IS_AN_WalkBodyHori, IS_AN_WalkBodyUp, IS_AN_WalkBodyHori,
        IS_AN_WalkBodyDown};
    static const int walks[4] = {IS_AN_WalkHori, IS_AN_WalkUp, IS_AN_WalkHori, IS_AN_WalkDown};
    int dir = is_direction(tv);
    if (e->type == 0x59) {
        is_sprite_play(&e->sprite, walks[dir], 0);
    } else if (e->child < 0 && e->type != 0xef) {
        is_sprite_play(&e->sprite, dir == 1 ? IS_AN_Butt : bodies[dir], 0);
    } else {
        is_sprite_play(&e->sprite, bodies[dir], 0);
    }
    e->flip_x = dir == 0;
    if (e->type == 0x13 && e->child < 0 && g->room.type != 0xb
            && (is_random_n(&g->mt, 100) == 0
                || (0.0f < e->damage_taken && is_random_n(&g->mt, 0x14) == 0))
            && e->subtype != 2) {
        int i = is_grid_index(&g->room, e->pos);
        assert(i >= 0 && i < IS_GRID_MAX);   // SpawnGridEntity(-1) reads outside the grid
        // the game reads the cell's GridEntity pointer and its type: nothing there, a
        // decoration, a poop or a spider web all take the poop
        int t = g->room.grid[i].type;
        if (t == IS_GRID_NULL || t == IS_GRID_DECORATION || t == IS_GRID_POOP
                || t == IS_GRID_SPIDERWEB) {
            is_grid_spawn(g, i, IS_GRID_POOP, 0, is_rng_next(&e->drop_rng), 0);
            if (g->room.grid[i].type == IS_GRID_POOP) {
                g->room.grid[i].reduced_spawn = 1;
            }
        }
    }
    return tv;
}

// Entity_NPC::ai_larryjr for Larry Jr. (19), The Hollow (19 variant 1), the Buttlicker (89)
// and the Grub (239). At its first update every segment links itself to the nearest earlier
// segment of its type within 42 px, the head takes the group index and hands it down the
// child links, and every segment keeps a position/velocity trail. The head walks (Larry Jr.
// axis-aligned, the others steering off the room's edges) and damages the grid 40 px ahead;
// a body copies its parent's trail entry a fixed depth back, so the chain retraces the
// head's path. The Grub bursts into flies when its chain dies.
IS_FN IS_NOINLINE void is_ai_larryjr(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    if (e->dead) {
        if (e->type == 0x13) {
            if (e->parent < 0 && e->child >= 0 && g->ent[e->child].hp > 0.0f
                    && e->subtype != 2) {
                is_add_health(&g->ent[e->child], 25.0f);
            }
        } else if (e->type == 0xef && n->i2 == 0) {
            // every segment of the chain lets its own update run once and its position is
            // collected, then the positions are shuffled and a few flies spawn on them
            V2 at[IS_MAX_ENT];
            int nc = 0;
            at[nc++] = e->pos;
            n->i2 = 1;
            for (int c = e->child; c >= 0; c = g->ent[c].child) {
                at[nc++] = g->ent[c].pos;
                g->ent[c].u.npc.i2 = 1;
                is_npc_update(g, c);
            }
            for (int p = e->parent; p >= 0; p = g->ent[p].parent) {
                at[nc++] = g->ent[p].pos;
                g->ent[p].u.npc.i2 = 1;
                is_npc_update(g, p);
            }
            for (int k = nc - 1; k > 0; k--) {
                int r = is_random_n(&g->mt, k + 1);
                V2 t = at[k];
                at[k] = at[r];
                at[r] = t;
            }
            int stop = is_random_n(&g->mt, 4) + 3;
            for (int i = 0; i < nc; i++) {
                if (is_grid_collision_at(&g->room, at[i]) == 0) {
                    int r = is_random_n(&g->mt, 3);
                    int type = r == 1 ? 0x1f : r == 2 ? 0x15 : 0x17;
                    is_spawn(g, type, 0, 0, at[i], v2(0, 0), s, is_mt_u32(&g->mt));
                }
                if (i + 1 >= nc || i + 1 == stop) {
                    break;
                }
            }
            e->flags &= ~0x40000ull;
        }
        is_larryjr_death_spawn(g, s);
        return;
    }
    if (n->state == 0) {
        e->flags |= 0x40000ull;
        n->i1 = 0;
        n->i2 = 0;
        n->state_frame = 0;
        if (!(e->type == 0x13 && e->variant == 1)) {
            e->grid_coll = IS_EGC_GROUND;
        }
        e->ent_coll = 4;
        int16_t q[IS_MAX_ENT];
        int nq = is_query_type(g, e->type, -1, q);
        for (int i = nq - 1; i >= 0; i--) {
            IsEnt* o = &g->ent[q[i]];
            if (o != e && o->parent != s && o->child < 0
                    && v2_len(v2_sub(o->pos, e->pos)) < 42.0f
                    && !is_circular_parent(g, s, q[i])) {
                e->parent = q[i];
            }
        }
        for (int i = 0; i < nq; i++) {
            IsEnt* o = &g->ent[q[i]];
            o->init_seed = e->init_seed;
            o->drop_rng = is_rng(e->init_seed, 0x1e);
        }
        if (e->parent < 0) {
            is_sprite_play(&e->sprite, IS_AN_WalkHeadDown, 0);
            for (int c = e->child; c >= 0; c = g->ent[c].child) {
                g->ent[c].u.npc.group = e->index;
            }
            n->group = e->index;
        } else {
            g->ent[e->parent].child = s;
            is_sprite_play(&e->sprite, IS_AN_WalkBodyHori, 0);
            if (e->type == 0xef) {
                // the Grub's segments pool their health: the larger end's plus its own max
                float hp = e->child >= 0 ? g->ent[e->child].hp : 0.0f;
                if (hp <= g->ent[e->parent].hp) {
                    hp = g->ent[e->parent].hp;
                }
                hp = hp + e->max_hp;
                e->hp = hp;
                for (int p = e->parent; p >= 0; p = g->ent[p].parent) {
                    g->ent[p].hp = hp;
                    hp = e->hp;
                }
                for (int c = e->child; c >= 0; c = g->ent[c].child) {
                    g->ent[c].hp = e->hp;
                }
            }
        }
        is_larryjr_trail_push(n, e->pos, e->vel);
        n->state = 4;
        return;
    }
    if (n->state != 4) {
        return;
    }
    if (e->type == 0x13) {
        if (e->subtype == 2) {
            e->friction = e->friction * 0.96f;
        }
        if (is_frame(g, e, 10, e->index)) {
            float f = is_random(&g->mt);
            is_make_splat(g, e->pos, f * 0.4f + 0.3f);
        }
    }
    V2 vel = e->parent < 0 ? is_larryjr_head(g, s) : is_larryjr_body(g, s);
    // "Larry: PositionTrail is empty": the game logs it and still subtracts the deque's
    // first Vector2, which is the untouched base of the deque's node (pushes fill the node
    // from its end). That memory comes from operator new; as floats it is a denormal pair
    // (1e-40 .. 1e-13 measured on the game's nodes), which is zero for this comparison
    V2 head = n->n_trail == 0 ? v2(0, 0) : n->trail_pos[0];
    if (3.0f < v2_len(v2_sub(head, e->pos))) {
        is_larryjr_trail_push(n, e->pos, vel);
    }
    e->friction = e->friction * 0.8f;
    is_larryjr_death_spawn(g, s);
}

// Entity_NPC::ai_dingle: Dingle (0x105). It idles a random while, then picks a slide at the
// player (each slide can leave a poop behind; after two of them it tires), a spit shot or a
// whistle that spawns dips. A whistle only adds more while more than four enemies are alive
// (the spawn cap counts the room's enemies); the dips go to a free pickup cell 60 px away.
// The variant-1 body (its tint, the fart, its fly spawn and the offset dip spawn) is not
// reached by a trace and stays asserted.
IS_FN IS_NOINLINE void is_ai_dingle(IsGame* g, int s) {
    IsEnt* e = &g->ent[s];
    IsNpc* n = &e->u.npc;
    assert(e->variant == 0 && e->subtype != 2);
    int16_t out[IS_MAX_SHOTS];
    if (n->state == 0) {
        n->state = 3;
        n->state_frame = 0;
        // ColorMod: reset, tint 0,0,0 and offset 0x41,0x29,0x23 (rendering only)
        n->i1 = 0;
        n->i2 = 0;
        return;
    }
    e->flip_x = 0;
    uint32_t st = n->state;
    if (st == 3) {
        is_sprite_play(&e->sprite, IS_AN_Idle, 0);
        int sf = n->state_frame;
        n->state_frame = sf + 1;
        if (0x1e < sf) {
            int go = is_random_n(&g->mt, 0x14) == 0;
            if (!go && 0.0f < e->damage_taken) {
                go = is_random_n(&g->mt, 10) == 0;
            }
            if (go) {
                int k = is_random_n(&g->mt, 3);
                if (k == 0) {
                    n->state = 9;
                } else if (is_random_n(&g->mt, 2) == 0 && !(e->flags & 0x1000a00)) {
                    n->state = 0xb;
                } else {
                    n->state = 10;
                }
            }
        }
    } else if (st == 8) {
        // the spit: one aimed shot (the "Shoot" event), the facing set at its end
        is_sprite_play(&e->sprite, IS_AN_Spit, 0);
        V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
        if (is_sprite_event(&e->sprite, IS_EV_Shoot)) {
            IsParams q = is_params(g);
            is_fire_projectiles(g, s, e->pos, v2_mul(v2_norm(d), 10.0f), 2, &q, out);
            is_sound(g, 0x12f, 2);
        }
        if (is_sprite_event_seen(&e->sprite, IS_EV_Shoot)) {
            e->flip_x = 0.0f < d.x;
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 3;
            n->state_frame = 0;
        }
    } else if (st == 4) {
        if (n->state_frame == 0) {
            is_sprite_play(&e->sprite, IS_AN_Slide, 0);
            if (is_sprite_event(&e->sprite, IS_EV_Slide)) {
                V2 d = v2_sub(g->ent[is_player_target(g, e)].pos, e->pos);
                e->vel = v2_add(e->vel, v2_mul(v2_norm(d), 10.0f));
                is_sound(g, 0x12d, 0x1e);
                if (n->i1 == 0 && is_random_n(&g->mt, 5) == 0) {
                    int i = is_grid_index(&g->room, e->pos);
                    assert(0 <= i && i < IS_GRID_MAX);  // SpawnGridEntity(-1) reports it
                    int t = g->room.grid[i].type;
                    if ((t == IS_GRID_NULL || t == IS_GRID_DECORATION
                            || t == IS_GRID_SPIDERWEB) && g->room.type != 0x10) {
                        is_grid_spawn(g, i, IS_GRID_POOP, 0, is_rng_next(&e->drop_rng), 0);
                    }
                    is_sound(g, 0x25, 2);
                }
            }
            e->friction = e->friction * 0.98f;
            if (is_sprite_event_seen(&e->sprite, IS_EV_Slide)) {
                V2 r = v2_resize(e->vel, 1.0f);
                if (e->friction != 0.0f) {
                    e->vel = v2_add(e->vel, v2_div(r, e->friction));
                }
            }
            e->flip_x = 0.0f < e->vel.x;
            if (is_frame(g, e, 2, e->index)) {
                float f = is_random(&g->mt);
                is_make_splat(g, e->pos, f * 0.5f + 0.2f);
            }
            if (is_sprite_finished(&e->sprite, -1) || (e->flags & 0x1000a00)) {
                if (n->i1 < (e->subtype == 1 ? 3 : 2)) {
                    int k = is_random_n(&g->mt, 4);
                    n->i1++;
                    n->state_frame = k + 0xc;
                } else {
                    n->state = 0x10;
                    n->state_frame = 0;
                    n->i1 = 0;
                }
            }
            if (e->grid_hit) {
                // it hit a wall: it teleports to a random cell, and a bigger splat is put on
                // a wall or door cell in the direction it came in from (cosmetic; the
                // effect's second update is a recorded one)
                e->target_pos = is_room_random_position(g, 0.0f);
                is_sound(g, 0x48, 2);
                float f = is_random(&g->mt);
                float m = f * 40.0f * -0.6f;
                V2 p = v2_add(e->pos, v2_mul(e->grid_normal, 200.0f));
                V2 cl = is_clamped_position_margins(&g->room, p, m, m, m, m);
                int i = is_grid_index(&g->room, cl);
                if (i >= 0 && i < IS_GRID_MAX) {
                    int t = g->room.grid[i].type;
                    if (t == IS_GRID_WALL || t == IS_GRID_DOOR) {
                        f = is_random(&g->mt);
                        is_make_splat(g, e->pos, f + f + 1.0f);
                        is_hook(g, 'U', 7);
                    }
                }
            }
        } else {
            n->state_frame--;
            e->friction = e->friction * 0.9f;
            if (n->state_frame == 0) {
                is_sprite_play(&e->sprite, IS_AN_Slide, 1);
            }
        }
    } else if (st == 9) {
        is_sprite_play(&e->sprite, IS_AN_Whistle, 0);
        is_sound(g, 0x13b, 0x3c);
        // the spawn cap: more than four enemies alive and six already out (subtype 1
        // always takes it); subtype 0 lets dips out, subtype 1 drops a poop
        if (is_sprite_event(&e->sprite, IS_EV_Spawn)
                && !((4 < is_room_alive_count(g) || e->subtype == 1) && 5 < n->i2)) {
            if (e->subtype == 0) {
                int k = is_random_n(&g->mt, 2);
                for (int i = 0; i < k + 1; i++) {
                    uint32_t seed = is_mt_u32(&g->mt);
                    V2 at = is_find_free_pickup_spawn(g, e->pos, 60.0f, 0);
                    is_spawn(g, 0xd9, 0, 0, at, v2(0, 0), s, seed);
                }
            } else if (e->subtype == 1) {
                V2 at = is_find_free_pickup_spawn(g, e->pos, 60.0f, 0);
                int i = is_grid_index(&g->room, at);
                assert(0 <= i && i < IS_GRID_MAX);
                int t = g->room.grid[i].type;
                if ((t == IS_GRID_NULL || t == IS_GRID_DECORATION || t == IS_GRID_SPIDERWEB)
                        && g->room.type != 0x10) {
                    is_grid_spawn(g, i, IS_GRID_POOP, 1, is_rng_next(&e->drop_rng), 0);
                    n->i2++;
                }
            }
            is_sound(g, 0x48, 2);
        }
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 8;
            n->state_frame = 0;
        }
    } else if (st == 10) {
        is_sprite_play(&e->sprite, IS_AN_Dance, 0);
        is_sound(g, 0x48, 0x3c);
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 8;
            n->state_frame = 0;
        }
    } else if (st == 0xb) {
        is_sprite_play(&e->sprite, IS_AN_BeforeSlide, 0);
        is_sound(g, 0x48, 0x3c);
        if (is_sprite_finished(&e->sprite, -1)) {
            n->state = 4;
            n->state_frame = 0;
        }
    } else if (st == 0x10) {
        is_sprite_play(&e->sprite, IS_AN_Tired, 0);
        int wait = is_random_n(&g->mt, 0x1e) + 0x3c;
        int sf = n->state_frame;
        n->state_frame = sf + 1;
        if (wait < sf) {
            n->state = 3;
            n->state_frame = 0;
        }
    }
    if (is_frame(g, e, 5, e->index)) {
        float f = is_random(&g->mt);
        is_make_splat(g, e->pos, f * 0.5f + 0.2f);
    }
    if (n->state != 4) {
        e->friction = e->friction * 0.7f;
    }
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

// Entity_NPC::CanBeDamagedFromVelocity: the armoured knights (41, 254, 283) and 0x61 only
// take a hit that comes at the side they face, which their animation name gives
IS_FN int is_can_be_damaged_from_velocity(const IsEnt* e, V2 v) {
    int t = e->type;
    if (t != 0x61 && t != 0x29 && t != 0xfe && t != 0x11b) {
        return 1;
    }
    int dir, right;
    if (t == 0x29 || t == 0xfe || t == 0x11b) {
        if (is_anim_is(&e->sprite.base, IS_AN_Up)) {
            dir = 1;
            right = 0;
        } else if (is_anim_is(&e->sprite.base, IS_AN_Hori)) {
            right = e->flip_x == 0;
            dir = right ? 2 : 0;
        } else {
            dir = is_direction(e->vel);
            right = dir == 2;
        }
    } else {
        dir = is_direction(e->vel);
        right = dir == 2;
    }
    if (right && v.x < 0.0f) {
        return 0;
    }
    if (dir == 0 && 0.0f < v.x) {
        return 0;
    }
    if (dir == 1 && 0.0f < v.y) {
        return 0;
    }
    return !(dir == 3 && v.y < 0.0f);
}

// Entity_Tear::handle_collision's body (FUN_006cf790) for a plain tear and enemy: the hit
// once per enemy, damage through TakeDamage, the tear dies (returns 0: bodies still push)
IS_FN IS_NOINLINE int is_tear_hit(IsGame* g, IsEnt* t, IsEnt* o) {
    IsTear* tr = &t->u.tear;
    assert((t->variant == 0 || t->variant == 11) && !(tr->tear_flags & ~0x803d7ull));
    int ot = o->type;
    if (ot == 4) {
        // A tear fired away from a bomb passes through it during its first three frames.
        V2 d = v2_sub(o->pos, t->pos);
        if (v2_dot(d, t->vel) < 0.0f && is_frame_count(g, t) < 3) {
            return 1;
        }
        assert(!o->u.bomb.is_fetus);   // a Dr. Fetus bomb shrugs off enemy tears
    }
    if (ot == 0x197 || ot == 0x123 || ot == 0x19b || ot == 9) {
        assert(0);
    }
    for (int i = 0; i < tr->n_hit; i++) {
        if (tr->hit[i] == o->index) {
            if (tr->tear_flags & 3) {
                return 1;
            }
            goto hit;  // piercing tears skip enemies they hit; plain ones hit again
        }
    }
    assert(tr->n_hit < IS_MAX_ENT);
    tr->hit[tr->n_hit++] = o->index;
hit:
    if (is_enemy(o)) {
        // an armoured knight only takes the hits that come at the side it faces (a
        // piercing tear and tear flag 1 against 0x12e skip the test)
        int hurt = 1;
        if (!(tr->tear_flags & 2) && !((tr->tear_flags & 1) && ot == 0x12e)) {
            hurt = is_can_be_damaged_from_velocity(o, t->vel);
        }
        if (hurt) {
            is_take_damage(g, o, 1.0f * t->coll_damage, 0, 0x1e, (int)(t - g->ent));
            tr->can_trigger_streak_end = 0;
        }
    }
    if ((ot == 0xe || ot == 0x12) && !(tr->tear_flags & 0x202)) {
        o->vel = v2_add(o->vel, v2_mul(t->vel, 0.5f));
    }
    // ApplyTearFlagEffects / Entity::AddPoison.
    if ((tr->tear_flags & 0x10) && is_enemy(o) && !(o->flags & 1)
            && o->status[10] < 1) {
        int duration = o->status[3] + 40;
        o->status[3] = duration < 120 ? duration : 120;
        o->flags |= 0x40;
        if (is_boss(o)) {
            o->status[10] = 240;
        }
    }
    is_tear_trigger_collision(g, t);
    // Rubber Cement (0x80000) throws the tear back off the target; a piercing one rolls the
    // four-in-one chance
    if ((tr->tear_flags & 0x80000) && (!(tr->tear_flags & 2) || is_random_n(&g->mt, 4) == 0)) {
        t->vel = v2_mul(is_random_unit_vector(g), v2_len(t->vel));
        tr->can_trigger_streak_end = 0;
        tr->tear_flags &= ~0x100000000000000ull;
        return 1;
    }
    // Polyphemus (0x200, not piercing, not spectral): the hit spends the tear's damage and
    // it flies on, shrinking to the fraction left
    if ((tr->tear_flags & 0x1000000000000202ull) == 0x200
            && (!(tr->tear_flags & 1) || o->type != 0x12e)) {
        float dmg = t->coll_damage;
        if (dmg <= o->hp) {
            t->dead = 1;
            tr->death_reason |= 8;
        } else {
            if (is_enemy(o)) {
                assert(ot != 0x61 && ot != 0x29 && ot != 0xfe && ot != 0x11b);  // armoured
            }
            float left = dmg - o->hp;
            t->coll_damage = left;
            is_tear_set_scale(t, left * t->u.tear.base_scale / dmg);
            tr->can_trigger_streak_end = 0;
        }
        assert(!is_has_collectible(&g->player, 0x175));   // AddDeadEyeCharge
        return 1;
    }
    // spectral/continuum, the Stone Grimace-like 0x12e, and the sticking variant 9 tears
    // survive the hit
    if (tr->tear_flags & 0x1000000000000002ull) {
        return 1;
    }
    if ((tr->tear_flags & 1) && o->type == 0x12e) {
        return 1;
    }
    if (t->variant == 9) {
        return 1;
    }
    t->pos = v2_add(t->pos, v2_mul(o->vel, 0.8f));
    tr->death_reason |= 8;
    t->dead = 1;
    return 0;
}

// Entity_NPC::handle_collision's body (FUN_005aeec0) for plain enemies: contact damage to
// the player when second in type order
IS_FN IS_NOINLINE int is_npc_contact(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    // Special pair exclusions precede ordinary contact damage.
    int t = e->type;
    assert(t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 15 || t == 16
        || t == 18 || t == 26 || t == 61 || t == 80 || t == 208 || t == 210 || t == 211 || t == 214
        || t == 217 || t == 220 || t == 238 || t == 248 || t == 249 || t == 252 || t == 256
        || t == 257 || t == 280 || t == 282 || t == 284 || t == 302 || (uint32_t)(t - 0x19) == 0
        || t == 0x1b || t == 0xde || t == 0xe1 || t == 0xf4 || t == 0xff || t == 0x102
        || t == 0x114 || t == 0x119 || t == 0x121 || t == 0x1d || t == 0x22 || t == 0x36
        || t == 0x56 || t == 0xf6 || t == 0x131 || t == 0x60 || t == 0x63 || t == 0x14
        || t == 0x55 || t == 0x5e || t == 0x15 || t == 0x17 || t == 0x37
        || t == 0x1f || t == 0xf3 || t == 0x47 || t == 0x48 || t == 0x49 || t == 0x16
        || t == 0xcd || t == 0x18 || t == 0x116 || t == 0x117 || t == 0x118 || t == 0x1e
        || t == 0x20 || t == 0x29 || t == 0x2c || t == 0x3a || t == 0x3b || t == 0x58
        || t == 0xce || t == 0xcf || t == 0xcc || t == 0xf7 || t == 0xd7 || t == 0xfa
        || t == 0x11b || t == 0x12d || t == 0xfe || t == 0x3f || t == 0x4f || t == 0x13
        || t == 0x59 || t == 0xef || t == 0x21 || t == 0xe2 || t == 0xe3 || t == 0xf0
        || t == 0xf2 || t == 0x4d || t == 0x120 || t == 0x132 || t == 0xe8 || t == 0xea
        || t == 0xca || t == 0x12c || t == 0x137 || t == 0x28 || t == 0xda || t == 0x27
        || t == 0x31 || t == 0x57 || t == 0x5b || t == 0xe5 || t == 0xe6 || t == 0xfd
        || t == 0x124 || t == 0x30 || t == 0xd9 || t == 0x105 || t == 0x24 || t == 0x64
        || t == 0x34 || t == 0x2b);
    assert(!(e->flags & 0x21000100) && !(o->flags & 0x100));
    assert(!(o->type == 4 && o->u.bomb.is_fetus));   // a Dr. Fetus bomb taken by an NPC
    if (t == 0x124 && o->type == 1 && e->u.npc.i1 > -4) {
        e->u.npc.i1 = 0;
        return 1;
    }
    // same-type pairs that ignore each other (the game's 0x100 flag test around the 0x28,
    // 0x119 and 0x104 cases is asserted away above); 0x1e ignores the 0x1c that hits it
    int ot2 = o->type;
    if ((ot2 == 0x28 && t == 0x28) || (ot2 == 0xda && t == 0xda)
            || (ot2 == 0x3e && t == 0x3e) || (ot2 == 0x119 && t == 0x119)
            || (ot2 == 0x104 && t == 0x104) || (ot2 == 0x1c && t == 0x1e)) {
        return 1;
    }
    if ((t == 0x15 || t == 0x17 || t == 0x37 || t == 0x1f || t == 0xf3)
            && (o->type == 0x15 || o->type == 0x17 || o->type == 0x1f
            || o->type == 0x37 || o->type == 0xf3)) {
        return 1;
    }
    // a chain's own segments (Larry Jr., The Hollow, the Grub, Chub) never collide with
    // each other unless one of them is charmed
    if ((t == 0x13 || t == 0x59 || t == 0x1c || t == 0xef)
            && (o->type == 0x13 || o->type == 0x59 || o->type == 0x1c || o->type == 0xef)) {
        assert(!(e->flags & 0x100) && !(o->flags & 0x100));
        return 1;
    }
    if (!first && o->type == 9) {
        return 1;
    }
    if (!first && o->type == 2) {
        // the flies and creepers that take a tear without the collision pushing either
        // body (Entity_NPC::handle_collision's tear list)
        int et = e->type;
        if (et == 0x3e || et == 0x19 || et == 0xfe || et == 0x29 || et == 0x17 || et == 0x5b
                || et == 0xf5 || et == 0x124) {
            return 1;
        }
    }
    if ((g->room.type == 0xb || g->room.type == 0x11) && e->u.npc.state == 1) {
        return 1;
    }
    int charmed = (e->flags & 0x100) || (o->flags & 0x100);
    // a boil or a spider does not collide with a long leg
    if ((o->type == 0x1e || o->type == 0x55) && (uint32_t)(t - 0xce) < 2 && !charmed) {
        return 1;
    }
    // a charging brain or knight that runs into anything but a player, a tear or a bomb
    // gives up its charge
    if (first && (t == 0x20 || t == 0x29 || t == 0xed) && o->type != 2
            && e->u.npc.state == 8 && o->type != 1 && o->type != 3) {
        e->u.npc.state = 4;
        is_pf_reset_movement_target(&e->u.npc);
        e->target_pos = v2(0, 0);
    }
    if (!first && t == 0x1e && o->type == 0x1e) {
        is_remove(o);   // two boils meeting: the second is removed
    }
    // Gurdy lets the children she spawned pass through her body
    if (!first && t == 0x24 && o->spawner_type == 0x24) {
        return 1;
    }
    // two ring-of-flies bodies ignore each other (its pair rule, past the 0x15 group)
    if (t == 0xde && ot2 == 0xde) {
        return 1;
    }
    if (!first && o->type == 1) {
        assert(!is_has_collectible(&g->player, 0x179));
        if (0.0f < e->coll_damage) {
            is_player_take_damage(g, e->coll_damage, 0);
        }
        if (e->x54c) {
            is_kill(g, e);
        }
    }
    // Gurdy Jr.'s slide kills the pooters out of its back
    if (t == 0x63 && o->type == 0xe && e->u.npc.state == 8) {
        is_kill(g, o);
    }
    // a fireplace burns whatever enemy touches it (another fireplace included)
    if (t == 0x21 && is_enemy(o)) {
        is_take_damage(g, o, 16.0f, 2, 0x1e, (int)(e - g->ent));
    }
    // Famine's dash runs enemies over for 10 damage
    if (!first && is_enemy(o) && t == 0x3f) {
        if (e->u.npc.state == 8) {
            is_take_damage(g, o, 10.0f, 0, 0x1e, (int)(e - g->ent));
        }
        return 0;
    }
    return 0;
}

// Entity_Projectile::handle_collision's body (FUN_006b9d70) for a plain enemy shot: it dies
// on the player and hurts by a half heart (a full one when large)
IS_FN int is_proj_hit(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    IsProj* p = &e->u.proj;
    assert(!(p->flags & 0x80000080));  // can't-hit-player, hit-enemies
    if (first || o->type != 1) {
        assert(o->type == 1 || (o->type != 3));
        return 0;
    }
    e->dead = 1;
    if (!(p->flags & 2)) {
        uint32_t flags = (uint32_t)((((int)p->flags << 16) >> 31) & 2);
        is_player_take_damage(g, p->scale <= 1.15f ? 1.0f : 2.0f, flags);
    }
    return 0;
}

// Entity::handle_collision dispatch (virtual +0x88)
// Entity_Bomb::handle_collision: the player pushes a bomb (and is braked by it), an enemy
// bounces off, and the handler's pair cases
IS_FN IS_NOINLINE int is_bomb_collision(IsGame* g, IsEnt* e, IsEnt* o, int first) {
    IsBomb* b = &e->u.bomb;
    int ot = o->type;
    if (ot == 2 || ot == 4) {
        if (e->pos_offset.y <= -3.0f) {
            return 1;   // a falling bomb passes through tears and bombs
        }
    }
    if (ot == 1) {
        assert(!(e->parent >= 0 && g->ent[e->parent].type == 3));   // a familiar bomb
        if (0 < b->c754) {
            b->c754 = 4;
            return 1;
        }
        e->vel = v2_add(e->vel, v2_mul(o->vel, 0.4f));
    } else {
        int vuln = is_vulnerable_enemy(o);
        if (vuln || (ot == 4 && o->u.bomb.is_fetus && b->is_fetus)) {
            if (b->flags & 0x1000) {
                b->countdown = 0;   // a fire bomb lights on contact
            }
        }
        assert(!(b->flags & 0x800000000ull));   // the "sticky bomb" target lock
        if (!(b->flags & 0x800001000ull) && vuln && !o->dead && 0.0f < e->coll_damage) {
            assert(0);   // a bomb with collision damage (fire/poison bombs)
        }
    }
    if (ot == 0x194 && o->spawner_type == 0x19b) {
        return 1;
    }
    if (o->flags & 0x20000000) {
        return 1;
    }
    if (ot == 0x123) {
        return 1;
    }
    if (first) {
        if (ot != 4) {
            if (ot == 9) {
                return 1;
            }
        } else if (!b->is_fetus) {
            if (first && ot != 0x3e) {
                o->vel = v2_mul(o->vel, 0.2f);
                e->vel = v2_mul(e->vel, 0.5f);
            }
            return 0;
        }
    }
    if (ot != 2) {
        if (ot == 8) {
            return 1;
        }
    }
    if (b->is_fetus) {
        return 1;
    }
    if (first && ot != 0x3e) {
        o->vel = v2_mul(o->vel, 0.2f);
        e->vel = v2_mul(e->vel, 0.5f);
    }
    return 0;
}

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
    if (a->type == 5) {
        return is_pickup_collision(g, a, b, first);
    }
    if (a->type == 4) {
        return is_bomb_collision(g, a, b, first);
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

// ---- KAGE::Math::Capsule (Entity::collide_capsules' capsule physics) ----
// A capsule is the segment (A, B) of radius Radius. Capsule::Capsule builds it from a
// position, Size, SizeMulti and SpriteRotation: the long axis lies along the larger
// SizeMulti axis, so the direction is (cos, sin) when X is the longer one and
// (sin, cos) when Y is (the game's two branches disagree on the order).
typedef struct IsCapsule {
    V2 center;                      // +0x0 Center
    V2 a, b;                        // +0x8, +0x10 the axis ends
    V2 dir;                         // +0x18 Direction
    float radius, half;             // +0x20 Radius, +0x24 HalfLength
} IsCapsule;

// Capsule::Capsule(position, size, size_multi, sprite_rotation)
IS_FN IsCapsule is_capsule(V2 pos, float size, V2 multi, float rotation) {
    IsCapsule c;
    float rad = is_degrees_to_radians(rotation);
    float x = multi.x * size, y = size * multi.y;
    c.center = pos;
    if (x > y) {
        c.radius = y;
        c.half = x - y;
        c.dir = v2(is_cosf(rad), is_sinf(rad));
    } else {
        float s, co;
        is_sincosf(rad, &s, &co);
        c.radius = x;
        c.half = y - x;
        c.dir = v2(s, co);
    }
    c.a = v2_sub(c.center, v2_mul(c.dir, c.half));
    c.b = v2_add(c.center, v2_mul(c.dir, c.half));
    return c;
}

// Capsule::pointSegmentVector: the vector from the point to its closest point on (a, b)
IS_FN V2 is_point_segment_vector(V2 p, V2 a, V2 b) {
    V2 d = v2_sub(b, a);
    float ls = v2_len_sq(d);
    if (fabsf(ls) < 0.0001f) {
        return v2_sub(p, a);
    }
    float t = v2_dot(v2_sub(p, a), d) / ls;
    if (t < 0.0f) {
        return v2_sub(p, a);
    }
    if (1.0f <= t) {
        return v2_sub(p, b);
    }
    return v2_sub(p, v2_add(a, v2_mul(d, t)));
}

// Capsule::segmentsIntersect: the crossing point of (p1, p2) with (p3, p4)
IS_FN int is_segments_intersect(V2 p1, V2 p2, V2 p3, V2 p4, V2* out) {
    V2 u = v2_sub(p2, p1), v = v2_sub(p4, p3);
    float den = u.y * v.x - u.x * v.y;
    if (den == 0.0f) {
        return 0;
    }
    float t = ((p3.y - p1.y) * u.x + (p1.x - p3.x) * u.y) / den;
    if (t < 0.0f || 1.0f < t) {
        return 0;
    }
    float s = ((p1.y - p3.y) * v.y + (p3.x - p1.x) * v.x) / -den;
    if (s < 0.0f || 1.0f < s) {
        return 0;
    }
    *out = v2_add(p1, v2_mul(u, t));
    return 1;
}

// Capsule::collide: whether two capsules touch and the separation vector that pushes
// them apart (the closest endpoint pair for the overlap, else the crossing push)
IS_FN int is_capsule_collide(const IsCapsule* a, const IsCapsule* b, V2* sep) {
    V2 off = v2(0, 0);
    V2 hit;
    if (is_segments_intersect(a->a, a->b, b->a, b->b, &hit)) {
        V2 best = v2_sub(hit, a->a);
        float d = v2_len_sq(best);
        float radius = a->radius;
        V2 t = v2_sub(hit, a->b);
        float f = v2_len_sq(t);
        if (f < d) {
            d = f;
            best = t;
        }
        t = v2_sub(b->a, hit);
        f = v2_len_sq(t);
        if (f < d) {
            d = f;
            best = t;
            radius = b->radius;
        }
        t = v2_sub(b->b, hit);
        f = v2_len_sq(t);
        if (f < d) {
            d = f;
            best = t;
            radius = b->radius;
        }
        d = sqrtf(d);
        d = d + radius;
        off = v2_mul(v2_norm(best), d);
    }
    V2 a1 = a->a, b1 = a->b, a2 = b->a, b2 = b->b;
    if (!v2_is_zero(off)) {
        a1 = v2_add(a1, off);
        b1 = v2_add(b1, off);
        a2 = v2_add(a2, off);
        b2 = v2_add(b2, off);
    }
    V2 c1 = is_point_segment_vector(a1, a2, b2);
    V2 c2 = is_point_segment_vector(b1, a2, b2);
    V2 c3 = is_point_segment_vector(a2, a1, b1);
    V2 c4 = is_point_segment_vector(b2, a1, b1);
    c1 = v2(-c1.x, -c1.y);
    c2 = v2(-c2.x, -c2.y);
    float f1 = v2_len_sq(c1), f2 = v2_len_sq(c2), f3 = v2_len_sq(c3), f4 = v2_len_sq(c4);
    V2 near_b = c2;
    if (f1 < f2) {
        near_b = c1;
        f2 = f1;
    }
    V2 near_a = c4;
    if (f3 < f4) {
        near_a = c3;
        f4 = f3;
    }
    if (f4 <= f2) {
        *sep = near_a;
    } else {
        *sep = near_b;
        f4 = f2;
    }
    float r = a->radius + b->radius;
    if (f4 < r * r) {
        if (f4 == 0.0f) {
            *sep = off;
            return 1;
        }
        float dist = sqrtf(f4);
        *sep = v2_add(v2_mul(v2_div(*sep, dist), r - dist), off);
        return 1;
    }
    return 0;
}

// Entity::collide_capsules: the two capsules, the handlers, then the mass push
IS_FN int is_collide_capsules(IsGame* g, IsEnt* a, IsEnt* b) {
    if (b->type < a->type) {
        IsEnt* t = a;
        a = b;
        b = t;
    }
    IsCapsule ca = is_capsule(a->pos, a->size, a->size_multi, a->sprite_rotation);
    IsCapsule cb = is_capsule(b->pos, b->size, b->size_multi, b->sprite_rotation);
    V2 sep;
    if (!is_capsule_collide(&ca, &cb, &sep)) {
        return 0;
    }
    if (is_handle_collisions(g, a, b) != 0) {
        return 0;
    }
    float wb = a->mass / (b->mass + a->mass);
    float wa = 1.0f - wb;
    if (!v2_is_zero(sep)) {
        V2 rel = v2_sub(b->vel, a->vel);
        float slen = v2_len(rel);
        float seplen = v2_len(sep);
        V2 imp = v2_mul(v2_div(sep, seplen), slen);
        if (!(a->flags & 0x40000000)) {
            a->pos = v2_sub(a->pos, v2_mul(sep, wa));
            a->vel = v2_sub(a->vel, v2_mul(imp, wa));
        }
        if (!(b->flags & 0x40000000)) {
            b->pos = v2_add(b->pos, v2_mul(sep, wb));
            b->vel = v2_add(b->vel, v2_mul(imp, wb));
        }
    }
    return 1;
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

// Entity::Collide: capsules whenever either SizeMulti is not One
IS_FN void is_collide(IsGame* g, IsEnt* a, IsEnt* b) {
    if (a->size_multi.x != 1.0f || a->size_multi.y != 1.0f || b->size_multi.x != 1.0f
            || b->size_multi.y != 1.0f) {
        is_collide_capsules(g, a, b);
        return;
    }
    is_collide_circles(g, a, b);
}

// CellSpace::insert's box: Size * SizeMulti, or the AABB of that box rotated by
// SpriteRotation when the size multiplier is not One
IS_FN void is_cells(const IsEnt* e, int* x0, int* x1, int* y0, int* y1) {
    V2 h = v2(e->size_multi.x * e->size, e->size_multi.y * e->size);
    if ((e->size_multi.x != 1.0f || e->size_multi.y != 1.0f) && e->sprite_rotation != 0.0f) {
        float s, c;
        is_sincosf(is_degrees_to_radians(e->sprite_rotation), &s, &c);
        h = v2(fabsf(c * h.x) + fabsf(h.y * s), fabsf(h.y * c) + fabsf(h.x * s));
    }
    *x0 = (int)((e->pos.x - h.x) / 80.0f);
    *x1 = (int)((e->pos.x + h.x) / 80.0f);
    *y0 = (int)((e->pos.y - h.y) / 80.0f);
    *y1 = (int)((e->pos.y + h.y) / 80.0f);
}

// The entry covers the cells x + 15 * y of its box (an x outside 0..14 lands in the next or
// the previous row, as in the game's cell index)
IS_FN void is_space_add(IsSpace* sp, const IsEnt* e, int slot) {
    int x0, x1, y0, y1;
    is_cells(e, &x0, &x1, &y0, &y1);
    int k = sp->n++;
    sp->ent[k] = slot;
    sp->idx[k] = e->index;
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            int c = x + 15 * y;
            if (0 <= c && c < 135) {
                sp->cell[c][k >> 5] |= 1u << (k & 31);
                sp->used[c >> 5] |= 1u << (c & 31);
            }
        }
    }
}

// An emptied space (only the cells its entries set are cleared)
IS_FN void is_space_clear(IsSpace* sp) {
    for (int w = 0; w < 5; w++) {
        for (uint32_t u = sp->used[w]; u != 0; u &= u - 1) {
            int c = 32 * w + is_ctz(u);
            for (int i = 0; i < IS_MAX_ENT / 32; i++) {
                sp->cell[c][i] = 0;
            }
        }
        sp->used[w] = 0;
    }
    sp->n = 0;
}

// The entries of one cell, in insertion order, up to its 40
IS_FN IS_NOINLINE int is_space_cell(const IsSpace* sp, int cell, int16_t* out) {
    int m = 0;
    for (int w = 0; w < IS_MAX_ENT / 32 && m < 40; w++) {
        for (uint32_t b = sp->cell[cell][w]; b != 0 && m < 40; b &= b - 1) {
            out[m++] = sp->ent[32 * w + is_ctz(b)];
        }
    }
    return m;
}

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

// CellSpace::collide(other): cells ascending (those this space has entries in), this
// space's entries then the other's
IS_FN void is_space_collide(IsGame* g, IsPairs* pr, const IsSpace* sa, const IsSpace* sb) {
    int16_t ca[40], cb[40];
    for (int w = 0; w < 5; w++) {
        for (uint32_t u = sa->used[w]; u != 0; u &= u - 1) {
            int cell = 32 * w + is_ctz(u);
            int na = is_space_cell(sa, cell, ca);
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
}

IS_FN void is_space_collide_self(IsGame* g, IsPairs* pr, const IsSpace* sp) {
    int16_t c[40];
    for (int w = 0; w < 5; w++) {
        for (uint32_t u = sp->used[w]; u != 0; u &= u - 1) {
            int n = is_space_cell(sp, 32 * w + is_ctz(u), c);
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    if (c[i] != c[j] && is_pair_new(pr, c[i], c[j], 1)) {
                        is_collide(g, &g->ent[c[i]], &g->ent[c[j]]);
                    }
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
    IsSpace *sf = &g->scratch.collide.f, *st = &g->scratch.collide.t;
    IsSpace *sn = &g->scratch.collide.n, *sp = &g->scratch.collide.p;
    IsSpace* sk = &g->scratch.collide.k;
    IsPairs* pr = &g->scratch.collide.pr;
    is_space_clear(sf);
    is_space_clear(st);
    is_space_clear(sn);
    is_space_clear(sp);
    is_space_clear(sk);
    pr->n_ord = 0;
    for (int k = 0; k < g->n_order; k++) {
        int s = g->order[k];
        IsEnt* e = &g->ent[s];
        e->ent_hit = 0;
        if (e->ent_coll == 0) {
            continue;
        }
        int t = e->type;
        if (t == 3) {
            is_space_add(sf, e, s);
        } else if (t == 2 || t == 8) {
            is_space_add(st, e, s);
        } else if (is_enemy(e) || t == 4) {
            assert(t != 406);
            is_space_add(sn, e, s);
        } else if (t == 9) {
            is_space_add(sp, e, s);
        } else if (t == 5 || t == 6) {
            is_space_add(sk, e, s);
        } else if (t != 1) {
            continue;
        }
        pr->ord[s] = pr->n_ord++;
    }
    for (int i = 0; i < (pr->n_ord * pr->n_ord + 31) / 32; i++) {
        pr->tested[i] = 0;
    }
    assert(sf->n == 0);
    is_space_collide(g, pr, sf, sp);
    is_space_collide(g, pr, sf, sn);
    is_space_collide_ent(g, pr, sf, 0);
    is_space_collide(g, pr, st, sn);
    is_space_collide_self(g, pr, sn);
    is_space_collide_ent(g, pr, sn, 0);
    is_space_collide_ent(g, pr, sp, 0);
    is_space_collide_ent(g, pr, sk, 0);
    is_space_collide_self(g, pr, sk);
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

IS_FN IsDesc* is_desc(IsGame* g, int idx);
IS_FN int is_get_target_slot(IsGame* g, int cell, int dir);
IS_FN int is_render_lights_on(const IsGame* g);
IS_FN int is_light_source(int type, int variant, uint64_t flags, float hp);
IS_FN void is_room_check_enter_door(IsGame* g);

// Room+0x2a08 the backdrop (eRoomBackdrop) of the floor, measured per (Game stage, stage
// type); only the water and rock gates below read it
IS_FN int is_backdrop_type(IsGame* g) {
    const uint8_t bd[13][3] = {{0, 0, 0}, {1, 2, 3}, {1, 2, 3}, {4, 5, 6}, {4, 5, 6},
        {7, 8, 9}, {7, 8, 9}, {10, 11, 12}, {10, 11, 12}, {13, 13, 13}, {14, 15, 16},
        {16, 17, 1}, {10, 16, 0}};
    int st = g->stage < 13 ? g->stage : 0;
    int ty = g->stage_type < 3 ? g->stage_type : 0;
    assert(bd[st][ty] != 0);
    return bd[st][ty];
}

// The stage id of a RoomConfig row (RoomConfig::Room's first field, the .stb file's)
IS_FN int is_cfg_stage(int cfg) {
    for (int s = 0; s < IS_N_ROOMCFG_STAGES; s++) {
        if (cfg >= IS_TAB(IS_ROOMCFG_RANGE)[s][0]
                && cfg < IS_TAB(IS_ROOMCFG_RANGE)[s][0] + IS_TAB(IS_ROOMCFG_RANGE)[s][1]) {
            return s;
        }
    }
    assert(0);
    return 0;
}

// Room::GetDoorGridIndex(slot, w, h, shape): the wall cell a door slot sits in
IS_FN int is_door_grid_index(int slot, int w, int h, int shape) {
    int h1 = h - 1;
    switch (shape) {
    case IS_SHAPE_LTL:   // 9
        switch (slot) {
        default: return w * 4 + 0xd;
        case 1: return w * 7 + 7;
        case 2: return w - 1 + w * 4;
        case 3: return h1 * w + 7;
        case 4: return w * 0xb;
        case 5: return 0x14;
        case 6: return w - 1 + w * 0xb;
        case 7: return h1 * w + 0x14;
        }
    case IS_SHAPE_LTR:   // 10
        switch (slot) {
        case 1: return 7;
        case 2: return w * 4 + 0xe;
        case 3: return h1 * w + 7;
        case 4: return w * 0xb;
        case 5: return w * 7 + 0x14;
        case 6: return w - 1 + w * 0xb;
        case 7: return h1 * w + 0x14;
        }
        return w * 4;
    case IS_SHAPE_LBL:   // 11
        switch (slot) {
        case 1: return 7;
        case 2: return w - 1 + w * 4;
        case 3: return w * 8 + 7;
        case 4: return w * 0xb + 0xd;
        case 5: return 0x14;
        case 6: return w - 1 + w * 0xb;
        case 7: return h1 * w + 0x14;
        }
        return w * 4;
    case IS_SHAPE_LBR:   // 12
        switch (slot) {
        case 1: return 7;
        case 2: return w - 1 + w * 4;
        case 3: return w * h1 + 7;
        case 4: return w * 0xb;
        case 5: return 0x14;
        case 6: return w * 0xb + 0xe;
        case 7: return w * 8 + 0x14;
        }
        return w * 4;
    }
    switch (slot) {
    case 1: return 7;
    case 2: return w - 1 + w * 4;
    case 3: return h1 * w + 7;
    case 4: return w * 0xb;
    case 5: return 0x14;
    case 6: return w - 1 + w * 0xb;
    case 7: return h1 * w + 0x14;
    }
    return w * 4;
}

// Room::GetLRoomTileDesc: the room's two interior rectangles (x0, y0, x1, y1) each
IS_FN void is_lroom_rects(int shape, int w, int h, int* r) {
    const int8_t t[4][8] = {{14, 1, 26, 7, 1, 8, 26, 14}, {1, 1, 13, 7, 1, 8, 26, 14},
        {1, 1, 26, 7, 14, 8, 26, 14}, {1, 1, 26, 7, 1, 8, 13, 14}};
    if (shape >= IS_SHAPE_LTL) {
        for (int i = 0; i < 8; i++) {
            r[i] = t[shape - IS_SHAPE_LTL][i];
        }
        return;
    }
    switch (shape) {
    case IS_SHAPE_IH: r[0] = 1; r[1] = 3; r[2] = 13; r[3] = 5; break;
    case IS_SHAPE_IV: r[0] = 5; r[1] = 1; r[2] = 9; r[3] = 7; break;
    case IS_SHAPE_IIH: r[0] = 1; r[1] = 3; r[2] = 26; r[3] = 5; break;
    case IS_SHAPE_IIV: r[0] = 5; r[1] = 1; r[2] = 9; r[3] = 14; break;
    default: r[0] = 1; r[1] = 1; r[2] = w - 2; r[3] = h - 2; break;
    }
    r[4] = r[0];
    r[5] = r[1];
    r[6] = r[2];
    r[7] = r[3];
}

// Room::GetRandomTileIndex(seed): a random interior cell, -1 when out of the room
IS_FN int is_room_random_tile(IsGame* g, uint32_t seed) {
    const IsRoom* r = &g->room;
    int rc[8];
    int shape = r->shape;
    is_lroom_rects(shape, r->w, r->h, rc);
    int x, y;
    IsRng rng = is_rng(seed, 3);
    if (IS_SHAPE_LTL <= shape) {
        // LRoomTileDesc::GetRandomTile: the rectangles are picked by their area
        int a1 = (rc[2] - rc[0]) * (rc[3] - rc[1]);
        int a2 = (rc[6] - rc[4]) * (rc[7] - rc[5]);
        uint32_t v = is_rng_int(&rng, (uint32_t)(a1 + a2));
        if ((int)v < a1) {
            x = is_rng_int(&rng, (uint32_t)(rc[2] - rc[0])) + rc[0];
            y = is_rng_int(&rng, (uint32_t)(rc[3] - rc[1])) + rc[1];
        } else {
            x = is_rng_int(&rng, (uint32_t)(rc[6] - rc[4])) + rc[4];
            y = is_rng_int(&rng, (uint32_t)(rc[7] - rc[5])) + rc[5];
        }
    } else {
        x = (int)is_rng_int(&rng, (uint32_t)(rc[2] - rc[0])) + rc[0];
        y = (int)is_rng_int(&rng, (uint32_t)(rc[3] - rc[1])) + rc[1];
    }
    if (x < 0 || y < 0 || x >= r->w || y >= r->h) {
        return -1;
    }
    return x + y * r->w;
}

// RoomConfig::Spawn::PickEntry(f)
IS_FN const IsRoomEntry* is_pick_entry(const IsRoomStack* sp, float f) {
    const IsRoomEntry* e = &IS_TAB(IS_ROOMCFG_ENTRY)[sp->first_entry];
    float acc = e->weight;
    int i = 0;
    while (acc <= f * sp->total) {
        i++;
        if (i >= (int)sp->n_entries) {
            return e;   // the game warns and picks the first entry
        }
        acc = acc + e[i].weight;
    }
    return &e[i];
}

// Room::ShouldSaveEntity(type, variant, spawner type, room is clear)
IS_FN int is_should_save(int type, int variant, int spawner, int cleared) {
    if ((uint32_t)(type - 4) < 3) {
        return 1;
    }
    if (type == 1000) {
        if (variant == 0x21 || variant == 0x15 || variant == 0x3f || variant == 0x44
                || variant == 0x40 || variant == 0x41 || variant == 0x45) {
            if (cleared || spawner == 0) {
                return 1;
            }
        }
        if (variant == 0x4c || variant == 0x4a || variant == 0x74 || variant == 0x27) {
            return 1;
        }
    } else {
        if (type == 0x21 || type == 0x11 || type == 0x124) {
            return 1;
        }
    }
    return spawner == 0 && type == 0x123;
}

// Entity_NPC::Redirect: the eRoomConfig stage picks a stage-appropriate variant of the
// WOTL "alternate" enemies (types 231 and 300..306); no draws
IS_FN IS_NOINLINE void is_npc_redirect(IsGame* g, IsRoomEntry* e) {
    int hard = 1;   // Game+0xa5a1e: 0xff in every traced run, so the hard branches run
    int cfg = is_desc(g, g->room_index)->data;
    int stage = cfg < 0 ? 0 : is_cfg_stage(cfg);
    if (is_unlocked(g, 0x15c)) {
        return;
    }
    switch (e->type) {
    case 0x12f:      // 303
        if (hard) {
            e->type = 0xfa;
            e->variant = 0;
        } else {
            e->type = 0x1d;
            e->variant = 1;
        }
        return;
    case 300:
        e->type = 0x1b;
        e->variant = 0;
        return;
    case 0x131:      // 305
        e->type = 0x1d;
        e->variant = 0;
        return;
    case 0xe7:       // 231
        e->variant = 0;
        return;
    case 0x12d:      // 301
        e->type = 0x20;
        e->variant = 0;
        return;
    case 0x12e:      // 302
        if (hard) {
            e->type = 0x101;
            e->variant = 0;
            return;
        }
        e->type = 0xd0;
        e->variant = 0;
        return;
    case 0x130:      // 304
        if (hard) {
            e->type = 0xf2;
            e->variant = 0;
            return;
        }
        e->type = 0xf0;
        e->variant = 0;
        return;
    case 0x132:      // 306
        break;
    default:
        return;
    }
    switch (stage) {
    case 0:
    case 2:
        e->type = hard ? 0x5e : 0x55;
        e->variant = 0;
        return;
    case 1:
    case 3:
        e->type = hard ? 0x11c : 10;
        e->variant = 0;
        return;
    case 4:
        e->type = hard ? 0x17 : 0x15;
        e->variant = 0;
        return;
    case 5:
        e->type = 0x1a;
        e->variant = hard ? 1 : 0;
        return;
    case 6:
        e->type = 0x17;
        e->variant = hard ? 1 : 0;
        return;
    case 7:
        e->type = hard ? 0xe3 : 0xd1;
        e->variant = 0;
        return;
    case 8:
        if (hard) {
            e->type = 0x18;
            e->variant = 1;
            return;
        }
        e->type = 0xe3;
        e->variant = 0;
        return;
    case 9:
        e->type = hard ? 0x115 : 0x18;
        e->variant = 0;
        return;
    case 10:
        e->type = hard ? 0x3a : 0xf;
        e->variant = 0;
        return;
    case 0xb:
        if (hard) {
            e->type = 0x27;
            e->variant = 0;
            return;
        }
        e->type = 0x3a;
        e->variant = 0;
        return;
    case 0xc:
        e->type = 0x27;
        e->variant = hard ? 1 : 0;
        return;
    case 0xd:
        e->type = 0x129;
        e->variant = 0;
        return;
    case 0xe:
        e->type = hard ? 0xfc : 0x57;
        e->variant = 0;
        return;
    case 0xf:
        e->type = hard ? 0x37 : 0x1a;
        e->variant = 2;
        return;
    case 0x10:
        e->type = hard ? 0x32 : 0x30;
        e->variant = 1;
        return;
    case 0x11:
        e->type = hard ? 0x19a : 0x10b;
        e->variant = 0;
        return;
    case 0x12: case 0x13: case 0x14: case 0x15:
    case 0x16: case 0x17: case 0x18: case 0x19:
        if ((uint32_t)(g->stage - 1) > 5) {
            e->type = 299;
            e->variant = 0;
            return;
        }
        switch (g->stage) {
        case 1: e->type = hard ? 0x11c : 10; e->variant = 0; break;
        case 2: e->type = hard ? 0x17 : 0x15; e->variant = 0; break;
        case 3: e->type = hard ? 0xe3 : 0xd1; e->variant = 0; break;
        case 4: e->type = hard ? 0x3a : 0xf; e->variant = 0; break;
        case 5: e->type = hard ? 0xfc : 0x57; e->variant = 0; break;
        case 6: e->type = 0x32; e->variant = hard ? 1 : 0; break;
        default: assert(0);
        }
        return;
    case 0x1a:
        e->type = 0x19c;
        e->variant = 0;
        return;
    default:
        assert(0);   // a stage beyond the room config pools
    }
}

// The three eChampionAchvement flag tables fix_spawn_entry reads (0x9a53e0, 0x9a5440,
// 0x9a54a0), indexed by Type - 14
IS_TABLE(uint8_t, IS_CHAMPION_A, [0x4b], {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1})
IS_TABLE(uint8_t, IS_CHAMPION_B, [0x4b], {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
IS_TABLE(uint8_t, IS_CHAMPION_C, [0x4b], {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1})

// Room::fix_spawn_entry: the champion roll and the room/stage dependent variant fixups
// (RNG(seed, 7); LuaEngine::PreRoomEntitySpawn is a no-op without mods)
IS_FN IS_NOINLINE void is_fix_spawn_entry(IsGame* g, IsRoomEntry* e, int tile, uint32_t seed) {
    IsRng r = is_rng(seed, 7);
    if (e->type == 0x578) {
        e->type = 0x21;
        e->variant = is_rng_int(&r, 0x28) == 0 ? 1 : 0;
    } else if (e->type == 0x582) {
        e->type = 0x21;
        e->variant = 1;
    }
    if (e->type == 5 && e->variant == 0x12d) {
        // the "random rune" entry becomes a card pickup with a rune from GetCard
        e->variant = 300;
        e->subtype = (uint16_t)is_item_pool_get_card(g, is_rng_next(&r), 0, 1, 1);
    }
    if (e->type == 5) {
        uint32_t u = is_rng_next(&r);
        int v = (int)e->variant | ((int)e->subtype << 16);
        int unlocked;
        if (v == 0x40028) {
            unlocked = is_unlocked(g, 0xe2);
        } else if (v == 0x7000a) {
            unlocked = is_unlocked(g, 0xe0);
        } else if (v == 0x50014) {
            unlocked = is_unlocked(g, 0xf2);
        } else if (v == 0x60014) {
            unlocked = is_unlocked(g, 0xf0);
        } else if (v == 0x4001e) {
            unlocked = is_unlocked(g, 0x14d);
            if (!unlocked) {
                e->subtype = 0;
            }
            goto after_pickup;
        } else if (v == 0x8000a) {
            unlocked = is_unlocked(g, 0x148);
            if (!unlocked) {
                e->subtype = 2;
            }
            goto after_pickup;
        } else if (v == 0xb000a) {
            unlocked = is_unlocked(g, 0x187);
            if (!unlocked) {
                e->subtype = 2;
            }
            goto after_pickup;
        } else {
            if (e->variant == 300 && e->subtype != 0 && e->subtype < IS_N_CARDS
                    && 0 <= IS_TAB(IS_CARDS)[e->subtype].achievement
                    && !is_unlocked(g, IS_TAB(IS_CARDS)[e->subtype].achievement)) {
                // a locked card is replaced by an unlocked one
                e->subtype = (uint16_t)is_item_pool_get_card(g, u, 1, 1, 0);
            }
            goto after_pickup;
        }
        if (!unlocked) {
            e->subtype = 0;
        }
        (void)u;
after_pickup:;
    }
    // the room type dependent variant fixups
    {
        IsDesc* d = is_desc(g, g->room_index);
        int cfg = d->data;
        int rtype = g->room.type;
        int s21 = g->stage + 1 - (int)((g->lev.curses & 2) == 0);
        int stage_type = g->stage_type;
        int cfg_var = cfg < 0 ? 0 : IS_TAB(IS_ROOMCFG)[cfg].variant;
        int type = e->type;
        int variant = e->variant;
        // the game's "no variant or champion rolls in that room" gate tests bit 0 of
        // RoomConfig::Room+0x40, the XML rooms' `flags` attribute: only mod rooms set it,
        // the .stb rooms carry 0 there (LoadStageBinary sets bits 2 and 3, read_room clears
        // the field), so the rolls below always run
        if (type == 9000) {
            // the trapdoor (Level::IsNextStageAvailable and the womb special case)
            assert(0);
        }
        if (type == 5 || type == 6 || (uint32_t)(type - 1) < 999) {
            if (type == 5) {
                if (rtype == IS_RT_ARCADE) {
                    assert(0);   // greed mode's arcade pickup
                }
                if (rtype == 10 && variant == 0x32) {
                    variant = 0x168;
                }
            } else if (type == 6) {
                if (cfg_var == 3 && rtype == IS_RT_ARCADE) {
                    variant = 3;
                }
            }
            e->variant = (uint16_t)variant;
            is_npc_redirect(g, e);
            type = e->type;
            variant = e->variant;
        }
        // the champion variants: the stage-type gates (iVar21 in the game's terms)
        {
            int bVar23 = 0, bVar2 = 0, bVar3 = 0, bVar4 = 0;
            assert(g->difficulty < 2);   // greed mode's alternate gates
            if (stage_type == 2) {
                bVar4 = 1;
                bVar23 = (uint32_t)(s21 - 1) < 2;
                bVar2 = (uint32_t)(s21 - 3) < 2;
                bVar3 = (uint32_t)(s21 - 5) < 2;
                if ((uint32_t)(s21 - 7) >= 2) {
                    bVar4 = 0;
                }
            }
            int unlocked = is_unlocked(g, 0x15c);
            int go_c288 = 0;
            if (type == 0x27) {
                if (variant != 2 && bVar4) {
                    if (is_rng_int(&r, 2) == 0) {
                        go_c288 = 1;
                        variant = 3;
                    }
                }
            } else if (type < 0x28) {
                if (type == 0x19) {
                    if (bVar2 && is_rng_int(&r, 2) == 0) {
                        go_c288 = 1;
                        variant = 2;
                    }
                } else if (type == 0x15 || type == 0x17 || type == 0x1f) {
                    if (bVar2) {
                        if (is_rng_int(&r, 2) == 0) {
                            type = 0x17;
                            variant = 1;
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        } else {
                            variant = e->variant;
                            type = e->type;
                        }
                    }
                } else if (type == 0x18) {
                    if (bVar3 && is_rng_int(&r, 2) == 0) {
                        go_c288 = 1;
                        variant = 2;
                    }
                } else if (type == 0x1b) {
                    if (is_rng_int(&r, 5) == 0) {
                        type = 300;
                        variant = 0;
                        if (unlocked) {
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                } else if (type == 0x1d) {
                    int hit = 0;
                    if (bVar23) {
                        if (is_rng_int(&r, 5) < 3) {
                            type = 0x36;
                            variant = 0;
                            hit = 1;
                        }
                    }
                    if (!hit && is_rng_int(&r, 5) == 0) {
                        type = 0x131;
                        variant = 0;
                        if (unlocked) {
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                } else if (type == 0x20) {
                    if (is_rng_int(&r, 5) == 0) {
                        type = 0x12d;
                        variant = 0;
                        if (unlocked) {
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                } else if (type == 0x23) {
                    if (is_rng_int(&r, 5) == 0) {
                        go_c288 = 1;
                        variant = 2;
                    }
                } else if (type == 0x56) {
                    if (rtype != IS_RT_SHOP) {
                        if (is_rng_int(&r, 5) == 0) {
                            type = 0x12f;
                            variant = 0;
                            if (unlocked) {
                                e->type = (uint16_t)type;
                                e->variant = 0;
                                go_c288 = 1;
                            }
                        }
                    }
                } else if (type == 0x28 || type == 0x3a) {
                    if (bVar4 && is_rng_int(&r, 2) == 0) {
                        go_c288 = 1;
                        variant = 1;
                    }
                } else if (type == 0xdc || type == 0xd4) {
                    if (bVar3 && is_rng_int(&r, 2) == 0) {
                        go_c288 = 1;
                        variant = 1;
                    }
                } else if (type == 0xd0) {
                    if (unlocked && variant == 1) {
                        if (is_rng_int(&r, 10) == 0) {
                            type = 0x12e;
                            variant = 0;
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                    if (!go_c288 && bVar23 && is_rng_int(&r, 5) < 3) {
                        go_c288 = 1;
                        variant = 2;
                    }
                } else if (type == 0xe2) {
                    if (bVar23) {
                        if (is_rng_int(&r, 5) < 2) {
                            go_c288 = 1;
                            variant = 2;
                        }
                    }
                } else if (type == 0xe7) {
                    if (is_rng_int(&r, 5) == 0 && unlocked) {
                        assert(0);   // the "off-grid room neighbour" variant roll
                    }
                } else if (type > 0xef && type < 0xf3) {
                    if (is_rng_int(&r, 5) == 0) {
                        type = 0x130;
                        variant = 0;
                        if (unlocked) {
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                } else if (type == 0xfa) {
                    if (is_rng_int(&r, 5) == 0) {
                        type = 0x12f;
                        variant = 0;
                        if (unlocked) {
                            e->type = (uint16_t)type;
                            e->variant = 0;
                            go_c288 = 1;
                        }
                    }
                } else if (type == 0x12e) {
                    if (g->lin.challenge_id == 7 || g->challenge == 0x20) {
                        variant = is_rng_int(&r, 5) == 0 ? 10 : variant;
                        if (variant == 10) {
                            go_c288 = 1;
                        }
                    }
                }
            }
            if (!go_c288) {
                variant = e->variant;
            }
            // champion kinds: the three per-type flags and the size roll
            {
                int cA = 0, cB = 0, cC = 0;
                if (variant == 0 && (uint32_t)(type - 0xe) < 0x4b) {
                    cA = IS_TAB(IS_CHAMPION_A)[type - 0xe];
                    cB = IS_TAB(IS_CHAMPION_B)[type - 0xe];
                    cC = IS_TAB(IS_CHAMPION_C)[type - 0xe];
                }
                if (type == 0x1e || (0xe < type && (type < 0x11 || type == 0x1a))
                        || type == 0x37 || type == 0x58 || type == 0x27) {
                    if (is_rng_int(&r, 100) == 0) {
                        e->variant = 2;
                    }
                }
                if (go_c288) {
                    e->variant = (uint16_t)variant;
                    return;
                }
                int roll2;
                if (cA) {
                    roll2 = cB != 0;
                    if (!cB && is_rng_int(&r, 0x15) != 0) {
                        roll2 = 1;
                    }
                } else {
                    roll2 = cB != 0;
                    if (!cB && !cC) {
                        return;
                    }
                    if (!cB && is_rng_int(&r, 0x15) != 0) {
                        roll2 = 1;
                    }
                }
                if (roll2) {
                    if ((cC || is_rng_int(&r, 0x19) != 0) && is_rng_int(&r, 100) != 0) {
                        return;
                    }
                }
                e->variant = 1;
            }
        }
    }
}

// Room::spawn_entity(tile, entry, seed): the weighted layout entry at a cell, a grid
// entity for the layout types above 999
IS_FN IS_NOINLINE int is_spawn_entity(IsGame* g, int tile, IsRoomEntry entry, uint32_t seed) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    IsRng rng = is_rng(seed, 0x23);
    is_fix_spawn_entry(g, &entry, tile, seed);
    int type = entry.type, variant = entry.variant;
    int cfg = d->data >= 0 ? d->data : -1;
    if (type > 999 || type == 0) {
        int gt = 0, gv = variant, vd = 0;
        if (r->grid[tile].type != IS_GRID_NULL) {
            return 0;
        }
        // RoomConfig::Room+0x40 flags are zero in the loaded binary rooms, not the
        // unrelated AllowedDoors bitmask at +0x28.
        int not_shop = 1;
        switch (type) {
        case 0: gt = IS_GRID_DECORATION; break;
        case 1000:
            gt = IS_GRID_ROCK;
            if (not_shop) {
                int v = (int)is_rng_int(&rng, 0x3e9);
                if (r->random_tile == tile) {
                    int z = (int)is_rng_int(&rng, 0x14);
                    if (z == 0 && is_unlocked(g, 0x143)) {
                        gt = IS_GRID_ROCK_SS;
                        break;
                    }
                    gt = IS_GRID_ROCKT;
                } else if (v < 10) {
                    gt = IS_GRID_ROCK_BOMB;
                } else if (v < 16) {
                    gt = IS_GRID_ROCK_ALT;
                }
            }
            break;
        case 1001: gt = IS_GRID_ROCK_BOMB; break;
        case 1002: gt = IS_GRID_ROCK_ALT; break;
        case 1300: gt = IS_GRID_TNT; break;
        case 1410: gt = IS_GRID_FIREPLACE; gv = 1; break;
        case 1490: case 1494: case 1495: case 1496: case 1497: case 1498: case 1500: {
            // the poop types: 1500 rolls a variant (0/2/3/4), the preset types keep theirs
            // and only variant 2 rerolls; the Petrified Poop trinket (0x5b) makes it 5
            gt = IS_GRID_POOP;
            gv = type == 1490 ? 1 : type == 1494 ? 4 : type == 1495 ? 2 : type == 1496 ? 3
                : type == 1497 ? 5 : type == 1498 ? 6 : 0;
            if (not_shop) {
                if (gv == 2 || (gv == 0 && is_rng_int(&rng, 0x28) == 0)) {
                    uint32_t u = is_rng_int(&rng, 0x28);
                    gv = u <= 2 ? 2 : u <= 7 ? 3 : 4;
                }
                if (is_has_trinket(g, &g->player, 0x5b)) {
                    IsRng tr = is_rng(rng.seed, 0xd);
                    if (is_rng_int(&tr, 100) < 0x21) {
                        gv = 5;
                    }
                }
                d->poop_count++;
            }
            break;
        }
        case 1900: gt = IS_GRID_ROCKB; break;
        case 1930: gt = IS_GRID_SPIKES; break;
        case 1931: gt = IS_GRID_SPIKES_ONOFF; break;
        case 1940: gt = IS_GRID_SPIDERWEB; break;
        case 3000: gt = IS_GRID_PIT; d->pits_count++; break;
        case 4000: gt = IS_GRID_LOCK; break;
        case 4500: gt = IS_GRID_PRESSURE_PLATE; break;
        case 5000: gt = IS_GRID_STATUE; assert(0); break;
        case 5001: gt = IS_GRID_STATUE; gv = 1; assert(0); break;
        case 9000: gt = IS_GRID_TRAPDOOR; assert(0); break;
        case 9100: gt = IS_GRID_STAIRS; assert(0); break;
        case 10000: gt = IS_GRID_GRAVITY; assert(0); break;
        default: assert(0);   // another layout type
        }
        if (gt == 0) {
            return 0;
        }
        is_grid_create(g, tile, gt);      // CreateGridEntity: the two seed draws
        r->grid[tile].variant = gv;
        r->grid[tile].vardata = vd;
        is_grid_init(g, tile, seed);      // GridEntity::Init(seed): InitSubclass, counters
        return 1;
    }
    // a normal entity: Game::Spawn at the cell's centre with the RNG's next draw
    if (tile < IS_GRID_MAX && r->grid[tile].type != IS_GRID_NULL) {
        is_grid_destroy(g, tile, 0);
        r->destroy_pending[tile] = 0;
        memset(&r->grid[tile], 0, sizeof(IsGrid));
    }
    V2 pos = is_grid_pos(r, tile);
    uint32_t eseed = is_rng_next(&rng);
    int s = is_spawn(g, type, variant, entry.subtype, pos, v2(0, 0), -1, eseed);
    if (s < 0) {
        return 0;
    }
    if (g->ent[s].type == 5) {
        g->ent[s].u.pickup.wait = 0;
    }
    if (is_should_save(g->ent[s].type, g->ent[s].variant, 0, 0)) {
        if (tile >= 0 && tile < IS_GRID_MAX) {
            d->saved_tile[tile] = 1;
        }
    }
    if (r->type == IS_RT_ISAACS || (r->type == IS_RT_TREASURE
            && (cfg >= 0 && IS_TAB(IS_ROOMCFG)[cfg].variant == 100))) {
        // the "Isaac's room" pedestal marker
        if (g->ent[s].type == 5 && g->ent[s].variant == 100) {
            g->ent[s].u.pickup.options = 1;
        }
    }
    return 1;
}

// The descriptor's saved cell i (Room::SaveState's +0x70 array); the pool entry is taken
// when the room is first left, since only that room's own w*h cells are ever read back
IS_FN uint8_t* is_desc_grid_state(IsGame* g, IsDesc* d, int i) {
    assert(d->grid_off >= 0 && i >= 0 && i < d->grid_cells);
    return g->lev.grid_state[d->grid_off + i];
}

// Room::restore_entity_from_state: a saved GridEntity::Desc back into its cell
IS_FN void is_room_restore_entity(IsGame* g, int i, const uint8_t* st) {
    int type = (int)(st[0] | st[1] << 8 | st[2] << 16 | (uint32_t)st[3] << 24);
    if (type == 0) {
        return;
    }
    is_grid_create(g, i, type);
    IsGrid* e = &g->room.grid[i];
    e->variant = (int16_t)(st[4] | st[5] << 8);
    e->state = (int16_t)(st[8] | st[9] << 8);
    e->spawn_count = (int16_t)(st[10] | st[11] << 8);
    e->init_seed = (uint32_t)st[12] | (uint32_t)st[13] << 8 | (uint32_t)st[14] << 16
        | (uint32_t)st[15] << 24;
    e->vardata = (int16_t)(st[16] | st[17] << 8);
    e->initialized = 0;
    e->spawn_seed = (uint32_t)st[28] | (uint32_t)st[29] << 8 | (uint32_t)st[30] << 16
        | (uint32_t)st[31] << 24;
    // GridEntity::Init(Desc const&): coll = 0, InitSubclass, SpawnCount++, initialised
    e->coll = 0;
    is_grid_init_subclass(g, i);
    e->spawn_count++;
    e->initialized = 1;
    e->created_frame = g->frame;
}

// GridEntity::Desc: the 32 bytes a cell's saved state holds (type, variant, state, spawn
// count, InitSeed, VarData, initialised, SpawnSeed)
IS_FN void is_grid_state_write(uint8_t* st, const IsGrid* e) {
    memset(st, 0, 0x20);
    st[0] = (uint8_t)(e->type & 0xff);
    st[1] = (uint8_t)((uint32_t)e->type >> 8);
    st[2] = (uint8_t)((uint32_t)e->type >> 16);
    st[3] = (uint8_t)((uint32_t)e->type >> 24);
    st[4] = (uint8_t)(e->variant & 0xff);
    st[5] = (uint8_t)((uint32_t)e->variant >> 8);
    st[8] = (uint8_t)(e->state & 0xff);
    st[9] = (uint8_t)((uint32_t)e->state >> 8);
    st[10] = (uint8_t)(e->spawn_count & 0xff);
    st[11] = (uint8_t)((uint32_t)e->spawn_count >> 8);
    for (int k = 0; k < 4; k++) {
        st[12 + k] = (uint8_t)(e->init_seed >> (8 * k));
        st[16 + k] = (uint8_t)((uint32_t)e->vardata >> (8 * k));
        st[28 + k] = (uint8_t)(e->spawn_seed >> (8 * k));
    }
    st[24] = e->initialized;   // +0x18 the "initialized" byte of the entity's +0x20
}

// Room::RestoreState: the entities a cleared room keeps spawn again
IS_FN void is_room_restore_state(IsGame* g) {
    IsDesc* d = is_desc(g, g->room_index);
    for (int k = 0; k < d->n_saved; k++) {
        IsSavedEnt* s = &d->saved[k];
        V2 pos = v2(s->px, s->py);
        int sl = is_spawn(g, s->type, s->variant, s->subtype, pos, v2(0, 0), -1,
            s->init_seed);
        if (sl < 0) {
            continue;
        }
        IsEnt* e = &g->ent[sl];
        e->drop_rng = is_rng(s->drop_seed, 0x1e);
        if (s->type == 5) {
            e->u.pickup.charge = s->charge;
            is_pickup_set_price(g, e, s->price);
            e->u.pickup.auto_update_price = (uint8_t)(s->f54 == 1);
            e->u.pickup.shop_item_id = s->shop_item;
            e->u.pickup.touched = s->touched;
            e->u.pickup.options = s->options;
            e->spawner_type = s->spawner_type;
            e->spawner_variant = s->spawner_variant;
            e->u.pickup.timeout = s->timeout;
            if (s->variant == 100 && s->price == 0) {
                assert(0);   // the "Alternates" overlay frame (a variant-100 pedestal)
            }
        } else if (s->type == 6) {
            assert(0);   // slots
        } else if (s->type == 1000) {
            if (s->variant == 0x15 || s->variant == 0x21 || s->variant == 0x3f
                    || s->variant == 0x40 || s->variant == 0x41 || s->variant == 0x45) {
                float x = is_random(&g->mt);
                float y = is_random(&g->mt);
                e->pos = v2(y * (g->room.right - g->room.left) + g->room.left,
                    x * (g->room.bottom - g->room.top) + g->room.top);
            } else if (s->variant == 0x44) {
                is_hook(g, 'U', 0);   // the effect's immediate Update
            } else if (s->variant == 0x74) {
                assert(0);
            }
        } else if (s->type == 0x21 || s->type == 0x124) {
            e->hp = (float)(uint32_t)s->f0c;
        } else if (s->type == 4) {
            assert(0);   // bombs
        }
    }
    d->n_saved = 0;
}

// Room::SaveState: the per-cell grid state, the entities that outlive the room, and the
// clear award when the room was cleared as the player left
IS_FN void is_room_save_state(IsGame* g) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    if (g->room_index == -3) {
        return;
    }
    if ((uint32_t)(r->clear_countdown - 1) < 8 && !(d->flags & 1)) {
        int n = d->clear_count;
        r->clear_countdown = 0;
        d->flags |= 1;
        d->clear_count = n + 1;
        // ScoreSheet::AddClearedRoom, the clear award and the devil/boss-rush doors
        assert(0);
    }
    d->n_saved = 0;
    if (d->grid_off < 0) {
        // the room's cells are saved the first time it is left: everything the restore
        // loop of Room::Init reads back
        d->grid_cells = r->w * r->h;
        d->grid_off = g->lev.grid_used;
        g->lev.grid_used += d->grid_cells;
        assert(g->lev.grid_used <= (int)(sizeof(g->lev.grid_state)
            / sizeof(g->lev.grid_state[0])));
    }
    for (int i = 0; i < r->w * r->h && i < IS_GRID_MAX; i++) {
        if (r->grid[i].type != IS_GRID_NULL) {
            is_grid_state_write(is_desc_grid_state(g, d, i), &r->grid[i]);
        } else {
            is_mt_u32(&g->mt);
            is_mt_u32(&g->mt);
            memset(is_desc_grid_state(g, d, i), 0, 0x20);
        }
    }
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (e->dead) {
            continue;
        }
        if (!is_should_save(e->type, e->variant, e->spawner_type, d->flags & 1)) {
            continue;
        }
        assert(d->n_saved < (int)(sizeof(d->saved) / sizeof(d->saved[0])));
        IsSavedEnt* s = &d->saved[d->n_saved++];
        memset(s, 0, sizeof(*s));
        s->type = e->type;
        s->variant = e->variant;
        s->subtype = e->subtype;
        s->px = e->pos.x;
        s->py = e->pos.y;
        s->init_seed = e->init_seed;
        s->drop_seed = e->drop_rng.seed;
        s->spawner_type = e->spawner_type;
        s->spawner_variant = e->spawner_variant;
        s->f54 = 1;
        if (e->type == 5) {
            if (e->variant == 100 && e->u.pickup.shop_item_id < 0) {
                continue;
            }
            s->charge = e->u.pickup.charge;
            s->price = e->u.pickup.price;
            s->f54 = e->u.pickup.auto_update_price;
            s->shop_item = e->u.pickup.shop_item_id;
            s->touched = e->u.pickup.touched;
            s->options = e->u.pickup.options;
            s->timeout = e->u.pickup.timeout;
        }
    }
}

// Room::make_door(slot): CreateGridEntity(DOOR) in the slot's wall cell, then its Init
IS_FN int is_room_make_door(IsGame* g, int slot) {
    IsRoom* r = &g->room;
    if (r->door_cell[slot] >= 0 && r->grid[r->door_cell[slot]].type == IS_GRID_DOOR) {
        return 0;
    }
    int i = r->door_cell[slot];
    assert(i >= 0);
    is_grid_create(g, i, IS_GRID_DOOR);
    r->grid[i].variant = 0;
    r->grid[i].state = 0;
    uint32_t seed = is_mt_u32(&g->mt);
    is_grid_init(g, i, seed);
    r->door[slot].direction = slot % 4;  // SetDirection (the sprite rotation is visual)
    r->door_cell[slot] = (int16_t)i;
    return 1;
}

// Room::make_wall(x, y): a wall cell where the room has none
IS_FN int is_room_make_wall(IsGame* g, int x, int y) {
    IsRoom* r = &g->room;
    int i = r->w * y + x;
    if (i < 0 || i >= r->w * r->h) {
        return 0;
    }
    if (r->grid[i].type != IS_GRID_NULL) {
        return 0;
    }
    assert(r->type != 0x10);   // the sacrifice room's special walls
    is_grid_create(g, i, IS_GRID_WALL);
    uint32_t seed = is_mt_u32(&g->mt);
    is_grid_init(g, i, seed);
    return 1;
}

// Room::make_walls: the ring of walls, which for the L and I shapes follows the shape
IS_FN IS_NOINLINE void is_room_make_walls(IsGame* g) {
    IsRoom* r = &g->room;
    int w = r->w, h = r->h, shape = r->shape;
    if (shape == IS_SHAPE_LBL) {          // 11
        for (int x = 0; x < w;) {
            is_room_make_wall(g, x, 0);
            if (x < 0xd) {
                is_room_make_wall(g, x, 8);
                x++;
                if (x >= w) {
                    break;
                }
                continue;
            }
            is_room_make_wall(g, x, h - 1);
            x++;
        }
        for (int y = 0; y < h - 1; y++) {
            if (y < 8) {
                is_room_make_wall(g, 0, y);
            } else {
                is_room_make_wall(g, 0xd, y);
            }
            is_room_make_wall(g, w - 1, y);
        }
    } else if (shape == IS_SHAPE_LBR) {   // 12
        for (int x = 0; x < w;) {
            is_room_make_wall(g, x, 0);
            if (x < 0xf) {
                is_room_make_wall(g, x, h - 1);
                x++;
                continue;
            }
            is_room_make_wall(g, x, 8);
            x++;
        }
        for (int y = 0; y < h - 1; y++) {
            is_room_make_wall(g, 0, y);
            if (y < 8) {
                is_room_make_wall(g, w - 1, y);
            } else {
                is_room_make_wall(g, 0xe, y);
            }
        }
    } else if (shape == IS_SHAPE_LTL) {   // 9
        for (int x = 0; x < w; x++) {
            if (x < 0xe) {
                is_room_make_wall(g, x, 7);
            } else {
                is_room_make_wall(g, x, 0);
            }
            is_room_make_wall(g, x, h - 1);
        }
        for (int y = 0; y < h - 1; y++) {
            if (y < 8) {
                is_room_make_wall(g, 0xd, y);
            } else {
                is_room_make_wall(g, 0, y);
            }
            is_room_make_wall(g, w - 1, y);
        }
    } else if (shape == IS_SHAPE_LTR) {   // 10
        for (int x = 0; x < w; x++) {
            if (x < 0xf) {
                is_room_make_wall(g, x, 0);
            } else {
                is_room_make_wall(g, x, 7);
            }
            is_room_make_wall(g, x, h - 1);
        }
        for (int y = 0; y < h - 1; y++) {
            is_room_make_wall(g, 0, y);
            if (y < 8) {
                is_room_make_wall(g, 0xe, y);
            } else {
                is_room_make_wall(g, w - 1, y);
            }
        }
    } else if (shape == IS_SHAPE_IH || shape == IS_SHAPE_IV || shape == IS_SHAPE_IIV
            || shape == IS_SHAPE_IIH) {
        int rc[8];
        is_lroom_rects(shape, w, h, rc);
        for (int x = rc[0] - 1; x <= rc[2]; x++) {
            is_room_make_wall(g, x, rc[1] - 1);
            is_room_make_wall(g, x, rc[3] + 1);
        }
        for (int y = rc[1] - 1; y <= rc[3]; y++) {
            is_room_make_wall(g, rc[0] - 1, y);
            is_room_make_wall(g, rc[2] + 1, y);
        }
    } else {
        for (int x = 0; x < w; x++) {
            is_room_make_wall(g, x, 0);
            is_room_make_wall(g, x, h - 1);
        }
        for (int y = 0; y < h - 1; y++) {
            is_room_make_wall(g, 0, y);
            is_room_make_wall(g, w - 1, y);
        }
    }
}

// The Room object's reset at the top of Room::Init
IS_FN void is_room_reset(IsGame* g) {
    IsRoom* r = &g->room;
    // Room::Init preserves the shockwave parameters and ambient sound volumes.
    V2 pos[2] = {r->shockwave_pos[0], r->shockwave_pos[1]};
    float sfx[2] = {r->amb_sfx[0], r->amb_sfx[1]};
    float value[2] = {r->ambient_value[0], r->ambient_value[1]};
    float strength[2] = {r->shockwave_strength[0], r->shockwave_strength[1]};
    float delta[2] = {r->ambient_delta[0], r->ambient_delta[1]};
    int duration[2] = {r->ambient_duration[0], r->ambient_duration[1]};
    memset(r, 0, sizeof(*r));
    for (int i = 0; i < 2; i++) {
        r->amb_sfx[i] = sfx[i];
        r->shockwave_pos[i] = pos[i];
        r->ambient_value[i] = value[i];
        r->shockwave_strength[i] = strength[i];
        r->ambient_delta[i] = delta[i];
        r->ambient_duration[i] = duration[i];
    }
    r->random_tile = -1;
    g->n_order = 0;
    // the room's update list is emptied and the player is put back first without taking a
    // spawn index (its Index stays what it was; the room's entities count from 0)
    g->order[g->n_order++] = 0;
    g->n_effect = 0;
    g->room_enemies = g->room_enemies_new = 0;
    g->next_index = 0;
    g->room_loaded = 1;
}

// Room::TrySpawnMegaSatanRoomDoor: the start room's door to the Mega Satan room (stage 11
// with the unlock behind it; the daily/challenge gates pick the layout)
IS_FN void is_room_try_mega_satan_door(IsGame* g) {
    int chall = g->challenge, daily = g->lin.daily, b;
    if (g->lin.daily_layout == 0 || chall == 0) {
        b = g->lin.d_c9 != 0 && daily != 0;
        if (g->room_index != g->lev.start_room) {
            return;
        }
    } else if (g->room_index != g->lev.start_room) {
        return;
    }
    if (g->stage != 11 || !is_unlocked(g, 0x9b) || !((chall == 0 && daily == 0) || b)) {
        return;
    }
    if (g->room.door_cell[1] >= 0 && g->room.grid[g->room.door_cell[1]].type == IS_GRID_DOOR) {
        return;                     // "no space for Mega Satan door"
    }
    is_room_make_door(g, 1);
    int i = g->room.door_cell[1];
    g->room.door[1].target_index = -7;
    is_door_set_room_types(g, i, g->room.type, 5);
}

// Room::Init's dungeon rock (Room+0xe94): RNG(Level::placement_seed, 0x23) picks a room by
// grid index (the shop, boss, miniboss and null descriptors are rejected), and when it is
// this room up to ten Random(w*h) draws look for a cell that holds a non-wall grid entity
IS_FN void is_room_dungeon_rock(IsGame* g) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    r->dungeon_rock = -1;
    IsRng pr = is_rng(g->lev.placement_seed, 0x23);
    int picked = 0;
    for (int k = 0;; k++) {
        uint32_t v = is_rng_int(&pr, (uint32_t)g->lev.n_room);
        int ct = g->lev.desc[v].data < 0 ? -1 : IS_TAB(IS_ROOMCFG)[g->lev.desc[v].data].type;
        picked = (int)v;
        if (g->lev.desc[v].data < 0 || (ct != IS_RT_CHALLENGE && ct != IS_RT_BOSS
                && ct != IS_RT_MINIBOSS)) {
            if (!(v >> 31)) {
                break;
            }
        } else {
            picked = -1;
        }
        if (k + 1 >= 3) {
            break;
        }
    }
    if (d->grid_index != picked) {
        return;
    }
    for (int k = 0; k < 10; k++) {
        if (0 <= r->dungeon_rock) {
            break;
        }
        uint32_t v = is_rng_int(&pr, (uint32_t)(r->w * r->h));
        r->dungeon_rock = (int)v;
        if (0x1bf < v || r->grid[v].type == IS_GRID_NULL || r->grid[v].type == IS_GRID_WALL) {
            r->dungeon_rock = -1;
        }
    }
}

// Room::RemoveDoor(slot): the door's grid entity is destroyed and its cell becomes a wall
IS_FN void is_room_remove_door(IsGame* g, int slot) {
    IsRoom* r = &g->room;
    int i = r->door_cell[slot];
    if (i < 0 || r->grid[i].type != IS_GRID_DOOR) {
        return;
    }
    is_grid_create(g, i, IS_GRID_WALL);
    uint32_t seed = is_mt_u32(&g->mt);
    is_grid_init(g, i, seed);
}

// Room::Init's no-door rooms: all eight slots lose their doors
IS_FN void is_room_remove_doors(IsGame* g) {
    for (int slot = 0; slot < 8; slot++) {
        is_room_remove_door(g, slot);
    }
}

// Room::Init's decoration position (not GetRandomPosition: no margin, and the first draw
// scales Y, the second X)
IS_FN V2 is_room_deco_position(IsGame* g) {
    const IsRoom* r = &g->room;
    float ry = is_random(&g->mt);
    float rx = is_random(&g->mt);
    return v2(rx * (r->right - r->left) + r->left, (r->bottom - r->top) * ry + r->top);
}

// A cosmetic effect at a random point of the room's bounds (the two Random() draws and the
// spawn seed; the position only moves the sprite). The ambient dust (0x15) and flies (0x21)
// are gameplay effects: they are real entities and the game updates them at once
IS_FN void is_room_effect_at_random(IsGame* g, int variant) {
    V2 p = is_room_deco_position(g);
    uint32_t seed = is_mt_u32(&g->mt);
    if (variant == 0x15 || variant == 0x21) {
        int s = is_spawn(g, 1000, variant, 0, p, v2(0, 0), -1, seed);
        is_effect_update(g, s);
        is_hook(g, 'E', s);
        return;
    }
    is_cosmetic_effect(g, variant);
    is_hook(g, 'U', variant);
}

// Entity_Player::GetCollectibleCount: the sum of the held counts
IS_FN int is_collectible_count(const IsPlayer* p) {
    int n = 0;
    for (int i = 0; i < IS_MAX_COLLECTIBLE; i++) {
        n += p->n_collectible[i];
    }
    return n;
}

// Room::Init's first-visit block (Room+1): the room type's own effect, then the decoration
// dust, flies and poofs the DecorationSeed-gated Random(2) turns on
IS_FN IS_NOINLINE void is_room_first_visit_spawns(IsGame* g, const IsRoomCfg* cfg) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    if (d->visited != 0) {
        return;
    }
    int type = cfg->type;
    if (type == IS_RT_BOSS) {
        is_sound(g, 0xbe, 2);
    } else if (type == IS_RT_ARCADE) {
        // PersistentGameData::IncreaseEventCounter(9, 1): nothing the sim reads
    } else if (type == IS_RT_ISAACS || type == IS_RT_BARREN) {
        is_room_effect_at_random(g, 0x4a);
    } else if (type == IS_RT_DICE) {
        IsRng pr = is_rng(d->deco_seed, 0x23);
        is_mt_u32(&g->mt);
        (void)is_rng_int(&pr, 6);   // the poof's spawner variant
        is_cosmetic_effect(g, 0x4c);
        is_hook(g, 'U', 0x4c);
    }
    IsRng dr = is_rng(d->spawn_seed, 0x23);
    int q = (int)is_rng_int(&dr, 2);
    if (!(q == 0 || g->stage == 9) || r->music_id == 0x37 || r->type == IS_RT_DUNGEON) {
        return;
    }
    // the two "more decoration" items (0x94, 0xea) raise the counts and the poof range
    int base = 0xf, nmax = 1, second = 0;
    if (is_has_collectible(&g->player, 0x94) || is_has_collectible(&g->player, 0xea)) {
        base = 0x1e;
        nmax = 2;
        second = 1;
    }
    int per = (d->grid_index == g->lev.start_room) + 1;
    int a = (int)is_rng_int(&dr, (uint32_t)base);
    int dust = (int)is_rng_int(&dr, (uint32_t)(a + 1));
    int b = (int)is_rng_int(&dr, (uint32_t)(nmax * 10));
    int flies = (int)is_rng_int(&dr, (uint32_t)(b + 1));
    int c = (int)is_rng_int(&dr, (uint32_t)(nmax * 10));
    int poofs = (int)is_rng_int(&dr, (uint32_t)(c + 1));
    int e = (int)is_rng_int(&dr, (uint32_t)(second * 10 + 0x14));
    int f = (int)is_rng_int(&dr, (uint32_t)(e + 1));
    (void)is_rng_int(&dr, (uint32_t)(f + 1));
    int n_poof = IS_TAB(IS_BACKDROP_WALLS)[r->backdrop] != 0 ? poofs / per : 0;
    int n_flies = flies / per;
    if (g->stage == 9 && n_flies < 5) {
        n_flies = 5;
    }
    for (int k = 0; k < dust / per; k++) {
        is_room_effect_at_random(g, 0x15);
    }
    for (int k = 0; k < n_flies; k++) {
        is_room_effect_at_random(g, 0x21);
    }
    for (int k = 0; k < n_poof; k++) {
        is_mt_u32(&g->mt);
        is_cosmetic_effect(g, 0x44);
        is_hook(g, 'U', 0x44);
    }
    // the stage specific crowds: the Womb's and the later floors' spawners
    int st = g->stage, ty = g->stage_type;
    if (st == 3 || st == 7 || st == 8 || st == 9) {
        int g1 = (int)is_rng_int(&dr, (uint32_t)base);
        int g2 = (int)is_rng_int(&dr, (uint32_t)(g1 + 1));
        int n = g2 / per;
        if (st == 9 && n < 5) {
            n = 5;
        }
        for (int k = 0; k < n; k++) {
            is_random(&g->mt);   // the position's two draws
            is_random(&g->mt);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x3f);
            is_hook(g, 'U', 0x3f);
        }
    }
    if (st == 10 && ty == 0) {
        int g1 = (int)is_rng_int(&dr, (uint32_t)base);
        int g2 = (int)is_rng_int(&dr, (uint32_t)(g1 + 1));
        for (int k = 0; k < g2 / per; k++) {
            is_random(&g->mt);
            is_random(&g->mt);
            is_mt_u32(&g->mt);
            is_cosmetic_effect(g, 0x3f);
            is_hook(g, 'U', 0x3f);
        }
    }
    int dark = 0;
    if (st == 3 || st == 5 || st == 6) {
        int g1 = (int)is_rng_int(&dr, (uint32_t)base);
        int g2 = (int)is_rng_int(&dr, (uint32_t)(g1 + 1));
        for (int k = 0; k < g2 / per; k++) {
            is_room_effect_at_random(g, 0x40);
        }
        dark = st == 11;
    } else if (st == 11 && ty == 0) {
        dark = 1;
    }
    if (!dark && !(cfg->type == IS_RT_SECRET || (g->curses & 1))) {
        return;
    }
    int h1 = (int)is_rng_int(&dr, (uint32_t)(second * 0x14 + 0x32));
    int h2 = (int)is_rng_int(&dr, (uint32_t)(h1 + 1));
    for (int k = 0; k < h2 / per; k++) {
        is_room_effect_at_random(g, 0x41);
    }
}

// Room::Init's boss room music ids (Room+0x24b0, +0x24b4): the layout's heaviest entry per
// spawn stack, and its EntityConfig bossID when nonzero
IS_FN void is_room_boss_ids(IsGame* g) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, g->room_index);
    const IsRoomLayout* lay = &IS_TAB(IS_ROOMCFG_ROOM)[d->data];
    r->music_id = r->music_id2 = 0;
    if (r->type != IS_RT_BOSS) {
        return;
    }
    for (int k = (int)lay->n_spawn - 1; k >= 0; k--) {
        const IsRoomStack* sp = &IS_TAB(IS_ROOMCFG_STACK)[lay->first_spawn + k];
        // a stack without entries reads the table slot before its first (the game's -0xc)
        const IsRoomEntry* en = &IS_TAB(IS_ROOMCFG_ENTRY)[sp->first_entry
            - (sp->n_entries == 0)];
        int best = -1;
        float w = 0.0f;
        for (int i = 0; i < sp->n_entries; i++) {
            if (w < en[i].weight) {
                w = en[i].weight;
                best = i;
            }
        }
        int c = best < 0 ? -1 : is_config(en[best].type, en[best].variant, en[best].subtype);
        int id = c < 0 ? 0 : IS_TAB(IS_CONFIGS)[c].boss_id;
        if (id != 0) {
            if (r->music_id == 0) {
                r->music_id = id;
            } else if (id != r->music_id) {
                r->music_id2 = id;
            }
        }
    }
}

// Room::LoadBackdropGraphics -> FXLayers::Init (fxlayers.xml): one Random() per fxRay node
// (the sixteen of the stock file, in every rayGroup: the group's `stages` attribute only
// picks which one renders) and one Random(2) per vein slot (ten). The sacrifice room and
// Mega Satan's room (music 0x37) run FXLayers::Unload instead.
IS_FN void is_room_fx_layers_init(IsGame* g) {
    IsRoom* r = &g->room;
    if (r->type == IS_RT_DUNGEON || r->music_id == 0x37) {
        return;
    }
    for (int i = 0; i < 16; i++) {
        is_random(&g->mt);
    }
    for (int i = 0; i < 10; i++) {
        is_random_n(&g->mt, 2);
    }
}

// Room::Init(RoomConfig::Room const*, RoomDescriptor*): the room's grid, its layout
// spawns, doors and walls, the saved entities and the first-visit decorations
IS_FN IS_NOINLINE void is_room_init(IsGame* g, int room_idx) {
    IsRoom* r = &g->room;
    IsDesc* d = is_desc(g, room_idx);
    assert(d->data >= 0 && d->data < IS_N_ROOMCFG);
    const IsRoomCfg* cfg = &IS_TAB(IS_ROOMCFG)[d->data];
    const IsRoomLayout* lay = &IS_TAB(IS_ROOMCFG_ROOM)[d->data];
    int shape = cfg->shape;
    is_room_reset(g);
    r->shape = shape;
    r->type = cfg->type;
    r->w = lay->w + 2;
    r->h = lay->h + 2;
    r->backdrop = is_backdrop_type(g);
    // the game reads the descriptor through Room+8: its flags stay in the level's
    // descriptor, which every write below goes through
    r->deco_seed = d->deco_seed;
    r->spawn_seed = d->spawn_seed;
    r->award_seed = d->award_seed;
    r->list_index = d->list_index;
    g->room_start = g->frame;      // Room+0x159c
    g->room_plates = 0;            // Room+0x416d
    for (int k = 0; k < IS_MAX_GRID_ANIM; k++) {
        r->anim[k].cell = -1;
    }
    for (int slot = 0; slot < 8; slot++) {
        r->door_cell[slot] = (int16_t)is_door_grid_index(slot, r->w, r->h, shape);
    }
    is_room_boss_ids(g);
    {
        int i = (r->w > 1 && r->h > 1) ? r->w + 1 : -1;
        V2 p = is_grid_pos(r, i);
        r->left = p.x - 20.0f;
        r->top = p.y - 20.0f;
        r->right = r->left + (float)(r->w - 2) * 40.0f;
        r->bottom = r->top + (float)(r->h - 2) * 40.0f;
        if (shape == IS_SHAPE_IH || shape == IS_SHAPE_IV || shape == IS_SHAPE_IIV
                || shape == IS_SHAPE_IIH) {
            int rc[8];
            is_lroom_rects(shape, r->w, r->h, rc);
            V2 a = is_grid_pos(r, rc[0] + rc[1] * r->w);
            V2 b = is_grid_pos(r, rc[6] + rc[7] * r->w);
            r->left = a.x - 20.0f;
            r->top = a.y - 20.0f;
            r->right = b.x + 20.0f;
            r->bottom = b.y + 20.0f;
        }
    }
    is_room_fx_layers_init(g);
    for (int i = 0; i < 2; i++) {
        r->ambient_frame[i] = r->ambient_duration[i];     // Room+0x3c44 = +0x3c48
    }
    g->room_first_visit = d->visited == 0;
    if (d->visited == 0) {
        // the first-visit flags: the darkness (0x20) and the lit-room (0x40) rolls
        IsRng ar = is_rng(d->deco_seed, 0x23);
        int q = (int)is_rng_int(&ar, 2);
        // the burnt floors (stage type 2) are dark whatever the roll, the other stages only
        // on a zero; Manager+0xf0ae gates the burnt Depths
        int burnt = g->stage_type == 2;
        if ((q == 0 && (((uint32_t)(g->stage - 3) < 2 && !burnt) || g->stage == 8
                || g->stage == 7))
                || (burnt && ((uint32_t)(g->stage - 7) < 2
                || ((uint32_t)(g->stage - 3) < 2 && g->lin.manager_f0ae == 0)))) {
            d->flags |= 0x20;
        }
        q = (int)is_rng_int(&ar, 2);
        if (q == 0) {
            d->flags |= 0x40;
        } else {
            d->flags &= ~0x40u;
        }
        if (r->type == IS_RT_SHOP) {
            assert(0);   // Game::AddShopVisits (the shop visit counter, item 0x1a5)
        }
    }
    // the descriptor's counts: Room::Init clears them right before the grid restore loop
    // (the loop counts the pits and poops it brings back), and the saved-entity list is
    // emptied every Init
    d->poop_count = 0;
    d->pits_count = 0;
    d->n_saved = 0;
    // the grid state the descriptor kept from an earlier visit (a room that was never
    // left has none: its cells start out empty, as the game's zeroed descriptor array)
    if (d->grid_off >= 0) {
        assert(d->grid_cells >= r->w * r->h);
        for (int i = 0; i < r->w * r->h && i < IS_GRID_MAX; i++) {
            is_room_restore_entity(g, i, is_desc_grid_state(g, d, i));
            if (r->grid[i].type == IS_GRID_PIT) {
                d->pits_count++;
            } else if (r->grid[i].type == IS_GRID_POOP) {
                d->poop_count++;
            }
        }
    }
    // the layout: one Random() per spawn stack picks the weighted entry
    {
        IsRng sr = is_rng(d->spawn_seed, 0xb);
        uint32_t v = is_rng_next(&sr);
        r->random_tile = is_room_random_tile(g, v);
        for (int k = 0; k < lay->n_spawn; k++) {
            const IsRoomStack* sp = &IS_TAB(IS_ROOMCFG_STACK)[lay->first_spawn + k];
            float f = is_rng_float(&sr);
            if (sp->n_entries == 0) {
                continue;
            }
            const IsRoomEntry* en = is_pick_entry(sp, f);
            int tile = (sp->x + 1) + (sp->y + 1) * r->w;
            if (tile < 0 || tile >= IS_GRID_MAX) {
                continue;
            }
            if (d->saved_tile[tile]) {
                continue;
            }
            // the seed is the spawn RNG's own, advanced by this stack's Random()
            is_spawn_entity(g, tile, *en, sr.seed);
        }
    }
    for (int slot = 0; slot < 8; slot++) {
        if ((d->doors >> slot) & 1) {
            int i = r->door_cell[slot];
            if (i >= 0 && r->grid[i].type == IS_GRID_DOOR) {
                // Restoring the grid does not populate Room's door pointers. make_door
                // finds the restored door in its cell and initializes it a second time.
                uint32_t seed = is_mt_u32(&g->mt);
                is_grid_init(g, i, seed);
                r->door[slot].direction = slot % 4;
            } else {
                is_room_make_door(g, slot);
            }
        }
    }
    is_room_try_mega_satan_door(g);
    is_room_make_walls(g);
    is_room_dungeon_rock(g);
    if (r->type == IS_RT_DUNGEON) {
        // the dungeon room: its variant-100 pickups move to the room's centre and every
        // empty cell gets a gravity field
        for (int k = 0; k < g->n_order; k++) {
            IsEnt* e = &g->ent[g->order[k]];
            if (e->type == 5 && e->variant == 100) {
                e->pos = v2(e->pos.x + 10.0f, e->pos.y + 30.0f);
            }
        }
        for (int i = 0; i < r->w * r->h && i < IS_GRID_MAX; i++) {
            if (r->grid[i].type == IS_GRID_NULL) {
                uint32_t seed = is_mt_u32(&g->mt);
                is_grid_spawn(g, i, IS_GRID_GRAVITY, 0, seed, 0);
            }
        }
    } else if (r->backdrop != 0x12 && r->backdrop != 0x10) {
        // the decorations: n cells of them, each attempt on an empty cell counts double
        // (RNG(DecorationSeed & 0x7fffffff + ListIndex, 0x23): the game reads the
        // descriptor's +0x08 ListIndex, not its GridIndex)
        IsRng rr = is_rng(((d->deco_seed & 0x7fffffffu) + (uint32_t)d->list_index), 0x23);
        int n = (int)is_rng_int(&rr, 4) + (int)is_rng_int(&rr, 5);
        if ((lay->h > 7) != (lay->w > 13)) {
            n += (int)is_rng_int(&rr, 9);
        }
        if (lay->w > 13 && lay->h > 7) {
            n += (int)is_rng_int(&rr, 9) + (int)is_rng_int(&rr, 0x12);
        }
        int want = n * 2, got = 0;
        while (got < want) {
            uint32_t v = is_rng_next(&rr);
            int tile = is_room_random_tile(g, v);
            assert(tile >= 0);      // the L rooms' rects are inside the grid
            if (r->grid[tile].type != IS_GRID_NULL) {
                got++;
                continue;
            }
            uint32_t seed = is_mt_u32(&g->mt);
            is_grid_spawn(g, tile, IS_GRID_DECORATION, 0, seed, 0);
            got += 2;
        }
    }
    for (int i = 0; i < r->w * r->h && i < IS_GRID_MAX; i++) {
        if (r->grid[i].type != IS_GRID_NULL) {
            is_grid_post_init(g, i);
        }
    }
    is_room_restore_state(g);
    // the devil room's doorway flag, the treasure room visit counter and the dungeon
    // room's black rocks (Room::Init's per-type block; the spirit-shovel poof above it is
    // only reachable in the first floor's start room with the quest begun)
    assert(!(g->stage == 1 && (g->level_state & 0x10000)
            && g->room_index == g->lev.start_room));   // the shovel quest poof
    if (r->type == IS_RT_DEVIL) {
        g->lin.flags |= 0x40;
    } else if (r->type == IS_RT_TREASURE && d->visited == 0) {
        g->treasure_visits++;       // Game+0x215e78
    } else if (r->type == IS_RT_DUNGEON && d->visited == 0) {
        // the black rocks of the dungeon room become walls
        for (int y = 1; y < r->h - 1; y++) {
            for (int x = 1; x < r->w - 1; x++) {
                int i = x + y * r->w;
                if (i >= IS_GRID_MAX || r->grid[i].type != IS_GRID_ROCKB) {
                    continue;
                }
                r->grid[i].path = 0;
                uint32_t seed = is_mt_u32(&g->mt);
                is_grid_spawn(g, i, IS_GRID_WALL, 0, seed, 0);
                is_grid_post_init(g, i);
            }
        }
    }
    // Room+0x24b0: Mom's, Mega Satan's and Ultra Greed's rooms lose their doors
    // (Game+0xbc98's entity-type set, which gates the last boss room's removal, is not
    // modelled: it is written outside the ported slices and empty in every traced run)
    if (r->music_id == 6) {
        if (!(g->challenge == 0x1f && (d->flags & 1))) {
            is_room_remove_doors(g);
        }
    } else if (r->music_id == 0x37) {
        if (g->challenge != 0x1f) {
            is_room_remove_doors(g);
        }
    } else if (r->music_id == 0x3e) {
        is_room_remove_doors(g);
    }
    // the first-visit block, before Room::Init's VisitedCount increment
    is_room_first_visit_spawns(g, cfg);
    d->visited = d->visited + 1;
    // the burning basement's (stage 1-2, type 2) ten poofs around the room
    if ((uint32_t)(g->stage - 1) < 2 && g->stage_type == 2) {
        for (int k = 0; k < 10; k++) {
            is_mt_u32(&g->mt);
            is_random(&g->mt);
            is_random(&g->mt);
            is_cosmetic_effect(g, 0x57);
            is_hook(g, 'U', 0x57);
        }
    }
    // the start room's slot machine when the player starts the floor with 9+ items (the
    // room was only just entered, so it is still a first visit)
    if (!(d->flags & 1) && g->room_index == g->lev.start_room
            && is_collectible_count(&g->player) >= 9 && g->room_first_visit) {
        assert(0);   // Game::Spawn(6, 0xc) at cell 0x1a (slots)
    }
    // the room starts clear when it has no enemies (no award, no reward)
    {
        int n = g->room_enemies_new + g->room_enemies;
        if (n < 1 && r->clear_countdown == 0) {
            d->flags |= 1;
        }
    }
    r->clear_countdown = 0;
    // the water: the flooded caves are flooded, the scarred womb rolls its water
    if (r->backdrop == 6) {
        r->water = 1.0f;
    } else if (r->backdrop == 0xc && d->pits_count < 1 && cfg->type == IS_RT_DEFAULT) {
        IsRng wr = is_rng(d->deco_seed, 6);
        r->water = is_rng_int(&wr, 5) == 0 ? 1.0f : 0.0f;
    } else {
        r->water = 0.0f;
    }
}

// Entity_Effect::Update's falling drip (variant 0x29) from Room::Update: Entity::Update
// scales the velocity by the friction (0.98 while it falls) and moves the position, then
// the case adds 1.0 and lands where Position.Y + Velocity.Y reaches the target Y the first
// update draws between the room's top and bottom; landing in water plays the drip's sound
IS_FN int is_drip_land_update(float target) {
    float p = -10.0f, v = 0.0f;
    for (int n = 1; n < 400; n++) {
        v = v * 0.98f;
        p = p + v;
        v = v + 1.0f;
        float s = p + v;
        if (target <= s && s != target) {
            return n;
        }
    }
    assert(0);      // a drip target above the room's own bounds: not a room Y
    return 0;
}

// A falling drip of that kind the room already holds when its state is imported (before
// the trace's first frame): the remaining updates until it lands follow from the state the
// import carries, and its landing sound is scheduled from there. Drips whose landing is
// already scheduled (by their spawn) or past (Position == TargetPosition) are left alone
IS_FN void is_drip_adopt(IsGame* g, uint32_t seed, float y, float vy, float target) {
    if (!(0.0f < g->room.water) || y == target) {
        return;
    }
    for (int i = 0; i < g->n_effect; i++) {
        if (g->effect[i].seed == seed) {
            return;
        }
    }
    int n = 1;
    while (1) {
        vy = vy * 0.98f;
        y = y + vy;
        vy = vy + 1.0f;
        float s = y + vy;
        if (target <= s && s != target) {
            break;
        }
        n++;
    }
    assert(g->n_effect < 32);
    g->effect[g->n_effect].frame = g->frame + n;
    g->effect[g->n_effect].ord = g->n_order;
    g->effect[g->n_effect].sound = 0x18d;
    g->effect[g->n_effect].seed = seed;
    g->n_effect++;
}

// Room::Update's falling ambient effects, before update_ambient_sounds.
IS_FN IS_NOINLINE void is_room_falling_ambient(IsGame* g) {
    int stage = g->stage, type = g->stage_type, variant = 0;
    assert(g->difficulty < 2);  // greed stage conversion is not modelled
    if (((uint32_t)(stage - 3) < 2 && type == 0) || stage == 7 || stage == 8
            || ((uint32_t)(stage - 5) < 2 && type == 2)) {
        if (is_random_n(&g->mt, 30) == 0) {
            variant = 0x29;
        }
    }
    if (!variant && type == 2) {
        if (((uint32_t)(stage - 3) < 2 && is_random_n(&g->mt, 6) == 0)
                || ((uint32_t)(stage - 7) < 2 && is_random_n(&g->mt, 8) == 0)) {
            variant = 0x29;
        } else if ((uint32_t)(stage - 1) < 2 && is_random_n(&g->mt, 20) == 0) {
            variant = 0x57;
        }
    }
    if (variant) {
        uint32_t seed = is_mt_u32(&g->mt);
        (void)is_random(&g->mt);
        is_cosmetic_effect(g, variant);
        if (variant == 0x29 && 0.0f < g->room.water) {
            // the first update's TargetPosition (its only draw) and the update its fall
            // reaches it on; the landing splash's sound is scheduled like the explosion's
            float t = g->room.top
                + is_random(&g->mt) * (g->room.bottom - g->room.top);
            int n = is_drip_land_update(t);
            if (n == 1) {
                is_sound(g, 0x18d, 2);
            } else {
                assert(g->n_effect < 32);
                g->effect[g->n_effect].frame = g->frame + n - 1;
                g->effect[g->n_effect].ord = g->n_order;
                g->effect[g->n_effect].sound = 0x18d;
                g->effect[g->n_effect].seed = seed;
                g->n_effect++;
            }
        }
        is_hook(g, 'U', variant);
    }
    IsRoom* r = &g->room;
    for (int i = 0; i < 2; i++) {
        if (r->ambient_frame[i] < r->ambient_duration[i]) {
            r->ambient_frame[i]++;
            r->ambient_value[i] += r->ambient_delta[i];
        }
    }
    if (r->perimeter_time > 0) {
        r->perimeter_time--;
        int count = r->perimeter_count < 32 ? r->perimeter_count : 32;
        for (int i = 0; i < count; i++) {
            (void)is_random(&g->mt);
            (void)is_mt_u32(&g->mt);
            (void)is_random_unit_vector(g);
            is_cosmetic_effect(g, 5);
            is_hook(g, 'U', 5);
        }
    }
    if (r->room_timer > 0) {
        r->room_timer--;
    }
}

// Level::Update (== Room::Update): the grid pass and the path decay, EntityList::Update
// (the player first, then the list's entities in order), the removal and the enemy
// counters, the collisions, then the room's tail (the clear countdown and the doors, the
// door entry check). `pdelta` is the number of 60 Hz frames since the previous player
// update ('P').
IS_FN IS_NOINLINE void is_level_update(IsGame* g, uint32_t held, int pdelta, int paused) {
    g->paused = paused;   // Game::IsPaused while the transition does the update
    is_hook(g, 'G', 0);  // the even manager frame has begun before grid updates
    is_room_update_grids(g);
    is_room_path_decay(g);
    // Room::Update's boss count (Room+0x4168): the alive bosses of the last recount plus
    // the spawns since it; a boss's death decrements it in Room::TriggerBossDeath
    int bosses_alive = g->el_bosses + g->room_bosses_new;
    g->room_bosses = bosses_alive < 1 ? 0 : bosses_alive;
    int n = g->n_order;
    is_player_update(g, held, 0);
    is_hook(g, 'P', pdelta);
    int alive = 0, bosses = 0;
    float boss_hp_max = 0.0f;
    for (int k = 1; k < n; k++) {
        // the effects appended at this point of the list update before the entity here
        is_cosmetic_effect_update(g, k);
        int s = g->order[k];
        IsEnt* e = &g->ent[s];
        if (!e->exists) {
            continue;
        }
        if (!(e->flags & 8) || (e->flags & 0x20000)) {
            is_hook(g, 'D', s);
            if (is_enemy(e)) {
                is_npc_update(g, s);
            } else if (e->type == 5) {
                // a pickup that removes itself still reaches its MC_POST_PICKUP_UPDATE
                is_pickup_update(g, s);
                is_hook(g, 'E', s);
            } else if (e->type == 4) {
                is_bomb_update(g, s);
                is_hook(g, 'E', s);
            } else if (e->type == 1000) {
                // an effect that removes itself still reaches its MC_POST_EFFECT_UPDATE
                is_effect_update(g, s);
                is_hook(g, 'E', s);
            } else if (e->type == 7) {
                is_laser_update(g, s);   // it emits its own MC_POST_LASER_UPDATE record
            } else {
                assert(e->type == 2 || e->type == 9);
                if (e->type == 2) {
                    is_tear_update(g, s);
                } else {
                    is_proj_update(g, s);
                }
                if (e->exists) {
                    is_hook(g, 'E', s);
                }
            }
            if (!e->exists) {
                continue;
            }
        }
        alive += is_can_shut_doors(e);
        // EntityList::Update's boss count and the health bar's totals (bosses that already
        // triggered their death and the flagged-as-encountered ones are left out)
        if (is_boss(e) && !(e->flags & 0x100000)) {
            bosses++;
            if (0 < is_frame_count(g, e) && !(e->flags & 0x80000000)) {
                boss_hp_max += e->max_hp;   // the bar's total; its HP sum only draws the bar
            }
        }
    }
    is_cosmetic_effect_update(g, n);
    int m = 0;
    for (int k = 0; k < g->n_order; k++) {
        if (g->ent[g->order[k]].exists) {
            g->order[m++] = g->order[k];
        } else {
            // Effects are omitted from order[]; keep their insertion points aligned as
            // removed entities before them disappear from the next frame's list.
            for (int i = 0; i < g->n_effect; i++) {
                if (g->effect[i].ord > m) {
                    g->effect[i].ord--;
                }
            }
            is_clear_laser_refs(g, g->order[k]);
            is_pf_free_costs(g, g->order[k]);
        }
    }
    g->n_order = m;
    g->room_enemies = alive + g->room_enemies_new;
    g->room_enemies_new = 0;
    g->el_bosses = bosses + g->room_bosses_new;
    g->room_bosses_new = 0;
    if (bosses == 0) {
        g->boss_hp_max = 0;
    } else {
        g->boss_hp_max = boss_hp_max <= g->boss_hp_max ? g->boss_hp_max : boss_hp_max;
    }
    is_hook(g, 'D', -1);
    is_collide_all(g);
    is_room_update_clear(g);
    is_room_check_enter_door(g);
    is_room_falling_ambient(g);
    is_room_ambient_sounds(g, paused);
}

// Room::PreRenderShadows' Random() draws: every light source jitters (two draws each)
IS_FN void is_render_light_draws(IsGame* g) {
    if (!is_render_lights_on(g)) {
        return;
    }
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        if (is_light_source(e->type, e->variant, e->flags, e->hp)) {
            is_mt_u32(&g->mt);
            is_mt_u32(&g->mt);
        }
    }
}

// Entity_Player::TriggerNewRoom: the player is placed 40 units inside the door it came
// through (the furniture and trinket paths are item code)
IS_FN void is_player_trigger_new_room(IsGame* g) {
    IsEnt* e = &g->ent[0];
    int slot = g->lev.enter_slot;
    assert(slot >= 0);          // the off-grid rooms pick a random slot (Random(7) each)
    V2 p = v2(0, 0);
    if ((unsigned)(slot + 1) < 9 && g->room.door_cell[slot] >= 0) {
        p = is_grid_pos(&g->room, g->room.door_cell[slot]);
    }
    assert(is_desc(g, g->room_index)->list_index < 0x80);
    switch (slot % 4) {
    case 0: p.x += 40.0f; break;
    case 1: p.y += 40.0f; break;
    case 2: p.x -= 40.0f; break;
    default: p.y -= 40.0f; break;
    }
    e->pos = p;
    e->vel = v2(0, 0);
    assert(!is_has_trinket(g, &g->player, 0x4b));   // EvaluateItems' trinket reroll
}

// Level::load_room's cleared-room doors (the same four Room::Update calls after the clear)
IS_FN void is_room_try_cleared_doors(IsGame* g) {
    if (!(is_desc(g, g->room_index)->flags & 1)) {
        return;
    }
    if (!((uint32_t)(g->difficulty - 2) < 2)) {   // Game::IsGreedMode
        is_room_try_spawn_devil_door(g, 0);
        is_room_try_spawn_boss_rush_door(g, 0);
        is_room_try_spawn_the_void_door(g);
    }
    is_room_try_spawn_blue_womb_door(g, 0, 0);
}

// Level::load_room: Room::Init of the new room, the doors' targets and the placement
IS_FN void is_room_load(IsGame* g) {
    IsDesc* d = is_desc(g, g->room_index);
    assert(!is_has_trinket(g, &g->player, 0x54));   // the "compass" flag clear
    assert(!is_has_collectible(&g->player, 0x19e)); // the boss-room reroll
    assert(!(d->flags & 0x10));                     // the alternate (rerolled) layout
    is_room_init(g, g->room_index);
    int cur_type = g->room.type;
    for (int slot = 0; slot < 8; slot++) {
        int nb = d->neighbor[slot];
        if (nb < 0 || g->lev.grid[nb] < 0) {
            continue;
        }
        int i = g->room.door_cell[slot];
        if (i < 0 || g->room.grid[i].type != IS_GRID_DOOR) {
            continue;
        }
        IsDesc* nd = is_desc(g, nb);
        assert(nd->data >= 0);
        is_door_state(&g->room, i)->target_index = nb;
        is_door_set_room_types(g, i, cur_type, IS_TAB(IS_ROOMCFG)[nd->data].type);
        is_door_state(&g->room, i)->slot = slot;
    }
    is_room_try_cleared_doors(g);
    is_player_trigger_new_room(g);
}

// Game::ChangeRoom's StoreGlowingHourGlassState -> Game::SaveState -> GameState::Clear: the
// clear loop runs the floor's 137 room save states, each filling its 448 EntitySaveState
// slots with two RandomU32 placeholder seeds (InitSeed, SpawnSeed) that the room's own
// writes overwrite, and GameStatePlayer::Init then draws one more. Game::ChangeRoom skips it
// only for a type-0xc transition, which no room's doors start.
IS_FN void is_game_state_clear_draws(IsGame* g) {
    for (int i = 0; i < 137 * 448 * 2 + 1; i++) {
        is_mt_u32(&g->mt);
    }
}

// Level::ChangeRoom + the gameplay half of RoomTransition::change_room
IS_FN IS_NOINLINE void is_change_room(IsGame* g, int target, uint32_t held) {
    IsLevel* L = &g->lev;
    // Game::ChangeRoom's StoreGlowingHourGlassState -> Game::SaveState clears the state
    // (GameState::Clear's draws) and saves the room; Level::ChangeRoom then saves the same
    // room once more at its top, after it has read the current index
    is_game_state_clear_draws(g);
    for (int k = 0; k < 2; k++) {
        is_room_save_state(g);
    }
    int cur = g->room_index;
    if (cur == target) {
        return;
    }
    if (target >= 0 || cur >= 0 || cur == -4 || cur == -3) {
        L->prev_room = cur;
    }
    L->current_room = target;
    g->room_index = target;
    assert(!(L->curses & 0x20));    // the curse of the maze's near-room reroll
    assert(g->enter_slot >= 0 && target != L->prev_room);
    int dir = (g->enter_slot + 2) & 3;
    if (L->prev_room >= 0) {
        IsDesc* pd = is_desc(g, L->prev_room);
        int nb = pd->neighbor[g->enter_slot];
        if ((pd->doors >> g->enter_slot) & 1) {
            assert(nb >= 0);
            int br = nb;
            if (dir == 2) {
                L->prev_room = br + 1;
            } else if (dir == 3) {
                L->prev_room = br + 0xd;
            } else if (dir == 1) {
                L->prev_room = br - 0xd;
            } else {
                L->prev_room = br - 1;
            }
            if (target >= 0 && ((pd->doors >> g->enter_slot) & 1)) {
                L->current_room = br;
                g->room_index = br;
            }
        }
    }
    int enter = is_get_target_slot(g, target, dir);
    L->enter_slot = enter;
    int prev_type = 0;
    if (L->prev_room >= 0) {
        int pc = is_desc(g, L->prev_room)->data;
        prev_type = pc >= 0 ? IS_TAB(IS_ROOMCFG)[pc].type : 0;
    }
    // Game::ChangeRoom runs the new room's first update with the player's controls on
    // (change_room sets ControlsEnabled before it and clears it again after)
    g->player.controls_enabled = 1;
    is_room_load(g);
    // the entry door: a new room's door stays shut while the room is not cleared, and a
    // door back into a visited room locks
    if (L->current_room >= 0) {
        int slot = L->enter_slot;
        if ((unsigned)(slot + 1) >= 9 || g->room.door_cell[slot] < 0
                || g->room.grid[g->room.door_cell[slot]].type != IS_GRID_DOOR) {
            assert(0);   // the Random(8) door fallback
        }
        IsDesc* nd = is_desc(g, L->current_room);
        IsGrid* door = &g->room.grid[g->room.door_cell[slot]];
        IsDoor* dd = is_door_state(&g->room, g->room.door_cell[slot]);
        assert(g->room.type != IS_RT_SECRET && g->room.type != IS_RT_SUPERSECRET);
        if (dd->target_index == L->prev_room && (uint32_t)(prev_type - 7) < 2) {
            assert(0);   // GridEntity_Door::TryBlowOpen (the secret room's door)
        }
        if (nd->visited != 0 && dd->target_index == L->prev_room) {
            // GridEntity_Door::SetLocked(false): (-(uint)!lock & 7) + 1, so an unlocked
            // door takes the open look (8); a barred (4) door keeps it
            if (door->variant != 4) {
                door->variant = 8;
                assert(door->state == 1);   // play_animation only animates
            }
        }
    }
    // Game::ChangeRoom's Level::Update: the new room's first update in the same frame
    // (its player update is the 'P' two 60 Hz frames after the walk started)
    is_level_update(g, held, 2, 1);   // the room transition keeps the game paused
    // change_room after Game::ChangeRoom: the player's velocity is zeroed and its
    // controls stay off until the walk ends; the walk's anim 0 shows the player again
    g->ent[0].vel = v2(0, 0);
    g->player.controls_enabled = 0;
    g->ent[0].visible = 1;
    // Room::PlayMusic: the treasure room's first visit rolls its jingle variant
    if (g->room.type == IS_RT_TREASURE && g->room_first_visit) {
        is_random_n(&g->mt, 4);
    }
    // the room change's own PreRenderShadows of the new room
    is_render_light_draws(g);
}

// Room::check_player_enter_door: the player standing in an open door starts the walk
IS_FN void is_room_check_enter_door(IsGame* g) {
    const float off[4][2] = {{-18.0f, 0.0f}, {0.0f, -18.0f}, {18.0f, 0.0f},
        {0.0f, 18.0f}};
    V2 pp = g->ent[0].pos;
    for (int slot = 0; slot < 8; slot++) {
        int i = g->room.door_cell[slot];
        if (i < 0 || g->room.grid[i].type != IS_GRID_DOOR) {
            continue;
        }
        IsGrid* e = &g->room.grid[i];
        int k = slot & 3;
        V2 dp = is_grid_pos(&g->room, i);
        V2 t = v2(dp.x + off[k][0], dp.y + off[k][1]);
        float dx = t.x - pp.x, dy = t.y - pp.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (e->state != 2 || 25.0f <= dist) {
            if ((e->variant == 1 || e->variant == 2 || e->variant == 3 || e->variant == 4
                    || e->variant == 5) && (is_desc(g, g->room_index)->flags & 1) && dist < 60.0f) {
                if ((uint32_t)k == (uint32_t)g->player.movement_direction) {
                    is_door_try_unlock(g, i);
                }
            }
            continue;
        }
        g->enter_slot = slot;
        int target = is_door_state(&g->room, i)->target_index;
        if (target == -1) {
            assert(0);   // the devil/angel room initialisation
        }
        // RoomTransition::Start(target, slot & 3, 0): the walk through the door
        g->trans_state = 1;
        g->trans_timer = 0;
        g->trans_anim = 0;
        g->trans_target = target;
        g->trans_dir = target == g->room_index ? -1 : k;
        g->ent[0].vel = v2(0, 0);
        g->player.controls_enabled = 0;
        g->trans_dur = g->trans_dir != -1 ? 7 : 3;
        g->trans_fade = 0.0f;
        return;
    }
    assert(g->room.type != 0x10);   // the challenge room's teleport bounds
}

// RoomTransition::Update for the walk through a door (animation 0): the first frame
// changes the room and runs the new room's Level::Update, 7 frames fade, and the tenth
// ends the walk with one player update
IS_FN void is_transition_frame(IsGame* g, uint32_t held) {
    g->paused = 1;   // RoomTransition is active: Game::IsPaused holds for the whole walk
    if (g->trans_state == 1) {
        g->trans_timer = 0;
        g->ent[0].visible = 0;
        is_render_light_draws(g);          // PreRenderShadows of the room being left
        g->trans_state = 3;
        is_change_room(g, g->trans_target, held);
        g->trans_fade = (float)g->trans_timer / (float)g->trans_dur;
        return;
    }
    assert(g->trans_state == 3);
    if (g->trans_timer < g->trans_dur) {
        g->trans_timer++;
        g->trans_fade = (float)g->trans_timer / (float)g->trans_dur;
        return;
    }
    g->trans_timer = 0;
    assert(g->trans_anim == 0 && g->trans_dir != -1);
    is_player_update(g, held, 0);
    is_hook(g, 'P', 16);
    g->ent[0].visible = 1;
    g->player.controls_enabled = 1;
    g->trans_state = 0;
    g->trans_fade = 0.0f;
    g->paused = 0;   // RoomTransition::IsActive is over
}

// ---- Level generation ----

IS_FN int is_has_shape_slot(int shape, int slot, int alt);
IS_FN int is_lg_cell(int x, int y);
IS_FN void is_door_source(int x, int y, int shape, int slot, int alt, int* ox, int* oy);
IS_FN void is_lg_make_rooms(IsLevelGen* gen, int target);
IS_FN int is_lg_make_new_dead_end(IsLevelGen* gen);
IS_FN void is_lg_calc_required_doors(IsLevelGen* gen);
IS_FN void is_lg_sort_dead_ends(IsLevelGen* gen);
IS_FN IsRoomGen* is_lg_get_new_end_room(IsLevelGen* gen, int shape, uint64_t doors);
IS_FN IsRoomGen* is_lg_get_new_boss_room(IsLevelGen* gen, int shape, uint64_t doors,
        int second);
IS_FN IsRoomGen* is_lg_get_new_secret_room(IsLevelGen* gen, const uint8_t* black);
IS_FN int is_lg_try_resize(IsLevelGen* gen, IsRoomGen* r, int shape, uint64_t doors);
IS_FN void is_build_secret_blacklist(IsGame* g, uint8_t* black);
IS_FN int is_get_near_rooms(IsGame* g, int cell, int* out);
IS_FN int is_get_stage_id(int stage, int type);
IS_FN int is_choose_boss(IsGame* g, int stage);
IS_FN int is_choose_double_trouble(IsGame* g, int stage);
IS_FN void is_place_room(IsGame* g, const IsRoomGen* r, int cfg, uint32_t seed);
IS_FN int is_place_rooms(IsGame* g, IsLevelGen* gen, int min_diff, int max_diff);
IS_FN IsDesc* is_desc(IsGame* g, int idx);
IS_FN int is_get_target_slot(IsGame* g, int cell, int dir);
IS_FN int is_can_enter_cell(IsGame* g, int cell, int dir);
IS_FN void is_precalc_allowed_doors(IsGame* g);
IS_FN void is_reset_room_list(IsGame* g);
IS_FN void is_level_init(IsGame* g);
IS_FN void is_level_start(IsGame* g, uint32_t start_seed);
IS_FN void is_door_target(int x, int y, int shape, int slot, int alt, int* ox, int* oy);
IS_FN int is_place_offsets(int shape, int* xs, int* ys);
IS_FN int is_lg_pos_free(IsLevelGen* gen, int x, int y, int shape);
IS_FN int is_lg_count_neighbors(IsLevelGen* gen, int x, int y);
IS_FN int is_lg_placement_valid(IsLevelGen* gen, int x, int y, int shape);
IS_FN int is_lg_place(IsLevelGen* gen, const IsRoomGen* r);
IS_FN void is_lg_calc_req(IsLevelGen* gen, IsRoomGen* r);
IS_FN void is_lg_get_neighbor_candidates(IsLevelGen* gen, int idx, int allow,
        IsRoomGen* out, int* n_out);

IS_TABLE(int, IS_LG_DAILY, [8], {0, 0x3c, 0x2b, 0x32, 0x17, 0x33, 0, 0xf})
IS_TABLE(int, IS_LG_USED, [37], {60, 43, 50, 23, 67, 69, 61, 57, 44, 64, 56, 65, 47, 45,
    43, 50, 52, 9, 10, 18, 32, 36, 27, 13, 14, 20, 17, 28, 2, 1, 21, 3, 4, 34, 37,
    29, 26})
IS_TABLE(int, IS_LG_PSEUDO_TYPES, [3], {IS_RT_ERROR, IS_RT_BLACK_MARKET, IS_RT_DUNGEON})
IS_TABLE(int, IS_LG_PSEUDO_SLOTS, [3], {-2, -6, -4})
IS_TABLE(int8_t, IS_LG_DOOR_L, [4][8][2], {
    {{0, 0}, {0, 0}, {2, 0}, {0, 2}, {-1, 1}, {1, -1}, {2, 1}, {1, 2}},
    {{-1, 0}, {0, -1}, {1, 0}, {0, 2}, {-1, 1}, {1, 0}, {2, 1}, {1, 2}},
    {{-1, 0}, {0, -1}, {2, 0}, {0, 1}, {0, 1}, {1, -1}, {2, 1}, {1, 2}},
    {{-1, 0}, {0, -1}, {2, 0}, {0, 2}, {-1, 1}, {1, -1}, {1, 1}, {1, 1}}})
IS_TABLE(int8_t, IS_LG_DOOR_D, [8][2], {{-1, 0}, {0, -1}, {0, 0}, {0, 0}, {-1, 1}, {1, -1},
    {0, 1}, {1, 0}})
IS_TABLE(int8_t, IS_LG_OFF, [13][4][2], {
    {{0, 0}},
    {{0, 0}}, {{0, 0}}, {{0, 0}},
    {{0, 0}, {0, 1}}, {{0, 0}, {0, 1}},
    {{0, 0}, {1, 0}}, {{0, 0}, {1, 0}},
    {{0, 0}, {1, 0}, {0, 1}, {1, 1}},
    {{1, 0}, {0, 1}, {1, 1}},
    {{0, 0}, {0, 1}, {1, 1}},
    {{0, 0}, {1, 0}, {1, 1}},
    {{0, 0}, {1, 0}, {0, 1}}})
IS_TABLE(int8_t, IS_LG_OFF_N, [13], {0, 1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3})
IS_TABLE(int8_t, IS_LG_STRIDE, [13], {0x30, 0x18, 0x18, 0x18, 0x18, 0x48, 0x48, 0x24, 0x24,
    0x24, 0x24, 0x18, 0x18})
IS_TABLE(uint8_t, IS_LG_SHAPES, [4][13], {
    {6, 4, 4, 8, 8, 12, 10, 11, 11, 9, 9, 2, 7},
    {4, 6, 6, 8, 8, 12, 11, 10, 10, 9, 9, 3, 5},
    {6, 4, 4, 8, 8, 11, 9, 10, 10, 12, 12, 2, 7},
    {4, 6, 6, 8, 8, 10, 9, 11, 11, 12, 12, 3, 5}})
IS_TABLE(uint8_t, IS_LG_RESIZE, [4][14], {
    {1, 6, 4, 4, 8, 8, 12, 11, 10, 10, 9, 9, 2, 7},
    {1, 4, 6, 6, 8, 8, 0, 0, 0, 0, 0, 0, 3, 5},
    {1, 6, 4, 4, 8, 8, 11, 9, 10, 10, 12, 12, 2, 7},
    {1, 4, 6, 6, 8, 8, 10, 9, 11, 11, 12, 12, 3, 5}})

// eRoomShape sizes in grid cells, LevelGenerator::get_room_size
IS_TABLE(uint8_t, IS_LG_SIZE, [13][2], {{0, 0}, {1, 1}, {1, 1}, {1, 1}, {1, 2}, {1, 2},
    {2, 1}, {2, 1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {2, 2}})

// LevelGenerator::travel: left, up, right, down
IS_TABLE(int8_t, IS_LG_TRAVEL, [4][2], {{-1, 0}, {0, -1}, {1, 0}, {0, 1}})

// LevelGenerator::GetNewSecretRoom: score the empty cells next to rooms and pick one
IS_FN IS_NOINLINE IsRoomGen* is_lg_get_new_secret_room(IsLevelGen* gen, const uint8_t* black) {
    int cand[IS_LEVEL_CELLS], n = 0, best = 0;
    for (int cell = 0; cell < IS_LEVEL_CELLS; cell++) {
        if (gen->map[cell] >= 0 || black[cell]) {
            continue;
        }
        int x = cell % 13, y = cell / 13;
        int score = (int)is_rng_int(&gen->rng, 5) + 10;
        int nb = 0;
        for (int k = 0; k < 4; k++) {
            int c = is_lg_cell(x + IS_TAB(IS_LG_TRAVEL)[k][0], y + IS_TAB(IS_LG_TRAVEL)[k][1]);
            if (c < 0 || gen->map[c] < 0) {
                continue;
            }
            IsRoomGen* r = &gen->room[gen->map[c]];
            int tx, ty;
            is_door_target(r->x, r->y, r->shape, (k + 2) & 3, 0, &tx, &ty);
            if (tx == -1 && ty == -1) {
                score -= 100;
            } else {
                nb++;
            }
        }
        if (score < 0 || nb == 0) {
            continue;
        }
        if (nb < 3) {
            int one = score - 6;
            score -= 3;
            if (nb == 1) {
                score = one;
            }
        }
        if (best < score) {
            n = 0;
            cand[n++] = cell;
            best = score;
        } else if (score == best) {
            cand[n++] = cell;
        }
#ifdef IS_LG_DEBUG
        fprintf(stderr, "  sec cell %d score %d nb %d best %d\n", cell, score, nb, best);
#endif
    }
    if (n == 0) {
        return NULL;
    }
    int cell = cand[is_rng_int(&gen->rng, (uint32_t)n)];
#ifdef IS_LG_DEBUG
    fprintf(stderr, "  sec pick cell %d rng %08x n %d best %d black108 %d map108 %d\n",
        cell, gen->rng.seed, n, best, black[108], gen->map[108]);
#endif
    IsRoomGen r;
    memset(&r, 0, sizeof(r));
    r.x = cell % 13;
    r.y = cell / 13;
    r.w = 1;
    r.h = 1;
    r.shape = IS_SHAPE_1x1;
    r.dir = -1;
    r.slot = -1;
    r.cx = -1;
    r.cy = -1;
    r.flag74 = 1;
    int idx = is_lg_place(gen, &r);
    is_lg_calc_req(gen, &gen->room[idx]);
    for (int k = 0; k < 4; k++) {
        int c = is_lg_cell(r.x + IS_TAB(IS_LG_TRAVEL)[k][0], r.y + IS_TAB(IS_LG_TRAVEL)[k][1]);
        if (c >= 0 && gen->map[c] >= 0) {
            is_lg_calc_req(gen, &gen->room[gen->map[c]]);
        }
    }
#ifdef IS_LG_DEBUG
    fprintf(stderr, "  sec placed r%d at %d,%d doors %llx map109 %d map95 %d\n", idx, r.x,
        r.y, (unsigned long long)gen->room[idx].doors, gen->map[109], gen->map[95]);
#endif
    return &gen->room[idx];
}

// LevelGenerator::Generate: (re)build the floor's room graph
IS_FN void is_lg_generate(IsLevelGen* gen, int target, int is11, int xl, int isvoid,
        uint32_t shapes) {
    gen->shapes = (uint16_t)shapes;
    gen->is_stage11 = (uint8_t)is11;
    gen->is_xl = (uint8_t)xl;
    gen->is_void = (uint8_t)isvoid;
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        gen->map[i] = -1;
    }
    gen->n_room = 0;
    gen->n_dead = gen->n_rest = 0;
    gen->boss = -1;
    gen->boss_count = 0;
    is_lg_make_rooms(gen, target);
    is_lg_calc_required_doors(gen);
    for (int k = 5; k > 0 && gen->n_dead < 5; k--) {
        is_lg_make_new_dead_end(gen);
        is_lg_calc_required_doors(gen);
    }
    is_lg_sort_dead_ends(gen);
}

// ---- RoomConfig: the room pools of build/isaac/isaac_data.h ----

typedef struct IsPoolF {
    int type, shape, subtype;
    uint32_t min_var, max_var;
    int min_diff, max_diff;
    uint32_t doors;
} IsPoolF;

// RoomConfig::GetRooms' filter
IS_FN int is_pool_match(const IsRoomCfg* c, const IsPoolF* f) {
    return c->type == f->type && (f->shape == 13 || c->shape == f->shape)
        && (uint32_t)c->variant >= f->min_var && (uint32_t)c->variant <= f->max_var
        && c->diff >= f->min_diff && c->diff <= f->max_diff
        && f->doors == (f->doors & c->doors)
        && (f->subtype == -1 || c->subtype == f->subtype);
}

// The config stages RoomConfig::GetRooms walks for one query: the stage itself, or every
// room stage in order for The Void (RoomConfig::GetRandomRoom's stage != 0 case)
IS_FN int is_pool_stage(IsGame* g, int stage, int k) {
    if (g->stage == 12 && stage != 0) {
        return k < 16 ? (k < 12 ? k + 1 : k + 2) : -1;
    }
    return k == 0 ? stage : -1;
}

IS_FN void is_reset_room_weights(IsGame* g, int stage) {
    int first = IS_TAB(IS_ROOMCFG_RANGE)[stage][0], n = IS_TAB(IS_ROOMCFG_RANGE)[stage][1];
    for (int i = 0; i < n; i++) {
        g->lev.weight[first + i] = IS_TAB(IS_ROOMCFG)[first + i].weight;
    }
}

// RoomConfig::GetRoom(eStage, eRoomType, variant): the first exact match
IS_FN int is_get_room(IsGame* g, int stage, int type, int variant) {
    (void)g;
    int first = IS_TAB(IS_ROOMCFG_RANGE)[stage][0], n = IS_TAB(IS_ROOMCFG_RANGE)[stage][1];
    for (int i = 0; i < n; i++) {
        if (IS_TAB(IS_ROOMCFG)[first + i].type == type && IS_TAB(IS_ROOMCFG)[first + i].variant == variant) {
            return first + i;
        }
    }
    return -1;
}

// RoomConfig::GetRandomRoom: a weighted pick over the matching rooms, preferring rooms
// whose door mask matches exactly when the caller requires specific doors
IS_FN IS_NOINLINE int is_random_room(IsGame* g, uint32_t seed, int lower, int stage, int type,
        int shape, uint32_t min_var, uint32_t max_var, int min_diff, int max_diff,
        uint32_t doors, int subtype) {
    IsPoolF f;
    f.type = type;
    f.shape = shape;
    f.subtype = subtype;
    f.min_var = min_var;
    f.max_var = max_var;
    f.min_diff = min_diff;
    f.max_diff = max_diff;
    f.doors = doors & 0xff;
    float total = 0.0f, exact = 0.0f;
    int n_exact = 0;
    for (int k = 0;; k++) {
        int s = is_pool_stage(g, stage, k);
        if (s < 0) {
            break;
        }
        int first = IS_TAB(IS_ROOMCFG_RANGE)[s][0], n = IS_TAB(IS_ROOMCFG_RANGE)[s][1];
        for (int i = 0; i < n; i++) {
            if (!is_pool_match(&IS_TAB(IS_ROOMCFG)[first + i], &f)) {
                continue;
            }
            float w = g->lev.weight[first + i];
            if (f.doors != 0 && f.doors == IS_TAB(IS_ROOMCFG)[first + i].doors) {
                n_exact++;
                exact += w;
            }
            total += w;
        }
    }
    if (total <= 0.0f) {
        return -1;
    }
    IsRng r = is_rng(seed, 7);
    float r1 = is_rng_float(&r);
    int pick = -1;
    int want_exact = n_exact != 0 && (exact / total) * 9.99f > is_rng_float(&r);
    float lim = r1 * (want_exact ? exact : total), acc = 0.0f;
#ifdef IS_LG_DEBUG
    printf("randroom seed %08x st %d ty %d sh %d var %u..%u diff %d..%d doors %x sub %d:"
        " n %d exact %d/%d r1 %a lim %a\n", seed, stage, type, shape, min_var, max_var,
        min_diff, max_diff, doors, subtype, n_exact, (int)exact, (int)total, r1, lim);
#endif
    for (int k = 0; pick < 0; k++) {
        int s = is_pool_stage(g, stage, k);
        if (s < 0) {
            break;
        }
        int first = IS_TAB(IS_ROOMCFG_RANGE)[s][0], n = IS_TAB(IS_ROOMCFG_RANGE)[s][1];
        for (int i = 0; i < n; i++) {
            const IsRoomCfg* c = &IS_TAB(IS_ROOMCFG)[first + i];
            if (!is_pool_match(c, &f) || (want_exact && f.doors != c->doors)) {
                continue;
            }
            acc += g->lev.weight[first + i];
            if (!(acc <= lim)) {
                pick = first + i;
#ifdef IS_LG_DEBUG
                printf("  pick %d (cfg %d var %d) acc %a\n", pick, first + i,
                    IS_TAB(IS_ROOMCFG)[first + i].variant, acc);
#endif
                break;
            }
        }
    }
    if (pick >= 0 && lower) {
        float w = g->lev.weight[pick] * 0.1f;
        g->lev.weight[pick] = 1e-07f <= w ? w : 1e-07f;
#ifdef IS_LG_DEBUG
        fprintf(stderr, "decay cfg %d ty %d var %d: %a -> %a (call ty %d)\n", pick,
            IS_TAB(IS_ROOMCFG)[pick].type, IS_TAB(IS_ROOMCFG)[pick].variant, w * 10.0f,
            g->lev.weight[pick], type);
#endif
    }
    return pick;
}

// RoomConfig::GetStageID
IS_FN int is_get_stage_id(int stage, int type) {
    if (type == 3) {
        return stage + 0x12;
    }
    if (stage > 8) {
        if (stage == 9) {
            return 0xd;
        }
        if (stage == 0xc) {
            return 0x1a;
        }
        return type - 6 + stage * 2;
    }
    return type + 1 + ((stage - 1) >> 1) * 3;
}

IS_FN int is_flag_byte(IsGame* g, int addr) {
    return (int)((g->lin.flags >> ((addr - 0x215e68) * 8)) & 0xff);
}

// Game::SetStateFlag
IS_FN void is_set_state_flag(IsGame* g, int bit, int val) {
    assert(bit <= 0x2b);
    if (val) {
        g->lin.flags |= 1ull << bit;
    } else {
        g->lin.flags &= ~(1ull << bit);
    }
}

// Level::choose_boss
IS_FN IS_NOINLINE int is_choose_boss(IsGame* g, int stage) {
    IsRng r = is_rng(is_rng_next(&g->lev.rng), 1);
    int st = g->stage_type;
    if (g->challenge == 0x20) {
        return 0x1e;
    }
    if (stage == 6) {
        return 6;
    }
    if (stage == 8) {
        return is_unlocked(g, 0x22) ? 0x19 : 8;
    }
    if (stage == 11) {
        if (st == 1) {
            return 0x28;
        }
        if (st == 0) {
            return 0x36;
        }
    } else if (stage == 10) {
        if (st == 1) {
            return 0x27;
        }
        if (st == 0) {
            return 0x18;
        }
    } else if (stage == 12) {
        return 0x46;
    }
    if (g->lin.challenge_id == 0xd) {
        if (stage < 8 && IS_TAB(IS_LG_DAILY)[stage]) {
            return IS_TAB(IS_LG_DAILY)[stage];
        }
    }
    if (is_unlocked(g, 0x15b)) {
        if (stage == 7) {
            float f = is_rng_float(&g->lev.rng);
            float th = st == 2 ? 0.33000001311302185f : 0.10000000149011612f;
            if (th > f) {
                return 0x48;
            }
        }
        if (is_rng_int(&g->lev.rng, 5) == 0) {
            if (stage == 3) {
                is_set_state_flag(g, 0x2a, is_rng_int(&g->lev.rng, 2) == 1);
            }
            int big = (g->lin.flags & 0x800000000ull) != 0;
            if (stage == 4) {
                return big ? 0x45 : 0x43;
            }
            if (stage > 4) {
                if (stage <= 7 && (g->lin.flags & 0x80000000000ull) == 0) {
                    is_set_state_flag(g, 0x2b, 1);
                    return 0x44;
                }
            } else if (stage == 3) {
                return big ? 0x43 : 0x45;
            }
        }
    }
    if (is_unlocked(g, 0x15a) && is_rng_int(&g->lev.rng, 4) == 0) {
        if (stage <= 8 && (stage & 1) == 1) {
            is_set_state_flag(g, 0x23, is_rng_int(&g->lev.rng, 2) == 1);
        }
        int alternate = is_rng_int(&g->lev.rng, 2) == 0 ? 0x42 : 0x3b;
        int al = (g->lin.flags & 0x800000000ull) != 0;
        switch (stage) {
        case 1: return al ? 0x3c : 0x3d;
        case 2: return al ? 0x3d : 0x3c;
        case 3: return al ? 0x39 : alternate;
        case 4: return al ? alternate : 0x39;
        case 5: case 6:
            if ((is_flag_byte(g, 0x215e6c) & 0x10) == 0) {
                is_set_state_flag(g, 0x24, 1);
                return 0x3a;
            }
            break;
        default: break;
        }
    }
    // 731178: the general case
    for (;;) {
        if (is_rng_int(&g->lev.rng, 6) != 0) {
            break;
        }
        if (stage <= 8 && (stage & 1) == 1) {
            is_set_state_flag(g, 0x14, is_rng_int(&g->lev.rng, 2) == 1);
        }
        int v14 = is_rng_int(&g->lev.rng, 2) == 0 ? 0x2c : 0x40;
        int v15 = is_rng_int(&g->lev.rng, 2) == 0 ? 0x38 : 0x41;
        if (!is_unlocked(g, 0x15a)) {
            v15 = 0x38;
            v14 = 0x2c;
        }
        {
            int al = (g->lin.flags & 0x100000ull) != 0;
            if (st == 0) {
                if (stage > 8) {
                    break;
                }
                switch (stage) {
                case 0: break;
                case 1: return al ? v14 : v15;
                case 2: return al ? v15 : v14;
                case 3: return al ? 0x2f : 0x2d;
                case 4: return al ? 0x2d : 0x2f;
                case 5: return al ? 0x30 : 0x2e;
                case 6: return al ? 0x2e : 0x30;
                case 7: case 8:
                    if ((is_flag_byte(g, 0x215e6a) & 0x80) != 0) {
                        goto general;
                    }
                    is_set_state_flag(g, 0x17, 1);
                    return 0x35;
                }
                goto general;
            }
            if (stage > 8) {
                break;
            }
            switch (stage) {
            case 0: break;
            case 1: case 2:
                if ((is_flag_byte(g, 0x215e6a) & 0x20) != 0) {
                    goto general;
                }
                is_set_state_flag(g, 0x15, 1);
                return 0x2b;
            case 3: return al ? 0x32 : 0x34;
            case 4: return al ? 0x34 : 0x32;
            case 5: case 6:
                if ((is_flag_byte(g, 0x215e6a) & 0x40) != 0) {
                    goto general;
                }
                is_set_state_flag(g, 0x16, 1);
                return 0x33;
            case 7: case 8:
                if ((is_flag_byte(g, 0x215e6b) & 1) != 0) {
                    goto general;
                }
                is_set_state_flag(g, 0x18, 1);
                return 0x31;
            }
            break;
        }
    }
general:
    {
        int r14 = 0;
        if (is_rng_int(&g->lev.rng, 2) == 0) {
            r14 = is_unlocked(g, 0x42);
        }
        if (is_rng_int(&g->lev.rng, 5) == 0 && is_unlocked(g, 5)
                && (stage == 3 || stage == 1 || stage == 7 || stage == 5)) {
            if (is_rng_int(&r, 10) == 0 && (is_flag_byte(g, 0x215e6b) & 0x10) == 0) {
                is_set_state_flag(g, 0x1c, 1);
                return 0x16;
            }
            int b0 = is_flag_byte(g, 0x215e68);
            if (stage == 3) {
                if ((b0 & 2) == 0) {
                    is_set_state_flag(g, 1, 1);
                    return 0x0a;
                }
            } else if (stage < 4) {
                if (stage == 1 && (b0 & 1) == 0) {
                    is_set_state_flag(g, 0, 1);
                    return 9;
                }
            } else if (stage == 5) {
                if ((b0 & 4) == 0) {
                    is_set_state_flag(g, 2, 1);
                    return 0x0b;
                }
            } else if (stage == 7 && (b0 & 8) == 0) {
                is_set_state_flag(g, 3, 1);
                return r14 ? 0x26 : 0x0c;
            }
        }
        int v14 = 0;
        if (is_rng_int(&g->lev.rng, 2) == 0) {
            v14 = is_unlocked(g, 0x44);
        }
        if (is_rng_int(&g->lev.rng, 3) == 0 && stage == 7) {
            return v14 ? 0x2a : 0x29;
        }
        if (is_rng_int(&g->lev.rng, 10) == 0 && (g->lin.flags & 0x40)
                && (g->lin.flags & 0x8000000) == 0) {
            is_set_state_flag(g, 0x1b, 1);
            return 0x17;
        }
        if (is_rng_int(&g->lev.rng, 3) == 0 && stage == 7) {
            return is_rng_int(&g->lev.rng, 2) == 0 ? 0x1e : 0x21;
        }
        if (is_rng_int(&g->lev.rng, 4) == 0 && st == 1) {
            if (stage == 4) {
                return is_rng_int(&g->lev.rng, 2) == 0 ? 0x24 : 0x1b;
            }
            if (stage == 2) {
                return is_rng_int(&g->lev.rng, 2) == 0 ? 0x12 : 0x20;
            }
        }
        if (is_rng_int(&g->lev.rng, 5) == 0
                && (stage == 3 || stage == 1 || stage == 7 || stage == 5)) {
            if (stage == 3) {
                return 0x0e;
            }
            if (stage < 4) {
                if (stage == 1) {
                    return 0x0d;
                }
            } else if (stage == 5) {
                return 0x0f;
            } else if (stage == 7) {
                return 0x10;
            }
        }
        int b14 = 0;
        if (is_rng_int(&g->lev.rng, 2) != 0) {
            b14 = is_unlocked(g, 0x10);
        }
        if (is_rng_int(&g->lev.rng, 4) == 0) {
            if (stage == 1) {
                if (st == 0) {
                    return b14 ? 0x14 : 0x11;
                }
            } else if (stage == 3) {
                return 0x1c;
            }
        }
        int b15 = 0, b16 = 0;
        if (is_rng_int(&g->lev.rng, 2) != 0) {
            b15 = is_unlocked(g, 0x11);
        }
        if (is_rng_int(&g->lev.rng, 2) != 0) {
            b16 = is_unlocked(g, 0x12);
        }
        int u22 = is_unlocked(g, 0x22);
        int ta[8] = {2, 1, b15 ? 0x15 : 3, 4, b16 ? 0x13 : 5, 6, 7, u22 ? 0x19 : 8};
        int r2 = is_rng_int(&g->lev.rng, 2) == 0 ? 0x1e : 0x23;
        int tb[8] = {0x22, 0x25, 0x1d, 0x1a, r2, 0x1e, 0x1f, u22 ? 0x19 : 8};
        int idx = stage - 1;
        if (stage == 3 || stage == 1) {
            if (is_rng_int(&g->lev.rng, 2) == 1) {
                is_set_state_flag(g, 4, 1);
                idx = stage;
            } else {
                is_set_state_flag(g, 4, 0);
            }
        } else if (stage == 4 || stage == 2) {
            if (g->lin.flags & 0x10) {
                idx = stage - 2;
            }
        } else if (stage == 9) {
            return 0x3f;
        }
        assert(idx >= 0 && idx <= 7);
        return st == 1 ? tb[idx] : ta[idx];
    }
}

// Level::choose_double_trouble
IS_FN int is_choose_double_trouble(IsGame* g, int stage) {
    int r;
    if (stage == 3 || stage == 4) {
        if (is_rng_int(&g->lev.rng, 0x32) == 0) {
            return 0xe74;
        }
        if (g->challenge == 0x22) {
            return 0xe74;
        }
    } else if (stage == 5) {
        r = (int)is_rng_int(&g->lev.rng, 0x19);
        return r != 0 && g->challenge != 0x22 ? 0 : 0xea6;
    }
    if (stage != 7) {
        return 0;
    }
    r = (int)is_rng_int(&g->lev.rng, 0x28);
    return r != 0 && g->challenge != 0x22 ? 0 : 0xed8;
}

// Level::place_room(const Room&, const RoomConfig::Room*, seed): one descriptor
IS_FN void is_place_room(IsGame* g, const IsRoomGen* r, int cfg, uint32_t seed) {
    IsLevel* L = &g->lev;
    assert(L->n_room < IS_LEVEL_MAX_PLACED && cfg >= 0);
    int i = L->n_room;
    IsDesc* d = &L->desc[i];
    IsRng rng = is_rng(seed, 0xc);
    d->deco_seed = is_rng_next(&rng);
    d->spawn_seed = is_rng_next(&rng);
    d->award_seed = is_rng_next(&rng);
    d->data = cfg;
    d->grid_index = is_lg_cell(r->x, r->y);
    d->safe_index = d->grid_index;
    d->list_index = i;
    d->doors = r->doors;
    int shape = IS_TAB(IS_ROOMCFG)[cfg].shape;
    if (shape == IS_SHAPE_LTL) {
        d->safe_index = d->grid_index + 1;
    }
    int xs[4], ys[4], n = is_place_offsets(shape, xs, ys);
    for (int k = 0; k < n; k++) {
        int c = is_lg_cell(r->x + xs[k], r->y + ys[k]);
        assert(c >= 0);
        L->grid[c] = i;
    }
    L->n_room++;
}

// The level's room type set (Level+0x2160d0): daily challenges pre-fill it, so the
// generator keeps those rooms out
IS_FN int is_marked(IsGame* g, int type) {
    return (g->lin.ch_types >> type) & 1;
}

IS_FN int is_lg_remaining(IsLevelGen* gen, int* out) {
    int n = 0;
    for (int i = 0; i < gen->n_rest; i++) {
        out[n++] = gen->rest[i];
    }
    for (int i = 0; i < gen->n_dead; i++) {
        out[n++] = gen->dead[i];
    }
    return n;
}

IS_FN void is_lg_add_end_room(IsLevelGen* gen, IsRoomGen* r) {
    gen->dead[gen->n_dead++] = r->index;
}

// Level::place_rooms: the special rooms, the remaining rooms' configs and the
// pseudo-descriptors. The blocks mirror the game's control flow (the decompile's labels
// are kept in comments) because the placement order decides the level RNG's draws.
IS_FN IS_NOINLINE int is_place_rooms(IsGame* g, IsLevelGen* gen, int min_diff, int max_diff) {
    IsLevel* L = &g->lev;
    int stage = g->stage;
    int stage_id = is_get_stage_id(stage, g->stage_type);
    int tr_room = -1;           // the shop/treasure descriptor the surprise miniboss uses
    int secret_room = -1;       // the secret room's descriptor
    int mb_placed = 0;          // the miniboss room went into a dead end instead (can)
    int cfg = -1;
    IsRoomGen* nroom = NULL;
    uint32_t saved_seed = 0;
    int r, r2, sub, i;
    for (i = 0; i < IS_LEVEL_CELLS; i++) {
        L->grid[i] = -1;
    }
    L->n_room = 0;
    if (!(g->lin.daily_layout && g->challenge)) {
        if (!((g->challenge || g->lin.daily) && g->lin.d_c9 && g->lin.daily)) {
            goto normal_boss;
        }
    }
    // daily runs with a fixed layout reuse the level's boss descriptor
    if (stage != 11) {
        goto normal_boss;
    }
    L->last_boss = L->desc[0x7f + 7].list_index;
    goto lab_37acb;
normal_boss:
    // LAB_00737803: the boss room, from the level's boss id and double-trouble roll
    {
        int boss = is_choose_boss(g, stage);
        int dt = is_choose_double_trouble(g, stage);
#ifdef IS_LG_DEBUG
        printf("boss id %d dt %d flags %llx\n", boss, dt, (unsigned long long)g->lin.flags);
#endif
        (void)0;
        int tries = 0x33;
        IsRng rng = is_rng(is_rng_next(&L->rng), 0x27);
        for (;;) {
            uint32_t s = is_rng_next(&rng);
            if (dt == 0) {
                cfg = is_random_room(g, s, 1, 0, IS_RT_BOSS, 13, 0, 0xffffffffu, 1, 10, 0,
                    boss);
            } else {
                cfg = is_random_room(g, s, 1, 0, IS_RT_BOSS, 13, (uint32_t)dt,
                    (uint32_t)(dt + 0x31), 1, 10, 0, -1);
            }
            if (--tries == 0) {
                if (cfg < 0) {
                    return 0;
                }
                break;
            }
            if (cfg < 0) {
                return 0;
            }
            if (dt == 0) {
                if ((uint32_t)(IS_TAB(IS_ROOMCFG)[cfg].variant - 0xe74) >= 0x96) {
                    break;
                }
            } else {
                sub = IS_TAB(IS_ROOMCFG)[cfg].subtype;
                int bad = (!is_unlocked(g, 0x10) && sub == 0x14)
                    || (!is_unlocked(g, 0x11) && sub == 0x15)
                    || (!is_unlocked(g, 0x12) && sub == 0x13)
                    || (!is_unlocked(g, 0x44) && sub == 0x2a)
                    || ((!is_unlocked(g, 0x15a) && sub > 0x38 && sub < 0x43)
                        || (!is_unlocked(g, 0x15b) && sub > 0x42 && sub < 0x49));
                if (!bad) {
                    break;
                }
            }
        }
#ifdef IS_LG_DEBUG
        printf("boss cfg %d: variant %d subtype %d shape %d doors %02x\n", cfg,
            IS_TAB(IS_ROOMCFG)[cfg].variant, IS_TAB(IS_ROOMCFG)[cfg].subtype, IS_TAB(IS_ROOMCFG)[cfg].shape,
            IS_TAB(IS_ROOMCFG)[cfg].doors);
#endif
        nroom = is_lg_get_new_boss_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors, 0);
        if (!nroom) {
            return 0;
        }
        L->last_boss = L->n_room;
        L->boss_room_grid = L->n_room;
        is_place_room(g, nroom, cfg, L->rng.seed);
    }
    if (stage == 12) {
        // The Void's several bosses: unused ids, five to eight extra rooms
        // the boss ids the run already has (DAT_0096c160, 37 ints) and the four the Void
        // skips
        int extra = (int)is_rng_int(&L->rng, 4);
        int cand[70], nc = 0;
        for (i = 0; i <= 0x45; i++) {
            int skip = i == 0x3f || i == 0x37 || i == 0x3e || i == 6;
            for (int k = 0; k < 37 && !skip; k++) {
                skip = IS_TAB(IS_LG_USED)[k] == i;
            }
            if (!skip) {
                cand[nc++] = i;
            }
        }
        for (i = nc - 1; i > 0; i--) {
            int j = (int)is_rng_int(&L->rng, (uint32_t)(i + 1)), t = cand[i];
            cand[i] = cand[j];
            cand[j] = t;
        }
        for (int k = 0; k < extra + 5; k++) {
            int tries = 0x33, boss = cand[k];
            for (;;) {
                cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSS, 13, 0,
                    0xffffffffu, 1, 10, 0, boss);
                if (--tries == 0) {
                    if (cfg < 0) {
                        return 0;
                    }
                    break;
                }
                if (cfg < 0) {
                    return 0;
                }
                if ((uint32_t)(IS_TAB(IS_ROOMCFG)[cfg].variant - 0xe74) >= 0x96) {
                    break;
                }
            }
            nroom = is_lg_get_new_boss_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape,
                IS_TAB(IS_ROOMCFG)[cfg].doors, 1);
            if (!nroom) {
                if (k < 5) {
                    return 0;
                }
                break;
            }
            L->last_boss = L->n_room;
            is_place_room(g, nroom, cfg, L->rng.seed);
            if (k == extra + 4) {
                break;
            }
        }
    }
    if (L->curses & 2) {
        // the Labyrinth's second boss, from the next stage; the floor RNG is restored
        uint32_t save = L->rng.seed;
        int boss = is_choose_boss(g, stage + 1);
        int dt = is_choose_double_trouble(g, stage + 1);
        int tries = 0x33;
        for (;;) {
            if (dt == 0) {
                cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSS, 13, 0,
                    0xffffffffu, 1, 10, 0, boss);
            } else {
                cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSS, 13,
                    (uint32_t)dt, (uint32_t)(dt + 0x31), 1, 10, 0, -1);
                break;
            }
            if (--tries == 0) {
                if (cfg < 0) {
                    return 0;
                }
                break;
            }
            if (cfg < 0) {
                return 0;
            }
            if ((uint32_t)(IS_TAB(IS_ROOMCFG)[cfg].variant - 0xe74) >= 0x96) {
                break;
            }
        }
        nroom = is_lg_get_new_boss_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors, 0);
        L->last_boss = L->n_room;
        if (!nroom) {
            return 0;
        }
        is_place_room(g, nroom, cfg, L->rng.seed);
        L->rng = is_rng(save, 0x23);
    }
lab_37acb:
    {
        // the supersecret room
        if (!is_marked(g, IS_RT_SUPERSECRET)) {
            cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_SUPERSECRET, 13, 0,
                0xffffffffu, 1, 10, 0, -1);
            nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
            if (!nroom) {
                return 0;
            }
            is_place_room(g, nroom, cfg, L->rng.seed);
        }
        saved_seed = is_rng_next(&L->rng);
        // the shop, for stages 1-6 (and 7-8 with the shop trinket)
        if (stage < 7 || (stage < 9 && g->lin.trinket_6e)) {
            if (!is_marked(g, IS_RT_SHOP) && g->victory_laps <= 2) {
                int lvl = is_unlocked(g, 0x98) ? 2 : is_unlocked(g, 0x97);
                if (is_unlocked(g, 0x99)) {
                    lvl = 3;
                }
                if (is_unlocked(g, 0x9a)) {
                    lvl = 4;
                }
                r = (int)is_rng_int(&L->rng, 0x100);
                if (r == 0) {
                    lvl = 0xb;
                } else if (lvl > 1 && r == 1) {
                    lvl = 10;
                }
                cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_SHOP, 13, 0,
                    0xffffffffu, 1, 10, 0, lvl);
                nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape,
                    IS_TAB(IS_ROOMCFG)[cfg].doors);
                if (!nroom) {
                    return 0;
                }
                tr_room = L->n_room;
                is_place_room(g, nroom, cfg, L->rng.seed);
            }
            if (stage > 6) {
                goto lab_37bf8;
            }
        } else if (stage < 9) {
            goto lab_398fa;
        } else {
            goto lab_37be4;
        }
        goto lab_38c15;
    }
lab_38c15:
    // the treasure room; the Labyrinth gets a second one
    if (!is_marked(g, IS_RT_TREASURE)) {
        r = (int)is_rng_int(&L->rng, 100);
        if (r == 0) {
            sub = g->lin.trinket_70 ? 3 : 1;
        } else {
            int v = (int)is_rng_int(&L->rng, (uint32_t)(100 / g->lin.trinket_mult));
            if (v < 0xf && g->lin.trinket_52) {
                sub = g->lin.trinket_70 ? 3 : 2;
            } else if (g->lin.challenge_id == 0x13) {
                sub = g->lin.trinket_70 ? 3 : 2;
            } else {
                sub = g->lin.trinket_70 ? 2 : 0;
            }
        }
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_TREASURE, 13, 0,
            0xffffffffu, 1, 10, 0, sub);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        if (!nroom) {
            return 0;
        }
        is_place_room(g, nroom, cfg, L->rng.seed);
        if (L->curses & 2) {
            uint32_t save = L->rng.seed;
            r2 = (int)is_rng_int(&L->rng, 100);
            if (r2 == 0) {
                sub = g->lin.trinket_70 ? 3 : 1;
            } else {
                int v = (int)is_rng_int(&L->rng, (uint32_t)(100 / g->lin.trinket_mult));
                if (v < 0xf && g->lin.trinket_52) {
                    sub = g->lin.trinket_70 ? 3 : 2;
                } else {
                    sub = g->lin.trinket_70 ? 2 : 0;
                }
            }
            cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_TREASURE, 13, 0,
                0xffffffffu, 1, 10, 0, sub);
            nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape,
                IS_TAB(IS_ROOMCFG)[cfg].doors);
            if (!nroom) {
                return 0;
            }
            is_place_room(g, nroom, cfg, L->rng.seed);
            L->rng = is_rng(save, 0x23);
        }
    }
lab_38d44:
    goto lab_specials;
lab_37be4:
    tr_room = -1;
    if (stage < 7) {
        goto lab_38c15;
    }
lab_37bf8:
    if (stage < 9) {
        if (g->lin.trinket_6f) {
            goto lab_38c15;
        }
        goto lab_38d44;
    }
    goto lab_specials;
lab_398fa:
    tr_room = -1;
    if (stage < 7) {
        goto lab_38c15;
    }
    goto lab_37bf8;
lab_specials:
    if (stage >= 11) {
        goto lab_secret;
    }
    {
        // the dice (21) or sacrifice (13) room
        int type;
        r = (int)is_rng_int(&L->rng, 0x32);
        if (r == 0) {
            type = is_marked(g, IS_RT_DICE) ? IS_RT_SACRIFICE : IS_RT_DICE;
        } else {
            r2 = (int)is_rng_int(&L->rng, 5);
            type = r2 == 0 && g->lin.coins > 1
                ? (is_marked(g, IS_RT_DICE) ? IS_RT_SACRIFICE : IS_RT_DICE)
                : IS_RT_SACRIFICE;
        }
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, type, 13, 0, 0xffffffffu, 1, 10,
            0, -1);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        if (is_marked(g, IS_RT_SACRIFICE)) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else {
            r = (int)is_rng_int(&L->rng, 7);
            int skip = r != 0;
            if (skip) {
                r2 = (int)is_rng_int(&L->rng, 4);
                skip = r2 != 0 || g->lin.hearts + g->lin.soul < g->lin.max_hearts;
            }
            if (skip) {
                if (nroom) {
                    is_lg_add_end_room(gen, nroom);
                }
            } else if (nroom) {
                is_place_room(g, nroom, cfg, L->rng.seed);
            }
        }
    }
    {
        // the library (12), its shelf count from the unlocks
        int u15 = is_unlocked(g, 0x97);
        int u16 = is_unlocked(g, 0x98) ? 2 : (u15 & 0xff);
        if (is_unlocked(g, 0x99)) {
            u16 = 3;
        }
        u15 = is_unlocked(g, 0x9a) ? 5 : u16 + 1;
        sub = (int)is_rng_int(&L->rng, (uint32_t)u15);
        cfg = is_random_room(g, is_rng_next(&L->rng), 0, 0, IS_RT_LIBRARY, 13, 0,
            0xffffffffu, 1, 10, 0, sub);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        if (is_marked(g, IS_RT_LIBRARY)) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else {
            r = (int)is_rng_int(&L->rng, 0x14);
            int skip = r != 0;
            if (skip) {
                r2 = (int)is_rng_int(&L->rng, 4);
                skip = r2 != 0 || (is_flag_byte(g, 0x215e69) & 1) == 0;
            }
            if (skip) {
                if (nroom) {
                    is_lg_add_end_room(gen, nroom);
                }
            } else if (nroom) {
                is_place_room(g, nroom, cfg, L->rng.seed);
            }
        }
    }
    {
        // the curse room (10)
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_CURSE, 13, 0,
            0xffffffffu, 1, 10, 0, -1);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        if (is_marked(g, IS_RT_CURSE)) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else {
            r = (int)is_rng_int(&L->rng, 2);
            int skip = r != 0;
            if (skip) {
                r2 = (int)is_rng_int(&L->rng, 4);
                skip = r2 != 0 || (is_flag_byte(g, 0x215e68) & 0x40) == 0;
            }
            if (skip) {
                if (nroom) {
                    is_lg_add_end_room(gen, nroom);
                }
            } else if (nroom) {
                is_place_room(g, nroom, cfg, L->rng.seed);
            }
        }
    }
    {
        // the miniboss room: one of six "boss chamber" variants (each once), or a random
        // one when the player has progressed far enough
        int u16 = is_unlocked(g, 4) ? 0x1e : 0x50;
        if (is_unlocked(g, 0x21)) {
            u16 = 10;
        }
        if (is_unlocked(g, 0x31) || is_unlocked(g, 0x32) || is_unlocked(g, 0x33)
                || is_unlocked(g, 0x34) || is_unlocked(g, 0x35) || is_unlocked(g, 0x37)) {
            u16 = 5;
        }
        int variant = -1, hi = 0;
        if (stage < 3 || (r = (int)is_rng_int(&L->rng, 10)) != 0
                || (is_flag_byte(g, 0x215e6c) & 1) != 0) {
            int flag = is_rng_int(&L->rng, (uint32_t)u16) != 0;
            int vec[6], nv = 0;
            uint64_t fl = g->lin.flags;
            if (!(fl & 0x200)) {
                vec[nv++] = flag ? 0x7d0 : 0x834;
            }
            if (!(fl & 0x400)) {
                vec[nv++] = flag ? 0x7da : 0x83e;
            }
            if (!(fl & 0x800)) {
                vec[nv++] = flag ? 0x7e4 : 0x848;
            }
            if (!(fl & 0x1000)) {
                vec[nv++] = flag ? 0x7ee : 0x852;
            }
            if (!(fl & 0x2000)) {
                vec[nv++] = flag ? 0x802 : 0x866;
            }
            if (!(fl & 0x4000)) {
                vec[nv++] = flag ? 0x80c : 0x870;
            }
            if (nv) {
                variant = vec[is_rng_int(&L->rng, (uint32_t)nv)];
                hi = variant + 9;
            }
        } else {
            is_rng_next(&L->rng);
            variant = 0x8d4;
            hi = 0x8dd;
        }
        if (variant >= 0) {
            cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_MINIBOSS, 13,
                (uint32_t)variant, (uint32_t)hi, 1, 10, 0, -1);
            nroom = cfg >= 0 ? is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape,
                IS_TAB(IS_ROOMCFG)[cfg].doors) : NULL;
        }
        if (is_marked(g, IS_RT_MINIBOSS)) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else {
            r = (int)is_rng_int(&L->rng, 4);
            int skip = r != 0;
            if (skip) {
                r2 = (int)is_rng_int(&L->rng, 3);
                skip = r2 != 0 || stage != 1;
            }
            if (skip) {
                if (nroom) {
                    is_lg_add_end_room(gen, nroom);
                }
            } else if (nroom) {
                is_place_room(g, nroom, cfg, L->rng.seed);
                mb_placed = 1;
                if (variant == 0x834 || variant == 2000) {
                    g->lin.flags |= 0x200;
                }
                if (variant == 0x83e || variant == 0x7da) {
                    g->lin.flags |= 0x400;
                }
                if (variant == 0x848 || variant == 0x7e4) {
                    g->lin.flags |= 0x800;
                }
                if (variant == 0x852 || variant == 0x7ee) {
                    g->lin.flags |= 0x1000;
                }
                if (variant == 0x866 || variant == 0x802) {
                    g->lin.flags |= 0x2000;
                }
                if (variant == 0x870 || variant == 0x80c) {
                    g->lin.flags |= 0x4000;
                }
                if (variant == 0x8d4) {
                    is_set_state_flag(g, 0x20, 1);
                }
            }
        }
    }
    {
        // the challenge room (11)
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_CHALLENGE, 13, 0,
            0xffffffffu, 1, 10, 0, -1);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        int add = 0;
        if (is_marked(g, IS_RT_CHALLENGE)) {
            add = 1;
        } else {
            r = (int)is_rng_int(&L->rng, 2);
            if (r != 0 && stage < 3) {
                add = 1;
            } else if (g->lin.hearts + g->lin.soul < g->lin.max_hearts || stage < 2) {
                add = 1;
            }
        }
        if (add) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else if (nroom) {
            is_place_room(g, nroom, cfg, L->rng.seed);
        }
    }
    {
        // the chest (20) room, or an arcade (9) when the floor already has one; a full
        // wallet and an odd stage give it directly
        int type;
        r = (int)is_rng_int(&L->rng, 10);
        if (r == 0) {
            type = is_marked(g, IS_RT_CHEST) ? IS_RT_ARCADE : IS_RT_CHEST;
        } else {
            r2 = (int)is_rng_int(&L->rng, 3);
            type = r2 == 0 && g->lin.keys > 1
                ? (is_marked(g, IS_RT_CHEST) ? IS_RT_ARCADE : IS_RT_CHEST) : IS_RT_ARCADE;
        }
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, type, 13, 0, 0xffffffffu, 1, 10,
            0, -1);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        int arcade = is_marked(g, IS_RT_ARCADE) || g->lin.coins < 5
            || (stage != 4 && stage != 2 && stage != 8 && stage != 6);
        if (arcade) {
            if (nroom) {
                is_lg_add_end_room(gen, nroom);
            }
        } else if (nroom) {
            is_place_room(g, nroom, cfg, L->rng.seed);
        }
    }
    if (stage < 7) {
        // Isaac's room (18) or the barren room (19)
        int c12 = is_marked(g, IS_RT_ISAACS), c13 = is_marked(g, IS_RT_BARREN);
        r = (int)is_rng_int(&L->rng, 2);
        int type = ((r == 0 || c13) && !c12) ? IS_RT_ISAACS : IS_RT_BARREN;
        cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, type, 13, 0, 0xffffffffu, 1, 10,
            0, -1);
        nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape, IS_TAB(IS_ROOMCFG)[cfg].doors);
        int hurt = 0;
        if (g->lin.soul > 0 || g->lin.hearts > 1) {
            hurt = g->lin.soul < 3 && g->lin.eff_max_hearts < 1;
        } else {
            hurt = 1;
        }
        r = (int)is_rng_int(&L->rng, 0x32);
        int place = r == 0;
        if (!place) {
            r2 = (int)is_rng_int(&L->rng, 5);
            place = r2 == 0 && hurt;
        }
        if (place) {
            if (nroom) {
                is_place_room(g, nroom, cfg, L->rng.seed);
            }
        } else if (nroom) {
            is_lg_add_end_room(gen, nroom);
        }
    }
lab_secret:
    {
        // the secret room (7), with the map-space blacklist
        uint8_t black[IS_LEVEL_CELLS];
        if (!is_marked(g, IS_RT_SECRET)) {
            cfg = is_random_room(g, saved_seed, 1, 0, IS_RT_SECRET, 13, 0, 0xffffffffu, 1,
                10, 0, -1);
            is_build_secret_blacklist(g, black);
            nroom = is_lg_get_new_secret_room(gen, black);
            secret_room = -1;
            if (nroom) {
                secret_room = L->n_room;
                is_place_room(g, nroom, cfg, saved_seed);
            }
        }
        if (g->lin.trinket_66) {
            IsRng rng = is_rng(saved_seed, 1);
            if (!is_marked(g, IS_RT_SECRET)) {
                cfg = is_random_room(g, is_rng_next(&rng), 1, 0, IS_RT_SECRET, 13, 0,
                    0xffffffffu, 1, 10, 0, -1);
                is_build_secret_blacklist(g, black);
                nroom = is_lg_get_new_secret_room(gen, black);
                if (nroom) {
                    secret_room = L->n_room;
                    is_place_room(g, nroom, cfg, saved_seed);
                }
            }
        }
        // the Dark Room's fixed room
        if (g->stage == 11 && g->stage_type == 0) {
            uint32_t seed = is_rng_next(&L->rng);
            cfg = !is_unlocked(g, 0x186) ? is_get_room(g, 0, 1, 3)
                : is_random_room(g, seed, 1, 0, 1, 13, 3, 9, 1, 10, 0, -1);
            nroom = is_lg_get_new_end_room(gen, IS_TAB(IS_ROOMCFG)[cfg].shape,
                IS_TAB(IS_ROOMCFG)[cfg].doors);
            if (!nroom) {
                return 0;
            }
            is_place_room(g, nroom, cfg, seed);
        }
    }
    {
        // every generator room left gets a default room config
        int rem[IS_LEVEL_MAX_GEN], nrem = is_lg_remaining(gen, rem);
        for (int k = 0; k < nrem; k++) {
            IsRoomGen* gr = &gen->room[rem[k]];
            int cell = is_lg_cell(gr->x, gr->y);
            int start = cell >= 0 && L->start_room == cell;
            if (cell < 0 && L->start_room == -1) {
                start = 1;
            }
            if (start && gr->depth == 0) {
                if (g->stage == 11 && g->stage_type == 1) {
                    cfg = is_get_room(g, 0x11, 1, 0);
                } else if (g->stage == 11 && g->stage_type == 0) {
                    cfg = is_get_room(g, 0x10, 1, 0);
                } else {
                    cfg = is_get_room(g, 0, 1, 2);
                }
            } else {
                cfg = is_random_room(g, is_rng_next(&L->rng), 1, stage_id, 1, gr->shape,
                    g->stage == 11 ? 1 : 0, 0xffffffffu, min_diff, max_diff, gr->doors, -1);
            }
            if (cfg < 0) {
                return 0;
            }
            is_place_room(g, gr, cfg, L->rng.seed);
        }
    }
    {
        // the surprise miniboss: a chance to turn the secret or shop/treasure room into
        // one, gated by how many rooms the player has seen
        uint64_t fl = g->lin.flags;
        int can = !mb_placed;
        if ((fl & 0x18000) == 0x18000) {
            can = 0;
        }
        float chance = g->lin.coins < 0x14 ? 1.0f : 1.05f;
        if (fl & 0x40000000ull) {
            fl &= ~0x40000000ull;
            chance = chance + 0.1f;
            g->lin.flags = fl;
        }
        if (fl & 0x80000000ull) {
            chance = chance + 0.02f;
            g->lin.flags = fl & ~0x80000000ull;
        }
        float base = 0.25f;
        if (g->lin.f88 < 5) {
            base = (float)g->lin.f88 * 0.05f;
        }
        g->lin.f88 = 0;
        float f1 = is_rng_float(&L->rng);
        float lim = (chance - base) * 0.33333334f;
        if (f1 < lim && can && secret_room >= 0 && stage > 4) {
            IsRng rng = is_rng(L->rng.seed, 0xc);
            int v = (int)is_rng_int(&rng, 1000);
            L->desc[secret_room].flags |= 0x10;
            can = v == 0;
        }
        float f2 = is_rng_float(&L->rng);
        if (f2 < lim && can && tr_room >= 0 && stage > 3) {
            IsRng rng = is_rng(L->rng.seed, 0xc);
            is_rng_int(&rng, 1000);
            L->desc[tr_room].flags |= 0x10;
        }
    }
    {
        // the pseudo-descriptors: error, black market, dungeon, boss rush, the "?" and
        // Blue Womb's start room
        for (int k = 0; k < 3; k++) {
            IsDesc* d = is_desc(g, IS_TAB(IS_LG_PSEUDO_SLOTS)[k]);
            d->deco_seed = is_rng_next(&L->rng);
            d->spawn_seed = is_rng_next(&L->rng);
            d->award_seed = is_rng_next(&L->rng);
            d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_TAB(IS_LG_PSEUDO_TYPES)[k], 13, 0,
                0xffffffffu, 1, 10, 0, -1);
        }
        IsDesc* d = is_desc(g, -5);
        d->deco_seed = is_rng_next(&L->rng);
        d->spawn_seed = is_rng_next(&L->rng);
        d->award_seed = is_rng_next(&L->rng);
        d->data = g->lin.coll_226 ? is_get_room(g, 0, IS_RT_BOSSRUSH, 0)
            : is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSSRUSH, 13, 0,
                0xffffffffu, 1, 10, 0, -1);
        d = is_desc(g, -7);
        d->deco_seed = is_rng_next(&L->rng);
        d->spawn_seed = is_rng_next(&L->rng);
        d->award_seed = is_rng_next(&L->rng);
        d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSS, 13, 0,
            0xffffffffu, 1, 10, 0, 0x37);
        d = is_desc(g, -8);
        d->deco_seed = is_rng_next(&L->rng);
        d->spawn_seed = is_rng_next(&L->rng);
        d->award_seed = is_rng_next(&L->rng);
        d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, 1, 13, 0, 0xffffffffu,
            1, 10, 0, 1);
    }
    return 1;
}
// Level::get_near_rooms: the room's neighbours (through an open door) and theirs, in a
// std::set: sorted, no duplicates
IS_FN int is_get_near_rooms(IsGame* g, int cell, int* out) {
    int n = 0;
#define IS_NEAR_ADD(v) do { \
        int v_ = (v), at_ = 0; \
        while (at_ < n && out[at_] < v_) at_++; \
        if (at_ == n || out[at_] != v_) { \
            for (int k_ = n; k_ > at_; k_--) out[k_] = out[k_ - 1]; \
            out[at_] = v_; \
            n++; \
        } \
    } while (0)
    IsDesc* d = is_desc(g, cell);
    for (int s = 0; s < 8; s++) {
        int nb = d->neighbor[s];
        if (nb < 0 || (d->doors & (1ull << s)) == 0) {
            continue;
        }
        IsDesc* nd = is_desc(g, nb);
        const IsRoomCfg* c = nd->data < 0 ? NULL : &IS_TAB(IS_ROOMCFG)[nd->data];
        assert(c);
        if (c->type != IS_RT_DEFAULT && nd->visited == 0) {
            continue;
        }
        IS_NEAR_ADD(nb);
        for (int s2 = 0; s2 < 8; s2++) {
            int nb2 = nd->neighbor[s2];
            if (nb2 < 0 || (nd->doors & (1ull << s2)) == 0 || nb2 == cell) {
                continue;
            }
            IsDesc* d2 = is_desc(g, nb2);
            const IsRoomCfg* c2 = d2->data < 0 ? NULL : &IS_TAB(IS_ROOMCFG)[d2->data];
            assert(c2);
            if (c2->type == IS_RT_DEFAULT || d2->visited != 0) {
                IS_NEAR_ADD(nb2);
            }
        }
    }
#undef IS_NEAR_ADD
    return n;
}

// LevelGenerator::has_shape_slot
IS_FN int is_has_shape_slot(int shape, int slot, int alt) {
    int w = IS_TAB(IS_LG_SIZE)[shape][0], h = IS_TAB(IS_LG_SIZE)[shape][1];
    if (h == 1 && (slot == 6 || slot == 4)) {
        return 0;
    }
    if (w == 1 && (slot == 7 || slot == 5)) {
        return 0;
    }
    if ((shape == 5 || shape == 3) && !alt && (slot == 2 || slot == 0 || slot == 6
            || slot == 4)) {
        return 0;
    }
    if (shape != 7 && shape != 2) {
        return 1;
    }
    if (alt) {
        return 1;
    }
    if (slot == 3 || slot == 1) {
        return 0;
    }
    return !(slot == 7 || slot == 5);
}

IS_FN int is_lg_cell(int x, int y) {
    return x < 0 || y < 0 || x > 12 || y > 12 ? -1 : x + y * 13;
}

// LevelGenerator::get_door_target_position: the neighbour cell of a door slot (the
// game's tables; an L room's missing quadrant maps to its own origin, which is not one
// of its cells and so reads as empty)
IS_FN void is_door_target(int x, int y, int shape, int slot, int alt, int* ox, int* oy) {
    int w = IS_TAB(IS_LG_SIZE)[shape][0], h = IS_TAB(IS_LG_SIZE)[shape][1], dx, dy;
    if (!is_has_shape_slot(shape, slot, alt)) {
        *ox = -1;
        *oy = -1;
        return;
    }
    if (shape >= IS_SHAPE_LTL) {
        dx = IS_TAB(IS_LG_DOOR_L)[shape - IS_SHAPE_LTL][slot][0];
        dy = IS_TAB(IS_LG_DOOR_L)[shape - IS_SHAPE_LTL][slot][1];
    } else {
        dx = IS_TAB(IS_LG_DOOR_D)[slot][0];
        dy = IS_TAB(IS_LG_DOOR_D)[slot][1];
        if (slot == 2) {
            dx = w;
        } else if (slot == 3) {
            dy = h;
        } else if (slot == 6) {
            dx = w;
            dy = 1;
        } else if (slot == 7) {
            dx = 1;
            dy = h;
        }
    }
    *ox = x + dx;
    *oy = y + dy;
}

// LevelGenerator::get_door_source_position: the cell of the room the door opens from
IS_FN IS_NOINLINE void is_door_source(int x, int y, int shape, int slot, int alt, int* ox,
        int* oy) {
    int dx = 0, dy = 0;
    // the game's switch has no case for a null or unknown shape: Invalid
    if (!is_has_shape_slot(shape, slot, alt) || shape < IS_SHAPE_1x1 || shape > IS_SHAPE_LBR) {
        *ox = -1;
        *oy = -1;
        return;
    }
    if (shape == 4 || shape == 5) {
        if (slot == 3 || slot == 4 || slot == 6) {
            dy = 1;
        }
    } else if (shape == 6 || shape == 7) {
        if (slot == 5 || slot == 2 || slot == 7) {
            dx = 1;
        }
    } else if (shape == 8) {
        if (slot == 2 || slot == 5) {
            dx = 1;
        } else if (slot == 3 || slot == 4) {
            dy = 1;
        } else if (slot == 6 || slot == 7) {
            dx = 1;
            dy = 1;
        }
    } else if (shape == 9) {
        if (slot == 5 || slot == 0 || slot == 2) {
            dx = 1;
        } else if (slot == 1 || slot == 4 || slot == 3) {
            dy = 1;
        } else {
            dx = 1;
            dy = 1;
        }
    } else if (shape == 10) {
        if (slot > 2) {
            if (slot == 3 || slot == 4) {
                dy = 1;
            } else {
                dx = 1;
                dy = 1;
            }
        }
    } else if (shape == 11) {
        if (slot > 1 && slot != 3) {
            if (slot == 2 || slot == 5) {
                dx = 1;
            } else {
                dx = 1;
                dy = 1;
            }
        }
    } else if (shape == 12) {
        if (slot > 1) {
            if (slot == 2 || slot == 5 || slot == 7) {
                dx = 1;
            } else {
                dy = 1;
            }
        }
    }
    *ox = x + dx;
    *oy = y + dy;
}

// LevelGenerator::get_room_placement_offsets: the cells a shape occupies, relative to
// the position the game stores (an L room's origin is the missing quadrant)
IS_FN int is_place_offsets(int shape, int* xs, int* ys) {
    for (int i = 0; i < IS_TAB(IS_LG_OFF_N)[shape]; i++) {
        xs[i] = IS_TAB(IS_LG_OFF)[shape][i][0];
        ys[i] = IS_TAB(IS_LG_OFF)[shape][i][1];
    }
    return IS_TAB(IS_LG_OFF_N)[shape];
}

IS_FN void is_lg_add_cand(IsRoomGen* v, int* n, int x, int y, int shape, int dir, int slot,
        int tx, int ty, int depth) {
    IsRoomGen* r = &v[(*n)++];
    memset(r, 0, sizeof(*r));
    r->x = x;
    r->y = y;
    r->w = IS_TAB(IS_LG_SIZE)[shape][0];
    r->h = IS_TAB(IS_LG_SIZE)[shape][1];
    r->shape = shape;
    r->dir = dir;
    r->slot = slot;
    r->cx = tx;
    r->cy = ty;
    r->depth = depth;
}

// std::random_shuffle(first, last, rng): for (i = n - 1; i > 0; i--)
// swap(v[i], v[rng.Random(i + 1)])
IS_FN void is_lg_shuffle(IsRng* rng, IsRoomGen* v, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)is_rng_int(rng, (uint32_t)(i + 1));
        IsRoomGen t = v[i];
        v[i] = v[j];
        v[j] = t;
    }
}

// LevelGenerator::get_neighbor_candidates: for every door slot, a plain 1x1 candidate
// and the other shapes the pool offers, at the offsets that line doors up. `allow`
// relaxes the per-shape probability the special-room paths need.
IS_FN void is_lg_get_neighbor_candidates(IsLevelGen* gen, int idx, int allow,
        IsRoomGen* out, int* n_out) {
    IsRoomGen* r = &gen->room[idx];
    *n_out = 0;
    for (int slot = 0; slot < 8; slot++) {
        int tx, ty;
        is_door_target(r->x, r->y, r->shape, slot, 0, &tx, &ty);
        if (tx > 12 || ty < 0 || ty > 12) {
            continue;
        }
        if (!is_lg_pos_free(gen, tx, ty, IS_SHAPE_1x1)) {
            continue;
        }
        int d = slot & 3;
        int dx = d < 2 ? IS_TAB(IS_LG_TRAVEL)[d][0] : 0, dy = d < 2 ? IS_TAB(IS_LG_TRAVEL)[d][1] : 0;
        int sx = (d == 0 || d == 2) ? 0 : -1, sy = (d == 0 || d == 2) ? -1 : 0;
        int px[13], py[13];
        int ax = tx + dx, ay = ty + dy, bx = ax + sx, by = ay + sy;
        px[0] = ax; py[0] = ay;
        px[1] = tx; py[1] = ty;
        px[2] = tx + sx; py[2] = ty + sy;
        px[3] = ax; py[3] = ay;
        px[4] = bx; py[4] = by;
        px[5] = ax; py[5] = ay;
        px[6] = bx; py[6] = by;
        px[7] = ax; py[7] = ay;
        px[8] = bx; py[8] = by;
        px[9] = ax; py[9] = ay;
        px[10] = bx; py[10] = by;
        px[11] = tx; py[11] = ty;
        px[12] = ax; py[12] = ay;
        if (gen->shapes & 2) {
            is_lg_add_cand(out, n_out, tx, ty, IS_SHAPE_1x1, d, slot, tx, ty, r->depth + 1);
        }
        for (int i = 0; i < 13; i++) {
            int draw = (int)is_rng_int(&gen->rng, (uint32_t)IS_TAB(IS_LG_STRIDE)[i]);
            int al = draw == 0 ? 1 : ((gen->shapes & 2) ? allow : 1);
            int sh = IS_TAB(IS_LG_SHAPES)[d][i];
            if (!((gen->shapes >> sh) & 1) || !al) {
                continue;
            }
            if (!is_lg_pos_free(gen, px[i], py[i], sh)) {
                continue;
            }
            is_lg_add_cand(out, n_out, px[i], py[i], sh, d, slot, tx, ty, r->depth + 1);
        }
    }
}

// LevelGenerator::make_new_dead_end
IS_FN int is_lg_make_new_dead_end(IsLevelGen* gen) {
    for (int i = 0; i < gen->n_room; i++) {
        IsRoomGen* cand = gen->cand;
        int n = 0;
        is_lg_get_neighbor_candidates(gen, i, 1, cand, &n);
        for (int k = 0; k < n; k++) {
            IsRoomGen* c = &cand[k];
            if (!is_lg_pos_free(gen, c->x, c->y, c->shape)) {
                continue;
            }
            if (is_lg_count_neighbors(gen, c->cx, c->cy) < 2) {
                is_lg_place(gen, c);
                return 1;
            }
        }
    }
    return 0;
}

// LevelGenerator::make_rooms: breadth/depth-first growth from the centre room, with a
// per-room placement budget and a deque that makes most new rooms continue the branch
IS_FN IS_NOINLINE void is_lg_make_rooms(IsLevelGen* gen, int target) {
    IsRoomGen start;
    memset(&start, 0, sizeof(start));
    start.x = 6;
    start.y = 6;
    start.w = 1;
    start.h = 1;
    start.shape = IS_SHAPE_1x1;
    start.dir = -1;
    start.slot = -1;
    start.cx = -1;
    start.cy = -1;
    start.depth = 0;
    int start_idx = is_lg_place(gen, &start);
    int q[IS_LEVEL_MAX_GEN * 2], qh = IS_LEVEL_MAX_GEN, qt = IS_LEVEL_MAX_GEN;
    q[qt++] = start_idx;
    int placed = 0;
    while (qh != qt) {
        if (target <= placed) {
            break;
        }
        int parent = q[qh++];
        IsRoomGen* cand = gen->cand;
        int n = 0;
        is_lg_get_neighbor_candidates(gen, parent, 0, cand, &n);
        is_lg_shuffle(&gen->rng, cand, n);
        int limit;
        if (parent == start_idx) {
            limit = target < 16 ? (int)is_rng_int(&gen->rng, 2) + 2 : n;
        } else {
            int sum = (int)is_rng_int(&gen->rng, 2) + (int)is_rng_int(&gen->rng, 2)
                + (int)is_rng_int(&gen->rng, 2) + (int)is_rng_int(&gen->rng, 2);
            limit = sum < n ? sum : n;
        }
        int count = 0;
        for (int i = 0; i < n; i++) {
            IsRoomGen* c = &cand[i];
            if (!is_lg_pos_free(gen, c->x, c->y, c->shape)) {
                continue;
            }
            int nb = is_lg_count_neighbors(gen, c->cx, c->cy);
            if (!(nb < 2 || ((gen->is_xl || gen->is_void)
                    && is_rng_int(&gen->rng, 10) == 0))) {
                continue;
            }
            if (!is_lg_placement_valid(gen, c->x, c->y, c->shape)) {
                continue;
            }
            int idx = is_lg_place(gen, c);
            if (is_rng_int(&gen->rng, 3) == 0) {
                q[qt++] = idx;
            } else {
                q[--qh] = idx;
            }
            count++;
            placed++;
            if (target <= placed || limit <= count) {
                break;
            }
        }
    }
}

// LevelGenerator::try_resize_endroom: turn a dead end into the shape a room config needs,
// moving it to the first offset where its cells and doors fit
IS_FN IS_NOINLINE int is_lg_try_resize(IsLevelGen* gen, IsRoomGen* r, int shape, uint64_t doors) {
    int d = r->dir & 3, opp = (d + 2) % 4;
#ifdef IS_LG_DEBUG
    printf("resize shape %d rooms %d: dir %d opp %d conn %d,%d pos %d,%d\n", shape,
        gen->n_room, d, opp, r->cx, r->cy, r->x, r->y);
#endif
    int dx = d < 2 ? IS_TAB(IS_LG_TRAVEL)[d][0] : 0, dy = d < 2 ? IS_TAB(IS_LG_TRAVEL)[d][1] : 0;
    int sx = (d == 0 || d == 2) ? 0 : -1, sy = (d == 0 || d == 2) ? -1 : 0;
    int tx = r->cx, ty = r->cy, ax = tx + dx, ay = ty + dy;
    int px[14], py[14];
    px[0] = tx; py[0] = ty;
    px[1] = ax; py[1] = ay;
    px[2] = tx; py[2] = ty;
    px[3] = tx + sx; py[3] = ty + sy;
    px[4] = ax; py[4] = ay;
    px[5] = ax + sx; py[5] = ay + sy;
    px[6] = ax; py[6] = ay;
    px[7] = ax + sx; py[7] = ay + sy;
    px[8] = ax; py[8] = ay;
    px[9] = ax + sx; py[9] = ay + sy;
    px[10] = ax; py[10] = ay;
    px[11] = ax + sx; py[11] = ay + sy;
    px[12] = tx; py[12] = ty;
    px[13] = ax; py[13] = ay;
    int at = is_lg_cell(r->cx, r->cy);
    int old = at < 0 ? -1 : gen->map[at];
    assert(old >= 0);
    for (int i = 0; i < 14; i++) {
        if (IS_TAB(IS_LG_RESIZE)[d][i] != shape) {
            continue;
        }
        int sl = (i >= 2 && i <= 10 && (i & 1) == 0) ? opp + 4 : opp;
        if ((doors & (1ull << sl)) == 0) {
            continue;
        }
        int xs[4], ys[4], n = is_place_offsets(shape, xs, ys), ok = 1;
#ifdef IS_LG_DEBUG
        printf("  cand %d shape %d sl %d maskbit %d pos %d,%d\n", i, shape, sl,
            (int)((doors >> sl) & 1), px[i], py[i]);
#endif
        for (int k = 0; k < n; k++) {
            int c = is_lg_cell(px[i] + xs[k], py[i] + ys[k]);
            if (c < 0 || (gen->map[c] >= 0 && gen->map[c] != old)) {
                ok = 0;
            }
        }
        if (!ok) {
            continue;
        }
        int nb = 0;
        for (int s2 = 0; s2 < 8; s2++) {
            int t2x, t2y;
            is_door_target(px[i], py[i], shape, s2, 0, &t2x, &t2y);
            int c = is_lg_cell(t2x, t2y);
            int ni = c < 0 ? -1 : gen->map[c];
            if (ni >= 0 && ni != old) {
                nb += gen->room[ni].flag74 == 0;
                if ((doors & (1ull << s2)) == 0) {
                    ok = 0;
                }
            }
        }
#ifdef IS_LG_DEBUG
        printf("   cells ok %d nb %d\n", ok, nb);
#endif
        if (nb >= 2 || !ok) {
            continue;
        }
        int oxs[4], oys[4], on = is_place_offsets(r->shape, oxs, oys);
        for (int k = 0; k < on; k++) {
            int c = is_lg_cell(r->x + oxs[k], r->y + oys[k]);
            assert(c >= 0);
            gen->map[c] = -1;
        }
        for (int k = 0; k < n; k++) {
            int c = is_lg_cell(px[i] + xs[k], py[i] + ys[k]);
            assert(c >= 0);
            gen->map[c] = old;
        }
        int req[8], nreq = r->n_req;
        memcpy(req, r->req, sizeof(req));
        r->x = px[i];
        r->y = py[i];
        r->w = IS_TAB(IS_LG_SIZE)[shape][0];
        r->h = IS_TAB(IS_LG_SIZE)[shape][1];
        r->shape = shape;
        for (int k = 0; k < nreq; k++) {
            is_lg_calc_req(gen, &gen->room[req[k]]);
        }
        is_lg_calc_req(gen, r);
#ifdef IS_LG_DEBUG
        printf("   accept %d at %d,%d doors %llx map108 %d map95 %d map110 %d\n", r->index,
            r->x, r->y, (unsigned long long)r->doors, gen->map[108], gen->map[95],
            gen->map[110]);
#endif
        return 1;
    }
#ifdef IS_LG_DEBUG
    printf("   reject %d\n", r->index);
#endif
    return 0;
}

// LevelGenerator::GetNewEndRoom: resize the first dead end that can take the shape
IS_FN IsRoomGen* is_lg_get_new_end_room(IsLevelGen* gen, int shape, uint64_t doors) {
#ifdef IS_LG_DEBUG
    printf("get_end shape %d dead %d:", shape, gen->n_dead);
    for (int z = 0; z < gen->n_dead; z++) printf(" %d", gen->dead[z]);
    printf("\n");
#endif
    for (int k = 0; k < gen->n_dead; k++) {
        IsRoomGen* r = &gen->room[gen->dead[k]];
        if (is_lg_try_resize(gen, r, shape, doors)) {
            for (int j = k; j + 1 < gen->n_dead; j++) {
                gen->dead[j] = gen->dead[j + 1];
            }
            gen->n_dead--;
#ifdef IS_LG_DEBUG
            printf("  removed %d, dead now %d\n", r->index, gen->n_dead);
#endif
            return r;
        }
    }
    return NULL;
}

// LevelGenerator::determine_boss_room: the dead end farthest from the centre, whose
// parent-side corridor is clear, becomes the boss room
IS_FN void is_lg_determine_boss_room(IsLevelGen* gen, int shape, uint64_t doors) {
    for (int k = 0; k < gen->n_dead; k++) {
        int idx = gen->dead[k];
        IsRoomGen* r = &gen->room[idx];
        if (r->depth <= 1) {
            continue;
        }
        if (gen->is_xl) {
            int x = r->cx, y = r->cy, ok = 1;
            for (int t = 0; t < 3; t++) {
                x += IS_TAB(IS_LG_TRAVEL)[r->dir][0];
                y += IS_TAB(IS_LG_TRAVEL)[r->dir][1];
                int c = is_lg_cell(x, y);
                if (c < 0) {
                    ok = 0;
                } else if (gen->map[c] >= 0 && gen->map[c] != idx) {
                    ok = 0;
                }
                int nb = 0;
                for (int q = 0; q < 4; q++) {
                    int c2 = is_lg_cell(x + IS_TAB(IS_LG_TRAVEL)[q][0], y + IS_TAB(IS_LG_TRAVEL)[q][1]);
                    if (c2 >= 0 && gen->map[c2] >= 0) {
                        nb += gen->map[c2] != idx;
                    }
                }
                if (nb != 0) {
                    ok = 0;
                }
            }
            if (!ok) {
                continue;
            }
        }
        if (is_lg_try_resize(gen, r, shape, doors)) {
            gen->boss = idx;
            for (int j = k; j + 1 < gen->n_dead; j++) {
                gen->dead[j] = gen->dead[j + 1];
            }
            gen->n_dead--;
            return;
        }
    }
}

// LevelGenerator::GetNewBossRoom
IS_FN IsRoomGen* is_lg_get_new_boss_room(IsLevelGen* gen, int shape, uint64_t doors,
        int second) {
    if (!gen->is_xl || gen->boss_count < 1 || second) {
        is_lg_determine_boss_room(gen, shape, doors);
    }
    if (gen->boss < 0) {
        return NULL;
    }
    int iVar2 = gen->boss, count = gen->boss_count;
    if (!is_lg_try_resize(gen, &gen->room[iVar2], shape, doors)) {
        return NULL;
    }
    gen->boss = -1;
    gen->boss_count = count + 1;
    if (gen->is_xl && count + 1 < 2) {
        // a second boss room next to the first, for XL floors
        IsRoomGen* cand = gen->cand;
        int n = 0;
        is_lg_get_neighbor_candidates(gen, iVar2, 0, cand, &n);
        is_lg_shuffle(&gen->rng, cand, n);
        for (int k = 0; k < n; k++) {
            IsRoomGen* c = &cand[k];
            if (!is_lg_pos_free(gen, c->x, c->y, c->shape)) {
                continue;
            }
            if (is_lg_count_neighbors(gen, c->cx, c->cy) >= 2) {
                continue;
            }
            if ((doors & (1ull << c->slot)) == 0) {
                continue;
            }
            int placed = is_lg_place(gen, c);
            gen->boss = placed;
            gen->room[placed].dead_end = 1;
            is_lg_calc_req(gen, &gen->room[placed]);
            gen->room[iVar2].doors |= 1ull << c->slot;
            break;
        }
    }
    return &gen->room[iVar2];
}

// Level::build_secret_room_index_blacklist: cells a secret room may not use (a std::set
// of cell indices in the game; membership is all that matters)
IS_FN void is_build_secret_blacklist(IsGame* g, uint8_t* black) {
    memset(black, 0, IS_LEVEL_CELLS);
    IsLevel* L = &g->lev;
    if (g->stage == 11) {
        int off[4] = {1, -1, 13, -13};
        for (int i = 0; i < 4; i++) {
            unsigned c = (unsigned)(L->start_room + off[i]);
            if (c < IS_LEVEL_CELLS) {
                black[c] = 1;
            }
        }
    }
    for (int i = 0; i < L->n_room; i++) {
        IsDesc* d = &L->desc[i];
        if (d->data < 0 || d->grid_index < 0) {
            continue;
        }
        const IsRoomCfg* c = &IS_TAB(IS_ROOMCFG)[d->data];
        int x = d->grid_index % 13, y = d->grid_index / 13;
        int nbx = IS_TAB(IS_LG_SIZE)[c->shape][0], nby = IS_TAB(IS_LG_SIZE)[c->shape][1];
        int cells[8];
        cells[0] = is_lg_cell(x - 1, y);
        cells[1] = is_lg_cell(x, y - 1);
        cells[2] = is_lg_cell(x + nbx, y);
        cells[3] = is_lg_cell(x, y + nby);
        cells[4] = is_lg_cell(x - 1, y + 1);
        cells[5] = is_lg_cell(x + 1, y - 1);
        cells[6] = is_lg_cell(x + nbx, y + 1);
        cells[7] = is_lg_cell(x + 1, y + nby);
        for (int s = 0; s < 8; s++) {
            int sh = c->shape;
            if (sh == 4) {
                if (s == 7 || s == 5) {
                    continue;
                }
            } else if (sh == 6) {
                if (s == 6 || s == 4) {
                    continue;
                }
            } else if (sh == 1 && s > 3) {
                continue;
            }
            // only a cell a room opens a door into may hold the secret room (plus the
            // boss/supersecret/secret rooms, whose cells are never used)
            if (((c->doors >> s) & 1) != 0 && c->type != IS_RT_BOSS
                    && c->type != IS_RT_SUPERSECRET && c->type != IS_RT_SECRET) {
                continue;
            }
            if (cells[s] >= 0) {
                black[cells[s]] = 1;
            }
        }
    }
}

IS_FN IsDesc* is_desc(IsGame* g, int idx) {
    // Level::GetRoomByIdx: -1..-9 are the special descriptors 128..136, the rest are the
    // room index of the cell
    if (idx < 0) {
        return &g->lev.desc[0x7f - idx];
    }
    int i = idx < IS_LEVEL_CELLS ? g->lev.grid[idx] : -1;
    return i < 0 ? &g->lev.desc[0] : &g->lev.desc[i];
}

// The descriptor whose data is a room config, or NULL
IS_FN const IsRoomCfg* is_desc_cfg(IsGame* g, int idx) {
    IsDesc* d = is_desc(g, idx);
    return d->data < 0 ? NULL : &IS_TAB(IS_ROOMCFG)[d->data];
}

// LevelGenerator::is_pos_free
IS_FN int is_lg_pos_free(IsLevelGen* gen, int x, int y, int shape) {
    IsRoomGen* start = &gen->room[0];
    int reserved = is_lg_cell(start->x, start->y - 1);
    int xs[4], ys[4], n = is_place_offsets(shape, xs, ys);
    for (int i = 0; i < n; i++) {
        int c = is_lg_cell(x + xs[i], y + ys[i]);
        if (gen->is_stage11 && c == reserved) {
            return 0;
        }
        if (c < 0 || gen->map[c] >= 0) {
            return 0;
        }
    }
    return 1;
}

// LevelGenerator::is_placement_valid: every door of the placed shape must meet a door of
// the neighbouring room pointing back at it. The target query passes alt = 1 (741d0b:
// `mov $0x1,%r8d`), so an L room's corner slots 4-7 count here even though has_shape_slot
// rejects them for alt = 0; the neighbour's slots are queried with alt = 0 (741da0).
IS_FN int is_lg_placement_valid(IsLevelGen* gen, int x, int y, int shape) {
    for (int slot = 0; slot < 8; slot++) {
        int sx, sy, tx, ty;
        is_door_source(x, y, shape, slot, 0, &sx, &sy);
        is_door_target(x, y, shape, slot, 1, &tx, &ty);
        int ti = is_lg_cell(tx, ty);
        if (ti < 0 || gen->map[ti] < 0) {
            continue;
        }
        if (sx == -1 && sy == -1) {
            return 0;
        }
        IsRoomGen* nb = &gen->room[gen->map[ti]];
        int ok = 0;
        for (int s2 = 0; s2 < 8 && !ok; s2++) {
            int ax, ay;
            is_door_target(nb->x, nb->y, nb->shape, s2, 0, &ax, &ay);
            ok = ax == sx && ay == sy;
        }
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

// LevelGenerator::count_neighbors
IS_FN int is_lg_count_neighbors(IsLevelGen* gen, int x, int y) {
    int n = 0, self = is_lg_cell(x, y);
    for (int k = 0; k < 4; k++) {
        int c = is_lg_cell(x + IS_TAB(IS_LG_TRAVEL)[k][0], y + IS_TAB(IS_LG_TRAVEL)[k][1]);
        if (c >= 0 && gen->map[c] >= 0 && gen->map[c] != gen->map[self]) {
            n++;
        }
    }
    return n;
}

// LevelGenerator::mark_dead_ends
IS_FN void is_lg_mark_dead_ends(IsLevelGen* gen) {
    for (int i = 1; i < gen->n_room; i++) {
        IsRoomGen* r = &gen->room[i];
        if (is_lg_count_neighbors(gen, r->cx, r->cy) < 2) {
            r->dead_end = 1;
        }
    }
    for (int i = 1; i < gen->n_room; i++) {
        IsRoomGen* r = &gen->room[i];
        if (r->cx == -1 && r->cy == -1) {
            continue;
        }
        int d = (r->dir + 2) % 4;
        int c = is_lg_cell(r->cx + IS_TAB(IS_LG_TRAVEL)[d][0], r->cy + IS_TAB(IS_LG_TRAVEL)[d][1]);
        int idx = c < 0 ? -1 : gen->map[c];
        // A corner door (slots 4-7) of an L room connects diagonally: the game reads the
        // cell between source and target, finds no room, logs "invalid connecting
        // neighbor" and writes rooms[-1].dead_end (out of bounds, no effect on the level)
        if (idx < 0) {
            continue;
        }
        gen->room[idx].dead_end = 0;
    }
}

// LevelGenerator::calc_required_doors(Room&): the door mask and the set of neighbour
// rooms a door leads to
IS_FN void is_lg_calc_req(IsLevelGen* gen, IsRoomGen* r) {
    r->doors = 0;
    r->n_req = 0;
    for (int slot = 0; slot < 8; slot++) {
        int tx, ty;
        is_door_target(r->x, r->y, r->shape, slot, 0, &tx, &ty);
        int c = is_lg_cell(tx, ty);
        if (c < 0 || gen->map[c] < 0) {
            continue;
        }
        r->doors |= 1ull << slot;
        int n = gen->map[c], k = 0;
        while (k < r->n_req && r->req[k] < n) {
            k++;
        }
        if (k < r->n_req && r->req[k] == n) {
            continue;
        }
        for (int j = r->n_req; j > k; j--) {
            r->req[j] = r->req[j - 1];
        }
        r->req[k] = n;
        r->n_req++;
    }
}

// LevelGenerator::calc_required_doors()
IS_FN void is_lg_calc_required_doors(IsLevelGen* gen) {
    gen->n_dead = gen->n_rest = 0;
    is_lg_mark_dead_ends(gen);
    for (int i = 0; i < gen->n_room; i++) {
        is_lg_calc_req(gen, &gen->room[i]);
        if (gen->room[i].dead_end) {
            gen->dead[gen->n_dead++] = i;
        } else {
            gen->rest[gen->n_rest++] = i;
        }
    }
}

// LevelGenerator::sort_dead_ends: largest depth first (a selection sort)
IS_FN void is_lg_sort_dead_ends(IsLevelGen* gen) {
    for (int i = 0; i + 1 < gen->n_dead; i++) {
        int best = gen->dead[i], at = i, v = best;
        for (int j = i + 1; j < gen->n_dead; j++) {
            if (gen->room[v].depth < gen->room[gen->dead[j]].depth) {
                at = j;
                v = gen->dead[j];
            }
        }
        gen->dead[i] = v;
        gen->dead[at] = best;
    }
}

// LevelGenerator::place_room(const Room&): append and claim the map cells
IS_FN int is_lg_place(IsLevelGen* gen, const IsRoomGen* r) {
    assert(gen->n_room < IS_LEVEL_MAX_GEN);
    int idx = gen->n_room;
    gen->room[idx] = *r;
    gen->room[idx].index = idx;
    gen->n_room++;
    int xs[4], ys[4], n = is_place_offsets(r->shape, xs, ys);
    for (int i = 0; i < n; i++) {
        int c = is_lg_cell(r->x + xs[i], r->y + ys[i]);
        assert(c >= 0);
        gen->map[c] = idx;
    }
    return idx;
}

// ---- Level generation: run start and Level::Init ----

// The room pool a query matches without materialising GetRooms' vector: how many rooms
// match, and the bitset of the shapes they offer (generate_dungeon's Generate argument)
IS_FN int is_pool_count(IsGame* g, int stage, int min_diff, int max_diff,
        uint32_t* shapes) {
    IsPoolF f;
    f.type = IS_RT_DEFAULT;
    f.shape = 13;
    f.subtype = -1;
    f.min_var = 0;
    f.max_var = 0xffffffffu;
    f.min_diff = min_diff;
    f.max_diff = max_diff;
    f.doors = 0;
    int n = 0;
    *shapes = 0;
    for (int k = 0;; k++) {
        int s = is_pool_stage(g, stage, k);
        if (s < 0) {
            break;
        }
        int first = IS_TAB(IS_ROOMCFG_RANGE)[s][0], cnt = IS_TAB(IS_ROOMCFG_RANGE)[s][1];
        for (int i = 0; i < cnt; i++) {
            const IsRoomCfg* c = &IS_TAB(IS_ROOMCFG)[first + i];
            if (is_pool_match(c, &f)) {
                n++;
                *shapes |= 1u << c->shape;
            }
        }
    }
    return n;
}

// Seeds::SetStartSeed(unsigned int): 13 stage seeds and the player init seed, drawn from
// an RNG(shift 27) over the start seed
IS_FN void is_seeds_set_start(IsGame* g, uint32_t seed) {
    if (seed == 0) {
        uint32_t v = is_mt_u32(&g->mt);
        seed = v ? v : 1;
    }
    g->seeds.start = seed;
    IsRng r = is_rng(seed, 0x1b);
    for (int i = 0; i < 13; i++) {
        g->seeds.stage[i] = is_rng_next(&r);
    }
    g->seeds.player_init = is_rng_next(&r);
    g->seeds.rng = r;
}

// The run's start: the seeds and RoomConfig's mutable weights (RoomConfig::Load); level
// generation then only resets the pools it uses
IS_FN void is_level_start(IsGame* g, uint32_t start_seed) {
    is_seeds_set_start(g, start_seed);
    for (int i = 0; i < IS_N_ROOMCFG; i++) {
        g->lev.weight[i] = IS_TAB(IS_ROOMCFG)[i].weight;
    }
}

// Level::reset_room_list: blank the descriptors (their per-cell decoration seed vectors
// stay the global MT's business; only the stream position is kept in step)
IS_FN void is_reset_room_list(IsGame* g) {
    IsLevel* L = &g->lev;
    is_rng_next(&L->rng);
    L->grid_used = 0;
    for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
        IsDesc* d = &L->desc[i];
        memset(d, 0, sizeof(*d));
        d->grid_index = -1;
        d->safe_index = -1;
        d->list_index = i;
        d->data = -1;
        d->grid_off = -1;
        for (int k = 0; k < 8; k++) {
            d->neighbor[k] = -1;
        }
        for (int c = 0; c < 448; c++) {
            is_mt_u32(&g->mt);
            is_mt_u32(&g->mt);
        }
    }
}

// Level::CanStageHaveCurseOfLabyrinth
IS_FN int is_can_stage_have_labyrinth(IsGame* g, int stage) {
    return stage % 2 == 1 && stage < 8 && g->difficulty < 2;
}

// LevelGenerator::CreateRoom: a room at a fixed cell with its map cells claimed, then the
// whole graph's doors recomputed
IS_FN int is_lg_create_room(IsLevelGen* gen, int x, int y, int shape, int cx, int cy,
        int dir) {
    IsRoomGen r;
    memset(&r, 0, sizeof(r));
    r.x = x;
    r.y = y;
    r.w = IS_TAB(IS_LG_SIZE)[shape][0];
    r.h = IS_TAB(IS_LG_SIZE)[shape][1];
    r.shape = shape;
    r.slot = -1;
    int idx = is_lg_place(gen, &r);
    gen->room[idx].cx = cx;
    gen->room[idx].cy = cy;
    gen->room[idx].dir = dir;
    is_lg_calc_required_doors(gen);
    return idx;
}

// Level::generate_blue_womb: the Blue Womb's five fixed rooms (the start, a shop, two
// treasure rooms and the boss) and the pseudo-descriptors, the same five rooms every run
IS_FN void is_generate_blue_womb(IsGame* g) {
    IsLevel* L = &g->lev;
    IsLevelGen* gen = &g->scratch.gen;
    memset(gen, 0, sizeof(*gen));
    gen->rng = is_rng(is_rng_next(&L->rng), 0x23);
    gen->shapes = 0x1fff;
    gen->boss = -1;
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        gen->map[i] = -1;
    }
    int r0 = is_lg_create_room(gen, 6, 6, IS_SHAPE_1x2, -1, -1, -1);
    L->last_boss = gen->room[r0].index;
    int r1 = is_lg_create_room(gen, 6, 8, IS_SHAPE_1x1, 6, 8, 3);
    int r2 = is_lg_create_room(gen, 7, 7, IS_SHAPE_1x1, 7, 7, 2);
    int r3 = is_lg_create_room(gen, 5, 7, IS_SHAPE_1x1, 5, 7, 0);
    int r4 = is_lg_create_room(gen, 6, 4, IS_SHAPE_2x2, 6, 5, 1);
    int cfg0 = is_get_room(g, 0xd, IS_RT_DEFAULT, 0);
    int cfg1 = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, IS_RT_SHOP, 1, 0,
        0xffffffffu, 1, 10, (uint32_t)gen->room[r1].doors, -1);
    int cfg2 = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, IS_RT_TREASURE, 1, 0,
        0xffffffffu, 1, 10, (uint32_t)gen->room[r2].doors, -1);
    int cfg3 = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, IS_RT_TREASURE, 1, 0,
        0xffffffffu, 1, 10, (uint32_t)gen->room[r3].doors, -1);
    int cfg4 = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, IS_RT_BOSS, 8, 0,
        0xffffffffu, 1, 10, (uint32_t)gen->room[r4].doors, -1);
    for (int i = 0; i < IS_LEVEL_CELLS; i++) {
        L->grid[i] = -1;
    }
    L->n_room = 0;
    is_place_room(g, &gen->room[r0], cfg0, is_rng_next(&L->rng));
    is_place_room(g, &gen->room[r1], cfg1, is_rng_next(&L->rng));
    is_place_room(g, &gen->room[r2], cfg2, is_rng_next(&L->rng));
    is_place_room(g, &gen->room[r3], cfg3, is_rng_next(&L->rng));
    is_place_room(g, &gen->room[r4], cfg4, is_rng_next(&L->rng));
    {
        // the pseudo-descriptors: error, black market, dungeon, the "?" and the start
        for (int k = 0; k < 3; k++) {
            IsDesc* d = is_desc(g, IS_TAB(IS_LG_PSEUDO_SLOTS)[k]);
            d->deco_seed = is_rng_next(&L->rng);
            d->spawn_seed = is_rng_next(&L->rng);
            d->award_seed = is_rng_next(&L->rng);
            d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_TAB(IS_LG_PSEUDO_TYPES)[k], 13, 0,
                0xffffffffu, 1, 10, 0, -1);
        }
        IsDesc* d = is_desc(g, -7);
        d->deco_seed = is_rng_next(&L->rng);
        d->spawn_seed = is_rng_next(&L->rng);
        d->award_seed = is_rng_next(&L->rng);
        d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_BOSS, 13, 0,
            0xffffffffu, 1, 10, 0, 0x37);
        d = is_desc(g, -9);
        d->deco_seed = is_rng_next(&L->rng);
        d->spawn_seed = is_rng_next(&L->rng);
        d->award_seed = is_rng_next(&L->rng);
        d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0xd, IS_RT_DEFAULT, 13, 0,
            0xffffffffu, 1, 10, 0, 1);
    }
}

// Level::Init's Level+8 roll (its own RNG's first draw): a zero makes the floor "alt";
// the Depths, Womb and Necropolis halves always are, the eighth stage only on a zero
IS_FN int is_level_alt_roll(IsRng* r, int stage) {
    if (is_rng_int(r, 1) != 0) {
        return 0;
    }
    return (stage != 4 && stage != 2 && stage != 6) ? (stage == 8) : 1;
}

// Level::Init
IS_FN IS_NOINLINE void is_level_init(IsGame* g) {
    IsLevel* L = &g->lev;
    int stage = g->stage;
    uint32_t seed = (unsigned)stage < 13 ? g->seeds.stage[stage] : 0;
    L->rng = is_rng(seed, 0x23);
    L->rng2 = is_rng(seed, 2);
    is_reset_room_list(g);
    L->is_alt = (uint8_t)is_level_alt_roll(&L->rng, stage);
    L->heart_picked = 0;
    L->n_room = 0;
    L->start_room = 0x54;
    L->current_room = -1;
    L->prev_room = -1;
    L->last_boss = -1;
    L->boss_room_grid = -1;
    L->placement_seed = 0;
    // the curse roll: a separate RNG stream that generate_dungeon also draws from
    int hard = g->difficulty != 1;
    uint32_t denom = hard ? 80 : 10;
    if (is_unlocked(g, 4)) {
        denom = hard ? 30 : 5;
    }
    if (is_unlocked(g, 0x21)) {
        denom = hard ? 10 : 3;
    }
    if (g->lin.manager_1f0 != 0 || g->lin.daily != 0) {
        denom = hard ? 5 : 2;
    }
    IsRng crng = is_rng(L->rng.seed, 0x23);
    L->curses = 0;
    if (!g->lin.coll_104 && g->lin.challenge_id != 0x12) {
        if (is_rng_int(&crng, denom) == 0) {
            int greed = g->difficulty >= 2;
            switch (is_rng_int(&crng, 6)) {
            case 0:
                if (is_can_stage_have_labyrinth(g, stage)) {
                    L->curses |= 2;
                }
                break;
            case 1: if (!greed) L->curses |= 4; break;
            case 2: L->curses |= 1; break;
            case 3: L->curses |= 8; break;
            case 4: if (!greed) L->curses |= 0x20; break;
            case 5: L->curses |= 0x40; break;
            }
        }
    }
    if (g->challenge != 0) {
        L->curses = ~g->lin.ch_bc & (g->lin.ch_c0 | L->curses);
        if (!is_can_stage_have_labyrinth(g, stage)) {
            L->curses &= ~2u;
        }
    }
    if (stage == 9 || g->victory_laps > 2) {
        L->curses &= ~1u;
    }
    if (stage == 12) {
        for (int id = 1; id <= 17; id++) {
            if (id != 13) {
                is_reset_room_weights(g, id);
            }
        }
    } else {
        is_reset_room_weights(g, is_get_stage_id(stage, g->stage_type));
    }
    if (stage != 9) {
        // generate_dungeon resets the Special pool as well (every special room pick)
        is_reset_room_weights(g, 0);
    }
    assert(g->difficulty < 2);      // greed mode is not simulated
    if (stage == 9) {
        // the Blue Womb has its own fixed dungeon
        is_generate_blue_womb(g);
    } else {
    // Level::generate_dungeon: the room count, the curses, the difficulty range and the
    // pool of room shapes
    int rooms = (int)is_rng_int(&L->rng, 2) + 5 + (stage * 10) / 3;
    if (rooms > 0x13) {
        rooms = 0x14;
    }
    int count = rooms;
    if (L->curses & 2) {
        count = (int)((double)rooms * 1.8);
        if (count > 0x2c) {
            count = 0x2d;
        }
    } else if (L->curses & 4) {
        count = rooms + 4;
    }
    if (g->challenge == 0x15) {
        count = (int)is_rng_int(&L->rng, 5) + 0x28;
    }
    if (stage == 12) {
        count = (int)is_rng_int(&L->rng, 5) + 0x32;
    }
    int hardrooms = (int)is_rng_int(&crng, 2);
    if (g->difficulty == 1) {
        count += 2 + hardrooms;
    }
    int req = ((stage != 1) + 6) - ((L->curses & 2) == 0);
    if (stage == 12) {
        req += 2;
    }
    IsLevelGen* gen = &g->scratch.gen;
    memset(gen, 0, sizeof(*gen));
    gen->rng = is_rng(is_rng_next(&L->rng), 0x23);
    int min_diff, max_diff;
    if (g->difficulty == 1) {
        // hard floors: 5-5, or by chapter parity 10-15 (even stages) / 5-5 (odd)
        max_diff = 5;
        min_diff = 5;
        if (stage < 9) {
            max_diff = (stage & 1) == 0 ? 15 : 5;
            min_diff = (stage & 1) == 0 ? 10 : 5;
        }
    } else {
        // normal floors: 1-5, or by chapter parity 5-10 (even stages) / 1-5 (odd)
        max_diff = 5;
        min_diff = 1;
        if (stage < 9) {
            max_diff = (stage & 1) == 0 ? 10 : 5;
            min_diff = (stage & 1) == 0 ? 5 : 1;
        }
    }
    int stage_id = is_get_stage_id(stage, g->stage_type);
    int pool_n;
    uint32_t shape_bits = 0;
    if (stage == 12) {
        // the Void's pool: GetRooms over every stage 1..17 but 13, difficulty 5-15
        // (the fallback below drops to 1-15, as every floor does)
        pool_n = is_pool_count(g, 1, 5, 0xf, &shape_bits);
        min_diff = 5;
        max_diff = 0xf;
    } else {
        pool_n = is_pool_count(g, stage_id, min_diff, max_diff, &shape_bits);
    }
    if (pool_n < 20) {
        uint32_t bits2 = 0;
        if (stage == 12) {
            pool_n = is_pool_count(g, 1, 1, 0xf, &bits2);
        } else {
            pool_n = is_pool_count(g, stage_id, 1, 0xf, &bits2);
        }
        shape_bits |= bits2;
        min_diff = 1;
        max_diff = 0xf;
    }
    for (int loop = 1;; loop++) {
        is_lg_generate(gen, count, stage == 11, (L->curses & 2) || g->challenge == 0x15,
            stage == 12, shape_bits);
#ifdef IS_LG_DEBUG
        if (loop == 1) {
            for (int z = 0; z < gen->n_room; z++) {
                IsRoomGen* gr = &gen->room[z];
                printf("  gen %d cell %d pos %d,%d shape %d dir %d conn %d,%d depth %d\n",
                    z, is_lg_cell(gr->x, gr->y), gr->x, gr->y, gr->shape, gr->dir, gr->cx,
                    gr->cy, gr->depth);
            }
            printf("  dead order:");
            for (int z = 0; z < gen->n_dead; z++) printf(" %d(d%d)", gen->dead[z],
                gen->room[gen->dead[z]].depth);
            printf("\n");
        }
#endif
        int ok = gen->n_dead >= req && is_place_rooms(g, gen, min_diff, max_diff);
#ifdef IS_LG_DEBUG
        printf("loop %d: count %d req %d rooms %d dead %d ok %d pool %d bits %x\n", loop,
            count, req, gen->n_room, gen->n_dead, ok, pool_n, shape_bits);
#endif
        if (ok) {
            break;
        }
        assert(loop < 1000);
    }
    }
    is_precalc_allowed_doors(g);
    L->placement_seed = is_rng_next(&L->rng);
    // The Void: Delirium's distance spreads outward from the boss room
    if (stage == 12 && L->boss_room_grid >= 0) {
        int near[128], stack[256], sp = 0;
        int gi = L->desc[L->boss_room_grid].grid_index;
        int nn = is_get_near_rooms(g, gi, near);
        for (int i = 0; i < nn; i++) {
            is_desc(g, near[i])->delirium = 1;
            stack[sp++] = near[i];
        }
        while (sp) {
            int cell = stack[--sp];
            IsDesc* d = is_desc(g, cell);
            assert(d->delirium >= 1);
            nn = is_get_near_rooms(g, cell, near);
            for (int i = 0; i < nn; i++) {
                IsDesc* d2 = is_desc(g, near[i]);
                if (d2->delirium < 1) {
                    d2->delirium = d->delirium + 1;
                    stack[sp++] = near[i];
                }
            }
        }
    }
    L->current_room = L->start_room;
    L->prev_room = L->start_room;
    // Room::Init's first-visit flags for the room the level opens in (the level dump is
    // taken after the start room loaded; the rooms slice owns Room::Init). Its
    // VisitedCount is 0, so the flags RNG is seeded with 0 and both Random(2) draws are
    // 0: the room is flagged 0x40, and 0x20 on the boss-floor stages
    int st = stage, ty = g->stage_type;
    IsDesc* sd = &L->desc[L->grid[L->start_room]];
    if (sd->visited == 0) {
        IsRng r = is_rng(sd->deco_seed, 0x23);
        int r1 = (int)is_rng_int(&r, 2), r2 = (int)is_rng_int(&r, 2);
        if ((r1 == 0 && (st == 7 || st == 8
                    || ((uint32_t)(st - 3) < 2 && ty != 2)))
                || (ty == 2 && ((uint32_t)(st - 7) < 2
                    || ((uint32_t)(st - 3) < 2 && g->lin.manager_f0ae == 0)))) {
            sd->flags |= 0x20;
        }
        sd->flags = r2 == 0 ? sd->flags | 0x40 : sd->flags & ~0x40u;
        sd->flags |= 1;     // the empty start room is cleared
    }
}

// Level::get_target_slot: which door slot of the room at `cell` faces direction `dir`
IS_FN int is_get_target_slot(IsGame* g, int cell, int dir) {
    IsDesc* d = is_desc(g, cell);
    int diff = 0, xd = 0, slot;
    if (cell >= 0) {
        diff = cell - d->grid_index;
        xd = diff % 13;
    }
    if (dir == 0) {
        slot = diff >= 13 ? 4 : 0;
    } else if (dir == 2) {
        slot = diff >= 13 ? 6 : 2;
    } else {
        slot = xd < 1 ? dir : dir + 4;
    }
    assert(d->data >= 0);
    uint64_t mask = IS_TAB(IS_ROOMCFG)[d->data].doors;
    if (((mask >> slot) & 1) == 0) {
        slot = dir + 4;
        for (int k = 8; k; k--) {
            if ((mask >> slot) & 1) {
                break;
            }
            slot = (slot + 1) % 8;
        }
    }
    return slot;
}

// Level::can_enter_cell
IS_FN int is_can_enter_cell(IsGame* g, int cell, int dir) {
    assert((unsigned)cell <= 0xa8);
    int slot = is_get_target_slot(g, cell, dir);
    int idx = g->lev.grid[cell];
    assert(idx >= 0);
    return (g->lev.desc[idx].doors >> slot) & 1;
}

// Level::precalc_allowed_doors: the door graph the placed rooms imply
IS_FN IS_NOINLINE void is_precalc_allowed_doors(IsGame* g) {
    IsLevel* L = &g->lev;
    if (L->n_room < 1) {
        for (int i = 0; i < 9; i++) {
            IsDesc* d = &L->desc[128 + i];
            if (d->data >= 0) {
                d->doors = IS_TAB(IS_ROOMCFG)[d->data].doors;
            }
        }
        return;
    }
    for (int k = 0; k < L->n_room; k++) {
        IsDesc* d = &L->desc[k];
        assert(d->data >= 0);
        const IsRoomCfg* c = &IS_TAB(IS_ROOMCFG)[d->data];
        int y = d->grid_index / 13, x = d->grid_index % 13;
        int w = IS_TAB(IS_LG_SIZE)[c->shape][0], h = IS_TAB(IS_LG_SIZE)[c->shape][1];
        int cells[8];
        cells[0] = is_lg_cell(x - 1, y);
        cells[1] = is_lg_cell(x, y - 1);
        cells[2] = is_lg_cell(x + w, y);
        cells[3] = is_lg_cell(x, y + h);
        cells[4] = is_lg_cell(x - 1, y + 1);
        cells[5] = is_lg_cell(x + 1, y - 1);
        cells[6] = is_lg_cell(x + w, y + 1);
        cells[7] = is_lg_cell(x + 1, y + h);
        if (c->shape == IS_SHAPE_LTL) {
            cells[0] = is_lg_cell(x, y);
            cells[1] = cells[0];
        } else if (c->shape == IS_SHAPE_LTR) {
            cells[2] = is_lg_cell(x + 1, y);
            cells[5] = cells[2];
        } else if (c->shape == IS_SHAPE_LBL) {
            cells[4] = is_lg_cell(x, y + 1);
            cells[3] = cells[4];
        } else if (c->shape == IS_SHAPE_LBR) {
            cells[6] = is_lg_cell(x + 1, y + 1);
            cells[7] = cells[6];
        }
        for (int s = 0; s < 8; s++) {
            d->neighbor[s] = (int16_t)cells[s];
            if (cells[s] < 0) {
                continue;
            }
            if (L->grid[cells[s]] >= 0) {
                IsDesc* nb = &L->desc[L->grid[cells[s]]];
                int dir = (s + 2) & 3;
                // the game tests both rooms' *config* door masks here (not the
                // descriptors' bits), which is what lets the secret room claim a door
                // into a neighbour that has not opened onto it
                if (c->type == IS_RT_SECRET && (c->doors & (1ull << s))) {
                    int ts = is_get_target_slot(g, cells[s], dir);
                    if (IS_TAB(IS_ROOMCFG)[nb->data].doors & (1ull << ts)) {
                        d->doors |= 1ull << s;
                        nb->doors |= 1ull << ts;
                    }
                }
                if (is_can_enter_cell(g, cells[s], dir)) {
                    continue;
                }
            }
            d->doors &= ~(1ull << s);
        }
    }
    for (int i = 0; i < 9; i++) {
        IsDesc* d = &L->desc[128 + i];
        if (d->data >= 0) {
            d->doors = IS_TAB(IS_ROOMCFG)[d->data].doors;
        }
    }
}

// ---- Game::Update ----

// Room::PreRenderShadows: the light sources whose glow jitters by Random() and
// RandomUnitVector() (two draws each, every render): burning enemies (EntityFlags
// 0x1000), 0x36, the variant 2 of 10/0xd0/0xe2, fireplaces (0x21) above 1 HP, fire
// projectiles (9.2), 0x107, bombs of variant 8, 0x111.10, and the effects 10 (blue
// flame), 0x33 (hot bomb fire), 0x34 (red candle flame) and 0x70 (hallowed ground). Every
// other light renders without drawing.
IS_FN int is_light_source(int type, int variant, uint64_t flags, float hp) {
    if (type == 1000) {
        return variant == 10 || variant == 0x33 || variant == 0x34 || variant == 0x70;
    }
    if (((uint32_t)(type - 10) < 0x3de && (flags & 0x1000)) || type == 0x36) {
        return 1;
    }
    switch (type) {
    case 10:
    case 0xd0:
    case 0xe2:
        return variant == 2;
    case 0x21:
        return 1.0f < hp;
    case 9:
        return variant == 2;
    case 0x107:
        return 1;
    case 4:
        return variant == 8;
    case 0x111:
        return variant == 10;
    default:
        return 0;
    }
}

// Room::PreRenderShadows' light pass runs with the lighting option on when the room is
// darkened, under the Curse of the Darkness, or on stages 1-6, Sheol (10, type 0), stages
// 7-8 of type 2, and stage 9's boss room
IS_FN int is_render_lights_on(const IsGame* g) {
    int st = g->stage, ty = g->stage_type, lit = 1;
    if ((uint32_t)(st - 1) > 5 && (ty != 0 || st != 10)) {
        lit = (uint32_t)(st - 7) < 2 && ty == 2;
        if (st == 9 && g->room.type == 5) {
            lit = 1;
        }
    }
    return g->lighting && (0.0f < g->darkness || (g->curses & 1) || lit);
}

// Game::Render's draws (every 60 Hz frame renders before it updates): Random(3) for the
// hallucination snapshot while the room's frame count is 30, then the light pass over the
// update list. The values only move sprites, so only the draws are kept.
IS_FN void is_render(IsGame* g) {
    if (is_room_frame_count(g) == 30) {
        is_random_n(&g->mt, 3);
    }
    is_render_light_draws(g);
    is_hook(g, 'R', 0);
}

// One logic frame (two 60 Hz manager frames, each rendering first): the odd frame only
// updates the player (its interpolation update and grid collision); the even frame
// advances the frame counter and runs Level::Update (Room::Update, see is_level_update).
// Walking through a door hands the next frames to RoomTransition, which has no game
// updates of its own: the sim runs the whole walk here, so one call still ends on the
// next 'F' the trace has
IS_FN void is_game_update(IsGame* g, uint32_t held) {
    g->pressed = held & ~g->held;   // Manager::IsActionTriggered's rising edges
    g->held = held;
    while (g->trans_state) {
        // the odd 60 Hz frame renders and only interpolates (no player update while the
        // walk runs), the even one renders and then updates the transition
        is_render(g);
        is_render(g);
        is_transition_frame(g, held);
    }
    // Game::Update's ItemOverlay branch: while a delay-less overlay plays, only the
    // overlay advances and the game renders (two 60 Hz frames per game frame); the call
    // whose animation has ended resumes the game from the frame's level update, so that
    // frame's player interpolation update is skipped and the 'P' covers the pause
    while (g->overlay_state == 2) {
        is_render(g);
        is_render(g);
        if (g->overlay_frame < 34) {
            g->overlay_frame++;     // ItemOverlay::Update's frame of the animation
            continue;
        }
        g->overlay_state = 0;
        g->frame++;
        is_level_update(g, held, 2 * (g->overlay_frame + 1), 0);
        return;
    }
    is_render(g);
    is_player_update(g, held, 1);
    is_hook(g, 'P', 1);
    is_player_collide_with_grid(g, &g->ent[0], 0);
    // Entity_Laser::Interpolate runs update_laser on the odd manager frame. Position is
    // reverted before the next logic update, but fade and rotation changes persist.
    for (int k = 1; k < g->n_order; k++) {
        int s = g->order[k];
        IsEnt* e = &g->ent[s];
        if (e->exists && e->type == 7 && !e->u.laser.first_update) {
            V2 pos = e->pos;
            is_laser_update_laser(g, s, 1);
            e->pos = pos;
        }
    }
    is_render(g);
    g->frame++;
    is_level_update(g, held, 1, 0);
}

// ---- Env: observations ----

// The policy's view of one IsGame, built the same way by the CUDA env and by the
// real-game runner (which imports the game's memory into an IsGame). Segments, in order:
//   self: the player (IS_OBS_SELF)
//   room: shape one-hot, size, live enemies (IS_OBS_ROOM)
//   grid: IS_OBS_W x IS_OBS_H cells from the room's top left, IS_OBS_CELL channels each:
//         blocks walking, pit, hazard, destructible, door; cells outside the room block
//   enemies: the IS_OBS_N_ENEMY nearest live enemies, IS_OBS_ENEMY features each
//   projectiles: the IS_OBS_N_PROJ nearest live projectiles, IS_OBS_PROJ features each
// Positions of records are relative to the player in units of 400 (10 cells), records
// are nearest first (ties in update-list order) and absent ones are zero. IS_OBS_T is
// the stored element type (the CUDA env defines it as bf16 before including this file).
#ifndef IS_OBS_T
#define IS_OBS_T float
#define IS_OBS_SET(p, v) (*(p) = (v))
#endif
#define IS_OBS_SELF 24
#define IS_OBS_ROOM 16
#define IS_OBS_W 28
#define IS_OBS_H 16
#define IS_OBS_CELL 5
#define IS_OBS_N_ENEMY 16
#define IS_OBS_ENEMY 13
#define IS_OBS_N_PROJ 24
#define IS_OBS_PROJ 9
#define IS_OBS_GRID_AT (IS_OBS_SELF + IS_OBS_ROOM)
#define IS_OBS_ENEMY_AT (IS_OBS_GRID_AT + IS_OBS_W * IS_OBS_H * IS_OBS_CELL)
#define IS_OBS_PROJ_AT (IS_OBS_ENEMY_AT + IS_OBS_N_ENEMY * IS_OBS_ENEMY)
#define IS_OBS_SIZE (IS_OBS_PROJ_AT + IS_OBS_N_PROJ * IS_OBS_PROJ)

IS_FN float is_obs_clamp(float v, float lo, float hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

IS_FN void is_obs_put(IS_OBS_T* o, int* i, float v) {
    IS_OBS_SET(&o[*i], v);
    (*i)++;
}

IS_FN int is_obs_live_enemy(const IsEnt* e) {
    return e->exists && !e->dead && is_enemy(e);
}

IS_FN int is_obs_live_proj(const IsEnt* e) {
    return e->exists && !e->dead && e->type == 9;
}

// The k (<= 32) nearest update-list entities of a kind (0 enemies, 1 projectiles)
IS_FN int is_obs_nearest(const IsGame* g, int kind, int* out, int k) {
    float d[32];
    int n = 0;
    V2 at = g->ent[0].pos;
    for (int j = 1; j < g->n_order; j++) {
        int s = g->order[j];
        const IsEnt* e = &g->ent[s];
        if (!(kind == 0 ? is_obs_live_enemy(e) : is_obs_live_proj(e))) {
            continue;
        }
        float dd = v2_dist_sq(e->pos, at);
        if (n == k && dd >= d[k - 1]) {
            continue;
        }
        int i = n < k ? n++ : k - 1;
        while (i > 0 && d[i - 1] > dd) {
            d[i] = d[i - 1];
            out[i] = out[i - 1];
            i--;
        }
        d[i] = dd;
        out[i] = s;
    }
    return n;
}

IS_FN int is_obs_bits(uint32_t v) {
    int n = 0;
    for (; v; v &= v - 1) {
        n++;
    }
    return n;
}

// One grid cell's channels: blocks walking, pit, hazard, destructible, door
IS_FN void is_obs_cell(const IsRoom* r, int x, int y, IS_OBS_T* o, int* i) {
    if (x >= r->w || y >= r->h) {
        float out[IS_OBS_CELL] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < IS_OBS_CELL; c++) {
            is_obs_put(o, i, out[c]);
        }
        return;
    }
    int k = x + y * r->w, c = is_grid_collision(r, k), t = r->grid[k].type;
    is_obs_put(o, i, c == IS_GC_OBJECT || c == IS_GC_SOLID || c == IS_GC_WALL);
    is_obs_put(o, i, c == IS_GC_PIT);
    is_obs_put(o, i, t == IS_GRID_SPIKES || t == IS_GRID_SPIKES_ONOFF || t == IS_GRID_FIREPLACE);
    is_obs_put(o, i, t == IS_GRID_ROCK || t == IS_GRID_ROCKT || t == IS_GRID_ROCK_BOMB
        || t == IS_GRID_ROCK_ALT || t == IS_GRID_ROCK_SS || t == IS_GRID_TNT
        || t == IS_GRID_POOP);
    is_obs_put(o, i, t == IS_GRID_DOOR);
}

IS_FN IS_NOINLINE void is_observe(const IsGame* g, IS_OBS_T* o) {
    const IsEnt* pe = &g->ent[0];
    const IsPlayer* p = &g->player;
    const IsRoom* r = &g->room;
    int i = 0;
    // self
    is_obs_put(o, &i, is_obs_clamp((pe->pos.x - r->left) / (r->right - r->left), 0, 1));
    is_obs_put(o, &i, is_obs_clamp((pe->pos.y - r->top) / (r->bottom - r->top), 0, 1));
    is_obs_put(o, &i, pe->vel.x / 8.0f);
    is_obs_put(o, &i, pe->vel.y / 8.0f);
    is_obs_put(o, &i, p->hearts / 24.0f);
    is_obs_put(o, &i, p->max_hearts / 24.0f);
    is_obs_put(o, &i, p->soul_hearts / 24.0f);
    is_obs_put(o, &i, is_obs_bits((uint32_t)p->black_hearts) / 12.0f);
    is_obs_put(o, &i, p->eternal_hearts);
    is_obs_put(o, &i, p->golden_hearts / 12.0f);
    is_obs_put(o, &i, p->bone_hearts / 12.0f);
    is_obs_put(o, &i, is_obs_clamp(p->damage_cooldown / 60.0f, 0, 2));
    float fd = p->max_fire_delay > 0 ? (float)p->fire_delay / p->max_fire_delay : 0.0f;
    is_obs_put(o, &i, is_obs_clamp(fd, 0, 1));
    is_obs_put(o, &i, p->max_fire_delay / 20.0f);
    is_obs_put(o, &i, p->damage / 10.0f);
    is_obs_put(o, &i, p->shot_speed / 2.0f);
    is_obs_put(o, &i, p->move_speed / 2.0f);
    is_obs_put(o, &i, p->luck / 10.0f);
    is_obs_put(o, &i, p->tear_height / -40.0f);
    is_obs_put(o, &i, p->num_coins / 99.0f);
    is_obs_put(o, &i, p->num_bombs / 99.0f);
    is_obs_put(o, &i, p->num_keys / 99.0f);
    is_obs_put(o, &i, p->can_fly);
    is_obs_put(o, &i, is_obs_clamp((g->frame - g->room_start) / 900.0f, 0, 1));
    // room
    int enemies = 0;
    for (int j = 1; j < g->n_order; j++) {
        enemies += is_obs_live_enemy(&g->ent[g->order[j]]);
    }
    for (int s = 1; s <= 12; s++) {
        is_obs_put(o, &i, r->shape == s);
    }
    is_obs_put(o, &i, r->w / (float)IS_OBS_W);
    is_obs_put(o, &i, r->h / (float)IS_OBS_H);
    is_obs_put(o, &i, enemies / 16.0f);
    is_obs_put(o, &i, enemies == 0);
    // grid
    for (int y = 0; y < IS_OBS_H; y++) {
        for (int x = 0; x < IS_OBS_W; x++) {
            is_obs_cell(r, x, y, o, &i);
        }
    }
    // enemies, then projectiles; absent records are zero
    int near[32];
    int n = is_obs_nearest(g, 0, near, IS_OBS_N_ENEMY);
    for (int k = n; k < IS_OBS_N_ENEMY; k++) {
        near[k] = -1;
    }
    for (int k = 0; k < IS_OBS_N_ENEMY; k++) {
        if (near[k] < 0) {
            for (int c = 0; c < IS_OBS_ENEMY; c++) {
                is_obs_put(o, &i, 0.0f);
            }
            continue;
        }
        const IsEnt* e = &g->ent[near[k]];
        is_obs_put(o, &i, 1.0f);
        is_obs_put(o, &i, (e->pos.x - pe->pos.x) / 400.0f);
        is_obs_put(o, &i, (e->pos.y - pe->pos.y) / 400.0f);
        is_obs_put(o, &i, e->vel.x / 8.0f);
        is_obs_put(o, &i, e->vel.y / 8.0f);
        is_obs_put(o, &i, e->max_hp > 0 ? is_obs_clamp(e->hp / e->max_hp, 0, 1) : 0);
        is_obs_put(o, &i, is_obs_clamp(e->max_hp / 100.0f, 0, 10));
        is_obs_put(o, &i, e->size / 40.0f);
        is_obs_put(o, &i, e->u.npc.boss);
        is_obs_put(o, &i, e->grid_coll == IS_EGC_NONE || e->grid_coll == IS_EGC_WALLS);
        is_obs_put(o, &i, e->invincible);
        is_obs_put(o, &i, e->u.npc.state == 1);
        is_obs_put(o, &i, e->coll_damage > 0);
    }
    n = is_obs_nearest(g, 1, near, IS_OBS_N_PROJ);
    for (int k = n; k < IS_OBS_N_PROJ; k++) {
        near[k] = -1;
    }
    for (int k = 0; k < IS_OBS_N_PROJ; k++) {
        if (near[k] < 0) {
            for (int c = 0; c < IS_OBS_PROJ; c++) {
                is_obs_put(o, &i, 0.0f);
            }
            continue;
        }
        const IsEnt* e = &g->ent[near[k]];
        is_obs_put(o, &i, 1.0f);
        is_obs_put(o, &i, (e->pos.x - pe->pos.x) / 400.0f);
        is_obs_put(o, &i, (e->pos.y - pe->pos.y) / 400.0f);
        is_obs_put(o, &i, e->vel.x / 8.0f);
        is_obs_put(o, &i, e->vel.y / 8.0f);
        is_obs_put(o, &i, e->u.proj.height / -100.0f);
        is_obs_put(o, &i, e->u.proj.falling_speed / 10.0f);
        is_obs_put(o, &i, e->size / 40.0f);
        is_obs_put(o, &i, e->u.proj.scale);
    }
    assert(i == IS_OBS_SIZE);
}
