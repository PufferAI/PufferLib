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

// One grid entity (GridEntity* at Room+0x30) or an empty cell
typedef struct IsGrid {
    int8_t type;        // GridEntity+0x8, IS_GRID_NULL when the cell has no grid entity
    int8_t coll;        // GridEntity+0x40 CollisionClass
    int16_t path;       // Room+0xe98 grid path weight (collision fallback without entity)
} IsGrid;

typedef struct IsRoom {
    int type, shape;    // Room+0x10, RoomConfig shape
    int w, h;           // Room+0x14, +0x18
    float left, top, right, bottom;  // Room+0x1c..+0x28 position clamp
    float water;        // Room+0x41ac, Room::HasWater when > 0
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

// RoomConfig::Room, the fields level generation reads (build/isaac/isaac_data.h)
typedef struct IsRoomCfg {
    uint16_t variant, subtype;  // +0x08, +0x0c
    uint8_t type;               // +0x04 eRoomType
    uint8_t shape;              // +0x3c eRoomShape
    uint8_t diff;               // +0x18 eDifficulty
    uint8_t doors;              // +0x28 AllowedDoors (DoorSlot bits)
    float weight;               // +0x1c base weight; +0x20 is the generator's mutable copy
} IsRoomCfg;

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
    int shop_idx, shop_disc;    // +0x108, +0x10c
    int delirium;               // +0x110 DeliriumDistance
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
} IsLevelGen;

// Seeds: the run's start seed, its per-stage seeds and the player init seed
typedef struct IsSeeds {
    uint32_t start;         // Seeds+0x04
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
    float weight[IS_N_ROOMCFG]; // RoomConfig::Room +0x20, the generator's mutable weights
} IsLevel;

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
    IsRoom room;
    uint8_t room_loaded;    // Room+0 set once Room::Init has placed the room's entities
    uint8_t room_first_visit;   // Room+1
    int room_start;         // Room+0x159c game frame the room began (Room::GetFrameCount)
    int next_index;         // Room+0x15c8, the next spawned entity's Index
    int n_order;
    int16_t order[IS_MAX_ENT];
    IsEnt ent[IS_MAX_ENT];
    IsPlayer player;
    IsLevel lev;            // the floor's room descriptors (Level::Init)
    IsLevelIn lin;          // the run state level generation reads
    IsSeeds seeds;          // the run's seeds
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

static int is_has_shape_slot(int shape, int slot, int alt);
static int is_lg_cell(int x, int y);
static void is_door_source(int x, int y, int shape, int slot, int alt, int* ox, int* oy);
static void is_lg_make_rooms(IsLevelGen* gen, int target);
static int is_lg_make_new_dead_end(IsLevelGen* gen);
static void is_lg_calc_required_doors(IsLevelGen* gen);
static void is_lg_sort_dead_ends(IsLevelGen* gen);
static IsRoomGen* is_lg_get_new_end_room(IsLevelGen* gen, int shape, uint64_t doors);
static IsRoomGen* is_lg_get_new_boss_room(IsLevelGen* gen, int shape, uint64_t doors,
        int second);
static IsRoomGen* is_lg_get_new_secret_room(IsLevelGen* gen, const uint8_t* black);
static int is_lg_try_resize(IsLevelGen* gen, IsRoomGen* r, int shape, uint64_t doors);
static void is_build_secret_blacklist(IsGame* g, uint8_t* black);
static int is_get_near_rooms(IsGame* g, int cell, int* out);
static int is_get_stage_id(int stage, int type);
static int is_choose_boss(IsGame* g, int stage);
static int is_choose_double_trouble(IsGame* g, int stage);
static void is_place_room(IsGame* g, const IsRoomGen* r, int cfg, uint32_t seed);
static int is_place_rooms(IsGame* g, IsLevelGen* gen, int min_diff, int max_diff);
static IsDesc* is_desc(IsGame* g, int idx);
static int is_get_target_slot(IsGame* g, int cell, int dir);
static int is_can_enter_cell(IsGame* g, int cell, int dir);
static void is_precalc_allowed_doors(IsGame* g);
static void is_reset_room_list(IsGame* g);
static void is_level_init(IsGame* g);
static void is_level_start(IsGame* g, uint32_t start_seed);
static void is_door_target(int x, int y, int shape, int slot, int alt, int* ox, int* oy);
static int is_place_offsets(int shape, int* xs, int* ys);
static int is_lg_pos_free(IsLevelGen* gen, int x, int y, int shape);
static int is_lg_count_neighbors(IsLevelGen* gen, int x, int y);
static int is_lg_placement_valid(IsLevelGen* gen, int x, int y, int shape);
static int is_lg_place(IsLevelGen* gen, const IsRoomGen* r);
static void is_lg_calc_req(IsLevelGen* gen, IsRoomGen* r);
static void is_lg_get_neighbor_candidates(IsLevelGen* gen, int idx, int allow,
        IsRoomGen* out, int* n_out);

// eRoomShape sizes in grid cells, LevelGenerator::get_room_size
static const uint8_t IS_LG_SIZE[13][2] = {{0, 0}, {1, 1}, {1, 1}, {1, 1}, {1, 2}, {1, 2},
    {2, 1}, {2, 1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {2, 2}};

// LevelGenerator::travel: left, up, right, down
static const int8_t IS_LG_TRAVEL[4][2] = {{-1, 0}, {0, -1}, {1, 0}, {0, 1}};

// LevelGenerator::GetNewSecretRoom: score the empty cells next to rooms and pick one
static IsRoomGen* is_lg_get_new_secret_room(IsLevelGen* gen, const uint8_t* black) {
    int cand[IS_LEVEL_CELLS], n = 0, best = 0;
    for (int cell = 0; cell < IS_LEVEL_CELLS; cell++) {
        if (gen->map[cell] >= 0 || black[cell]) {
            continue;
        }
        int x = cell % 13, y = cell / 13;
        int score = (int)is_rng_int(&gen->rng, 5) + 10;
        int nb = 0;
        for (int k = 0; k < 4; k++) {
            int c = is_lg_cell(x + IS_LG_TRAVEL[k][0], y + IS_LG_TRAVEL[k][1]);
            if (c < 0 || gen->map[c] < 0) {
                continue;
            }
            IsRoomGen* r = &gen->room[gen->map[c]];
            int tx, ty;
            is_door_target(r->x, r->y, r->shape, (k + 2) & 3, 0, &tx, &ty);
            if (tx == -1 && ty == 0) {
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
    }
    if (n == 0) {
        return NULL;
    }
    int cell = cand[is_rng_int(&gen->rng, (uint32_t)n)];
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
    r.cy = 0;
    r.flag74 = 1;
    int idx = is_lg_place(gen, &r);
    is_lg_calc_req(gen, &gen->room[idx]);
    for (int k = 0; k < 4; k++) {
        int c = is_lg_cell(r.x + IS_LG_TRAVEL[k][0], r.y + IS_LG_TRAVEL[k][1]);
        if (c >= 0 && gen->map[c] >= 0) {
            is_lg_calc_req(gen, &gen->room[gen->map[c]]);
        }
    }
    return &gen->room[idx];
}

// LevelGenerator::Generate: (re)build the floor's room graph
static void is_lg_generate(IsLevelGen* gen, int target, int is11, int xl, int isvoid,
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
static int is_pool_match(const IsRoomCfg* c, const IsPoolF* f) {
    return c->type == f->type && (f->shape == 13 || c->shape == f->shape)
        && (uint32_t)c->variant >= f->min_var && (uint32_t)c->variant <= f->max_var
        && c->diff >= f->min_diff && c->diff <= f->max_diff
        && f->doors == (f->doors & c->doors)
        && (f->subtype == -1 || c->subtype == f->subtype);
}

// The config stages RoomConfig::GetRooms walks for one query: the stage itself, or every
// room stage in order for The Void (RoomConfig::GetRandomRoom's stage != 0 case)
static int is_pool_stage(IsGame* g, int stage, int k) {
    if (g->stage == 12 && stage != 0) {
        return k < 17 ? (k < 12 ? k + 1 : k + 2) : -1;
    }
    return k == 0 ? stage : -1;
}

static void is_reset_room_weights(IsGame* g, int stage) {
    int first = IS_ROOMCFG_RANGE[stage][0], n = IS_ROOMCFG_RANGE[stage][1];
    for (int i = 0; i < n; i++) {
        g->lev.weight[first + i] = IS_ROOMCFG[first + i].weight;
    }
}

// RoomConfig::GetRoom(eStage, eRoomType, variant): the first exact match
static int is_get_room(IsGame* g, int stage, int type, int variant) {
    (void)g;
    int first = IS_ROOMCFG_RANGE[stage][0], n = IS_ROOMCFG_RANGE[stage][1];
    for (int i = 0; i < n; i++) {
        if (IS_ROOMCFG[first + i].type == type && IS_ROOMCFG[first + i].variant == variant) {
            return first + i;
        }
    }
    return -1;
}

// RoomConfig::GetRandomRoom: a weighted pick over the matching rooms, preferring rooms
// whose door mask matches exactly when the caller requires specific doors
static int is_random_room(IsGame* g, uint32_t seed, int lower, int stage, int type,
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
        int first = IS_ROOMCFG_RANGE[s][0], n = IS_ROOMCFG_RANGE[s][1];
        for (int i = 0; i < n; i++) {
            if (!is_pool_match(&IS_ROOMCFG[first + i], &f)) {
                continue;
            }
            float w = g->lev.weight[first + i];
            if (f.doors != 0 && f.doors == IS_ROOMCFG[first + i].doors) {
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
    for (int k = 0; pick < 0; k++) {
        int s = is_pool_stage(g, stage, k);
        if (s < 0) {
            break;
        }
        int first = IS_ROOMCFG_RANGE[s][0], n = IS_ROOMCFG_RANGE[s][1];
        for (int i = 0; i < n; i++) {
            const IsRoomCfg* c = &IS_ROOMCFG[first + i];
            if (!is_pool_match(c, &f) || (want_exact && f.doors != c->doors)) {
                continue;
            }
            acc += g->lev.weight[first + i];
            if (!(acc <= lim)) {
                pick = first + i;
                break;
            }
        }
    }
    if (pick >= 0 && lower) {
        float w = g->lev.weight[pick] * 0.1f;
        g->lev.weight[pick] = 1e-07f <= w ? w : 1e-07f;
    }
    return pick;
}

// RoomConfig::GetStageID
static int is_get_stage_id(int stage, int type) {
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

static int is_flag_byte(IsGame* g, int addr) {
    return (int)((g->lin.flags >> ((addr - 0x215e68) * 8)) & 0xff);
}

// PersistentGameData::Unlocked: the save's unlock byte, or the debug-run shortcut
static int is_unlocked(IsGame* g, int id) {
    assert(id < IS_MAX_UNLOCKED);
    if (g->lin.unlocked[id]) {
        return 1;
    }
    if (g->lin.manager_mode == 2) {
        return g->lin.daily == 0 ? g->lin.ea5 : 1;
    }
    return 0;
}

// Game::SetStateFlag
static void is_set_state_flag(IsGame* g, int bit, int val) {
    assert(bit <= 0x2b);
    if (val) {
        g->lin.flags |= 1ull << bit;
    } else {
        g->lin.flags &= ~(1ull << bit);
    }
}

// Level::choose_boss
static int is_choose_boss(IsGame* g, int stage) {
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
        static const int daily[8] = {0, 0x3c, 0x2b, 0x32, 0x17, 0x33, 0, 0xf};
        if (stage < 8 && daily[stage]) {
            return daily[stage];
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
        (void)is_rng_int(&g->lev.rng, 2);
        int al = (g->lin.flags & 0x100000ull) != 0;
        switch (stage) {
        case 1: return al ? 0x3c : 0x3d;
        case 2: return al ? 0x3d : 0x3c;
        case 3: if (al) return 0x39; break;
        case 4: if (!al) return 0x39; break;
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
            case 3: return al ? 0x34 : 0x32;
            case 4: return al ? 0x32 : 0x34;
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
static int is_choose_double_trouble(IsGame* g, int stage) {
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
static void is_place_room(IsGame* g, const IsRoomGen* r, int cfg, uint32_t seed) {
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
    int shape = IS_ROOMCFG[cfg].shape;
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
static int is_marked(IsGame* g, int type) {
    return (g->lin.ch_types >> type) & 1;
}

static int is_lg_remaining(IsLevelGen* gen, int* out) {
    int n = 0;
    for (int i = 0; i < gen->n_rest; i++) {
        out[n++] = gen->rest[i];
    }
    for (int i = 0; i < gen->n_dead; i++) {
        out[n++] = gen->dead[i];
    }
    return n;
}

static void is_lg_add_end_room(IsLevelGen* gen, IsRoomGen* r) {
    gen->dead[gen->n_dead++] = r->index;
}

// Level::place_rooms: the special rooms, the remaining rooms' configs and the
// pseudo-descriptors. The blocks mirror the game's control flow (the decompile's labels
// are kept in comments) because the placement order decides the level RNG's draws.
static int is_place_rooms(IsGame* g, IsLevelGen* gen, int min_diff, int max_diff) {
    IsLevel* L = &g->lev;
    int stage = g->stage;
    int stage_id = is_get_stage_id(stage, g->stage_type);
    int tr_room = -1;           // the shop/treasure descriptor the surprise miniboss uses
    int secret_room = -1;       // the secret room's descriptor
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
                if ((uint32_t)(IS_ROOMCFG[cfg].variant - 0xe74) >= 0x96) {
                    break;
                }
            } else {
                sub = IS_ROOMCFG[cfg].subtype;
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
            IS_ROOMCFG[cfg].variant, IS_ROOMCFG[cfg].subtype, IS_ROOMCFG[cfg].shape,
            IS_ROOMCFG[cfg].doors);
#endif
        nroom = is_lg_get_new_boss_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors, 0);
        if (!nroom) {
            return 0;
        }
        L->last_boss = L->n_room;
        L->boss_room_grid = L->n_room;
        is_place_room(g, nroom, cfg, L->rng.seed);
    }
    if (stage == 12) {
        // The Void's several bosses: unused ids, five to eight extra rooms
        static const int used[37] = {60, 43, 50, 23, 67, 69, 61, 57, 44, 64, 56, 65, 47, 45,
            43, 50, 52, 9, 10, 18, 32, 36, 27, 13, 14, 20, 17, 28, 2, 1, 21, 3, 4, 34, 37,
            29, 26};
        int extra = (int)is_rng_int(&L->rng, 4);
        int cand[70], nc = 0;
        for (i = 0; i <= 0x45; i++) {
            int skip = i == 0x3f || i == 0x37 || i == 0x3e || i == 6;
            for (int k = 0; k < 37 && !skip; k++) {
                skip = used[k] == i;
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
                if ((uint32_t)(IS_ROOMCFG[cfg].variant - 0xe74) >= 0x96) {
                    break;
                }
            }
            nroom = is_lg_get_new_boss_room(gen, IS_ROOMCFG[cfg].shape,
                IS_ROOMCFG[cfg].doors, 1);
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
            if ((uint32_t)(IS_ROOMCFG[cfg].variant - 0xe74) >= 0x96) {
                break;
            }
        }
        nroom = is_lg_get_new_boss_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors, 0);
        L->last_boss = L->n_room;
        if (!nroom) {
            return 0;
        }
        is_place_room(g, nroom, cfg, L->rng.seed);
        L->rng = is_rng(save, 0x23);
    }
lab_37acb:
    {
        saved_seed = is_rng_next(&L->rng);
        // the supersecret room
        if (!is_marked(g, IS_RT_SUPERSECRET)) {
            cfg = is_random_room(g, is_rng_next(&L->rng), 1, 0, IS_RT_SUPERSECRET, 13, 0,
                0xffffffffu, 1, 10, 0, -1);
            nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
            if (!nroom) {
                return 0;
            }
            is_place_room(g, nroom, cfg, L->rng.seed);
        }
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
                nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape,
                    IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
            nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape,
                IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
                vec[nv++] = flag ? 0x834 : 0x7d0;
            }
            if (!(fl & 0x400)) {
                vec[nv++] = flag ? 0x83e : 0x7da;
            }
            if (!(fl & 0x800)) {
                vec[nv++] = flag ? 0x848 : 0x7e4;
            }
            if (!(fl & 0x1000)) {
                vec[nv++] = flag ? 0x852 : 0x7ee;
            }
            if (!(fl & 0x2000)) {
                vec[nv++] = flag ? 0x866 : 0x802;
            }
            if (!(fl & 0x4000)) {
                vec[nv++] = flag ? 0x870 : 0x80c;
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
            nroom = cfg >= 0 ? is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape,
                IS_ROOMCFG[cfg].doors) : NULL;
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
        nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape, IS_ROOMCFG[cfg].doors);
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
            nroom = is_lg_get_new_end_room(gen, IS_ROOMCFG[cfg].shape,
                IS_ROOMCFG[cfg].doors);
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
        int can = 1;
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
        static const int types[3] = {IS_RT_ERROR, IS_RT_BLACK_MARKET, IS_RT_DUNGEON};
        static const int slots[3] = {-2, -6, -4};
        for (int k = 0; k < 3; k++) {
            IsDesc* d = is_desc(g, slots[k]);
            d->deco_seed = is_rng_next(&L->rng);
            d->spawn_seed = is_rng_next(&L->rng);
            d->award_seed = is_rng_next(&L->rng);
            d->data = is_random_room(g, is_rng_next(&L->rng), 1, 0, types[k], 13, 0,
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
static int is_get_near_rooms(IsGame* g, int cell, int* out) {
    int n = 0;
    IsDesc* d = is_desc(g, cell);
    for (int s = 0; s < 8; s++) {
        int nb = d->neighbor[s];
        if (nb < 0 || (d->doors & (1ull << s)) == 0) {
            continue;
        }
        IsDesc* nd = is_desc(g, nb);
        const IsRoomCfg* c = nd->data < 0 ? NULL : &IS_ROOMCFG[nd->data];
        assert(c);
        if (c->type != IS_RT_DEFAULT && nd->visited == 0) {
            continue;
        }
        out[n++] = nb;
        for (int s2 = 0; s2 < 8; s2++) {
            int nb2 = nd->neighbor[s2];
            if (nb2 < 0 || (nd->doors & (1ull << s2)) == 0 || nb2 == cell) {
                continue;
            }
            IsDesc* d2 = is_desc(g, nb2);
            const IsRoomCfg* c2 = d2->data < 0 ? NULL : &IS_ROOMCFG[d2->data];
            assert(c2);
            if (c2->type == IS_RT_DEFAULT || d2->visited != 0) {
                out[n++] = nb2;
            }
        }
    }
    return n;
}

// LevelGenerator::has_shape_slot
static int is_has_shape_slot(int shape, int slot, int alt) {
    int w = IS_LG_SIZE[shape][0], h = IS_LG_SIZE[shape][1];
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

static int is_lg_cell(int x, int y) {
    return x < 0 || y < 0 || x > 12 || y > 12 ? -1 : x + y * 13;
}

// LevelGenerator::get_door_target_position: the neighbour cell of a door slot (the
// game's tables; an L room's missing quadrant maps to its own origin, which is not one
// of its cells and so reads as empty)
static void is_door_target(int x, int y, int shape, int slot, int alt, int* ox, int* oy) {
    static const int8_t lt[4][8][2] = {
        {{0, 0}, {0, 0}, {2, 0}, {0, 2}, {-1, 1}, {1, -1}, {2, 1}, {1, 2}},
        {{-1, 0}, {0, -1}, {1, 0}, {0, 2}, {-1, 1}, {1, 0}, {2, 1}, {1, 2}},
        {{-1, 0}, {0, -1}, {2, 0}, {0, 1}, {0, 1}, {1, -1}, {2, 1}, {1, 2}},
        {{-1, 0}, {0, -1}, {2, 0}, {0, 2}, {-1, 1}, {1, -1}, {1, 1}, {1, 1}}};
    static const int8_t d[8][2] = {{-1, 0}, {0, -1}, {0, 0}, {0, 0}, {-1, 1}, {1, -1},
        {0, 1}, {1, 0}};
    int w = IS_LG_SIZE[shape][0], h = IS_LG_SIZE[shape][1], dx, dy;
    if (!is_has_shape_slot(shape, slot, alt)) {
        *ox = -1;
        *oy = 0;
        return;
    }
    if (shape >= IS_SHAPE_LTL) {
        dx = lt[shape - IS_SHAPE_LTL][slot][0];
        dy = lt[shape - IS_SHAPE_LTL][slot][1];
    } else {
        dx = d[slot][0];
        dy = d[slot][1];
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
static void is_door_source(int x, int y, int shape, int slot, int alt, int* ox, int* oy) {
    int w = IS_LG_SIZE[shape][0], h = IS_LG_SIZE[shape][1], dx = 0, dy = 0;
    if (!is_has_shape_slot(shape, slot, alt)) {
        *ox = -1;
        *oy = 0;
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
    (void)w;
    (void)h;
    *ox = x + dx;
    *oy = y + dy;
}

// LevelGenerator::get_room_placement_offsets: the cells a shape occupies, relative to
// the position the game stores (an L room's origin is the missing quadrant)
static int is_place_offsets(int shape, int* xs, int* ys) {
    static const int8_t off[13][4][2] = {
        {{0, 0}},
        {{0, 0}}, {{0, 0}}, {{0, 0}},
        {{0, 0}, {0, 1}}, {{0, 0}, {0, 1}},
        {{0, 0}, {1, 0}}, {{0, 0}, {1, 0}},
        {{0, 0}, {1, 0}, {0, 1}, {1, 1}},
        {{1, 0}, {0, 1}, {1, 1}},
        {{0, 0}, {0, 1}, {1, 1}},
        {{0, 0}, {1, 0}, {1, 1}},
        {{0, 0}, {1, 0}, {0, 1}}};
    static const int8_t n[13] = {0, 1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3};
    for (int i = 0; i < n[shape]; i++) {
        xs[i] = off[shape][i][0];
        ys[i] = off[shape][i][1];
    }
    return n[shape];
}

static void is_lg_add_cand(IsRoomGen* v, int* n, int x, int y, int shape, int dir, int slot,
        int tx, int ty, int depth) {
    IsRoomGen* r = &v[(*n)++];
    memset(r, 0, sizeof(*r));
    r->x = x;
    r->y = y;
    r->w = IS_LG_SIZE[shape][0];
    r->h = IS_LG_SIZE[shape][1];
    r->shape = shape;
    r->dir = dir;
    r->slot = slot;
    r->cx = tx;
    r->cy = ty;
    r->depth = depth;
}

// std::random_shuffle(first, last, rng): for (i = n - 1; i > 0; i--)
// swap(v[i], v[rng.Random(i + 1)])
static void is_lg_shuffle(IsRng* rng, IsRoomGen* v, int n) {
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
static void is_lg_get_neighbor_candidates(IsLevelGen* gen, int idx, int allow,
        IsRoomGen* out, int* n_out) {
    static const int8_t stride[13] = {0x30, 0x18, 0x18, 0x18, 0x18, 0x48, 0x48, 0x24, 0x24,
        0x24, 0x24, 0x18, 0x18};
    static const uint8_t shapes[4][13] = {
        {6, 4, 4, 8, 8, 12, 10, 11, 11, 9, 9, 2, 7},
        {4, 6, 6, 8, 8, 12, 11, 10, 10, 9, 9, 3, 5},
        {6, 4, 4, 8, 8, 11, 9, 10, 10, 12, 12, 2, 7},
        {4, 6, 6, 8, 8, 10, 9, 11, 11, 12, 12, 3, 5}};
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
        int dx = d < 2 ? IS_LG_TRAVEL[d][0] : 0, dy = d < 2 ? IS_LG_TRAVEL[d][1] : 0;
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
            int draw = (int)is_rng_int(&gen->rng, (uint32_t)stride[i]);
            int al = draw == 0 ? 1 : ((gen->shapes & 2) ? allow : 1);
            int sh = shapes[d][i];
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
static int is_lg_make_new_dead_end(IsLevelGen* gen) {
    for (int i = 0; i < gen->n_room; i++) {
        IsRoomGen cand[IS_LEVEL_MAX_CAND];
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
static void is_lg_make_rooms(IsLevelGen* gen, int target) {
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
    start.cy = 0;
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
        IsRoomGen cand[IS_LEVEL_MAX_CAND];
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
static int is_lg_try_resize(IsLevelGen* gen, IsRoomGen* r, int shape, uint64_t doors) {
    static const uint8_t shp[4][14] = {
        {1, 6, 4, 4, 8, 8, 12, 10, 11, 11, 9, 9, 2, 7},
        {1, 4, 6, 6, 8, 8, 12, 11, 10, 10, 9, 9, 3, 5},
        {1, 6, 4, 4, 8, 8, 11, 9, 10, 10, 12, 12, 2, 7},
        {1, 4, 6, 6, 8, 8, 10, 9, 11, 11, 12, 12, 3, 5}};
    int d = r->dir & 3, opp = (d + 2) % 4;
#ifdef IS_LG_DEBUG
    printf("resize shape %d rooms %d: dir %d opp %d conn %d,%d pos %d,%d\n", shape,
        gen->n_room, d, opp, r->cx, r->cy, r->x, r->y);
#endif
    int dx = d < 2 ? IS_LG_TRAVEL[d][0] : 0, dy = d < 2 ? IS_LG_TRAVEL[d][1] : 0;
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
        if (shp[d][i] != shape) {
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
        r->w = IS_LG_SIZE[shape][0];
        r->h = IS_LG_SIZE[shape][1];
        r->shape = shape;
        for (int k = 0; k < nreq; k++) {
            is_lg_calc_req(gen, &gen->room[req[k]]);
        }
        is_lg_calc_req(gen, r);
#ifdef IS_LG_DEBUG
        printf("   accept %d at %d,%d\n", r->index, r->x, r->y);
#endif
        return 1;
    }
#ifdef IS_LG_DEBUG
    printf("   reject %d\n", r->index);
#endif
    return 0;
}

// LevelGenerator::GetNewEndRoom: resize the first dead end that can take the shape
static IsRoomGen* is_lg_get_new_end_room(IsLevelGen* gen, int shape, uint64_t doors) {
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
static void is_lg_determine_boss_room(IsLevelGen* gen, int shape, uint64_t doors) {
    for (int k = 0; k < gen->n_dead; k++) {
        int idx = gen->dead[k];
        IsRoomGen* r = &gen->room[idx];
        if (r->depth <= 1) {
            continue;
        }
        if (gen->is_xl) {
            int x = r->cx, y = r->cy, ok = 1;
            for (int t = 0; t < 3; t++) {
                x += IS_LG_TRAVEL[r->dir][0];
                y += IS_LG_TRAVEL[r->dir][1];
                int c = is_lg_cell(x, y);
                if (c < 0) {
                    ok = 0;
                } else if (gen->map[c] >= 0 && gen->map[c] != idx) {
                    ok = 0;
                }
                int nb = 0;
                for (int q = 0; q < 4; q++) {
                    int c2 = is_lg_cell(x + IS_LG_TRAVEL[q][0], y + IS_LG_TRAVEL[q][1]);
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
static IsRoomGen* is_lg_get_new_boss_room(IsLevelGen* gen, int shape, uint64_t doors,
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
        for (int i = 0; i < gen->n_room; i++) {
            IsRoomGen cand[IS_LEVEL_MAX_CAND];
            int n = 0;
            is_lg_get_neighbor_candidates(gen, i, 0, cand, &n);
            is_lg_shuffle(&gen->rng, cand, n);
            for (int k = 0; k < n; k++) {
                IsRoomGen* c = &cand[k];
                if (!is_lg_pos_free(gen, c->x, c->y, c->shape)) {
                    continue;
                }
                if (is_lg_count_neighbors(gen, c->cx, c->cy) >= 2) {
                    continue;
                }
                if (c->slot > 7 || (doors & (1ull << c->slot)) == 0) {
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
    }
    return &gen->room[iVar2];
}

// Level::build_secret_room_index_blacklist: cells a secret room may not use (a std::set
// of cell indices in the game; membership is all that matters)
static void is_build_secret_blacklist(IsGame* g, uint8_t* black) {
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
        const IsRoomCfg* c = &IS_ROOMCFG[d->data];
        int x = d->grid_index % 13, y = d->grid_index / 13;
        int nbx = IS_LG_SIZE[c->shape][0], nby = IS_LG_SIZE[c->shape][1];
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
            if (((c->doors >> s) & 1) == 0 && c->type != IS_RT_BOSS
                    && c->type != IS_RT_SUPERSECRET && c->type != IS_RT_SECRET) {
                continue;
            }
            if (cells[s] >= 0) {
                black[cells[s]] = 1;
            }
        }
    }
}

static IsRoomCfg* is_room_cfg(IsGame* g, int idx) {
    (void)g;
    return idx < 0 ? NULL : (IsRoomCfg*)&IS_ROOMCFG[idx];
}

static IsDesc* is_desc(IsGame* g, int idx) {
    // Level::GetRoomByIdx: -1..-9 are the special descriptors 128..136, the rest are the
    // room index of the cell
    if (idx < 0) {
        return &g->lev.desc[0x7f - idx];
    }
    int i = idx < IS_LEVEL_CELLS ? g->lev.grid[idx] : -1;
    return i < 0 ? &g->lev.desc[0] : &g->lev.desc[i];
}

// The descriptor whose data is a room config, or NULL
static const IsRoomCfg* is_desc_cfg(IsGame* g, int idx) {
    IsDesc* d = is_desc(g, idx);
    return d->data < 0 ? NULL : &IS_ROOMCFG[d->data];
}

// LevelGenerator::index (the room index of a cell)
static int is_lg_index(IsLevelGen* gen, int x, int y) {
    int c = is_lg_cell(x, y);
    return c < 0 ? -1 : gen->map[c];
}

// LevelGenerator::is_pos_free
static int is_lg_pos_free(IsLevelGen* gen, int x, int y, int shape) {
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
// the neighbouring room pointing back at it
static int is_lg_placement_valid(IsLevelGen* gen, int x, int y, int shape) {
    for (int slot = 0; slot < 8; slot++) {
        int sx, sy, tx, ty;
        is_door_source(x, y, shape, slot, 0, &sx, &sy);
        is_door_target(x, y, shape, slot, 0, &tx, &ty);
        int ti = is_lg_cell(tx, ty);
        if (ti < 0 || gen->map[ti] < 0) {
            continue;
        }
        if (sx == -1 && sy == 0) {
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
static int is_lg_count_neighbors(IsLevelGen* gen, int x, int y) {
    int n = 0, self = is_lg_cell(x, y);
    for (int k = 0; k < 4; k++) {
        int c = is_lg_cell(x + IS_LG_TRAVEL[k][0], y + IS_LG_TRAVEL[k][1]);
        if (c >= 0 && gen->map[c] >= 0 && gen->map[c] != gen->map[self]) {
            n++;
        }
    }
    return n;
}

// LevelGenerator::mark_dead_ends
static void is_lg_mark_dead_ends(IsLevelGen* gen) {
    for (int i = 1; i < gen->n_room; i++) {
        IsRoomGen* r = &gen->room[i];
        if (is_lg_count_neighbors(gen, r->x, r->y) < 2) {
            r->dead_end = 1;
        }
    }
    for (int i = 1; i < gen->n_room; i++) {
        IsRoomGen* r = &gen->room[i];
        if (r->cx == -1 && r->cy == 0) {
            continue;
        }
        int d = (r->dir + 2) % 4;
        int c = is_lg_cell(r->cx + IS_LG_TRAVEL[d][0], r->cy + IS_LG_TRAVEL[d][1]);
        int idx = c < 0 ? -1 : gen->map[c];
        assert(idx >= 0);
        gen->room[idx].dead_end = 0;
    }
}

// LevelGenerator::calc_required_doors(Room&): the door mask and the set of neighbour
// rooms a door leads to
static void is_lg_calc_req(IsLevelGen* gen, IsRoomGen* r) {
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
static void is_lg_calc_required_doors(IsLevelGen* gen) {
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
static void is_lg_sort_dead_ends(IsLevelGen* gen) {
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
static int is_lg_place(IsLevelGen* gen, const IsRoomGen* r) {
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
static int is_pool_count(IsGame* g, int stage, int min_diff, int max_diff,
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
        int first = IS_ROOMCFG_RANGE[s][0], cnt = IS_ROOMCFG_RANGE[s][1];
        for (int i = 0; i < cnt; i++) {
            const IsRoomCfg* c = &IS_ROOMCFG[first + i];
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
static void is_seeds_set_start(IsGame* g, uint32_t seed) {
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
}

// The run's start: the seeds and RoomConfig's mutable weights (RoomConfig::Load); level
// generation then only resets the pools it uses
static void is_level_start(IsGame* g, uint32_t start_seed) {
    is_seeds_set_start(g, start_seed);
    for (int i = 0; i < IS_N_ROOMCFG; i++) {
        g->lev.weight[i] = IS_ROOMCFG[i].weight;
    }
}

// Level::reset_room_list: blank the descriptors (their per-cell decoration seed vectors
// stay the global MT's business; only the stream position is kept in step)
static void is_reset_room_list(IsGame* g) {
    IsLevel* L = &g->lev;
    is_rng_next(&L->rng);
    for (int i = 0; i < IS_LEVEL_ROOMS; i++) {
        IsDesc* d = &L->desc[i];
        memset(d, 0, sizeof(*d));
        d->grid_index = -1;
        d->safe_index = -1;
        d->list_index = i;
        d->data = -1;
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
static int is_can_stage_have_labyrinth(IsGame* g, int stage) {
    return stage % 2 == 1 && stage < 8 && g->difficulty < 2;
}

// Level::Init
static void is_level_init(IsGame* g) {
    IsLevel* L = &g->lev;
    int stage = g->stage;
    uint32_t seed = (unsigned)stage < 13 ? g->seeds.stage[stage] : 0;
    L->rng = is_rng(seed, 0x23);
    L->rng2 = is_rng(seed, 2);
    is_reset_room_list(g);
    // Level+8: only the second Womb half reports as "alt"
    L->is_alt = is_rng_int(&L->rng, 1) == 0 ? (uint8_t)(stage == 8) : 0;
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
    assert(g->difficulty < 2);      // greed mode is not simulated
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
    IsLevelGen gen;
    gen.rng = is_rng(is_rng_next(&L->rng), 0x23);
    int min_diff, max_diff;
    if (g->difficulty == 1) {
        max_diff = 5;
        min_diff = 5;
        if (stage < 9) {
            max_diff = (stage & 1) == 0 ? 5 : 15;
            min_diff = (stage & 1) == 0 ? 5 : 10;
        }
    } else {
        max_diff = 5;
        min_diff = 1;
        if (stage < 9) {
            max_diff = (stage & 1) == 0 ? 5 : 10;
            min_diff = (stage & 1) == 0 ? 1 : 5;
        }
    }
    int stage_id = is_get_stage_id(stage, g->stage_type);
    int pool_n;
    uint32_t shape_bits = 0;
    if (stage == 12) {
        pool_n = is_pool_count(g, 0, 5, 0xf, &shape_bits);
    } else {
        pool_n = is_pool_count(g, stage_id, min_diff, max_diff, &shape_bits);
    }
    if (pool_n < 20) {
        uint32_t bits2 = 0;
        if (stage == 12) {
            pool_n += is_pool_count(g, 0, 1, 0xf, &bits2);
        } else {
            pool_n = is_pool_count(g, stage_id, 1, 0xf, &bits2);
        }
        shape_bits |= bits2;
        min_diff = 1;
        max_diff = 0xf;
    }
    for (int loop = 1;; loop++) {
        is_lg_generate(&gen, count, stage == 11, (L->curses & 2) || g->challenge == 0x15,
            stage == 12, shape_bits);
#ifdef IS_LG_DEBUG
        if (loop == 1) {
            for (int z = 0; z < gen.n_room; z++) {
                IsRoomGen* gr = &gen.room[z];
                printf("  gen %d cell %d pos %d,%d shape %d dir %d conn %d,%d depth %d\n",
                    z, is_lg_cell(gr->x, gr->y), gr->x, gr->y, gr->shape, gr->dir, gr->cx,
                    gr->cy, gr->depth);
            }
            printf("  dead order:");
            for (int z = 0; z < gen.n_dead; z++) printf(" %d(d%d)", gen.dead[z],
                gen.room[gen.dead[z]].depth);
            printf("\n");
        }
#endif
        int ok = gen.n_dead >= req && is_place_rooms(g, &gen, min_diff, max_diff);
#ifdef IS_LG_DEBUG
        printf("loop %d: count %d req %d rooms %d dead %d ok %d pool %d bits %x\n", loop,
            count, req, gen.n_room, gen.n_dead, ok, pool_n, shape_bits);
#endif
        if (ok) {
            break;
        }
        assert(loop < 1000);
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
}

// Level::get_target_slot: which door slot of the room at `cell` faces direction `dir`
static int is_get_target_slot(IsGame* g, int cell, int dir) {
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
    uint64_t mask = IS_ROOMCFG[d->data].doors;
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
static int is_can_enter_cell(IsGame* g, int cell, int dir) {
    assert((unsigned)cell <= 0xa8);
    int slot = is_get_target_slot(g, cell, dir);
    int idx = g->lev.grid[cell];
    assert(idx >= 0);
    return (g->lev.desc[idx].doors >> slot) & 1;
}

// Level::precalc_allowed_doors: the door graph the placed rooms imply
static void is_precalc_allowed_doors(IsGame* g) {
    IsLevel* L = &g->lev;
    if (L->n_room < 1) {
        for (int i = 0; i < 9; i++) {
            IsDesc* d = &L->desc[128 + i];
            if (d->data >= 0) {
                d->doors = IS_ROOMCFG[d->data].doors;
            }
        }
        return;
    }
    for (int k = 0; k < L->n_room; k++) {
        IsDesc* d = &L->desc[k];
        assert(d->data >= 0);
        const IsRoomCfg* c = &IS_ROOMCFG[d->data];
        int y = d->grid_index / 13, x = d->grid_index % 13;
        int w = IS_LG_SIZE[c->shape][0], h = IS_LG_SIZE[c->shape][1];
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
                if (c->type == IS_RT_SECRET && (d->doors & (1ull << s))) {
                    int ts = is_get_target_slot(g, cells[s], dir);
                    if (nb->doors & (1ull << ts)) {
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
            d->doors = IS_ROOMCFG[d->data].doors;
        }
    }
}
