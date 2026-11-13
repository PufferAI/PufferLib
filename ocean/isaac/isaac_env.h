// The Isaac env's episodes, shared by the CPU env (isaac_cpu.h: the trainer's threads step
// each env on the host) and the CUDA env (isaac.cu: one thread per env). The simulation is
// isaac.h, bit-exact against the real game (tests/test_isaac_parity.c); the including file
// defines IS_OBS_T, obs_t and its assert before isaac.h, then includes this.
//
// Episodes (env.mode). Floor (1, training): a run from a real Basement floor, one of the
// base states in env.state_file at random (run starts recorded from random seeds,
// isaac_trace.py floors1: the game's own floor of each seed, settled in its start room),
// played through its doors, past its bosses (perf counts the floors beaten) and down the
// trapdoor into the next floors (descents), until the player dies, env.max_steps decisions
// pass without a new floor, or the sim reaches a branch it has not ported (faults). The
// earlier, easier floors come first in every run. Arena (0, a test): the settled start room
// of one run (env.state_index), shut at every reset as ocean/isaac/isaac_play.py shuts it in
// the real game (ARENA_LUA: Room:SetClear(false), then Door:Close(true) on every door), with
// 1..env.max_enemies flies and pooters; it ends when they are dead, the player dies, the
// player walks into a door (left) or after env.max_steps. Each step runs env.frameskip
// frames.
//
// Rewards, on the trainer's [-1, 1] clip (config/isaac.ini, after the NetHack env's
// recipes): each floor's bosses beaten and each new floor reached 1 (NetHack's descent);
// each room entered for the first time and each room cleared; kills and damage dealt; each
// collectible gained (character power, NetHack's experience levels) and each coin, key, bomb
// and half heart picked up (NetHack's gold), gains only; damage taken and death subtract. A
// death ends the episode (terminal 1); a floor's timeout or a fault cuts it short (terminal
// 2: the trainer drops the cut step and bootstraps the steps before it from the last state's
// value, so the policy neither seeks nor avoids what the sim cannot simulate).
// A treasure room's first entry pays reward_treasure in place of reward_room.
#ifndef PUFFER_ISAAC_ENV_H
#define PUFFER_ISAAC_ENV_H

#define OBS_SIZE IS_OBS_SIZE
#define NUM_ATNS 3
#define ACT_SIZES {IS_ACT_MOVE, IS_ACT_SHOOT, IS_ACT_USE}
// per isaac.h line (the file passed 32768 lines: faults past it tallied as line 0)
#define ISAAC_FAULT_LINES 65536

struct Log {
    float perf;             // arena: rooms cleared; floor: floors beaten (their bosses dead)
    float score;            // enemies killed
    float episode_return;
    float episode_length;
    float damage_taken;     // half hearts
    float deaths;
    float timeouts;
    float left;             // arena: walked out through a door (it opened with enemies alive)
    float rooms;            // floor: rooms entered for the first time
    float clears;           // floor: rooms cleared
    float flawless;         // floor: rooms cleared without health lost in them
    float descents;         // floor: new floors reached (the trapdoor)
    float items;            // collectibles gained
    float pickups;          // coins, keys, bombs, half hearts and pocket items picked up
    float keys;             // keys picked up
    float treasure;         // floor: treasure rooms entered for the first time
    float bombs;            // decisions on the use head's bomb (legal: bombs left)
    float actives;          // decisions on its active item (legal: a ported use, charged)
    float pocket;           // decisions on its pill/card (legal: a ported use)
    float faults;           // an unported branch ended the episode (the env's assert)
    float n;
};

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "damage_taken", log->damage_taken);
    dict_set(out, "deaths", log->deaths);
    dict_set(out, "timeouts", log->timeouts);
    dict_set(out, "left", log->left);
    dict_set(out, "rooms", log->rooms);
    dict_set(out, "clears", log->clears);
    dict_set(out, "descents", log->descents);
    dict_set(out, "items", log->items);
    dict_set(out, "pickups", log->pickups);
    dict_set(out, "keys", log->keys);
    dict_set(out, "treasure", log->treasure);
    dict_set(out, "bombs", log->bombs);
    dict_set(out, "actives", log->actives);
    dict_set(out, "pocket", log->pocket);
    dict_set(out, "faults", log->faults);
    dict_set(out, "flawless", log->flawless);
    dict_set(out, "n", log->n);
}

typedef struct IsaacConfig {
    int mode;               // 0 arena, 1 floor
    int frameskip;
    int max_steps;
    int max_enemies;
    int fresh_floors;       // floor: each episode's first floor from a new random seed
    float reward_damage;    // per point of enemy HP removed
    float reward_kill;
    float reward_clear;     // arena: the wave; floor: each room cleared
    float reward_room;      // floor: each room entered for the first time
    float reward_treasure;  // floor: a treasure room entered for the first time
    float reward_boss;      // floor: the floor's bosses beaten
    float reward_descent;   // floor: each new floor reached
    float reward_item;      // each collectible gained
    float reward_stats;     // the stat value's change (isaac_stat_value), a loss subtracted
    float reward_coin;      // each coin picked up
    float reward_key;       // each key picked up
    float reward_bomb;      // each bomb picked up
    float reward_heart;     // each half heart picked up (at most reward_hurt: no hit pays)
    float reward_pocket;    // a pill or card that fills the empty pocket slot
    float reward_hurt;      // per half heart lost (subtracted)
    float reward_health;    // the health value's change (isaac_health_value)
    float reward_flawless;  // a room cleared without health lost in it, on top of the clear
    float reward_death;     // subtracted
} IsaacConfig;

// Per-env state. Log first (the trainer reduces it); trainer-facing fields as in the
// CPU Env contract.
typedef struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    int steps;
    int kills;
    float ret;
    float hurt;
    int rooms, clears;      // floor: rooms entered for the first time, rooms cleared
    int room_hurt;          // half hearts lost since the current room was entered
    int flawless;           // rooms cleared without health lost in them this episode
    int treasure;           // floor: treasure rooms entered for the first time
    int boss_seen;          // floor: 1 a live boss was in the boss room, 2 the floor beaten
    int bosses, descents;   // floor: floors beaten, new floors reached
    int stage;              // floor: the deepest stage reached
    int floor_steps;        // decisions since the episode's start or its last new floor
    int items;              // collectibles held after the last step
    int coins, keys, bombs, pocket; // the counts (and a pocket item held) after the last step
    float stats;            // isaac_stat_value after the last step
    int n_items, n_pickups, n_keys; // gained this episode
    int uses[3];            // decisions on bomb, active item, pill/card this episode
    uint32_t rng;           // the env's own choices (reset layout), not the game's MT
    int resetting;          // set while isaac_step resets an episode it already logged
    float hp[IS_MAX_ENT];   // enemy HP by slot before the frame (reward bookkeeping)
    uint32_t id[IS_MAX_ENT];    // InitSeed + 1 of the live enemy in the slot, 0 none
    IsObsMem mem;           // what the observation remembers of the floor's rooms
    IsGame g;
} Env;

IS_FN static uint32_t isaac_rand(Env* env) {
    uint32_t x = env->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    env->rng = x ? x : 0x9e3779b9u;
    return env->rng;
}

IS_FN static int isaac_health(const IsPlayer* p) {
    return p->hearts + p->soul_hearts + p->eternal_hearts;
}

// The health value: health as a share of the red heart containers (soul hearts above them
// count as full), linear: every half heart lost or healed moves it by the same 1/containers
// (a sixth of Isaac's six). A concave value (1 - (1 - x)^2, to 13 November) made the first
// hits nearly free (0.03 from six half hearts to five, 0.31 for the last): the 2.94B-step
// policy was hit 2.5 times as often in rooms it entered at full health as at one half heart,
// and its critic saw the first hit as 0.34 of value against 2.6 for the last, so it spent
// its health on floor 1 and died of the attrition on floors 2-3. Its change is a
// potential's: an episode's sum is its last value less its first, so time spent at full
// health earns nothing (no reason to stall)
IS_FN static float isaac_health_value(const IsPlayer* p, int health) {
    int cap = p->max_hearts < 2 ? 2 : p->max_hearts;
    float x = (float)health / (float)cap;
    return x < 1.0f ? x : 1.0f;
}

// The permanent collectibles held (passives and familiars). An active item pays nothing:
// the slot's item swaps with a pedestal's, and swapping back and forth raised the summed
// count at every swap (a policy farmed ~150 swaps a floor); what an active is worth, like
// which items combine well, the policy learns from what they do
IS_FN static int isaac_items(const IsPlayer* p) {
    int n = 0;
    for (int i = 0; i < IS_MAX_COLLECTIBLE; i++) {
        if (p->n_collectible[i] > 0) {
            const IsItemCfg* c = is_item_config(i);
            n += c != NULL && c->type != 3 ? p->n_collectible[i] : 0;
        }
    }
    return n;
}

// What the stats are worth (isaac_gains pays its change, so a room's damage buff and its end,
// or a D8 reroll and the next, net out): the log of the damage, the tears per shot and the
// shots per second (30 / (MaxFireDelay + 1)), so a trade of one for another is worth its DPS
// change (Polyphemus +0.63, Mutant Spider +0.57, Soy Milk +0.1), then half the speed, half
// the range (TearHeight; Isaac's -23.75 is 1), half the shot speed and a tenth of the luck.
// Tears per shot are is_get_multishot_params' counts of The Inner Eye (3), Mutant Spider (4)
// and 20/20 (2), without its Bookworm draw, which would take from the game's MT
IS_FN static float isaac_stat_value(const IsPlayer* p) {
    int shots = 3 * (p->n_collectible[2] + is_has_effect(p, 2)) + 4 * p->n_collectible[0x99]
        + 2 * (p->n_collectible[0xf5] + is_has_effect(p, 0xf5));
    shots = shots < 1 ? 1 : shots < 16 ? shots : 16;
    float rate = (float)(p->max_fire_delay + 1);
    float dps = logf(p->damage > 0.1f ? p->damage : 0.1f) + logf((float)shots)
        - logf(rate > 1.0f ? rate : 1.0f);
    return dps + 0.5f * p->move_speed + 0.5f * p->tear_height / -23.75f
        + 0.5f * p->shot_speed + 0.1f * p->luck;
}

// The counts isaac_gains pays the gains of, written after every step and at a reset
IS_FN static void isaac_counts(Env* env) {
    const IsPlayer* p = &env->g.player;
    env->items = isaac_items(p);
    env->coins = p->num_coins;
    env->keys = p->num_keys;
    env->bombs = p->num_bombs;
    env->pocket = p->pocket_id[0] != 0;
    env->stats = isaac_stat_value(p);
}

// The permanent collectibles and the pickups gained since the last count, each kind on
// its own (gains only, NetHack's rule: spending coins takes nothing back, and a key used
// in the step a coin is taken does not cancel the coin); a pill or card pays when it fills
// the empty pocket slot (a swap pays nothing). The stats pay their change either way: a
// stat down an item or a pill brings costs what the same stat up pays
IS_FN static float isaac_gains(Env* env, const IsaacConfig* c) {
    const IsPlayer* p = &env->g.player;
    int got[5] = {isaac_items(p) - env->items, p->num_coins - env->coins,
        p->num_keys - env->keys, p->num_bombs - env->bombs,
        (p->pocket_id[0] != 0) - env->pocket};
    const float w[5] = {c->reward_item, c->reward_coin, c->reward_key, c->reward_bomb,
        c->reward_pocket};
    float r = c->reward_stats * (isaac_stat_value(p) - env->stats);
    for (int k = 0; k < 5; k++) {
        if (got[k] > 0) {
            r += w[k] * got[k];
            *(k == 0 ? &env->n_items : &env->n_pickups) += got[k];
        }
    }
    env->n_keys += got[2] > 0 ? got[2] : 0;
    isaac_counts(env);
    return r;
}

// The live enemies the player can hit (Entity::IsVulnerableEnemy, which reads no Exists:
// alone it took a removed enemy's stale slot every frame, a kill and its HP each, 2000
// kills in an episode), whose HP isaac_hits pays as it goes. Gemini's eighteen umbilical
// cords (0x4f.20, 140 HP each) never are: as live enemies their removal with Gemini paid
// 2520 HP and 18 kills, 52 in one step
IS_FN static void isaac_snapshot(Env* env) {
    const IsGame* g = &env->g;
    for (int s = 0; s < IS_MAX_ENT; s++) {
        const IsEnt* e = &g->ent[s];
        int hit = is_obs_live_enemy(e) && is_vulnerable_enemy(e);
        env->id[s] = hit ? e->init_seed + 1 : 0;
        env->hp[s] = hit ? e->hp : 0.0f;
    }
}

// Damage dealt and kills since the snapshot, over the enemies it saw
IS_FN static float isaac_hits(Env* env, int* kills) {
    const IsGame* g = &env->g;
    float dmg = 0.0f;
    for (int s = 0; s < IS_MAX_ENT; s++) {
        if (!env->id[s]) {
            continue;
        }
        const IsEnt* e = &g->ent[s];
        int same = e->exists && e->init_seed + 1 == env->id[s];
        if (same && is_obs_live_enemy(e)) {
            dmg += env->hp[s] - (e->hp > 0 ? e->hp : 0.0f);
        } else {
            dmg += env->hp[s];
            (*kills)++;
        }
    }
    return dmg;
}

IS_FN static int isaac_enemies(const IsGame* g) {
    int n = 0;
    for (int k = 1; k < g->n_order; k++) {
        n += is_obs_live_enemy(&g->ent[g->order[k]]);
    }
    return n;
}

IS_FN static int isaac_bosses(const IsGame* g) {
    int n = 0;
    for (int k = 1; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        n += is_obs_live_enemy(e) && e->u.npc.boss;
    }
    return n;
}

// A new run's first floor on a base state's run start (isaac_trace.py's floors1, which
// starts each recorded floor with Seeds::SetStartSeed and the console's "stage 1": the
// Basement): the seeds and RoomConfig's weights of `seed`, the run's item pools from its
// Seeds RNG, the floor's Level::Init into its start room (as a descent's, with the base's
// player and level inputs; the Game state flags carry over between runs in the game
// process too), then the 29 frames after the stage command's floors1 settles the room for
// before it takes the state. The policy never meets the same floor layout twice.
IS_FN static void isaac_new_floor(IsGame* g, uint32_t seed) {
    is_level_start(g, seed ? seed : 1u);
    is_item_pool_init(g);
    g->stage = 1;
    g->stage_type = 0;
    is_update_zodiac(g);
    is_level_init_next(g);
    for (int f = 0; f < 29; f++) {
        is_game_update(g, 0);
    }
}

// A new episode. Arena: the base state with a fresh MT, the room shut as isaac_play.py's
// ARENA_LUA shuts it, then the enemies (Fly 13, Attack Fly 18, Pooter 14 of both variants)
// on free cells at least 120 units away, spawned before the first frame as isaac_play.py
// spawns them. Floor: one of the base states at random (a recorded run start: its seed's
// floor, settled in the start room) with a fresh MT, and with env.fresh_floors its floor
// replaced by a new random seed's (isaac_new_floor).
IS_FN static void isaac_reset(Env* env, const IsaacConfig* c, const IsGame* bases,
        int n_base) {
    IsGame* g = &env->g;
    if (c->mode == 1) {
        *g = bases[isaac_rand(env) % (uint32_t)n_base];
        is_mt_seed(&g->mt, isaac_rand(env));
        if (c->fresh_floors) {
            isaac_new_floor(g, isaac_rand(env));
        }
    } else {
        *g = bases[0];
        is_mt_seed(&g->mt, isaac_rand(env));
        is_room_set_clear(g, 0);
        for (int s = 0; s < 8; s++) {
            // Room:GetDoor(s) is the door pointer of slot s (Room+0xe30)
            if (g->room.door_cell[s] >= 0) {
                is_door_close(g, g->room.door_cell[s], 1);
            }
        }
        int n = 1 + (int)(isaac_rand(env) % (uint32_t)c->max_enemies);
        V2 at = g->ent[0].pos;
        for (int k = 0; k < n; k++) {
            V2 p;
            do {
                int x = 1 + (int)(isaac_rand(env) % (uint32_t)(g->room.w - 2));
                int y = 1 + (int)(isaac_rand(env) % (uint32_t)(g->room.h - 2));
                p = is_grid_pos(&g->room, x + y * g->room.w);
            } while (is_grid_collision(&g->room, is_grid_index(&g->room, p)) != IS_GC_NONE
                || v2_dist(p, at) < 120.0f);
            uint32_t r = isaac_rand(env) % 4;
            int type = r == 0 ? 13 : r == 1 ? 18 : 14;
            int variant = r == 3 ? 1 : 0;
            is_spawn(g, type, variant, 0, p, v2(0, 0), -1, is_mt_u32(&g->mt));
        }
    }
    env->steps = 0;
    env->kills = 0;
    env->ret = 0.0f;
    env->hurt = 0.0f;
    env->rooms = 1;
    env->treasure = 0;
    env->mem.stage = -1;
    env->clears = 0;
    env->room_hurt = 0;
    env->flawless = 0;
    env->boss_seen = 0;
    env->bosses = 0;
    env->descents = 0;
    env->stage = g->stage;
    env->floor_steps = 0;
    isaac_counts(env);
    env->n_items = 0;
    env->n_pickups = 0;
    env->n_keys = 0;
    env->uses[0] = env->uses[1] = env->uses[2] = 0;
}

// The three heads' buttons (isaac.h is_action_held); the wrappers write is_action_mask's
// legal actions next to each observation
IS_FN static uint32_t isaac_held(const float* a) {
    return is_action_held((int)a[0], (int)a[1], (int)a[2]);
}

IS_FN static void isaac_log(Env* env, int perf, int timeout, int left, int fault) {
    Log* l = &env->log;
    l->perf += perf;
    l->score += env->kills;
    l->episode_return += env->ret;
    l->episode_length += env->steps;
    l->damage_taken += env->hurt;
    l->deaths += env->g.player_dead;
    l->timeouts += timeout;
    l->left += left;
    l->rooms += env->rooms;
    l->clears += env->clears;
    l->descents += env->descents;
    l->items += env->n_items;
    l->pickups += env->n_pickups;
    l->keys += env->n_keys;
    l->treasure += env->treasure;
    l->flawless += env->flawless;
    l->bombs += env->uses[0];
    l->actives += env->uses[1];
    l->pocket += env->uses[2];
    l->faults += fault;
    l->n += 1.0f;
}

// A new episode's first observation, after a reset
IS_FN static void isaac_start(Env* env, const IsaacConfig* c, const IsGame* bases, int n_base,
        IS_OBS_T* obs, float* reward, float* terminal) {
    isaac_reset(env, c, bases, n_base);
    *reward = 0.0f;
    *terminal = 0.0f;
    is_observe(&env->g, &env->mem, obs);
}

// One decision: env.frameskip frames of the held buttons and their rewards; an episode that
// ends is logged and the env reset, so the observation is the next episode's first. The
// outputs are written as a cut-short episode first: the CUDA env's failed assert ends the
// thread inside the sim and leaves them so.
IS_FN static void isaac_step(Env* env, const IsaacConfig* c, const IsGame* bases, int n_base,
        const float* action, IS_OBS_T* obs, float* reward_out, float* terminal_out) {
    IsGame* g = &env->g;
    *reward_out = 0.0f;
    *terminal_out = 2.0f;
    uint32_t held = isaac_held(action);
    if ((int)action[2] > 0) {
        env->uses[(int)action[2] - 1]++;
    }
    float reward = 0.0f;
    int done = 0, cleared = 0, left = 0;
    for (int f = 0; f < c->frameskip && !done; f++) {
        int room = g->room_index;
        int was_clear = is_desc(g, room)->flags & 1;
        isaac_snapshot(env);
        int health = isaac_health(&g->player);
        is_game_update(g, held);
        int descended = c->mode == 1 && g->stage > env->stage;
        if (descended) {
            // a new floor (the trapdoor's StageTransition and Level::Init): NetHack's
            // descent; the floor's own step budget starts again. The frame's room, kills
            // and clear bit belong to the floor left behind, and the start room the new
            // floor opens in is not a room entered (no more than the first floor's is)
            reward += c->reward_descent;
            env->stage = g->stage;
            env->descents++;
            env->boss_seen = 0;
            env->floor_steps = 0;
        } else if (g->room_index == room) {
            int kills = 0;
            reward += c->reward_damage * isaac_hits(env, &kills);
            reward += c->reward_kill * kills;
            env->kills += kills;
        } else if (is_desc(g, g->room_index)->visited == 1) {
            // a room entered for the first time (the old room's entities left with it)
            int treasure = g->room.type == IS_RT_TREASURE;
            reward += treasure ? c->reward_treasure : c->reward_room;
            env->treasure += treasure;
            env->rooms++;
        }
        if (g->room_index != room) {
            env->room_hurt = 0;     // a room's fight starts clean
        }
        int now = isaac_health(&g->player);
        // both values against this frame's containers: a container gained empty moves the
        // share but is no loss
        reward += c->reward_health * (isaac_health_value(&g->player, now)
            - isaac_health_value(&g->player, health));
        if (now < health) {
            reward -= c->reward_hurt * (health - now);
            env->hurt += health - now;
            env->room_hurt += health - now;
        } else if (now > health && !g->player_dead) {
            // hearts picked up (or given by an item)
            reward += c->reward_heart * (now - health);
            env->n_pickups += now - health;
        }
        if (g->player_dead) {
            reward -= c->reward_death;
            done = 1;
        } else if (c->mode == 0) {
            if (isaac_enemies(g) == 0) {
                reward += c->reward_clear + (env->room_hurt == 0 ? c->reward_flawless : 0.0f);
                env->flawless += env->room_hurt == 0;
                cleared = 1;
                done = 1;
            } else if (g->trans_state != 0) {
                // Room::check_player_enter_door started the walk (isaac_play.py's "left")
                left = 1;
                done = 1;
            }
        } else if (g->room.type == IS_RT_BOSS && isaac_bosses(g) > 0) {
            env->boss_seen = 1;
        } else if (g->room.type == IS_RT_BOSS && env->boss_seen == 1) {
            // the floor's bosses are dead: the floor is beaten. The run goes on: the boss
            // room's clear award, then its trapdoor down to the next floor
            reward += c->reward_boss;
            env->boss_seen = 2;
            env->bosses++;
        } else if (!descended && g->room_index == room && !was_clear
                && (is_desc(g, room)->flags & 1)) {
            // Room::Update's clear branch set the room's clear bit this frame; a clear
            // without health lost in the room pays reward_flawless more (hiding never clears)
            reward += c->reward_clear + (env->room_hurt == 0 ? c->reward_flawless : 0.0f);
            env->flawless += env->room_hurt == 0;
            env->clears++;
        }
    }
    reward += isaac_gains(env, c);
    env->steps++;
    env->floor_steps++;
    env->ret += reward;
    int timeout = !done && env->floor_steps >= c->max_steps;
    *reward_out = reward;
    *terminal_out = done ? 1.0f : timeout ? 2.0f : 0.0f;
    if (done || timeout) {
        // logged and its outputs written before the reset: a fault in the new floor's
        // generation (the CPU env retries it on another seed) must not touch either
        isaac_log(env, c->mode == 1 ? env->bosses : cleared, timeout, left, 0);
        env->resetting = 1;
        isaac_reset(env, c, bases, n_base);
        env->resetting = 0;
    }
    is_observe(g, &env->mem, obs);
}

// An episode an unported branch ended (the env's failed assert inside isaac_step): logged
// and the env reset. `ended` is this step's terminal: 2 when it reports the cut-short
// episode (the CPU env), 0 when that was reported at the step that faulted (the CUDA env).
// The faulted step pays nothing: the trainer bootstraps it with the value of the state
// before it, which already counts on what that step was about to gain (an unported item a
// pickup had just counted would be paid twice). The log still counts the item.
IS_FN static void isaac_fault_end(Env* env, const IsaacConfig* c, const IsGame* bases,
        int n_base, IS_OBS_T* obs, float* reward, float* terminal, float ended) {
    if (ended != 0.0f) {
        (void)isaac_gains(env, c);
    }
    isaac_log(env, c->mode == 1 ? env->bosses : 0, 0, 0, 1);
    isaac_start(env, c, bases, n_base, obs, reward, terminal);
    *terminal = ended;
}

static const char* isaac_str(Dict* kwargs, const char* key, const char* def) {
    DictItem* item = dict_find(kwargs, key);
    return item && item->str && item->str[0] && strcmp(item->str, "None") != 0 ? item->str : def;
}

static void isaac_config(IsaacConfig* c, Dict* kwargs) {
    c->mode = dict_get(kwargs, "mode");
    c->frameskip = dict_get(kwargs, "frameskip");
    c->max_steps = dict_get(kwargs, "max_steps");
    c->max_enemies = dict_get(kwargs, "max_enemies");
    c->fresh_floors = dict_get(kwargs, "fresh_floors");
    c->reward_damage = dict_get(kwargs, "reward_damage");
    c->reward_kill = dict_get(kwargs, "reward_kill");
    c->reward_clear = dict_get(kwargs, "reward_clear");
    c->reward_room = dict_get(kwargs, "reward_room");
    c->reward_treasure = dict_get(kwargs, "reward_treasure");
    c->reward_boss = dict_get(kwargs, "reward_boss");
    c->reward_descent = dict_get(kwargs, "reward_descent");
    c->reward_item = dict_get(kwargs, "reward_item");
    c->reward_stats = dict_get(kwargs, "reward_stats");
    c->reward_coin = dict_get(kwargs, "reward_coin");
    c->reward_key = dict_get(kwargs, "reward_key");
    c->reward_bomb = dict_get(kwargs, "reward_bomb");
    c->reward_heart = dict_get(kwargs, "reward_heart");
    c->reward_pocket = dict_get(kwargs, "reward_pocket");
    c->reward_hurt = dict_get(kwargs, "reward_hurt");
    c->reward_health = dict_get(kwargs, "reward_health");
    c->reward_flawless = dict_get(kwargs, "reward_flawless");
    c->reward_death = dict_get(kwargs, "reward_death");
    assert((c->mode == 0 || c->mode == 1) && c->frameskip >= 1 && c->max_steps >= 1
        && c->max_enemies >= 1);
}

// The base states, from a test_isaac_parity "states" file: arena, record state_index
// (build.sh writes the file from the arena trace); floor, every record (recorded run starts,
// isaac_trace.py floors1). The dump sets each record up as the parity driver sets a trace
// up, with the player's stat blocks and the run's item pools.
static IsGame* isaac_load_bases(const IsaacConfig* c, Dict* kwargs, int* count) {
    const char* path = isaac_str(kwargs, "state_file", "build/isaac/arena_states.bin");
    int all = c->mode == 1, index = (int)dict_get(kwargs, "state_index");
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "isaac: cannot open %s (build.sh writes it)\n", path);
        exit(1);
    }
    uint32_t hdr[3];
    assert(fread(hdr, 4, 3, f) == 3 && hdr[0] == 0x54535349 && hdr[1] == sizeof(IsGame));
    assert(all || (index >= 0 && (uint32_t)index < hdr[2]));
    int n = all ? (int)hdr[2] : 1;
    IsGame* out = (IsGame*)malloc((size_t)n * sizeof(IsGame));
    for (int k = 0; k < n; k++) {
        long at = all ? k : index;
        fseek(f, 12 + at * (long)(4 + sizeof(IsGame)) + 4, SEEK_SET);
        assert(fread(&out[k], sizeof(IsGame), 1, f) == 1);
    }
    fclose(f);
    *count = n;
    return out;
}

// The isaac.h lines whose asserts ended episodes, most first: the unported branches the
// training floors reach
static void isaac_report_faults(int* lines) {
    long total = 0;
    for (int l = 0; l < ISAAC_FAULT_LINES; l++) {
        total += lines[l];
    }
    if (total == 0) {
        return;
    }
    fprintf(stderr, "isaac: %ld episodes ended on an unported branch; by isaac.h line:\n", total);
    for (int k = 0; k < 20; k++) {
        int best = 0;
        for (int l = 1; l < ISAAC_FAULT_LINES; l++) {
            best = lines[l] > lines[best] ? l : best;
        }
        if (lines[best] == 0) {
            break;
        }
        fprintf(stderr, "  isaac.h:%d  %d\n", best, lines[best]);
        lines[best] = 0;
    }
}

// One env from the top: grid cells, then entities as circles of their collision radius
static void isaac_draw(const Env* h, int frameskip, int* rendering) {
    const IsGame* g = &h->g;
    const IsRoom* r = &g->room;
    float s = 1.5f;
    if (!*rendering) {
        InitWindow((int)(40 * IS_OBS_W * s), (int)(40 * IS_OBS_H * s), "PufferLib Isaac");
        SetTargetFPS(30 / frameskip > 0 ? 30 / frameskip : 1);
        *rendering = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    BeginDrawing();
    ClearBackground((Color){24, 18, 14, 255});
    for (int i = 0; i < r->w * r->h; i++) {
        int c = is_grid_collision(r, i), t = r->grid[i].type;
        V2 p = is_grid_pos(r, i);
        Color col = t == IS_GRID_DOOR ? (Color){140, 100, 40, 255}
            : c == IS_GC_WALL ? (Color){60, 50, 45, 255}
            : c == IS_GC_PIT ? (Color){5, 5, 5, 255}
            : c != IS_GC_NONE ? (Color){120, 110, 100, 255}
            : (Color){70, 55, 45, 255};
        DrawRectangle((int)((p.x - 20) * s), (int)((p.y - 100) * s), (int)(40 * s),
            (int)(40 * s), col);
    }
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        Color col = e->type == 1 ? (Color){240, 200, 180, 255}
            : e->type == 2 ? (Color){90, 160, 255, 255}
            : e->type == 9 ? (Color){255, 60, 60, 255}
            : (Color){200, 40, 120, 255};
        DrawCircle((int)((e->pos.x - 20) * s), (int)((e->pos.y - 100) * s),
            (e->size > 2 ? e->size : 2) * s, col);
    }
    DrawText(TextFormat("hearts %d  kills %d  step %d", g->player.hearts, h->kills, h->steps),
        10, 10, 20, RAYWHITE);
    EndDrawing();
    puf_web_vsync();
}

#endif
