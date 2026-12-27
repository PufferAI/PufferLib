#ifndef OSRS_WORLD_VIEW_H
#define OSRS_WORLD_VIEW_H

#include <math.h>

#include "ocean/osrs/world/gen/combat_anims_generated.h"
#include "ocean/osrs/world/gen/combat_gfx_generated.h"
#include "ocean/osrs/world/world_render_api.h"
#include "ocean/osrs/world/world_construction.h"
#include "ocean/osrs/world/world_skill.h"

/* Sim to viewer: pure reads of a World into draw lists. Nothing here is compiled into training builds, and nothing here
   writes the World. What the sim does not hold (last tick's tiles, last facing) lives in viewer-owned WorldViewMemory. */

enum { WORLD_VIEW_PILE = 3, WORLD_VIEW_CYCLES = 30, WORLD_VIEW_PROJECTILES = 1024, WORLD_VIEW_SPLASHES = 256 };

/* What the viewer remembers of one actor: its seq requests, rotation, hitsplats (splat_src: who dealt each), health bar and the
   spotanims combat set on it, as WorldViewEntity carries them; anim and anim_tick: the agent's last sim seq request taken in;
   face_tick: its last face square taken in. */
typedef struct {
    int32_t seq[WORLD_VIEW_SEQS];
    uint32_t seq_cycle[WORLD_VIEW_SEQS];
    uint32_t anim_tick, face_tick;
    uint16_t anim, anim_pad;
    uint8_t seq_n, splat_next, hp30, prev_toxin;
    uint8_t prev_disease, pad[3];
    uint16_t rot, orient;
    uint32_t bar_cycle;
    WorldViewSplat splat[WORLD_VIEW_SPLATS];
    uint32_t splat_src[WORLD_VIEW_SPLATS];
    WorldViewSpot spot[WORLD_VIEW_SPOTS];
} WorldViewActor;

/* A magic attack from src that missed, its hit landing on dst at tick: that hit draws no hitsplat and no health bar. */
typedef struct {
    uint32_t src, dst, tick;
} WorldViewSplash;

/* proj: the projectiles in flight, serial the last one's. */
typedef struct {
    uint32_t* agent_tile;
    WorldViewActor* agent;
    uint32_t* npc_tile;
    WorldViewActor* npc;
    uint32_t agent_cap, npc_cap;
    WorldViewProjectile proj[WORLD_VIEW_PROJECTILES];
    WorldViewSplash splash[WORLD_VIEW_SPLASHES];
    uint32_t proj_n, splash_n, serial;
} WorldViewMemory;

/* Worn obj ids of an agent by client wearpos (0xFFFF empty). Equipment has no world owner yet, so the caller supplies it. */
typedef struct {
    void (*worn)(const void* ctx, uint32_t agent, uint16_t out[WORLD_WORN_SLOTS]);
    const void* ctx;
} WorldViewWorn;

typedef struct {
    const char* label;
    const char* icon;
} WorldViewStyle;

typedef struct {
    const WorldViewStyle* buttons[WORLD_STANCES];
    int count, selected, special;
} WorldViewCombatTab;

/* Rev 241 (osrs-dumps 4392371), combat_interface_weapon_category:button and combat_interface_setup.
   Labels and icons belong to the weapon and com_mode slot, not the XP style. Pack only the simulator's legal slots. */
static inline WorldViewCombatTab world_view_combat_tab(const WorldAgent* a) {
    static const WorldViewStyle styles[WORLD_WEAPON_CATEGORIES][WORLD_STANCES] = {
        [0]  = {{"Punch", "combaticons_14"}, {"Kick", "combaticons_15"}, [3] = {"Block", "combaticons_16"}},
        [1]  = {{"Chop", "combaticons_1"}, {"Hack", "combaticons_2"}, {"Smash", "combaticons_3"}, {"Block", "combaticons_0"}},
        [2]  = {{"Pound", "combaticons2_2"}, {"Pummel", "combaticons2_3"}, [3] = {"Block", "combaticons2_0"}},
        [3]  = {{"Accurate", "combaticons2_15"}, {"Rapid", "combaticons2_16"}, [3] = {"Longrange", "combaticons2_17"}},
        [4]  = {{"Chop", "combaticons3_6"}, {"Slash", "combaticons3_5"}, {"Lunge", "combaticons3_4"}, {"Block", "combaticons3_7"}},
        [5]  = {{"Accurate", "combaticons2_5"}, {"Rapid", "combaticons2_6"}, [3] = {"Longrange", "combaticons2_7"}},
        [6]  = {{"Scorch", "combaticons3_16"}, {"Flare", "combaticons3_17"}, {"Blaze", "combaticons3_18"}},
        [7]  = {{"Short fuse", "combaticons3_15"}, {"Medium fuse", "combaticons3_9"}, [3] = {"Long fuse", "combaticons3_8"}},
        [8]  = {[1] = {"Kick", "combaticons_15"}},
        [9]  = {{"Chop", "combaticons_6"}, {"Slash", "combaticons_5"}, {"Lunge", "combaticons_7"}, {"Block", "combaticons_4"}},
        [10] = {{"Chop", "combaticons_6"}, {"Slash", "combaticons_5"}, {"Smash", "combaticons_5"}, {"Block", "combaticons_4"}},
        [11] = {{"Spike", "combaticons3_1"}, {"Impale", "combaticons3_3"}, {"Smash", "combaticons3_2"}, {"Block", "combaticons3_0"}},
        [12] = {{"Jab", "combaticons3_11"}, {"Swipe", "combaticons3_12"}, [3] = {"Fend", "combaticons3_10"}},
        [13] = {{"Bash", "combaticons2_13"}, {"Pound", "combaticons2_14"}, [3] = {"Block", "combaticons_19"}},
        [14] = {{"Reap", "combaticons2_19"}, {"Chop", "combaticons2_9"}, {"Jab", "combaticons2_18"}, {"Block", "combaticons2_8"}},
        [15] = {{"Lunge", "combaticons_8"}, {"Swipe", "combaticons_18"}, {"Pound", "combaticons_9"}, {"Block", "combaticons_17"}},
        [16] = {{"Pound", "combaticons_13"}, {"Pummel", "combaticons_11"}, {"Spike", "combaticons_12"}, {"Block", "combaticons_10"}},
        [17] = {{"Stab", "combaticons_7"}, {"Lunge", "combaticons_6"}, {"Slash", "combaticons_5"}, {"Block", "combaticons_4"}},
        [18] = {{"Bash", "combaticons2_13"}, {"Pound", "combaticons2_14"}, [3] = {"Focus", "combaticons_19"}},
        [19] = {{"Accurate", "combaticons2_10"}, {"Rapid", "combaticons2_11"}, [3] = {"Longrange", "combaticons2_12"}},
        [20] = {{"Flick", "combaticons3_13"}, {"Lash", "combaticons3_14"}, [3] = {"Deflect", "combaticons3_13"}},
        [21] = {{"Jab", "combaticons2_13"}, {"Swipe", "combaticons2_14"}, [3] = {"Fend", "combaticons_19"}},
        [22] = {{"Lunge", "combaticons_8"}, {"Swipe", "combaticons_18"}, {"Pound", "combaticons_9"}, {"Block", "combaticons_17"}},
        [23] = {{"Chop", "combaticons_6"}, {"Slash", "combaticons_5"}, {"Smash", "combaticons_5"}, {"Block", "combaticons_4"}},
        [24] = {{"Accurate", "combaticons2_10"}, {"Accurate", "combaticons2_10"}, [3] = {"Longrange", "combaticons2_12"}},
        [27] = {{"Pound", "combaticons2_2"}, {"Pummel", "combaticons2_3"}, [3] = {"Smash", "combaticons2_0"}},
        [28] = {{"Pummel", "combaticons2_1"}, [3] = {"Block", "combaticons2_0"}},
    };
    /* The simulator's category 22 is Banner (client 25). Partisans (client 30) share Pickaxe's stance rules, not its graphics. */
    static const WorldViewStyle partisan[] = {
        {"Stab", "combaticons_7"}, {"Lunge", "combaticons_6"}, {"Pound", "combaticons_5"}, {"Block", "combaticons_4"},
    };
    uint16_t weapon = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    const WorldGearRow* gear = world_gear_row(weapon);
    uint32_t cat = world_weapon_category(a);
    const WorldViewStyle* row = styles[cat];
    if (cat == 11 && (gear->family == WGF_KERIS || gear->family == WGF_KERIS_BREACHING || gear->family == WGF_KERIS_AMASCUT)) row = partisan;

    WorldViewCombatTab tab = {.selected = -1, .special = gear->spec != OSRS_SPEC_NONE || world_script_spec_cost(weapon)};
    int active = world_autocast(a) == WORLD_NONE16 ? world_stance_slot(a) : -1;
    for (int k = 0; k < WORLD_STANCES; k++) {
        if (!world_stance_legal(a, k)) continue;
        if (k == active) tab.selected = tab.count;
        tab.buttons[tab.count++] = &row[k];
    }
    return tab;
}

static inline uint32_t world_view_agent_tile(const WorldAgent* a) { return osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane); }

static inline uint32_t world_view_npc_tile(const WorldNpc* n) { return osrs_world_pack_tile(n->x, n->y, n->plane); }

/* Client orientation (0 south, 512 west, 1024 north, 1536 east) of an entity centred at (x, y) facing (tx, ty), tile units (class101). */
static inline uint16_t world_view_face(double x, double y, double tx, double ty) {
    return (uint16_t)((int)(atan2(x - tx, y - ty) * 325.94932345220167) & 2047);
}

static inline void world_view_memory_seed(WorldViewMemory* m, const World* w) {
    m->proj_n = m->splash_n = m->serial = 0;
    if (!w->agent_count) m->agent_tile[0] = 0;
    for (uint32_t i = 0; i < w->agent_count; i++) m->agent_tile[i] = world_view_agent_tile(&w->agents[i]);
    for (uint32_t i = 0; i < w->npc_count; i++) {
        m->npc_tile[i] = world_view_npc_tile(&w->npcs[i]);
        m->npc[i].rot = m->npc[i].orient = (uint16_t)(world_tile_hash(i, 1, 2) & 2047);
    }
    m->npc_tile[w->npc_count] = 0;
}

static inline void world_view_memory_init(WorldViewMemory* m, const World* w) {
    uint32_t an = w->agent_count ? w->agent_count : 1;
    uint32_t nn = w->npc_count + 1;
    m->agent_tile = (uint32_t*)calloc(an, sizeof(uint32_t));
    m->agent = (WorldViewActor*)calloc(an, sizeof(WorldViewActor));
    m->npc_tile = (uint32_t*)calloc(nn, sizeof(uint32_t));
    m->npc = (WorldViewActor*)calloc(nn, sizeof(WorldViewActor));
    if (!m->agent_tile || !m->agent || !m->npc_tile || !m->npc) world_abort("world_view_memory_init: allocation failed");
    m->agent_cap = an;
    m->npc_cap = nn;
    world_view_memory_seed(m, w);
}

static inline void world_view_memory_free(WorldViewMemory* m) {
    free(m->agent_tile);
    free(m->agent);
    free(m->npc_tile);
    free(m->npc);
    m->agent_tile = NULL;
    m->agent = NULL;
    m->npc_tile = NULL;
    m->npc = NULL;
    m->agent_cap = 0;
    m->npc_cap = 0;
}

static inline void world_view_memory_reset(WorldViewMemory* m, const World* w) {
    uint32_t an = w->agent_count ? w->agent_count : 1;
    uint32_t nn = w->npc_count + 1;
    if (!m->agent_tile || !m->agent || !m->npc_tile || !m->npc || m->agent_cap != an || m->npc_cap != nn) {
        world_view_memory_free(m);
        world_view_memory_init(m, w);
        return;
    }
    memset(m->agent, 0, sizeof(WorldViewActor) * an);
    memset(m->npc, 0, sizeof(WorldViewActor) * nn);
    world_view_memory_seed(m, w);
}

/* Before world_step: every entity's tile and toxin state at the start of the tick. */
static inline void world_view_tick_begin(WorldViewMemory* m, const World* w) {
    for (uint32_t i = 0; i < w->agent_count; i++) {
        m->agent_tile[i] = world_view_agent_tile(&w->agents[i]);
        m->agent[i].prev_toxin = w->agents[i].c.toxin;
        m->agent[i].prev_disease = w->agents[i].c.disease_level != 0;
    }
    for (uint32_t word = 0; word <= w->npc_count / 64; word++)
        for (uint64_t bits = w->npc_active[word]; bits; bits &= bits - 1) {
            uint32_t i = word * 64 + (uint32_t)__builtin_ctzll(bits);
            m->npc_tile[i] = world_view_npc_tile(&w->npcs[i]);
            m->npc[i].prev_toxin = w->combat.npc[i].toxin;
        }
}

/* Centre of an NPC or player interaction target in tile units, for facing. */
static inline void world_view_target_centre(const World* w, const WorldTarget* t, double* x, double* y) {
    if (t->kind == WORLD_TARGET_NPC) {
        const WorldNpc* n = &w->npcs[t->handle];
        *x = n->x + n->size * 0.5, *y = n->y + n->size * 0.5;
    } else {
        *x = w->agents[t->handle].p.x + 0.5, *y = w->agents[t->handle].p.y + 0.5;
    }
}

static inline WorldViewActor* world_view_actor(WorldViewMemory* m, uint32_t id) {
    return id & WORLD_ENTITY_NPC ? &m->npc[id & ~WORLD_ENTITY_NPC] : &m->agent[id];
}

/* Inserts seq request seq (-1: resetAnim) starting at client cycle in cycle order, after the requests of the same cycle, keeping the
   newest WORLD_VIEW_SEQS: the oldest falls out, the new one itself when it is the oldest. */
static inline void world_view_seq(WorldViewActor* v, int32_t seq, uint32_t cycle) {
    int32_t s[WORLD_VIEW_SEQS + 1];
    uint32_t t[WORLD_VIEW_SEQS + 1];
    int n = 0, put = 0;
    for (int k = 0; k < v->seq_n; k++) {
        if (!put && v->seq_cycle[k] > cycle) s[n] = seq, t[n++] = cycle, put = 1;
        s[n] = v->seq[k], t[n++] = v->seq_cycle[k];
    }
    if (!put) s[n] = seq, t[n++] = cycle;
    int drop = n > WORLD_VIEW_SEQS ? n - WORLD_VIEW_SEQS : 0;
    memcpy(v->seq, s + drop, sizeof(s[0]) * (size_t)(n - drop));
    memcpy(v->seq_cycle, t + drop, sizeof(t[0]) * (size_t)(n - drop));
    v->seq_n = (uint8_t)(n - drop);
}

/* Client addHitSplat (Actor.java): 4 slots; with every slot showing the new splat is dropped (the standard hitmarks have no
   replace mode); after every slot expired the round robin restarts at 0; else the first free slot from the round robin. */
static inline void world_view_splat(WorldViewActor* v, int damage, WorldSplatKind kind, uint32_t src, uint32_t cycle) {
    int showing = 0;
    for (int k = 0; k < WORLD_VIEW_SPLATS; k++) showing += v->splat[k].cycle && cycle < v->splat[k].cycle + WORLD_SPLAT_CYCLES;
    if (showing == WORLD_VIEW_SPLATS) return;
    if (!showing) v->splat_next = 0;
    for (int k = 0; k < WORLD_VIEW_SPLATS; k++) {
        int s = (v->splat_next + k) % WORLD_VIEW_SPLATS;
        if (v->splat[s].cycle && cycle < v->splat[s].cycle + WORLD_SPLAT_CYCLES) continue;
        v->splat[s] = (WorldViewSplat){(int16_t)damage, 0, (uint8_t)kind, cycle};
        v->splat_src[s] = src;
        v->splat_next = (uint8_t)((s + 1) % WORLD_VIEW_SPLATS);
        return;
    }
}

/* Health in 30ths (headbar 0, 30 segments), at least 1 while above 0. */
static inline uint8_t world_view_hp30(int hp, int max) {
    int f = hp * 30 / max;
    return (uint8_t)(hp > 0 && !f ? 1 : f);
}

/* Attack seq of an attack event's attacker (OpenRune MeleeAnimationAndSound): an NPC's attack_anim; a spell's cast seq, the staff one
   with a staff wielded (OpenRune ElementalSpells castStrikeAnim); a special's seq; an agent's wielded weapon's seq for its stance, the
   unarmed punch (kick at stance 2) when the weapon has none. */
static inline int32_t world_view_attack_seq(const World* w, const WorldCombatEvent* e) {
    if (e->src & WORLD_ENTITY_NPC) {
        const OsrsNpcCombatAnims* a = osrs_npc_combat_anims(world_npc_type(w, e->src & ~WORLD_ENTITY_NPC));
        return a ? a->attack : -1;
    }
    uint16_t weapon = w->agents[e->src].worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (e->swing == WORLD_SWING_RANGED && osrs_weapon_combat_anims(e->arg)) weapon = e->arg;
    if (e->swing == WORLD_SWING_SPELL || e->swing == WORLD_SWING_SPLASH) {
        const OsrsSpellGfx* g = osrs_spell_gfx(e->arg);
        assert(g);
        return osrs_obj_is_staff(weapon) ? g->seq_staff : g->seq;
    }
    const OsrsSpecGfx* spec = e->swing == WORLD_SWING_SPEC ? osrs_spec_gfx(weapon) : NULL;
    if (spec && spec->seq >= 0) return spec->seq;
    const OsrsWeaponCombatAnims* wa = osrs_weapon_combat_anims(weapon);
    if (wa && wa->stance[e->stance] >= 0) return wa->stance[e->stance];
    return e->stance == 1 ? OSRS_SEQ_HUMAN_UNARMED_KICK : OSRS_SEQ_HUMAN_UNARMED_PUNCH;
}

/* Defend seq of an attacked actor: an NPC's defend_anim; an agent's shield defend seq unless it is the unarmed block, else its
   weapon's, else the unarmed block (OpenRune Player.resolveDefendAnim). */
static inline int32_t world_view_defend_seq(const World* w, uint32_t id) {
    if (id & WORLD_ENTITY_NPC) {
        const OsrsNpcCombatAnims* a = osrs_npc_combat_anims(world_npc_type(w, id & ~WORLD_ENTITY_NPC));
        return a ? a->defend : -1;
    }
    const OsrsWeaponCombatAnims* left = osrs_weapon_combat_anims(w->agents[id].worn.obj[OSRS_WEARPOS_LEFT_HAND]);
    const OsrsWeaponCombatAnims* right = osrs_weapon_combat_anims(w->agents[id].worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
    if (left && left->defend >= 0 && left->defend != OSRS_SEQ_HUMAN_UNARMED_BLOCK) return left->defend;
    if (right && right->defend >= 0) return right->defend;
    return OSRS_SEQ_HUMAN_UNARMED_BLOCK;
}

/* Packed tile and footprint size of an agent or NPC id. */
static inline uint32_t world_view_id_tile(const World* w, uint32_t id, int* size) {
    if (!(id & WORLD_ENTITY_NPC)) {
        *size = 1;
        return world_view_agent_tile(&w->agents[id]);
    }
    const WorldNpc* n = &w->npcs[id & ~WORLD_ENTITY_NPC];
    *size = n->size;
    return world_view_npc_tile(n);
}

/* Sets spotanim spot (OSRS_SPOT_NONE: none) on slot of v, requested at tick, shown delay client cycles later. */
static inline void world_view_spot_set(WorldViewActor* v, int slot, uint16_t spot, int16_t height, uint32_t tick, uint32_t delay) {
    if (spot != OSRS_SPOT_NONE) v->spot[slot] = (WorldViewSpot){tick, (uint16_t)(spot + 1), height, (uint16_t)delay, 0};
}

/* Launches attack e's projectile of spotanim travel along projanim p (OpenRune ProjAnim: from the attacker's tile, or the attacker
   itself when src_tracks, at the target, ending delay + length + step * distance cycles after the attack). Returns that end. */
static inline uint32_t world_view_launch(WorldViewMemory* m, const World* w, const WorldCombatEvent* e, uint16_t travel, const OsrsProjAnim* p,
                                         int src_tracks) {
    int ss, ds;
    uint32_t st = world_view_id_tile(w, e->src, &ss), dt = world_view_id_tile(w, e->dst, &ds);
    int d = encounter_rect_distance((int)osrs_world_tile_x(st), (int)osrs_world_tile_y(st), ss, (int)osrs_world_tile_x(dt), (int)osrs_world_tile_y(dt), ds);
    uint32_t end = (uint32_t)(p->delay + p->length + p->step * d), cycle = w->tick * WORLD_VIEW_CYCLES;
    if (travel == OSRS_SPOT_NONE) return end;
    if (m->proj_n == WORLD_VIEW_PROJECTILES) world_abort("world_view_launch: more projectiles in flight than WORLD_VIEW_PROJECTILES");
    m->proj[m->proj_n++] = (WorldViewProjectile){++m->serial, src_tracks ? e->src : WORLD_VIEW_NO_ID, e->dst, st, dt, cycle + (uint32_t)p->delay,
                                                 cycle + end, travel, p->start_height, p->end_height, p->angle, p->offset, 0};
    return end;
}

/* An attack event's seqs, spotanims and projectile: an agent turns to face its target (a spell cast ends the interaction that would
   face it); the attacker's attack seq; an NPC with ranged or magic data its launch spotanim,
   projectile and impact (splash when it missed) on the target as it lands; a spell's launch spotanim, projectile and impact or splash
   (OpenRune ElementalSpells, playMagicHitFx, playMagicSplashFx); a special's launch spotanim, optional projectile and target impact;
   the target's defend seq where the hit lands (OpenRune combatPlayDefendAnim(clientDelay), LostCity anim(defendanim, duration)), at
   the swing for melee. */
static inline void world_view_attack(WorldViewMemory* m, const World* w, const WorldCombatEvent* e) {
    WorldViewActor* src = world_view_actor(m, e->src);
    WorldViewActor* dst = world_view_actor(m, e->dst);
    uint32_t cycle = w->tick * WORLD_VIEW_CYCLES, hit = 0;
    int splash = e->swing == WORLD_SWING_SPLASH;
    if (splash) {
        if (m->splash_n == WORLD_VIEW_SPLASHES) world_abort("world_view_attack: more splashes in flight than WORLD_VIEW_SPLASHES");
        m->splash[m->splash_n++] = (WorldViewSplash){e->src, e->dst, w->tick + e->delay};
    }
    if (e->src & WORLD_ENTITY_NPC) {
        const OsrsNpcAttackGfx* g = osrs_npc_attack_gfx(world_npc_type(w, e->src & ~WORLD_ENTITY_NPC));
        if (g) {
            world_view_spot_set(src, 0, g->launch, g->launch_height, w->tick, 0);
            hit = world_view_launch(m, w, e, g->travel, &g->proj, 1);
            world_view_spot_set(dst, 0, splash ? g->splash : g->impact, splash ? g->splash_height : g->impact_height, w->tick, hit);
        }
    } else if (e->swing == WORLD_SWING_SPELL || splash) {
        const OsrsSpellGfx* g = osrs_spell_gfx(e->arg);
        world_view_spot_set(src, 0, g->launch, g->launch_height, w->tick, 0);
        hit = world_view_launch(m, w, e, g->travel, &g->proj, 0);
        world_view_spot_set(dst, 0, splash ? OSRS_SPOT_SPLASH : g->impact, splash ? OSRS_SPLASH_HEIGHT : g->impact_height, w->tick, hit);
    } else if (e->swing == WORLD_SWING_SPEC) {
        const OsrsSpecGfx* g = osrs_spec_gfx(w->agents[e->src].worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
        if (g) {
            world_view_spot_set(src, g->slot, g->spot, g->height, w->tick, (uint32_t)g->delay);
            if (g->travel != OSRS_SPOT_NONE) hit = world_view_launch(m, w, e, g->travel, &g->proj, 0);
            world_view_spot_set(dst, 0, g->impact, g->impact_height, w->tick, hit);
        }
    } else if (e->swing == WORLD_SWING_RANGED) {
        const OsrsRangedGfx* ammo = osrs_ranged_gfx(e->arg);
        const OsrsRangedGfx* weapon = ammo->proj.step ? ammo : osrs_ranged_gfx(w->agents[e->src].worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
        world_view_spot_set(src, 0, ammo->launch, OSRS_RANGED_LAUNCH_HEIGHT, w->tick, 0);
        hit = world_view_launch(m, w, e, ammo->travel, &weapon->proj, 0);
    }
    if (!(e->src & WORLD_ENTITY_NPC)) {
        const WorldAgent* a = &w->agents[e->src];
        WorldTarget t = {.kind = e->dst & WORLD_ENTITY_NPC ? WORLD_TARGET_NPC : WORLD_TARGET_PLAYER, .handle = e->dst & ~WORLD_ENTITY_NPC};
        double tx, ty;
        world_view_target_centre(w, &t, &tx, &ty);
        if (tx != a->p.x + 0.5 || ty != a->p.y + 0.5) src->orient = world_view_face(a->p.x + 0.5, a->p.y + 0.5, tx, ty);
    }
    int32_t attack = world_view_attack_seq(w, e), defend = world_view_defend_seq(w, e->dst);
    if (attack >= 0) world_view_seq(src, attack, cycle);
    if (defend >= 0) world_view_seq(dst, defend, cycle + hit);
}

/* Takes the splash of a hit event landing this tick out; 1 when there was one. */
static inline int world_view_splashed(WorldViewMemory* m, const WorldCombatEvent* e, uint32_t tick) {
    for (uint32_t k = 0; k < m->splash_n; k++) {
        const WorldViewSplash* s = &m->splash[k];
        if (s->src != e->src || s->dst != e->dst || s->tick != tick) continue;
        m->splash[k] = m->splash[--m->splash_n];
        return 1;
    }
    return 0;
}

/* After world_step: an agent's new sim seq request, a despawned NPC forgets its seqs, splats and health bar (the client builds a new
   NPC when it respawns), rotation reached over the tick, the new facing (class85: an interacting NPC or player overrides the step
   direction; an agent that took no step faces the last loc, obj or grave square it targeted, once, as LostCity reorient), the
   projectiles and splashes still to land, and the tick's combat events: world_view_attack, a hitsplat and a health bar where a hit
   lands (none for a splash), the death seq where it brought an NPC to dying. */
static inline void world_view_tick_end(WorldViewMemory* m, const World* w) {
    uint32_t cycle = w->tick * WORLD_VIEW_CYCLES;
    for (uint32_t k = 0; k < m->proj_n;) {
        if (m->proj[k].end < cycle) m->proj[k] = m->proj[--m->proj_n];
        else k++;
    }
    for (uint32_t k = 0; k < m->splash_n;) {
        if (m->splash[k].tick < w->tick) m->splash[k] = m->splash[--m->splash_n];
        else k++;
    }
    for (uint32_t i = 0; i < w->agent_count; i++) {
        const WorldAgent* a = &w->agents[i];
        WorldViewActor* v = &m->agent[i];
        if ((a->cold->anim || a->cold->anim_tick) && (a->cold->anim != v->anim || a->cold->anim_tick != v->anim_tick)) {
            world_view_seq(v, a->cold->anim == WORLD_ANIM_RESET ? -1 : (int32_t)a->cold->anim, a->cold->anim_tick * WORLD_VIEW_CYCLES);
            v->anim = a->cold->anim, v->anim_tick = a->cold->anim_tick;
        }
        v->rot = world_view_turn(v->rot, v->orient, 30);
        int px = (int)osrs_world_tile_x(m->agent_tile[i]), py = (int)osrs_world_tile_y(m->agent_tile[i]);
        double tx, ty;
        if (a->ix.kind == WORLD_TARGET_NPC || a->ix.kind == WORLD_TARGET_PLAYER) {
            world_view_target_centre(w, &a->ix, &tx, &ty);
            if (tx != a->p.x + 0.5 || ty != a->p.y + 0.5) v->orient = world_view_face(a->p.x + 0.5, a->p.y + 0.5, tx, ty);
        } else if (px != a->p.x || py != a->p.y) {
            v->orient = world_view_face(px, py, a->p.x, a->p.y);
        } else if (a->cold->face_tick != v->face_tick) {
            v->face_tick = a->cold->face_tick;
            tx = a->cold->face_x2 * 0.5, ty = a->cold->face_y2 * 0.5;
            if (tx != a->p.x + 0.5 || ty != a->p.y + 0.5) v->orient = world_view_face(a->p.x + 0.5, a->p.y + 0.5, tx, ty);
        }
    }
    for (uint32_t i = 0; i < w->npc_count; i++) {
        const WorldNpc* n = &w->npcs[i];
        WorldViewActor* v = &m->npc[i];
        if (!world_npc_active(w, i) || n->mode == WORLD_NPC_DEAD) {
            v->seq_n = 0, v->bar_cycle = 0;
            memset(v->splat, 0, sizeof(v->splat));
            memset(v->spot, 0, sizeof(v->spot));
            continue;
        }
        v->rot = world_view_turn(v->rot, v->orient, 30);
        uint32_t target = w->combat.npc[i].target;
        double cx = n->x + n->size * 0.5, cy = n->y + n->size * 0.5;
        int px = (int)osrs_world_tile_x(m->npc_tile[i]), py = (int)osrs_world_tile_y(m->npc_tile[i]);
        if (n->mode != WORLD_NPC_DYING && target != WORLD_NO_AGENT && w->agents[target].c.life == WORLD_LIFE_ALIVE) {
            double tx = w->agents[target].p.x + 0.5, ty = w->agents[target].p.y + 0.5;
            if (tx != cx || ty != cy) v->orient = world_view_face(cx, cy, tx, ty);
        } else if (px != n->x || py != n->y) v->orient = world_view_face(px, py, n->x, n->y);
    }
    for (uint32_t k = 0; k < w->combat_event_n; k++) {
        const WorldCombatEvent* e = &w->combat_events[k];
        WorldViewActor* dst = world_view_actor(m, e->dst);
        if (e->kind == WORLD_EVENT_ATTACK) {
            world_view_attack(m, w, e);
            continue;
        }
        if (world_view_splashed(m, e, w->tick)) continue;
        WorldSplatKind skind = WORLD_SPLAT_NORMAL;
        if (e->src == e->dst && e->swing == WORLD_SWING_NPC && e->damage > 0) {
            if (dst->prev_toxin == WORLD_TOXIN_VENOM) skind = WORLD_SPLAT_VENOM;
            else if (dst->prev_toxin == WORLD_TOXIN_POISON) skind = WORLD_SPLAT_POISON;
            else if (dst->prev_disease) skind = WORLD_SPLAT_DISEASE;
        } else if (e->is_max && e->damage > 0) {
            skind = WORLD_SPLAT_MAX;
        }
        world_view_splat(dst, e->damage, skind, e->src, cycle);
        dst->bar_cycle = cycle;
        if (e->dst & WORLD_ENTITY_NPC) {
            uint32_t i = e->dst & ~WORLD_ENTITY_NPC;
            dst->hp30 = world_view_hp30(w->combat.npc[i].hp, OSRS_NPC_DEFS[w->combat.npc[i].def].hp);
            const OsrsNpcCombatAnims* a = osrs_npc_combat_anims(world_npc_type(w, i));
            if (w->npcs[i].mode == WORLD_NPC_DYING && a && a->death >= 0) world_view_seq(dst, a->death, cycle);
        } else {
            const WorldPlayer* p = &w->agents[e->dst].p;
            dst->hp30 = world_view_hp30(p->current[OSRS_SKILL_HITPOINTS], p->base[OSRS_SKILL_HITPOINTS]);
        }
    }
}

/* Copies an actor's state into a view entity; lit splats are those the observer dealt or took. */
static inline void world_view_actor_out(const WorldViewActor* v, uint32_t self, uint32_t observer, WorldViewEntity* e) {
    e->seq_n = v->seq_n;
    memcpy(e->seq, v->seq, sizeof(e->seq));
    memcpy(e->seq_cycle, v->seq_cycle, sizeof(e->seq_cycle));
    e->rot = v->rot, e->orient = v->orient;
    e->bar_cycle = v->bar_cycle, e->hp30 = v->hp30;
    for (int k = 0; k < WORLD_VIEW_SPLATS; k++) {
        e->splat[k] = v->splat[k];
        e->splat[k].lit = (uint8_t)(self == observer || v->splat_src[k] == observer);
    }
}

static inline int world_view_near(uint32_t x, uint32_t y, int cx, int cy, int radius) {
    return abs((int)x - cx) <= radius && abs((int)y - cy) <= radius;
}

/* Ground objs the observer sees on its plane within radius, at most WORLD_VIEW_PILE per tile by the client pile rule
   (class348.updateItemPile2), walking oldest first: the most valuable (price, times count + 1 when stackable, the oldest on
   ties), then the two oldest other ids. */
static inline int world_view_objs(const World* w, uint32_t observer, int cx, int cy, uint32_t plane, int radius, WorldViewEntity* out, int n, int cap) {
    for (int zx = (cx - radius) >> 3; zx <= (cx + radius) >> 3; zx++)
        for (int zy = (cy - radius) >> 3; zy <= (cy + radius) >> 3; zy++) {
            uint32_t zone = osrs_world_zone(w->s, (uint32_t)zx << 3, (uint32_t)zy << 3, plane);
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
            const WorldZone* z = world_zone_find(w, zone);
            for (uint16_t i = z ? z->obj_head : WORLD_NONE16; i != WORLD_NONE16; i = w->objs[i].next) {
                const WorldObj* o = &w->objs[i];
                if (!world_obj_visible(w, o, observer) || !world_view_near(osrs_world_tile_x(o->tile), osrs_world_tile_y(o->tile), cx, cy, radius)) continue;
                int first = 1;
                for (uint16_t j = z->obj_head; j != i && first; j = w->objs[j].next)
                    first = w->objs[j].tile != o->tile || !world_obj_visible(w, &w->objs[j], observer);
                if (!first) continue;
                uint16_t shown[WORLD_VIEW_PILE] = {WORLD_NONE16, WORLD_NONE16, WORLD_NONE16};
                int64_t best_value = -1;
                for (uint16_t j = i; j != WORLD_NONE16; j = w->objs[j].next) {
                    const WorldObj* q = &w->objs[j];
                    if (q->tile != o->tile || !world_obj_visible(w, q, observer)) continue;
                    int64_t value = (int64_t)osrs_obj_value(q->obj) * (osrs_obj_has(q->obj, OSRS_OBJ_STACKABLE) ? (int64_t)q->count + 1 : 1);
                    if (value >= best_value) shown[0] = j, best_value = value;
                }
                int count = 1;
                for (; count < WORLD_VIEW_PILE; count++) {
                    for (uint16_t j = i; j != WORLD_NONE16; j = w->objs[j].next) {
                        const WorldObj* q = &w->objs[j];
                        if (q->tile != o->tile || !world_obj_visible(w, q, observer)) continue;
                        int dup = 0;
                        for (int k = 0; k < count; k++) dup |= w->objs[shown[k]].obj == q->obj;
                        if (!dup) shown[count] = j;
                    }
                    if (shown[count] == WORLD_NONE16) break;
                }
                for (int k = 0; k < count; k++) {
                    if (n == cap) world_abort("world_view_objs: more ground objs than cap");
                    const WorldObj* q = &w->objs[shown[k]];
                    out[n++] = (WorldViewEntity){.kind = WORLD_VIEW_OBJ, .id = WORLD_VIEW_ID_OBJ | shown[k], .tile = q->tile, .prev_tile = q->tile,
                                                 .obj = q->obj, .overhead_prayer = -1, .count = q->count};
                }
            }
        }
    return n;
}

_Static_assert(WORLD_VIEW_SPOTS == WORLD_SPOT_SLOTS, "one view spot per sim spotanim slot");

/* Each slot shows its newest request: the sim's (s) or combat's (v), combat's on the same tick. */
static inline void world_view_spot(WorldViewEntity* e, const WorldSpot* s, const WorldViewActor* v) {
    for (int k = 0; k < WORLD_SPOT_SLOTS; k++)
        e->spot[k] = v->spot[k].spot && v->spot[k].tick >= s[k].tick ? v->spot[k] : (WorldViewSpot){s[k].tick, s[k].spot, s[k].height, s[k].delay, 0};
}

/* headicons_prayer frame index for an agent's active overhead prayer, or -1 for none. */
static inline int8_t world_view_overhead_prayer(uint32_t prayers) {
    if (prayers & (1u << OSRS_PRAYER_PROTECT_FROM_MELEE)) return 0;
    if (prayers & (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES)) return 1;
    if (prayers & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC)) return 2;
    if (prayers & (1u << OSRS_PRAYER_RETRIBUTION)) return 3;
    if (prayers & (1u << OSRS_PRAYER_SMITE)) return 4;
    if (prayers & (1u << OSRS_PRAYER_REDEMPTION)) return 5;
    return -1;
}

/* Every entity around tile (cx, cy, plane) within radius tiles, with private/splat state resolved for observer. */
static inline int world_view_fill_at(const World* w, const WorldViewMemory* m, const WorldViewWorn* worn, uint32_t observer,
                                     int cx, int cy, uint32_t plane, int radius, WorldViewEntity* out, int cap) {
    int n = 0;
    for (uint32_t i = 0; i < w->agent_count; i++) {
        const WorldAgent* a = &w->agents[i];
        if (!a->placed || a->plane != plane || !world_view_near((uint32_t)a->p.x, (uint32_t)a->p.y, cx, cy, radius)) continue;
        if (n == cap) world_abort("world_view_fill: more entities than cap");
        int moved = a->last_movement == w->tick + 1;
        WorldViewEntity* e = &out[n++];
        *e = (WorldViewEntity){.kind = WORLD_VIEW_PLAYER, .pose = (uint8_t)(!moved ? WORLD_POSE_IDLE : a->steps_taken > 1 ? WORLD_POSE_RUN : WORLD_POSE_WALK),
                               .id = i, .tile = world_view_agent_tile(a), .prev_tile = m->agent_tile[i],
                               .overhead_prayer = world_view_overhead_prayer(a->c.prayers), .skulled = (uint8_t)(a->c.skull_until > w->tick),
                               .phase = world_tile_hash(i, 0, 0)};
        world_view_actor_out(&m->agent[i], i, observer, e);
        world_view_spot(e, a->cold->spot, &m->agent[i]);
        worn->worn(worn->ctx, i, e->worn);
    }
    for (uint32_t word = 0; word <= w->npc_count / 64; word++)
        for (uint64_t bits = w->npc_active[word]; bits; bits &= bits - 1) {
            uint32_t i = word * 64 + (uint32_t)__builtin_ctzll(bits);
            const WorldNpc* npc = &w->npcs[i];
            if (npc->mode == WORLD_NPC_DEAD || npc->plane != plane || !world_view_near(npc->x, npc->y, cx, cy, radius)) continue;
            if (!world_npc_clickable_by(w, i, observer)) continue;
            if (n == cap) world_abort("world_view_fill: more entities than cap");
            WorldViewEntity* e = &out[n++];
            *e = (WorldViewEntity){.kind = WORLD_VIEW_NPC, .pose = (uint8_t)(npc->last_move == w->tick && m->npc_tile[i] != world_view_npc_tile(npc) ? WORLD_POSE_WALK : WORLD_POSE_IDLE),
                                   .npc = world_npc_type(w, i), .id = WORLD_VIEW_ID_NPC | i, .tile = world_view_npc_tile(npc),
                                   .prev_tile = m->npc_tile[i], .overhead_prayer = -1, .phase = world_tile_hash(i, 1, 0)};
            world_view_actor_out(&m->npc[i], WORLD_ENTITY_NPC | i, observer, e);
            static const WorldSpot no_spot[WORLD_SPOT_SLOTS] = {{0}};
            world_view_spot(e, w->npc_spot ? &w->npc_spot[i * WORLD_SPOT_SLOTS] : no_spot, &m->npc[i]);
        }
    return world_view_objs(w, observer, cx, cy, plane, radius, out, n, cap);
}

/* Every entity the observer agent sees within radius tiles on its plane: agents with their worn objs, live NPCs, ground objs. */
static inline int world_view_fill(const World* w, const WorldViewMemory* m, const WorldViewWorn* worn, uint32_t observer, int radius,
                                  WorldViewEntity* out, int cap) {
    const WorldAgent* me = &w->agents[observer];
    return world_view_fill_at(w, m, worn, observer, me->p.x, me->p.y, me->plane, radius, out, cap);
}

/* The projectiles in flight launched on plane within radius tiles of (cx, cy). */
static inline int world_view_projectiles_at(const World* w, const WorldViewMemory* m, int cx, int cy, uint32_t plane, int radius,
                                            WorldViewProjectile* out, int cap) {
    (void)w;
    int n = 0;
    for (uint32_t k = 0; k < m->proj_n; k++) {
        const WorldViewProjectile* p = &m->proj[k];
        if (osrs_world_tile_plane(p->src_tile) != plane ||
            !world_view_near(osrs_world_tile_x(p->src_tile), osrs_world_tile_y(p->src_tile), cx, cy, radius))
            continue;
        if (n == cap) world_abort("world_view_projectiles: more projectiles than cap");
        out[n++] = *p;
    }
    return n;
}

/* The projectiles in flight launched on the observer's plane within radius tiles of it. */
static inline int world_view_projectiles(const World* w, const WorldViewMemory* m, uint32_t observer, int radius, WorldViewProjectile* out, int cap) {
    const WorldAgent* me = &w->agents[observer];
    return world_view_projectiles_at(w, m, me->p.x, me->p.y, me->plane, radius, out, cap);
}

/* A depleted node may borrow an unrelated world.bin def for collision. Its model comes from the
   original node's next stage (skill_data/depleted.tsv), never from the collision stand-in. */
static inline uint32_t world_view_added_loc_id(const World* w, const WorldLocDelta* l) {
    if (l->def == WORLD_NONE16) return WORLD_NONE32;
    if (l->hidden != WORLD_NONE32 && l->tile == l->hidden_tile && w->skill) {
        const OsrsWorldLoc* original = &w->s->locs[l->hidden];
        if (l->shape_angle == original->shape_angle && l->def == w->skill->ix->def_depleted[original->def])
            return wsk_depleted_cache_id(w->s->loc_def_cache_id[original->def]);
    }
    return w->s->loc_def_cache_id[l->def];
}

/* Every live loc delta as renderer rows: HIDE for the static placement a delta hides, ADD for the loc it places. */
static inline int world_view_locs(const World* w, WorldViewLoc* out, int cap) {
    int n = 0;
    for (uint32_t d = 0; d < w->loc_delta_used; d++) {
        const WorldLocDelta* l = &w->loc_deltas[d];
        if (l->tile == WORLD_NONE32) continue;
        uint32_t added_id = world_view_added_loc_id(w, l);
        int hide = l->hidden != WORLD_NONE32, add = added_id != WORLD_NONE32;
        if (n + hide + add > cap) world_abort("world_view_locs: more rows than cap");
        if (hide) {
            const OsrsWorldLoc* s = &w->s->locs[l->hidden];
            out[n++] = (WorldViewLoc){osrs_world_tile_x(l->hidden_tile), osrs_world_tile_y(l->hidden_tile), w->s->loc_def_cache_id[s->def],
                                      (uint8_t)osrs_world_tile_plane(l->hidden_tile), s->shape_angle, WORLD_VIEW_LOC_HIDE, 0};
        }
        if (add)
            out[n++] = (WorldViewLoc){osrs_world_tile_x(l->tile), osrs_world_tile_y(l->tile), added_id,
                                      (uint8_t)osrs_world_tile_plane(l->tile), l->shape_angle, WORLD_VIEW_LOC_ADD, 0};
    }
    return n;
}

/* Every loaded house as the renderer rebuilds its square: room zones copy their template chunk turned with the room, the zones
   around them the template grass (world_construction.h wcn_load). */
static inline int world_view_houses(const World* w, WorldViewHouse* out, int cap) {
    int n = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        uint64_t zones = w->con->agents[a].zones;
        if (!zones) continue;
        if (n == cap) world_abort("world_view_houses: more loaded houses than cap");
        const WcnHouse* h = &w->con->houses[a];
        uint32_t r = osrs_world_house_region(a);
        WorldViewHouse* v = &out[n++];
        *v = (WorldViewHouse){.rx = (int)(r >> 8), .ry = (int)(r & 0xFF), .template_x = WCN_TEMPLATE_X, .template_y = WCN_TEMPLATE_Y,
                              .template_plane = WCN_TEMPLATE_PLANE, .plane = WCN_PLANE};
        for (uint64_t m = zones; m; m &= m - 1) {
            int b = __builtin_ctzll(m), i = wcn_room_at(h, b >> 3, b & 7);
            const WcnRoom* room = i >= 0 ? &h->rooms[i] : NULL;
            v->zones[v->zone_count++] = (WorldViewHouseZone){(uint8_t)(b >> 3), (uint8_t)(b & 7), room ? WCN_ROOMS[room->type].sx : WCN_LAND_SX,
                                                             room ? WCN_ROOMS[room->type].sy : WCN_LAND_SY, room ? room->rot : 0};
        }
        v->key = (uint32_t)osrs_world_fnv(OSRS_WORLD_FNV_SEED, v->zones, sizeof(WorldViewHouseZone) * (size_t)v->zone_count) | 1u;
    }
    return n;
}

/* Changes whenever a loc change is logged. */
static inline uint32_t world_view_loc_version(const World* w) { return w->loc_clock; }

#endif
