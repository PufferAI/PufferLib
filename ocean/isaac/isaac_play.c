// The real-game policy runner's native half (ocean/isaac/isaac_play.py loads it): an 'F'
// record of the live game becomes an IsGame through the parity test's own import, the
// observation is the one the CUDA env trains on (is_observe), and puffercpu's PufferNet
// samples the buttons, mapped as ocean/isaac/isaac.cu's isaac_held maps them.
//
// clang -O2 -ffp-contract=off -shared -fPIC -Wall -Wno-unused-function -Iocean/isaac \
//     -Ibuild/isaac -Isrc ocean/isaac/isaac_play.c -lm -o build/isaac/libisaac_play.so
#define ISAAC_IMPORT_ONLY
#include <setjmp.h>
#include "../../tests/test_isaac_parity.c"
#include "puffercpu.c"

#define PLAY_FAULT 0xffffffffu

static IsGame play_g;
static Rec play_rec;
static PufferNet* play_net;
static float play_obs[IS_OBS_SIZE];
static IsObsMem play_mem;
static int play_last[3];
static const unsigned char* play_mask;
static jmp_buf play_jmp;
static int play_guarded;

// glibc's assert calls this. A failed assert inside a runner call returns from that call
// as a fault, which its caller ends the run on, as the env ends an episode on an unported
// branch (the default abort killed the watcher). Hidden, so the library's own asserts bind
// here and not to libc's
__attribute__((visibility("hidden"), noreturn)) void __assert_fail(const char* expr,
        const char* file, unsigned int line, const char* fn) {
    fprintf(stderr, "%s:%u: %s: Assertion `%s' failed.\n", file, line, fn, expr);
    if (!play_guarded) {
        abort();
    }
    play_guarded = 0;
    longjmp(play_jmp, 1);
}

// The checkpoint's network (the [policy] hidden_size/num_layers it was trained with)
int isaac_play_init(const char* weights, int hidden, int layers, unsigned int seed) {
    Weights* w = load_weights(weights);
    if (w == NULL) {
        return 0;
    }
    int act_sizes[3] = {IS_ACT_MOVE, IS_ACT_SHOOT, IS_ACT_USE};
    play_net = make_puffernet(w, 1, IS_OBS_SIZE, hidden, layers, act_sizes, 3);
    is_init_units();
    srand(seed);
    return 1;
}

// The game's state at one 'F' record (the bytes Trace.build made); 0 on a fault. The parity
// test's import leaves the item-derived stats to EvaluateItems (it only compares them), so
// they are read here from the player's own record, the observation seeing the game's values;
// the held collectibles too, before the import, which would otherwise run EvaluateItems for
// a new one only to recompute those stats (its unported weapon block ended a watch)
int isaac_play_import(const uint8_t* rec, long len) {
    if (setjmp(play_jmp)) {
        return 0;
    }
    play_guarded = 1;
    Trace t = {rec, rec + len};
    int ok = trace_next(&t, &play_rec);
    assert(ok && play_rec.kind == 'F' && t.p == t.end);
    // the sim's scheduled effect sounds (drip landings, blasts) are consumed by its own
    // updates, which the runner never runs: a water room's drips filled the 32 slots
    // (is_drip_adopt's assert ended a watch on floor 2)
    play_g.n_effect = 0;
    const Blob* ib = items_of(&play_rec);
    for (int k = 0; ib != NULL && k < (int)(ib->size / 4) && k < IS_MAX_COLLECTIBLE; k++) {
        play_g.player.n_collectible[k] = (int16_t)G(int, ib->b, 4 * k);
    }
    import_game(&play_g, &play_rec);
    for (int k = 0; k < play_rec.n_ents; k++) {
        if (play_rec.ents[k].type != 1) {
            continue;
        }
        const uint8_t* b = play_rec.ents[k].b;
        IsPlayer* p = &play_g.player;
        p->max_fire_delay = G(int, b, 0x26e0);
        p->shot_speed = G(float, b, 0x26e4);
        p->damage = G(float, b, 0x26f0);
        p->tear_height = G(float, b, 0x26f4);
        p->tear_falling_speed = G(float, b, 0x26f8);
        p->tear_falling_accel = G(float, b, 0x26fc);
        p->tear_flags = G(uint64_t, b, 0x2700);
        p->move_speed = G(float, b, 0x27e4);
        p->luck = G(float, b, 0x27e8);
        p->can_fly = G(uint8_t, b, 0x27ec);
        p->tear_poison_damage = G(float, b, 0x27f8);
        break;
    }
    play_guarded = 0;
    return 1;
}

// One decision from the imported state, its buttons or PLAY_FAULT; `first` clears the
// recurrent state as the trainer does after a terminal, and the observation's room memory
// as the env's reset does. The observation stays in isaac_play_obs for checks; the use head
// is masked as the env masks it (is_action_mask)
uint32_t isaac_play_act(int first) {
    if (setjmp(play_jmp)) {
        return PLAY_FAULT;
    }
    play_guarded = 1;
    if (first) {
        play_mem.stage = -1;
    }
    is_observe(&play_g, &play_mem, play_obs);
    float act[3];
    float term = first ? 1.0f : 0.0f;
    static unsigned char mask[IS_ACT_N];
    is_action_mask(&play_g, mask);
    play_mask = mask;
    forward_puffernet(play_net, play_obs, act, mask, &term);
    for (int h = 0; h < 3; h++) {
        play_last[h] = (int)act[h];
    }
    play_guarded = 0;
    return is_action_held((int)act[0], (int)act[1], (int)act[2]);
}

// The last decision's network, for isaac_watch.py's in-game overlay: the decoder's output
// (the 9 movement, 5 shooting and 4 use logits, then the value), every MinGRU layer's state
// after the step (layers x hidden; never negative: each is a convex mix of its last value
// and a positive candidate) and the three sampled action indices
const float* isaac_play_decoder(void) {
    return play_net->decoder->output;
}

const float* isaac_play_gru_state(void) {
    return play_net->mingru->state;
}

void isaac_play_last_action(int* out) {
    for (int h = 0; h < 3; h++) {
        out[h] = play_last[h];
    }
}

// The last decision's action mask (IS_ACT_N bytes): the overlay hides masked options
const unsigned char* isaac_play_mask(void) {
    return play_mask;
}

// The env's episode bookkeeping on the imported state, ISAAC_PLAY_STATUS ints: live enemies
// (is_obs_live_enemy, as isaac_enemies counts them), the player's health (isaac_health:
// red, soul, eternal), the room index, the room type, the live bosses (isaac_bosses), the
// stage, the current room's clear bit (the descriptor's flags, imported every frame), the
// player's death (its entity's Dead, or Entity_Player::TakeDamage's rule: no red, soul or
// bone hearts left; bone hearts keep a player alive, so the health sum alone misreads a
// run whose last hearts are bones) and, for the runners' logs, the hearts one by one: red,
// soul, the black-heart bits, eternal, bone, the containers and the entity's Dead flag
void isaac_play_status(int* out) {
    int n = 0, bosses = 0;
    for (int k = 1; k < play_g.n_order; k++) {
        const IsEnt* e = &play_g.ent[play_g.order[k]];
        n += is_obs_live_enemy(e);
        bosses += is_obs_live_enemy(e) && e->u.npc.boss;
    }
    const IsPlayer* p = &play_g.player;
    int dead = play_g.ent[0].dead;
    out[0] = n;
    out[1] = p->hearts + p->soul_hearts + p->eternal_hearts;
    out[2] = play_g.room_index;
    out[3] = play_g.room.type;
    out[4] = bosses;
    out[5] = play_g.stage;
    out[6] = is_desc(&play_g, play_g.room_index)->flags & 1;
    out[7] = dead || (p->hearts < 1 && p->soul_hearts < 1 && p->bone_hearts < 1);
    out[8] = p->hearts;
    out[9] = p->soul_hearts;
    out[10] = p->black_hearts;
    out[11] = p->eternal_hearts;
    out[12] = p->bone_hearts;
    out[13] = p->max_hearts;
    out[14] = dead;
}

const float* isaac_play_obs(void) {
    return play_obs;
}

int isaac_play_obs_size(void) {
    return IS_OBS_SIZE;
}
