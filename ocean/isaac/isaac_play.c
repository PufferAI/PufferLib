// The real-game policy runner's native half (ocean/isaac/isaac_play.py loads it): an 'F'
// record of the live game becomes an IsGame through the parity test's own import, the
// observation is the one the CUDA env trains on (is_observe), and puffercpu's PufferNet
// samples the buttons, mapped as ocean/isaac/isaac.cu's isaac_held maps them.
//
// clang -O2 -ffp-contract=off -shared -fPIC -Wall -Wno-unused-function -Iocean/isaac \
//     -Ibuild/isaac -Isrc ocean/isaac/isaac_play.c -lm -o build/isaac/libisaac_play.so
#define ISAAC_IMPORT_ONLY
#include "../../tests/test_isaac_parity.c"
#include "puffercpu.c"

static IsGame play_g;
static Rec play_rec;
static PufferNet* play_net;
static float play_obs[IS_OBS_SIZE];
static int play_last[2];

// The checkpoint's network (the [policy] hidden_size/num_layers it was trained with)
int isaac_play_init(const char* weights, int hidden, int layers, unsigned int seed) {
    Weights* w = load_weights(weights);
    if (w == NULL) {
        return 0;
    }
    int act_sizes[2] = {9, 5};
    play_net = make_puffernet(w, 1, IS_OBS_SIZE, hidden, layers, act_sizes, 2);
    is_init_units();
    srand(seed);
    return 1;
}

// The game's state at one 'F' record (the bytes Trace.build made)
void isaac_play_import(const uint8_t* rec, long len) {
    Trace t = {rec, rec + len};
    int ok = trace_next(&t, &play_rec);
    assert(ok && play_rec.kind == 'F' && t.p == t.end);
    import_game(&play_g, &play_rec);
}

// One decision from the imported state; `first` clears the recurrent state as the trainer
// does after a terminal. The observation stays in isaac_play_obs for checks.
uint32_t isaac_play_act(int first) {
    is_observe(&play_g, play_obs);
    float act[2];
    float term = first ? 1.0f : 0.0f;
    unsigned char mask[14];
    memset(mask, 1, sizeof(mask));
    forward_puffernet(play_net, play_obs, act, mask, &term);
    play_last[0] = (int)act[0];
    play_last[1] = (int)act[1];
    static const uint32_t move[9] = {0, IS_BTN_LEFT, IS_BTN_RIGHT, IS_BTN_UP, IS_BTN_DOWN,
        IS_BTN_UP | IS_BTN_LEFT, IS_BTN_UP | IS_BTN_RIGHT, IS_BTN_DOWN | IS_BTN_LEFT,
        IS_BTN_DOWN | IS_BTN_RIGHT};
    static const uint32_t shoot[5] = {0, IS_BTN_SHOOTLEFT, IS_BTN_SHOOTRIGHT, IS_BTN_SHOOTUP,
        IS_BTN_SHOOTDOWN};
    return move[(int)act[0]] | shoot[(int)act[1]];
}

// The last decision's network, for isaac_watch.py's in-game overlay: the decoder's output
// (the 9 movement and 5 shooting logits, then the value), every MinGRU layer's state after
// the step (layers x hidden; never negative: each is a convex mix of its last value and a
// positive candidate) and the two sampled action indices
const float* isaac_play_decoder(void) {
    return play_net->decoder->output;
}

const float* isaac_play_gru_state(void) {
    return play_net->mingru->state;
}

void isaac_play_last_action(int* out) {
    out[0] = play_last[0];
    out[1] = play_last[1];
}

// The env's episode bookkeeping on the imported state, ISAAC_PLAY_STATUS ints: live enemies
// (is_obs_live_enemy, as isaac_enemies counts them), the player's health (isaac_health:
// red, soul, eternal), the room index, the room type, the live bosses (isaac_bosses), the
// stage and the current room's clear bit (the descriptor's flags, imported every frame)
void isaac_play_status(int* out) {
    int n = 0, bosses = 0;
    for (int k = 1; k < play_g.n_order; k++) {
        const IsEnt* e = &play_g.ent[play_g.order[k]];
        n += is_obs_live_enemy(e);
        bosses += is_obs_live_enemy(e) && e->u.npc.boss;
    }
    const IsPlayer* p = &play_g.player;
    out[0] = n;
    out[1] = p->hearts + p->soul_hearts + p->eternal_hearts;
    out[2] = play_g.room_index;
    out[3] = play_g.room.type;
    out[4] = bosses;
    out[5] = play_g.stage;
    out[6] = is_desc(&play_g, play_g.room_index)->flags & 1;
}

const float* isaac_play_obs(void) {
    return play_obs;
}

int isaac_play_obs_size(void) {
    return IS_OBS_SIZE;
}
