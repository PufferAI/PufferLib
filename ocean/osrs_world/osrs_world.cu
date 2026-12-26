// Encoder layout of the open-world obs (world_obs.h): scalars, then SLOT blocks expanded through the world type tables.

static const OsrsWorldTypeTable OSRS_WORLD_ITEM_TABLE = {wtab_alloc(wtab_items, WTAB_ITEM_ROWS, WTAB_ITEM_COLS), WTAB_ITEM_ROWS, WTAB_ITEM_COLS};
static const OsrsWorldTypeTable OSRS_WORLD_NPC_TABLE = {wtab_alloc(wtab_npcs, WTAB_NPC_ROWS, WTAB_NPC_COLS), WTAB_NPC_ROWS, WTAB_NPC_COLS};
static const OsrsWorldTypeTable OSRS_WORLD_LOC_TABLE = {wtab_alloc(wtab_locs, WTAB_LOC_ROWS, WTAB_LOC_COLS), WTAB_LOC_ROWS, WTAB_LOC_COLS};
static const OsrsWorldTypeTable OSRS_WORLD_PLAYER_TABLE = {wtab_alloc(wtab_players, WTAB_PLAYER_ROWS, WTAB_PLAYER_COLS), WTAB_PLAYER_ROWS,
    WTAB_PLAYER_COLS};

#define WORLD_BRANCH(at, count, bytes, kind) {at, count, bytes, &OSRS_WORLD_##kind##_TABLE},
static const OsrsWorldBranchDescriptor OSRS_WORLD_BRANCHES[] = {WOBS_ENCODER_BRANCHES(WORLD_BRANCH)};
#undef WORLD_BRANCH

static const OsrsWorldEncoderDescriptor OSRS_WORLD_ENCODER_DESCRIPTOR = {
    WOBS_SCALARS, OSRS_WORLD_BRANCHES, (int)(sizeof(OSRS_WORLD_BRANCHES) / sizeof(OSRS_WORLD_BRANCHES[0])),
};
