# What the simulator still lacks, and the order to port it in

The sim stops at game behaviour it has not ported: an `assert` in `isaac.h` ends the
episode (a "fault"; the trainer bootstraps the cut step, so the policy neither seeks nor
avoids it). A fault costs the policy the rest of that run, so the fault rate and where it
falls decide what to port next. This document is the snapshot of 31 October 2026 (after
commit `0e824cce`, floor17's policy at 3B steps): measured faults first, then the full
inventory. `isaac.h` line numbers are this snapshot's; search by function name once they
drift.

Sampled lasers, the pink Haunt's bouncing beams, and Jacob's Ladder's split beams have
simulation paths and trace scenarios pending game-trace parity. The sampled pool holds 16
beams; circle lasers, targeted homing types, beam-splitting familiars and several item
effects still assert.

## Measuring

- **The census** (`isaac_census.c`, `isaac_census.py`): a checkpoint plays the env's own
  episodes (floor mode, fresh floors, the trainer's config) and every episode prints how
  it ended, on which floor, and for a fault the `isaac.h` line and the collectible,
  trinket or pocket item the faulting step added. Build and run as the header of
  `isaac_census.c` shows (four processes of 500 episodes: about 15 minutes), then
  `python3 ocean/isaac/isaac_census.py census-*.txt`.
- **The training log** prints the fault tally by `isaac.h` line every 20,000 faults.
- **Static inventories** (the tables below): the unported tables in `isaac.h`
  (`IS_ITEM_UNPORTED`, `IS_TRINKET_UNPORTED`, `is_card_use_ported`, `is_pill_use_ported`),
  the NPC dispatch (`is_npc_ai`), and the game's room and pool data. They list everything,
  but only the census says how often each piece ends a run.

## Snapshot: floor17 at 3B steps, 2,000 census episodes

| ended by | episodes |
|---|---:|
| a fault | 1609 (80%) |
| death | 289 (14%) |
| the floor's timeout | 102 (5%) |

| floor the episode ended on | episodes | faults | deaths | timeouts |
|---|---:|---:|---:|---:|
| Basement 1 | 1106 | 1030 | 49 | 27 |
| Basement 2 | 587 | 372 | 158 | 57 |
| Caves 1 | 304 | 205 | 81 | 18 |
| Caves 2 | 3 | 2 | 1 | 0 |

Half of all episodes end on a fault on the first floor. The faults by cause:

| faults | cause | where (`isaac.h`) |
|---:|---|---|
| 454 | an unported collectible taken (100 different ones, 2-10 each; 106 of the treasure pool's items are unported) | `is_add_collectible` 14458 |
| 206 | a familiar other than Little Steven or Ball of Bandages entering a new room (Robo-Baby, Dark Bum, Little C.H.A.D., Friend Zone, ...) | `is_room_reset` 30590 |
| 124 | the devil/angel door after a won roll (a boss room cleared) | `is_room_try_spawn_devil_door` 9039 |
| 104 | an NPC type with no AI | `is_npc_ai` 22364 |
| 89 | an NPC in a room with water (splashes) | `is_npc_update` 22938 |
| 57 | a champion's death spawn of blue flies (familiars) | `is_npc_champion_deathspawn` 22423 |
| 54 | familiar AIs not ported (GB Bug, ...) | `is_familiar_update` 24865 |
| 48 | tear flags `is_tear_hit` does not handle | `is_tear_hit` 28542 |
| 47 | damage taken with black hearts (their explosion) | `is_player_take_damage` 3466 |
| 45 | maggot/leech variants (troll bombs' kin, variant 2 of 237) | `is_ai_maggot_leech` 18866 |
| 39 | Dingle variants (Dangle, subtype 2) | `is_ai_dingle` 26234 |
| 36 | familiar inits not ported (BBF, Lost Fly, Bloodshot Eye, Punching Bag) | `is_familiar_init` 25027 |
| 28 | a rock burst's long path (tinted rocks) | `is_rock_drop_burst` 6870 |
| 24 | a lucky penny / coin trinket (DonateLuck) | `is_pickup_collision` 11361 |
| 23 | champion colours 6 and 17 | `is_npc_update` 22800 |
| 20 | timed actives (Glass Cannon, Butter Bean, Wait What?, Brown Nugget) | `is_active_item_slot` 14331 |
| 18 | weapon types (Dr. Fetus, Mom's Knife, Ipecac, Tiny Planet) | `is_evaluate_items` 14210 |
| 17 | the mimic chest's morph | `is_pickup_update` 11072 |
| 16 | a fly's spit (boss projectile) | `is_ai_fly` 15858 |
| 12 | slot machines restored on re-entry | `is_room_restore_state` 30297 |
| 11 | delayed familiars (Obsessed Fan, Multidimensional Baby) | `is_familiar_init` 25017 |
| 10 | locked and eternal chests | `is_pickup_collision` 11410 |
| 8 | Magneto's pull | `is_pickup_magnet` 10895 |
| 8 | golden hearts breaking | `is_update_golden_hearts` 9366 |
| 7 | Libra; paired split tears; Game::Fart from alt rocks; unported trinkets | 13319, 2650, 7023, 9804 |
| 6 or fewer | split lasers, TNT's trinket drop, Eve's Mascara, spectral tears on grid, Fistula/Squirt/Pin variants, eternal hearts at a new floor, laser familiars, red/spiked chests, pressure plates' morph, poop confusion | 2651, 7679, 2721, 2765, 23012, 16237, 28215, 34976, 24835, 11402, 9152, 6762 |

## Progress: the first porting wave (31 October)

Merged into isaac-sim, each with its traces in the shared set (now 449 frame traces):

- Familiars: room and floor transitions for every familiar the sim updates; delayed
  familiars and Obsessed Fan; blue flies (AddBlueFlies, a colour-4 champion's death spawn).
- Collectibles: Scatter Bombs, Ghost Pepper (its red candle flame), God's Flesh (shrink
  tears; crushing a shrunken enemy on touch still asserts), Adrenaline, Eve's Mascara.
- Enemies: NPC water splashes.
- Found on the way: an intact lock (key block) is a wall, not a solid rock
  (GridEntity_Lock::InitSubclass); the unported item and trinket tables size themselves,
  after parallel removals twice left a stale size.

Open on their branches (worktrees `port-*`):

- Blue spiders (scenarios only, in `port-familiars`' working tree), which Mom's Wig,
  Infestation 2, Spiderbaby and Bursting Sack wait on.
- Eternal hearts at a new floor: the nightmare's render records upset the parity driver;
  left asserted.

## Progress: the second wave (1 November)

A fresh census (floor17b's policy at 3.1B steps, 1,200 episodes, before this wave): faults
73% (from 80%), deaths 23%, timeouts 5%. Familiars that no longer fault on a room change
now reach their unported AI, so the familiar-AI line grew (54 to 99) while the transition
line went away. Merged since, all at 0 with the shared set (472 frame traces):

- Black hearts' explosion (the Necronomicon under its giant book).
- The Haunt (260.0) and its Lil Haunts (260.10), the black one throwing spiders; the pink
  one (SubType 2) asserts: its beams bounce (laser TearFlags 0x80000).
- The Lucky Penny (DonateLuck); blasts on every familiar but Isaac's Heart and the
  Punching Bag (Entity_Familiar::TakeDamage).
- Devil and angel rooms: the door after a boss, the rooms' generation, the angel room's
  options and the devil deals' heart prices.
- Found on the way:
  - Room::SaveState drops an emptied chest or pedestal. The sim kept the empty pedestal,
    and its restore rolled a new item: re-entering a treasure room gave another item.
  - Room+0xe30's door pointers are modelled (a restored door is not a door until
    make_door takes it up).
  - The sound hook carries 16-bit replay delays (The Haunt's skin sound waits 600).
  - Entity_Pickup::SetPrice's overlay.

Faults per 1,200 episodes the census named before this wave and which it removes: the
devil door 81, The Haunt 26, the Lucky Penny 18, blasts on familiars 15. Next by the same
census: unported collectibles 279; familiar AIs 99 (Headless Baby, Mongo Baby, Abel, Jaw
Bone, Little C.H.A.D., ???'s Only Friend, YO LISTEN!, Depression, Bum Friend, Lil Chest:
2-6 each); NPCs with no AI 87 less The Haunt (Mr. Mine 21, Tumor 11, Gaping Maw 5); the
Turdlings (237.2) 22; Dangle (261.1) 17; tear flags 27; a rock burst's long path 20;
champion colours 6 and 17 20; familiar inits 16; weapon types 14; timed actives 13.

Known gaps (parity only, nothing asserts):

- Re-entering a room whose first visit spawned Wall Bugs (1000.0x44): the game saves them
  as entities and restores them (a seed and two Init draws each); the sim spawns them as
  cosmetics, so it restores none. angel-room22 and devil-room22 diverge there; angel-room8
  by one draw of a decoration restored the same way.
- Little Horn's SubType 2 death draws one value more in the game (devil-room23,
  angel-room23 and -26).

## Progress: collectibles (1 November)

Merged, each new item traced on two seeds, the shared set at 0 (520 frame traces):

- Infestation's blue flies on damage, Chemical Peel's left-eye tear and Tough Love's tooth
  tears (and the tooth's splash: eight particles and effect 0x61).
- The parity test compares every entity's Variant. Until now the frame import overwrote a
  tear's variant with the game's, so the fire code's choice was never checked: the sim
  fired plain tears for Blood of the Martyr, The Pact and the other blood items, and
  Cupid's Arrow's arrow only came from the import.
- Entity_Player::GetTearHitParams in full for every collectible that picks up: the blood
  check; the per-tear rolls of trinkets 30 and 31, Mom's Contacts, Iron Bar, Mom's Perfume
  and Abaddon, Sulfuric Acid, Dark Matter and Apple; the scales of Soy Milk, Dead Onion,
  Proptosis, Pisces, Pupula Duplex and the explosive and quad-split tears; the looks of
  Cupid's Arrow, Sagittarius, 8 Inch Nails, Pupula Duplex, Strange Attractor, Compound
  Fracture, Pop!, Fire Mind, Mysterious Liquid, Dark Matter and Death's Touch. Every
  multiply is single precision (the binary's constants are floats).
- Death's Touch's scythe doubles its own Scale (Entity_Tear::reset_sprite_scale);
  Abaddon's pickup trades the red hearts for six black ones; Room::Render's glow around a
  player holding Fire Mind or Hot Bombs draws twice a render (not while the room
  transition renders instead).
- `is_tear_update` asserts on the flags whose Entity_Tear::Update branches are not ported:
  such a tear (explosive, wait, quad split, orbit, bounce, shrink, attractor, glow,
  continuum, acid, laser, pop, flat stone, Ludovico) used to fly and splash like a plain
  one. The hit-only effects (freeze, confusion, fear, burn, knockback) already asserted in
  `is_tear_hit`; items with them are traced shooting at walls (`items_walk(...,
  foes=False)`).
- Spelunker Hat (Level::UpdateVisibility: only the minimap's DisplayFlags) and Leo. Leo
  and Thunder Thighs crush the rocks they walk into (Entity::PlayerCollideWithGrid:
  Destroy(false) and a bridge over the pit beyond); Thunder Thighs used to pick up
  without it. The Stompy counter (Magic Mushroom, Leo) is counted; the pill that also
  feeds it is unported, so it stays below the transformation.
- Game::Fart (poison for 200 frames and 5 damage to the vulnerable enemies in reach), first
  for the caves' alt rocks (their fart and the 1-damage hit on a player within 100), and
  Entity::AddPoison and AddConfusion in full (the friendly-NPC rule, trinket 0x4e, the
  status-sharing parts' root and children); the tears' poison goes through it too. The
  poison's own damage is never read: the tick deals the player's TearPoisonDamage.
- The bombs: GetBombFlags and GetBombVariant, Mr. Mega (variant 10), Bob's Curse (its
  poison in Game::BombDamage), Hot Bombs and Butt Bombs (Game::BombTearflagEffects: 10 and
  60 frames of confusion to every vulnerable enemy of the room), and the black poop's
  same hit. A confused NPC heads for a random spot (CalcTargetPosition, +0xfd0). The bomb
  flags whose behaviour is unported (homing, the attractor's pull, sticky; sad, glitter
  and the creeps at the blast) assert; Sacred Heart's bombs used to drop as plain ones.
- The parity test imports the room's backdrop (the alt rocks' kind read 0 before).

## Progress: temporary effects (1 November)

Merged, each item traced on two seeds (on-hit walks and floor walkthroughs), the shared set
at 0:

- TemporaryEffects (Entity_Player+0x2778) is modelled: the item effects with their count
  and countdown, the cache flags a change collects and Entity_Player::Update's EvaluateItems
  of them, TemporaryEffects::Update's countdown, the clearing at every room exit
  (TriggerRoomExit, also Game::SaveState's) and TriggerNewRoom_TemporaryEffects' re-grant
  after each room load and at a floor's start; a used active item adds its own entry. The
  recorder dumps the vector (blob 20) and the parity test compares it every frame. The
  trinket and null-item effects some asserts named as collectibles (Samson's Lock, Red
  Patch, Bat Wing, trinket 60, null items 41/42) use their own ids now.
- Holy Mantle (the room's shield), Scapular (two soul hearts at the last one, once a room),
  Cancer (The Wafer's cap for the room), Virgo (Book of Shadows' 300-frame shield on a luck
  roll, and the bad pills turned good: the table PHD uses too), Curse of the Tower
  (Anarchist Cookbook's troll bombs for a hit that is not a bomb's) and Lusty Blood (half a
  point of damage per kill of the room, at most 5).
- The heart-threshold effects: Whore of Babylon (at half a red heart or less: its giant book,
  damage and speed), Crown of Light (at full red health: double damage and the diamond
  tear, gone with a hit), Dark Prince's Crown (at exactly one red heart: tears, range, shot
  speed), Purity (a stat drawn at the pickup and after each hit that ends the aura), Empty
  Vessel (flight with no red heart, and Book of Shadows' shield every 1200th frame of an
  uncleared room) and Camo Undies (each room's enemies confused until the player shoots).
- Silently wrong before: Bloody Lust's counter never went up; Stop Watch's hit never slowed
  the room (enemies take 0.7 friction, enemy shots move at 0.7 and, once halved, fall at
  0.7); Hot Bombs' fire immunity was missing (the last batch's). Blind Rage doubles the
  invincibility and Fish Head adds blue flies to a hit.
- `is_player_take_damage` takes the source's slot (the EntityRef): Curse of the Tower skips
  bomb hits, and Mom's and Mom's Heart's hits laugh.
- Guarded now, as they picked up with paths missing: Anemic (its creep trail), Marked (the
  crosshair), Maw of the Void (the ring), Kidney Stone (the stone burst), Bozo (its poop and
  charm/fear rolls); Crow Heart on pickup, and Cursed Skull asserts at its teleport (the
  pickup traces hold it).

## Progress: room spawns (1 November)

Room::spawn_entity against the sim's layout spawns, the shared set at 0:

- A layout TNT (1300) is a Movable TNT (0x124, variant and subtype 0) when the spawn RNG's
  Random(10), right after fix_spawn_entry, is 0. The sim always built the TNT grid, so such
  a room's first visit drew the grid's two seeds more and lacked the NPC: the Camo Undies
  and Empty Vessel walkthroughs on seeds 4 and 5 diverged there and pass now.
- Every layout spawn records its cell in SpawnGridIndex (Entity+0x648), which the sim never
  set. Gurdy's first update in a one-cell room moves the player to her column at y 400
  (Entity_Player::Teleport, with its familiar moves): `gurdywalk` (a Caves walk to her boss
  room) shows it from the left and the top doors. Poky's death keeps its cell from
  respawning, and the ported deaths of the Guts and the Constant Stonehead run now.
- The option pedestals (taking one makes the others leave) are the boss rush's, an angel
  room's and those of a treasure room of SubType 1 or 3 (a floor rolls SubType 1 one time
  in a hundred); the sim had Isaac's room and a treasure variant 100 that no config has, so
  the env let the player take both items there. `optionswalk` (a walk to such a room that
  takes the nearest item) shows it.
- The layouts' effects are type 999 (spawned as 1000): the only ones, variant 0x74 in seven
  start-room variants, assert in `is_effect_init`.
- walkthrough1 on seed 3 diverges at its first re-entry (room 86, frame 792): the Wall Bug
  gap of the second wave, which is wider. Room::SaveState keeps the room's ambient
  creatures (wall bugs 0x44, worms 0x3f, also those an enemy's gibs leave, beetles 0x40,
  0x41 and 0x45, besides the dust and flies the sim models) and the static decorations
  (0x4a, 0x4c, 0x27, 0x74), and RestoreState brings them back; the sim spawns them as
  cosmetics, so it restores none. They draw the global MT every frame, and worms and
  beetles die under a moving player who does not fly (within 10 units) or near a tear
  (+0x54b, within 5), so an exact restore needs them modelled (Init and Update).
- Seen in this slice's walks, as before it and not traced down: on gurdywalk's seed 35 a
  fire ember (1000.0x42) has a falling speed and a 1.3 fall acceleration in the game and
  neither in the sim; on optionswalk's seed 712 a projectile update draws 3 values more
  (frame 150).

## Progress: familiars (1 November)

A fresh census (floor17d's policy at 8.7B steps, 1,200 episodes): faults 72%, deaths 20%,
timeouts 8%. Familiars made 143 faults: 92 an unported AI (36 variants, 1-6 each: Abel and
GB Bug 6, Mystery Sack 5, Lil Chest, Headless Baby and Farting Baby 4, ...), 23 an init
(BBF, Sacrificial Dagger, Punching Bag, Bloodshot Eye), 8 a laser, 6 blue-fly shots. Merged,
each traced on two seeds, the shared set at 0:

- Entity_Player::TriggerRoomClear: the active item's room-clear charge, one (two in the 2x2
  and L rooms outside the boss rush; Isaac's Tears and Breath of Life charge their own
  way). It was missing, so the env's active items never recharged from a clear. Then every
  familiar's TriggerRoomClear: the clear counter (+0x10ec) and the bags' drops on a
  fraction of the clears (Bomb Bag, Sack of Pennies, Little C.H.A.D., The Relic, Mystery
  Sack, Lil Chest, Rune Bag, Acid Baby, Sack of Sacks), with their update (follow, Spawn
  and Float animations). Juicy Sack's and Spider Mod's blue spiders and Bumbo assert.
- Entity_Player::FullCharge (batteries, the charged key) was a stub answering 0: batteries
  could never be picked up and the charged key never charged.
- Sack of Sacks (item 500) was missing from EvaluateItems' familiar table, so the item gave
  nothing. Acid Baby poisons every enemy (40 frames) when a pill is used, and the env's
  mask no longer withholds pills while it is around (Lil Spewer still does).
- The shooting familiars follow Entity_Familiar::fire_projectiles: Little Gish (its slow
  tears assert in `is_tear_hit`) and Ghost Baby shoot (they asserted as a laser and as blue
  flies), Harlequin Baby fires its two tears (it fired one), Rainbow Baby rolls one of ten
  kinds per shot, Seraphim fires homing shots of 10 (it fired plain ones), Ball of Bandages
  L2-L4 charm one shot in ten (every shot did, with no draw), Abel mirrors the player.
  Fate's Reward, Incubus and Cain's Eye (the player's tear parameters) and Mongo Baby
  assert.
- Entity_Pickup::Init's three trinket tests whose id the decompile dropped tested trinket
  0, which any empty slot holds: the coin tables' 0x54 and Black Lipstick (0x11). So 5% of
  random pickups were coins instead of keys and a tenth of soul hearts were black. The
  parity test missed it because a room's pickups roll on the transition frame, which it
  re-imports.
- Parity test: an 'X' record is the state right after a Lua call between frames, imported
  for the next frame (the 'F' before it still checks the frame). `familiar_clears` re-arms
  the start room through it for a clear every few dozen frames (15-23 clears in 1,500
  frames); `walkthrough-charge` empties the D6 on floors whose first room is a 2x2 or L
  room (seeds 37 and 131) or that hold a charged key (seed 2).

## Progress: familiars, second batch (1 November)

Merged, each traced on two seeds, the shared set at 0:

- Entity_Familiar::handle_collision's enemy-shot branch: the orbitals and blockers destroy a
  shot they touch (Sacrificial Dagger, the Cube of Meat levels, Halo of Flies, Guardian
  Angel, Guillotine, Samson's Chains, ...; Big Chubby and two others by their state). Each
  of them asserted; only Ball of Bandages was ported. Dry Baby (one block in four) and
  Farting Baby (one in five) play Hit behind FireCooldown: Dry Baby's ends in The
  Necronomicon and its giant book, Farting Baby's in a fart or a butter-bean fart. Its
  third, the charm fart, asserts (Entity::AddCharmed is unported; its traces use seeds 3 and
  4, where it never comes up), as do Sworn Protector's eternal heart, Leprosy's and the
  bone orbital's wear and Slipped Rib's reflection.
- BBF: 10 contact damage, the room-bounce AI, and the blast on a new contact after the
  room's 20th frame (60, 85 with BFFS, 50 more with bomb variants 1, 6 and 10, with the
  player's bomb flags). It hides for 300 frames, reappears at the player and regrows 0.05 a
  frame, its contact off until full size: the new `layer_scale` is the ANM2 layer scale,
  which the parity test carries across frame imports like the hit sets.
- Sacrificial Dagger and Slipped Rib orbit at 1.5 times their layer's distance. Bloodshot
  Eye's blood tear every 50 frames, 45 degrees off its bearing, updates at once (an 'E'
  hook pairs that update). Guillotine moves the player's TearsOffset to its head, which
  Entity_Familiar::Render hides while the player draws his whole sprite (a hurt or item
  animation; `is_render` sets it).
- KAGE::Math::Vector2::GetAngleDegrees scales the radians in double (RadiansToDegrees). The
  sim's float multiply missed the odd angle by an ulp, here 1-8 ulps of the eye's tear
  velocity; it also feeds the multishot spread and one NPC's spawns.
- Parity test: familiars' sprites are imported like the player's and the enemies' (an
  imported familiar never finished an animation, so Dry Baby's and Farting Baby's Hit never
  ended). `items_shots` keeps the player still in the room's centre while a ring of eight
  flat shots closes in on the familiar every 20 frames ('X' records).
- Not done here: GB Bug (its contact rolls eight status effects; only poison and confusion
  are ported), Punching Bag (an NPCAI_Pathfinder of its own), Headless Baby (the player's
  red creep, 0x2e), Cain's Eye (GetTearHitParams).

## Progress: Headless Baby and the Punching Bag (1 November)

Merged, traced on two or three seeds, the shared set at 0:

- The player's red creep (effect 0x2e): the creeps' Init and first update (frame 0,
  stopped), 2 damage (its CollisionDamage) with flags 0x50 and a 10-frame countdown to each
  grounded vulnerable enemy within Size times SpriteScale (the vertical offset counts 1.75
  times), and, a player creep, it outlives the room's clear. Trinket 0x6a makes player
  creeps 1.75 times bigger (it asserted on every creep). Headless Baby leaves a blood splat
  every third frame and this creep on three even frames in five.
- The Punching Bag: the NPCAI_Pathfinder is now the first member of IsNpc and of
  IsFamiliar, a common initial sequence of IsEnt's union, so the pathfinder code steers the
  bag unchanged. ai_punchingbag evades the mean position of the threats within 50 units
  (enemies, fireplaces, bombs, the red poops in the cells around it; with none the game
  evades NaN, which the sim follows) and otherwise stands and walks to random spots in
  turns. It is invincible; Entity_Familiar::TakeDamage knocks it 5 units away from blasts,
  enemy contact and enemy shots; it is pushed by everything but the player.
- Entity_NPC::GetPlayerTarget: an NPC's own Target comes first, and an NPC whose +0xed8 is
  not negative chases a Punching Bag nearer than the player (a decoy). A charmed NPC
  asserts there (it would pick the nearest other enemy).
- Scenarios: `items_walk`'s `foe_types` (gapers for ground effects; the gushers they become
  shoot, so those traces record projectile updates, sync bit 8).
- Not done: Anemic (collectible 214: its temporary effect 0xd6 and the creep it leaves).

## Progress: status effects, GB Bug and the shot blockers (1 November)

Merged, traced on two or more seeds (each path confirmed by debug counts), the shared set
at 0:

- Status effects: Entity::AddSlowing, AddFreeze, AddFear, AddBurn, AddShrink and
  AddCharmed beside the ported poison and confusion (shared helpers: a child's status goes
  to its parent, trinket 0x4e lengthens it, bosses get a cooldown); the burn tick (the
  player's TearPoisonDamage every 20 frames); CalcTargetPosition's fear and shrink flight;
  a shrunk non-boss dies touching the player; a slowed NPC's shots fly at half speed. A
  charmed NPC targets the nearest other enemy (chosen again every 15 frames), hurts the
  others by a quarter of its MaxHitPoints on contact and fires shots that hit enemies
  (flag 0x80: EntityList::collide's extra space pairs them with the NPCs; 5 damage, 10
  when large). Fear still asserts in the Dip, Fistula and Larry Jr. AIs.
- Farting Baby's charm fart (Game::CharmFart).
- GB Bug: move_diagonally, its contact rolls (its damage or one of the eight statuses) and
  the pickup reroll on every 15th frame of an uncleared room (Morph; one time in ten a twin
  instead). The Peeper shares move_diagonally and leaves the unported list (its only other
  code is AddCollectible's sound); so does Guardian Angel (its one check, the orbit speed,
  was ported).
- Sworn Protector bends the enemy shots near it and leaves an eternal heart on its tenth
  block; Leprosy's orbitals (one per hit taken, up to three; Entity_Familiar::Kill on the
  third block each); Slipped Rib reflects the shots coming at its outer face (they then hit
  enemies and spare the player: flags 0x80000080). acosf joins the device libm port
  (glibc's CORE-MATH kernel behind the SVID compat wrapper, all 2^32 inputs checked).
- Entity_Player::GetTearHitParams is a function now (`is_tear_hit_params`, the tears weapon
  at the plain multiplier, the eye a parameter): the player's shots, Cain's Other Eye
  (the right eye's damage; its drift and unflipped Float/Shoot) and the blue fly's Init,
  which before ran only two of its rolls and would desync with Mom's Contacts, Iron Bar
  or the other rolling items held.
- Not done: the bone orbital (Book of the Dead's corpses: the active's use and its
  permanently charmed bonies), Incubus (GetMultiShotParams) and Fate's Reward (the
  player's tear with its own falling speed; its multiplier is 1.0 without BFFS), and the
  tear flags that apply these statuses (Mom's Contacts, Iron Bar, Mom's Perfume, Abaddon,
  Fire Mind, Dark Matter in `is_tear_hit`), which now only need their hit branches.
- Scenarios: `status_fight`, `items_gb_bug` (and its reroll variant with an idle player),
  `items_shots`' ring around the player and walking mode, `items-cains-eye`.

## Snapshot: floor18 at 1.5B steps, 2,000 census episodes

floor18's policy (checkpoint at 1.55B steps) on the build of the batch above:

| ended by | episodes |
|---|---:|
| a fault | 1158 (58%) |
| death | 723 (36%) |
| the floor's timeout | 119 (6%) |

| floor the episode ended on | episodes | faults | deaths | timeouts |
|---|---:|---:|---:|---:|
| Basement 1 | 961 | 786 | 146 | 29 |
| Basement 2 | 589 | 157 | 372 | 60 |
| Caves 1 | 440 | 210 | 200 | 30 |
| Caves 2 | 10 | 5 | 5 | 0 |

| faults | cause | where |
|---:|---|---|
| 397 | an unported collectible taken (Pyromaniac, Lazarus' Rags, Technology, Glass Cannon 9 each; Isaac's Heart, Shard of Glass, Tractor Beam 8; Best Bud, Libra, Parasitoid, 3 Dollar Bill, X-Ray Vision, Gnawed Leaf, Friendly Ball 7) | `is_add_collectible` |
| 135 | an NPC type with no AI: Mr. Mine (311) 55, Tumor (229) 32, then Peep, The Stain, Gaping Maw, Rag Mega, The Forsaken, Big Horn | `is_npc_ai` |
| 102 | familiar AIs: Dark Bum, Key Bum, Bum Friend, Lil' Brimstone, Robo-Baby 2.0 (7-8 each), Daddy's Foot, Lil' Haunt, YO LISTEN!, Hushy, Jaw Bone, Multidimensional Baby | `is_familiar_update` |
| 51 | Dangle (261.1) and the subtype-2 Dingle | `is_ai_dingle` |
| 47 | the Turdlings (237.2), the Gurglings' subtype 2, the plain Gurgling (237.0) | `is_ai_maggot_leech` |
| 44 | tear flags at the tear's update (Continuum, Cricket's Body, Mysterious Liquid, Strange Attractor) | `is_tear_update` |
| 33 | tear flags at the hit (the status tears; tear variants 9 and 10) | `is_tear_hit` |
| 33 | a tinted rock's burst | `is_rock_drop_burst` |
| 23 | a fly's spit | `is_ai_fly` |
| 22 | timed actives (Glass Cannon, Butter Bean, Wait What?, Sharp Straw) | `is_active_item_slot` |
| 21 | weapon types (Ipecac, Dr. Fetus, Mom's Knife, Tiny Planet) | `is_evaluate_items` |
| 21 | familiars entering a new room (Sissy Longlegs, Mystery Egg, Holy Water, Punching Bag) | `is_player_trigger_new_room` |
| 19 | the mimic chest's morph | `is_pickup_update` |
| 25 | locked and eternal chests (18), red and spiked chests (7) | `is_pickup_collision` |
| 15 | slot machines restored on re-entry | `is_room_restore_state` |
| 13 | unported trinkets | `is_add_trinket` |
| 10 | Dank Squirt (220.1) | `is_ai_squirt` |
| 9 each | spectral tears on the grid; The Haunt's subtype 2 | `is_tear_update`, `is_ai_haunt` |
| 8 or fewer | golden hearts breaking, room shapes 9 and up, Libra, TNT's trinket drop, the Lost Fly and Angry Fly inits, split lasers, Scolex and The Frail, Magneto, Lil Gurdy, the Fistula's walkers, Robo-Baby's laser, Leprosy's contact | |

## Progress: the Dingle and Gurgling families (1 November)

Merged, traced on two or more seeds (each path confirmed by debug counts), the shared set
at 0:

- Dangle (261.1) and the subtype-2 Dingle in `is_ai_dingle`: the corn shots (projectile
  variant 5: its animation, the particles and splash of its death), the subtype-2
  eight-shot ring, the faster slides, Dangle's Corn Mine (0x127, `is_ai_corn_mine`: its
  pulse and burst; the player's touch kills it and the Dingle passes through it), the farts
  with their slippery creep, Dangle's thrown Dip and the subtype-2 spiders.
- The slippery creep (effect 0x5e): its timeout and the player's slide (flag 0x8000000).
- The Gurgling family in `is_ai_maggot_leech`: the plain Gurgling (237.0: a nine-shot
  ring at each stop and a red creep trail) and the Turdlings (237.2: a slippery creep
  trail with a fart sound one time in three, and at each stop four Dips of 0.1 HP thrown
  out while fewer than nine enemies live, ButterBeanFart otherwise).
- The parity test no longer compares a creep's height and fall: Entity_Effect::Init
  leaves them alone, so a recycled effect object keeps its previous occupant's values (a
  corn particle's fall showed on a Turdling's creep).
- Not done: the Gurglings' subtype 2 (its damage cap on its own kind and the troll bombs)
  and Dangle's champion subtypes.
- Scenarios: `dangle-bosses`, `dingle-champion-bosses`, `turdlings-bosses`,
  `gurglings-plain`.

## Progress: Mr. Mine and the Tumors (1 November)

Merged, traced on two or more seeds per path (debug counts), the shared set at 0:

- Mr. Mine (311, `is_ai_mr_mine`): find_target_pit (the free pits by distance; leaving one,
  those 60 or more from the target with a Random() * 500), digging out (collidable and
  shadowed from DigOut's Shoot event) and in, the lunge at the player's lead pulled back to
  the pit, the pit marked taken for 15 frames, the death's nine-shot ring, its removal
  after 30 frames without a pit and its death when its pit is bridged; the water splashes
  (effect 99) in rooms with water or water pits. Its eight neck segments (311.10) follow
  the head's NeckPos null.
- ANM2 null frames: `gen_data.py` emits every animation's null keys (`IS_NULL_ANIMS`,
  `IS_NULL_KEYS`) and `is_sprite_null_key` returns the key the animation's position is in
  (ANM2::GetNullFrame: the keys are not interpolated); `is_sprite_null` is a test on it.
- Parity test: a falling drip already in the room when its state is imported has its
  landing sound scheduled at its own place in the update list (its sample draw is part of
  the drip's update), not at the list's end.
- Scenarios: `mr-mines` (shooting, plain Caves), `mr-mines-flooded`, `mr-mines-no-pits`,
  `mr-mines-weak` (6 HP: the deaths), `mr-mine-bridge` (a bomb bridges its only pit).
- The Tumor (229) and the Psy Tumor (253, its shots homing) in `is_ai_swarmer`: the
  diagonal drift (Skatole's slower push, MoveRandomly when confused, the flight when
  feared or shrunk), the nine-shot ring at the Shoot event of a ShootUp/ShootDown played
  one frame in a hundred or every fifth frame while the damage taken is ahead of the shots
  (V1.x; V1.y catches up by Random() + 1 steps), and the friction (0.2 under ShootDown
  only). The Swarmer (91) and Camillo Jr. (230) share the function and stay asserted.
  Scenarios: `tumors`, `psy-tumors`, `status-tumor-fear`, `status-tumor-confusion`.

## Progress: the tear flags' hit effects and the explosive tear (1 November)

Merged, traced on two or more seeds per path (debug counts), the shared set at 0:

- Entity_Tear::ApplyTearFlagEffects (`is_tear_flag_effects`, called for a vulnerable
  enemy after the hit's push): slow, poison, freeze, charm, confusion (150 +
  Random(30)), fear, burn, shrink, the knockback (the tear's direction by its Mass, the
  target's and the tear's KnockbackMultiplier) and the permanent confusion and 0x800000
  mark (no ported item sets those two). An explosive tear gives none: its blast does.
- Entity_Player::FireTearEx: Pisces, 8 Inch Nails and Blister triple the tear's Mass,
  Sacred Heart's homing friction is 0.7, the KnockbackMultiplier is 3 with Blister and 2
  with 8 Inch Nails. Sacred Heart's homing tears turned at 0.85 before.
- Fire Mind: a burning tear rolls Random(10 - Luck * 0.7) on each hit but a fireplace's
  and turns explosive on 0; an explosive tear dies in a blast (BombTearflagEffects, now
  `is_bomb_tearflag_effects`, then BombDamage of its damage within 60, a poisonous one's
  splat, the explosion effect). Game::BombDamage applies the blast's status flags (slow,
  freeze, charm, confusion, fear, the mark, shrink) instead of asserting on them.
- Pyromaniac leaves the unported list: Entity_Player::TakeDamage's branch (fire does
  nothing; a blast heals a heart below full health, with its heart effect, and does
  nothing at full). Scenario `items-pyromaniac` (bombs at the player's feet, no debug 3).
- Spider Bite and Mom's Eyeshadow leave the unported list: GetTearHitParams' slowing
  (Random(4 - Luck * 0.2)) and charming (Random(10 - Luck * 0.334)) rolls were all they
  lacked (their other use is the tear's tint). Scenarios `items-spider-bite-tears`,
  `items-eyeshadow-tears`.
- Not done: an explosive tear's hit on an enemy (the hit skips the damage block; a
  piercing Fire Mind tear asserts on its next hit), the Midas freeze, the beam of light,
  the subtype-2 and Ludovico paths of the blast.
- The water rooms' drip known difference (`water-investigate`, now in the shared set)
  was the adopted drips' list place fixed with Mr. Mine.
- Scenarios: `items-contacts-tears`, `items-iron-bar-tears`, `items-perfume-tears`,
  `items-dark-matter-tears`, `items-pisces-tears`, `items-nails-tears`, `items-fire-mind`,
  `items-fire-status` (the items given from Lua: stacked pedestals pick up early in the
  sim), `tear-blasts` and `tear-status-drops` (status tears dropped beside a gaper from
  Lua, explosive or not).

## Progress: the bums (1 November)

Merged, traced on two or more seeds (debug counts), the shared set at 0:

- Entity_Familiar::ai_bumfriend (`is_familiar_bum`) for Bum Friend, Dark Bum and Key Bum:
  the trail behind the player and the bums before it, the nearest unpriced pickup of its
  kind within 200 every fifth frame, Entity::Collide on reaching it, PreSpawn near the
  player with enough held, and Spawn's payment and reward from its DropSeed: Bum Friend's
  trinket, pill, card, heart, key or bomb (trinket 0x16's roll), Dark Bum's soul or black
  heart or hostile spider, Key Bum's chest and the keys it wants next (State). Their Init
  plays FloatDown.
- Entity_Pickup::handle_collision credits a bum (AddCoins, AddHearts, AddKeys) and the
  pickup is collected as by the player.
- Not done: the super bum (all three held), Bumbo's coins.
- Scenarios: `items-bum-friend`, `items-dark-bum`, `items-key-bum` (the bum among two rows
  of its pickups, the player standing still).

## Progress: blue spiders (1 November)

Merged, traced on two or more seeds (debug counts), the shared set at 0:

- The blue spider (familiar 0x49): Entity_Player::ThrowBlueSpider with
  Entity_Familiar::ThrowSpider (`is_throw_blue_spider`: the arc to a free spot by the
  thrower, NumBlueSpiders), its Init (2.5 times a random eye's tear damage, Appear),
  Entity_Familiar::ai_bluespider (`is_ai_bluespider`: the landing, an enemy within 240,
  the walk, the dash and the hop) and its contact: the hit (Hive Mind's multiplier), then
  its burst effect and Remove. Entity_Familiar::pick_enemy_target (`is_familiar_pick_target`,
  the enemy partition) now serves the blue fly too. The test compares NumBlueSpiders and
  imports the damage entries' source Variant.
- Its sources: Dark Bum's coin flip, Spiderbaby (TakeDamage: one or two), Mom's Wig
  (fire: one time in 20 - 2 Luck while fewer than five are out, behind
  Entity_Player::can_charge_isaacs_tears), Infestation 2 (Entity_NPC::Kill: one per kill of
  an active enemy that no blue spider damaged) and Box of Spiders (one to four). The three
  passive items leave the unported list.
- Not done: Juicy Sack's and Spider Mod's room-clear spiders, Louse, the death spiders of
  the NPC flag 0x400000, the pills, cards and chests that throw them, Hive Mind's scale.
- Scenarios: `items-spiderbaby`, `items-infestation2`, `items-moms-wig`,
  `items-box-of-spiders`, `items-dark-bum` (seeds 2 and 3 throw one).

## Progress: Celtic Cross, Gimpy, Piggy Bank (1 November)

Merged, traced on two or more seeds (debug counts), the shared set at 0:

- Entity_Player::TakeDamage's branches: Celtic Cross (one time in 5 - Luck * 0.15, Book
  of Shadows' shield for Celtic Cross's own cooldown), Gimpy (a soul heart one time in
  10 - Luck * 0.4 on its RNG) and Piggy Bank (one or two pennies flung from the player,
  none or one for the Keeper); Entity_NPC::Kill's Gimpy half heart (one time in 100, 20
  or 10 by the enemy's max HP, on its DropSeed). Trinket 0x16's extra roll stays asserted.
- Scenarios: `items-celtic-cross`, `items-piggy-bank` (the hurt walk), `items-gimpy`
  (twelve gapers shot down). The recorder's update bits are 4 tears, 8 projectiles, 16
  effects, 32 pickups, 64 familiars, 128 bombs and 256 lasers; a scenario that spawns
  pickups needs 32, since the test expects every pickup's update record.
- Libra: EvaluateItems marks the damage, fire delay, range and speed blocks dirty
  together, then its closing block averages the four on their own scales (InverseLerp,
  Lerp: damage 3.5..4.5, speed 1..1.15, tear height -23.75..-26.25, tears 0.1..0.111),
  summed damage, speed, height, tears. Scenario `items-libra` (with The Halo, SMB Super
  Fan and Wooden Spoon stacked).

## Progress: map items, X-Ray Vision, stone heads, three familiars (2 November)

Merged, traced on two or more seeds (debug counts), the shared set at 0:

- The Compass, Treasure Map, Blue Map and The Mind leave the unported list: their only
  effects (Level::ApplyCompassEffect, ApplyMapEffect, ApplyBlueMapEffect at a new floor,
  the minimap's icons) set DisplayFlags, which the sim does not model; holding Compass or
  The Mind only skips trinket 0x3b's compass roll, which stays asserted.
- Scenarios: `items-maps` (all four taken), `items-the-mind-floor` (a floor change).
- X-Ray Vision: Level::UpdateVisibility (on taking it, at the end of Level::ChangeRoom and
  of a floor's Level::Init, after a blow-open) turns each hidden door (variant 7) into or
  out of a secret room that can be blown open into variant 0, with sound 0x21, and spawns
  the wall hole effect 0x24 there (now modelled: when its 29-frame Appearing ends it blows
  the door open, closing it again in an uncleared room). Scenario `walkthrough-xray`.
- Entity_NPC::ai_stonehead (`is_ai_stonehead`) for Stone Grimace (42: Shoot with the stone
  shooter's arc, the Vomit Grimace's slower lobbed shots; CloseEyes once no enemy is left)
  and the Gaping Maws (235, and 236 on 150 of every 240 frames: the players at 0.6 and the
  tears and projectiles at 0.9 pulled toward it within 300, off once the room's pressure
  plates are pressed); Brimstone Head (203) stays asserted (its lasers). Scenario
  `grimaces`.
- The Smart Fly (familiar 0x32): Entity_Familiar::ai_smartfly (the orbit, then the enemy
  within 200 once its SubType is 1, the blue fly's pull) and
  Entity_Familiar::TriggerPlayerDamaged on every familiar in Entity_Player::TakeDamage
  (the Smart Fly's SubType 1; the other variants' parts stay asserted). Scenario
  `items-smart-fly`.
- Samson's Chains' ball (familiar 0x4b): Entity_Familiar::ai_samsons_chain (the pull past
  70 and past 100, the 0.8836 damping, 20 units from the other balls; the leash at 120
  never triggered in the traces, the pull keeps it inside). Scenarios
  `items-samsons-chains`, `items-samsons-chains-run`.
- Daddy Longlegs' foot (familiar 0x10): Entity_Familiar::ai_daddy_legs (the enemy within
  365 led by both velocities, the leg or arm stomp from Idle within 30, its hit frames
  10..31 with EntityCollisionClass 3 and the 100-frame cooldown, the follow from 80).
  Scenario `items-daddy-longlegs`.
- The tinted and super special rocks' burst takes its long path (two in three: one more
  drop direction; the trinkets' extra drops stay asserted). Its asserted "interleaving"
  was the sim's: the burst's pickups had their immediate update without its
  MC_POST_PICKUP_UPDATE record. Scenario `tintedrocks` (seeds 5-8; 1-4 reach the locked
  chest's collision, which is unported).
- A blast that reaches a door: GridEntity_Door::Destroy ignores its argument and calls
  TryBlowOpen(true), so a blown door (or a hidden one a blast uncovers) spawns its
  particles and dust; the sim passed the destroy's own flag (0 from Game::BombDamage).
  Found in `tintedrocks` seed 6.
- Entity_Pickup::handle_collision's CanPickupItem gate was inverted: a player who cannot
  pick up items (an extra animation other than Hit without a held item, or the death)
  still takes coins, keys, grab bags, hearts but the eternal one and bombs but the troll
  ones, while collectibles, chests, cards and the rest wait; the sim did the opposite.
  Checked against the disassembly (0x64ff8a); no recorded trace reaches the gate yet.
- The Spit's (61.1) death shot: one Entity_NPC::fire_boss_projectiles shot at the player,
  slowed to 0.55 and made a big lobbed EXPLODE one (scale 1.6, falling acceleration 0.3
  less, falling speed 0.7 of it less 13), whose death blast was already ported. Scenario
  `spits`.

## Progress: The Hollow's subtypes (3 November)

- Entity_NPC::ai_larryjr's last block (LAB_005f3054: The Hollow's subtype 1, 2 and 3
  leave a Charger, a Boom Fly or a penny) runs only on death; the alive update's friction
  (0x5f32ee) jumps past it to the epilogue. The sim also ran it at the end of every alive
  update, so a Hollow with those subtypes spawned one per segment per frame until the
  room's 128 entity slots ran out (four census episodes). Checked against the
  disassembly; the recorded Hollows (`hollow-bosses`) are subtype 0, which spawns nothing
  either way.

## Progress: weapons, items, familiars and trinkets (4-7 November)

Each with its scenario (pending recording); the shared set stays at 813 of 815.

- Lasers: Technology's laser weapon (fire's left-eye FireTechLaser per multishot slot,
  Mom's Eye and Loki's Horns beams), Tech.5, Technology 2 (the right eye's held beam at a
  fifth of the Damage, removed without a shoot input; `is_laser_remove` takes a bounced
  beam along), Technology Zero, Tractor Beam (the player's laser 7.7 and the tears riding
  it), Finger!, The Frail's held beam.
- Items: Zodiac (GetZodiacEffect from the stage seed, cached in `IsPlayer.zodiac`; the
  harness derives the stage seeds from blob 15's start seed), Kidney Stone (charge, stone,
  burst; Dark Prince's Crown's pickup draws its first frame too), Hallowed Ground, Betrayal,
  Taurus, Isaac's Heart (the decoy), Fast Bombs, Midas' Touch, Large Zit, Sulfuric Acid's
  grid acid, the Blood Donation Machine's Blood Bag, the red chest's contents.
- Familiars: Bumbo (levels by coins, coin tears, drops), Rotten Baby, Leech and Meat Boy
  (`ai_meatboy`), Mongo Baby, Depression, Gemini, Lil Monstro, Incubus, Fate's Reward,
  Papa Fly, YO LISTEN!.
- Trinkets: Hairpin, Samson's Lock, Maggy's Faith, Louse, Swallowed Penny.
- Enemies: Mr. Maw and Mr. Red Maw, Mega Maw, The Forsaken; a charmed, confused or feared
  Little Horn takes CalcTargetPosition's spot; pooters past variant 1 fire nothing.
- Fixes: a preset champion colour survives load_entity_config; a layout's trapdoor stays
  one below stage 11; acid tears reach `is_tear_hit`; 32 temporary effects.
- Census 22 (8be68cb4, 2000 episodes): 146 faults (7.3%; census 21 at 4d0dfdda: 174, 8.7%).
  By site: unported collectibles 69, trinkets 22, the weapon types' block 9 (Mom's Knife 5,
  Dr. Fetus 4), familiar AIs 7 (Bumbo 5, Mystery Egg 2), NPC AIs 7 (Fat Sack, Mega Fatty,
  Blue Boil, Hanger), HomingLaser's Orbit, UTurn, ApplyHook and ApplyWiggle 6, a charmed
  portal's child 3, then ones and twos.

## Progress: trinkets, lasers and the charge weapons (7-8 November)

Each with its scenario (pending recording); the shared set stays at 813 of 815.

- Trinkets: the per-trinket RNG vector (`IsPlayer.trinket_rng`, derived from the
  collectible RNG as Entity_Player::Init does), the penny trinkets (Bloody, Burnt, Flat,
  Counterfeit, Butt and Rotten Penny), the five Locusts, Daemon's Tail in TakeDamage, the
  worm trinkets (Pulse, Wiggle, Ring, Flat, Hook and Ouroboros Worm: EvaluateItems' flags,
  the range block and the tear paths in Entity_Tear::Update), Blister, and EvaluateItems'
  stat trinkets (Whip Worm, Curved Horn, Goat Hoof, Cancer, Tape Worm, Lazy Worm, Black
  Feather, Cracked Crown; Mom's Box as the active item doubles each), Monkey Paw (its
  black hearts at half a heart, `IsPlayer.monkey_paw` +0x2600 imported and compared,
  TryRemoveTrinket), Liberty Cap (a room's mushroom effect: the effects' stats in
  EvaluateItems; Odd Mushroom (Thin)'s damage now reads its effect too), and in
  TakeDamage Walnut (a blast's four drops), Bag Lunch, Wish Bone and Finger Bone; Black
  Tooth's tooth in GetTearHitParams; the trinket familiars off the trinket RNGs (Isaac's
  Head, and Eve's Bird Foot's kill roll and dead bird; ???'s Soul's familiar 0xd stays);
  TriggerTrinketRemoved and AddTrinket's own effects (Rosary's Bible-upgrade chance on the
  shop and library pools, Wooden Cross's Holy Mantle effect; DropTrinket now spawns before
  it and evaluates last, as the game does); Umbilical Cord's Little Steven at half a heart;
  Meconium's black poop heart (its other poop rolls sit behind The Poop, the poop pill
  effect, Mysterious Candy and Card Against Humanity, all unported).
- Lasers: HomingLaser::ApplyWiggle, Orbit and UTurn (My Reflection's boomerang: the curve
  easing toward the parent's sideways speed) for the beams; the circle lasers (Tech X's
  ring: init_laser's circle branch, update_circle_laser, ComputeCircleLaser with the
  homing ring's calculate_smooth_tangents, Interpolate's half step, damage()'s circle
  multiplier).
- Weapons: Tech X (9) and Monstro's Lung (7) with fire's charge counter (+0x2634,
  `IsPlayer.charge`), Chocolate Milk's charged tears (FireTearEx scales the damage by the
  charge). Haemolacria: the tears weapon (Monstro's Lung's with it, 7 balloons a shot), its
  balloon tear (variant 0x23 at 1.71 of the scale, lobbed by FireTearEx), the blood trail
  every other frame and explode_balloon's burst of 6 to 11 blood tears (3 to 5 with the
  Lung, halved on a Flat Stone skip); the balloon's laser and bomb bursts (Brimstone,
  Technology, Tech X, Dr. Fetus) assert. Lachryphagy: its bubble (flag 1 << 57, variant
  0x24) hovers at TearHeight, slows by 0.95, merges with the bubbles it meets and bursts
  into 8 tears (12 with the split flag, half again with the quad split) at its size or
  frame limit or on a wall (Brimstone's laser burst asserts).
- Items and familiars: Evil Eye (the shot turned into the eye effect 1000.0x54), Lil
  Spewer (its creep chains, ShootSpewerCreep and update_spewer_creep, and its colour
  change on a pill).
- The revive items (Ankh, Lazarus' Rags, Judas' Shadow, Guppy's Collar, Broken Ankh) pick
  up; a lethal hit that TriggerDeath would revive asserts (`is_player_revives`), so a run
  holding one faults only if the player dies.
- Flat Stone: Entity_Tear::Update's skip (the landing's -1.6 rebound, the next update's
  revive with TearSplashDamage, a ripple for the splash, half-damage explosions, Cricket's
  Body's children), FireTearEx's rising start; `IsTear.bounces` (+0x7bc) is imported and
  compared.
- Enemies: Hanger, Fat Sack, Blue Boil, Mega Fatty (subtype 1's puke flag 0x200000 and
  subtype 2's landing shockwaves 1000.0x48 assert). Scenario `megafatty-bosses`. A feared
  or shrunk dip hops away from its target.
- E. Coli: an enemy the player touches (Entity_NPC::CanReroll, vulnerable) becomes the poop
  NPC 0xf5 (`is_ai_poop`: grid poop's stages, drops and golden variant as an NPC); grid
  poops roll its extra heart off the item's RNG. Scenarios `items-e-coli`,
  `items-e-coli-midas`.
- Fixes: a multishot volley leaves from the player (more than one shot drops the eye's
  muzzle offset), the Analog Stick's normalized aim for the tears, FireTearEx's Kidney
  Stone burst spread, the Ipecac and Anti-Gravity tear-flag conditions.
- The harness models Evil Eye's eye and the player creeps 0x2c, 0x2d and 0x35, which it
  dropped at every frame's import before.
- Census 23 (6d809e77, 2000 episodes): 128 faults (6.4%). Census 24 (970f3a12, Tech X):
  141 (7.0%; the two differ by about their sampling noise). By site: unported collectibles
  71, trinkets 21, the weapon block 11 (Mom's Knife 6, Dr. Fetus 5), NPC AIs 8 (Mega Fatty
  5), Flat Stone's tear 4, the beams' UTurn and ApplyHook 5, then ones and twos.
- Census 25 (338ec98a, after Mega Fatty, 2000 episodes): 106 faults (5.3%). By site:
  unported collectibles 33 (Marked 7, Fruit Cake 5, Ludovico 5, Lachryphagy 4, E. Coli 4,
  Epic Fetus 3, Haemolacria 3, Cursed Eye 2), trinkets 19 (Liberty Cap 4, then twos and
  ones), a lethal hit with a revive due 15, the weapon block 10 (Mom's Knife 6, Dr. Fetus
  4), Mystery Egg's hatchling 3, UTurn 3, then twos and ones; no NPC type without an AI.
  E. Coli, Monkey Paw, UTurn and the fleeing dip came after it.
- Census 26 (6bb8f0db, after the trinket batches, 2000 episodes): 91 faults (4.5%). By
  site: unported collectibles 32 (Marked 8, the Ludovico Technique 7, Fruit Cake 5,
  Lachryphagy 4, Epic Fetus 3, Haemolacria 3, Cursed Eye 2), a lethal hit with a revive
  due 15, the weapon block 14 (Dr. Fetus 9, Mom's Knife 5), Mystery Egg's hatchling 3,
  UpdateChildStatusEffects 3, trinkets 2 (Broken Remote, Missing Poster), then twos and
  ones. Haemolacria and Lachryphagy came after it.

## Progress: Mom and the floors before her (9 November)

Ported on `pending-familiars` (pending traces: the shared set passes, but no game trace
covers them yet):

- **Mom** (45: the foot's stomps, the door parts' eyes, arms and spawns), the entry into her
  doorless room, her clear award (the Womb's trapdoor; the Polaroid/Negative) and
  Room::TrySpawnBossRushDoor.
- **Depths enemies**: Rage Creep (241, `is_ai_wall_creeps`), the Dinga (223) with MemBrain
  and Mama Guts (57, `is_ai_membrain`), the Baby family (38.0-2), Tar Boy (307), Gush
  (309), Mom's Hand (213) and Mom's Dead Hand (287: its ground breaks, effect 1000.0x48, and
  death spiders), Mask (93) and Heart (92: ai_heart beyond Chub's), Wizoob (219), Mega
  Clotty's Globin spawn, the champions' random-pickup drop.
- **Floor-5 bosses**: Brownie (402), Sisters Vis (410, with laser variant 6) and the
  Begotten (251, ai_homunculus), War, Conquest and War's rider (65.0/1/10), Loki and Lokii
  (69), The Adversary (268; homing laser types 4 and 5, 25 Bézier points), Mask and Heart of
  Infamy (97/98), The Gate (263), The Cage (265); Monstro II's variant 1 (the creep landing,
  the explosive goo shot; GOO's 3x creep for any other spawner), Mega Fatty's subtype-2
  ground breaks.
- **The surprise miniboss**: Level::load_room's own layout for a descriptor with flag 0x10
  (`IsDesc.alt_data` and `surprise_var`: Greed's layouts 2040-2049, Super Greed's
  2140-2149, Krampus's 2300-2309, of the base room's shape and doors; the doors keep the
  descriptor's room type), Greed and Super Greed (50.0/1). Krampus (81.1) has no AI yet.
- **Entity_Player::TakeDamage's coin theft**, which no port had: the hits of Keeper, Greed,
  0x5a, Ultra Greed and 0x126 and their shots cost a coin and scatter one to three more.
- **Super secret rooms' hearts**: the layout variant picks them (0 red, 1 eternal, 6 black).
- The observation guard's NaN (`isaac_cpu.h`) is the game's own: Mr. Maw's head pulled onto
  its body divides 0.7 by a zero length.
- Census 27 (the fresh run's 2.16B checkpoint on 604b26cc, before these ports, 300
  episodes): 13 faults (4.3%), all Tier 1: unported collectibles 6 (Cursed Eye 2, Marked 2,
  Epic Fetus, Fruit Cake), a lethal hit with a revive due 3, unported trinkets 2, the
  dungeon-rock trinket 1, a charmed portal's child 1. Episodes ended on floor 1 130 times,
  floor 2 131, floor 3 38, floor 4 once: the floors before Mom are still ahead of it.

## Snapshot: the room crawl, floors 1-6 (9 November)

The depth policy rarely reaches the Caves, so the census says little past floor 3.
`isaac_crawl.c` generates floors of any stage and visits every room of each on its own
copy, entered through a neighbour's door (Mom's room, which loses its doors, by the start
room's teleport), and plays 600 frames with the player standing still and kept from
damage: an upper bound, since AI branches that need the player near stay unexercised.
100 floors per stage and stage type (`isaac_crawl STATES STAGE TYPE 100 7 600`), after the
ports above (8dff3123; before them the Depths ran 80-89% of their rooms, their boss rooms
0-18%, and floors 1-4 lost 0.5-2.3% of theirs to the super secret rooms' hearts and the
shops' surprise layout):

| floor | rooms | run 600 frames | boss rooms | faults (rooms) |
|---|---:|---:|---:|---|
| Basement | 1125 | 100.0% | 100/100 | none |
| Cellar | 1123 | 100.0% | 100/100 | none |
| Burning Basement | 1123 | 100.0% | 100/100 | none |
| Basement 2 | 1349 | 100.0% | 100/100 | none |
| Cellar 2 | 1350 | 99.9% | 100/100 | transition animation 1 |
| Burning Basement 2 | 1349 | 100.0% | 100/100 | none |
| Caves | 1740 | 100.0% | 100/100 | none |
| Catacombs | 1740 | 100.0% | 100/100 | none |
| Flooded Caves | 1740 | 100.0% | 100/100 | none |
| Caves 2 | 2015 | 100.0% | 100/100 | none |
| Catacombs 2 | 2016 | 100.0% | 100/100 | none |
| Flooded Caves 2 | 2015 | 100.0% | 100/100 | none |
| Depths | 2228 | 100.0% | 101/102 | damage entries 1 |
| Necropolis | 2228 | 100.0% | 102/102 | none |
| Dank Depths | 2228 | 98.2% | 101/102 | entity slots 38, damage entries 1 |
| Depths 2 | 2192 | 99.8% | 100/100 | entity slots 2, no AI 2 |
| Necropolis 2 | 2192 | 99.9% | 100/100 | entity slots 1, no AI 1 |
| Dank Depths 2 | 2192 | 97.6% | 100/100 | entity slots 51, no AI 1 |

What is left on floors 1-6:

- **Entity slots** on the Dank Depths (`IS_MAX_ENT`, 128): the Dank Chargers' and Dank
  Squirts' black creep (1000.26, ~120 of them) over 20 s of standing still; likely rarer in
  play. More slots cost 1648 bytes per slot and environment.
- **Mom's Hand's grab** (213, 287): a vulnerable player under a landing hand asserts in
  `is_npc_contact` (NotifyGrabbed, then Game::StartRoomTransition to the start room with
  animation 1, which `is_transition_frame` does not run yet). The crawl's player is never
  vulnerable, so the table does not show it.
- **No AI**: the Hush Fly (296, ai_hush_fly, with 303.0); Krampus (81.1, ai_fallen, in a
  devil room's surprise layout) and Camillo Jr. (230, its ShootPos laser).
- **Damage entries** (`IS_MAX_DAMAGE`, 16 a frame): Brownie's fight, 2 rooms.
- Room::FindFreePickupSpawnPosition has two ports that differ past a 500 radius and in the
  give-up position (`is_find_free_spawn`, `is_find_free_pickup_spawn`; the game's wraps
  the radius back to 5 like the second).

## Work list, in order

### Tier 1: what ends runs on floors 1-3 now (the census)

1. **Collectibles** (32 faults on pickup and 14 in the weapon block in census 26): the
   revives first (15 lethal hits: Lazarus' Rags, Ankh, Judas' Shadow, Broken Ankh and
   Guppy's Collar pick up and assert at the lethal hit, `is_player_revives`: the death
   animation, TriggerDeath's revive with its room transition and the characters they turn
   into are next, verified against the death traces; 1up! and Dead Cat still assert on
   pickup for their familiars), then Marked 8 (the target effect 1000.0x1e that fire and
   control_shooting steer), the weapons (Dr. Fetus 9, the Ludovico Technique 7, Mom's
   Knife 5, Epic Fetus 3), Fruit Cake 5 (its random flag, bits 0-59 but 40, needs bits 11,
   15, 17, 28-30, 32, 34, 38, 50, 51, 54 and 58 in the tear's hit and update), Cursed Eye
   2. Census counts per item are in the inventory below.
2. **Trinkets** (2 in census 26: Broken Remote, Missing Poster): ones (inventory below).
   **Familiars** (3): Mystery Egg's hatchling needs
   AddCharmed(-1)'s EntityList::MakePersistent, like a charmed portal's child; Spider Mod's
   spider. **Laser flags** (1): HomingLaser::ApplyHook, which reads the Manager's frame
   counter (Isaac.GetFrameCount, which the sim does not keep yet), as do ApplyWiggle's
   circle branch and Pulse Worm's ring.
3. **Devil and angel rooms**: done in the second wave (the Wall Bug re-entry gap above).
4. **Enemies of floors 1-3** (about 300 with variants; The Haunt, Mr. Mine, the Tumor, Mr.
   Maw, Mega Maw, Fat Sack, Blue Boil, Hanger and Mega Fatty done): census 25 met no NPC
   type without an AI (census 24: 38.2 2, 309 1; before: Cross Stone Shooter, Dank Squirt,
   Psychic Maw, Swarmer, Teratoma Small, Blister, Mega Clotty), champion colours 6 and 17.
5. **Health**: golden hearts breaking, eternal hearts at a new floor (black hearts done).
6. **Tears**: the explosive tear's hit, split tears and lasers, spectral tears on the grid,
   Eve's Mascara, the tear update's flags (Continuum, Strange Attractor, ...).
7. **Pickups and machines**: chests (mimic, locked, eternal, red, spiked), slot machines
   restored on re-entry, Magneto, timed actives, then pills and cards (below).
8. **Grid**: alt rocks' farts and poison, TNT's trinket drop, pressure plates' morph, poop
   confusion.
9. **Transformations**: the third item of a set (Mom's Heels, Lipstick and Underwear make
   "Yes Mother?"; Guppy, Beelzebub, Fun Guy, ...) asserts in `is_add_transformation`
   (14271, "the transformation's costume and effect"). floor17 rarely lives that long;
   floor16f's policy, which skipped treasure rooms and lived longer, faulted there most
   (16 of 150 census episodes).

### Tier 2: floors 3-8, which the policy reaches more as Tier 1 lands

- **Floors 3-6** run in the crawl (above); left: Mom's Hand's grab and its room transition,
  the Dank Depths' entity slots, the Hush Fly, Krampus.
- **The Womb (floors 7-8)**: its enemies (Eye, Lump, Meatball, Swinger, Flesh Death's Head,
  Cod Worm, Leper, ...) and bosses, **Mom's Heart and It Lives**; Mama Guts and MemBrain
  have their AI (`is_ai_membrain`) but their death spawns' AIs are not checked.
- **Progression**: the boss-clear reward asserts from floor 8 (Mom's is ported); the
  trapdoor asserts for a next stage of 10 or more.

### Tier 3: the end of the game

Sheol and Cathedral (47% and 47% of room weight ported), Dark Room and Chest (49%, 48%),
their bosses (Satan, Isaac, ???, The Lamb), the Blue Womb (Hush; the `102.2` boss), the
Void (Delirium), and the doors to them: Boss Rush (9043-9061), Blue Womb (9064-9084), Void
(9087-9099). Mega Satan and the Polaroid/Negative (unported collectibles 327, 328) decide
the path at floor 10.

### Not planned

Greed mode (level generation asserts at 34564), challenges, daily runs, characters other
than Isaac, co-op: training never plays them.

## Pills and cards

The env masks the pill/card button unless the sim can run the use exactly, and the
real-game runner applies the same mask, so the policy cannot use most of what it picks up
(floor17 used its pocket 0.03 times per episode).

- **Pills** (`is_pill_use_ported` 14780): of the 47 effects, Bombs Are Key is usable;
  Balls of Steel, Full Health, Health Down and Health Up as Isaac without golden or bone
  hearts; Bad Trip, Pretty Fly and the eight stat pills (Range, Speed, Tears, Luck Up and
  Down) only with no passive item and no trinket, which blocks them for most of a run. The
  other 32 effects are unported: Bad Gas, Explosive Diarrhea, I Found Pills, Puberty,
  Telepills, 48 Hour Energy, Hematemesis, Paralysis, I Can See Forever, Pheromones,
  Amnesia, Lemon Party, R U A Wizard, Percs, Addicted, Re-Lax, ???, One Makes You Larger,
  One Makes You Small, Infested! and Infested?, Power Pill, Retro Vision, Friends Till The
  End, X-Lax, Something's Wrong, I'm Drowsy, I'm Excited, Gulp, Horf, Walking On Sunshine,
  Vurp.
- **Cards and runes** (`is_card_use_ported` 14822): 9 of 54 are usable (V The Hierophant,
  VI The Lovers, VIII Justice, X Wheel of Fortune, XIV Temperance, the four 2s). Unported:
  0 The Fool, I The Magician, II The High Priestess, III The Empress, IV The Emperor, VII
  The Chariot, IX The Hermit, XI Strength, XII The Hanged Man, XIII Death, XV The Devil,
  XVI The Tower, XVII The Stars, XVIII The Moon, XIX The Sun, XX Judgement, XXI The World,
  the four Aces, Joker, the runes (Hagalaz, Jera, Ehwaz, Dagaz, Ansuz, Perthro, Berkano,
  Algiz, Blank, Black), Chaos Card, Credit Card, Rules Card, A Card Against Humanity,
  Suicide King, Get Out Of Jail Free Card, ? Card, Dice Shard, Emergency Contact, Holy
  Card, Huge Growth, Ancient Recall, Era Walk.
- **The observation** shows that a pill or card is held and whether it is usable, not
  which one: the pill's colour and identified effect and the card's id belong in it.

## Inventory

### Collectibles that assert on pickup (`IS_ITEM_UNPORTED`, 65)

By the first pool the item appears in (greed mode's pools aside); **bold** numbers are
census 26's faults on it (2000 episodes, 8 November).

**Treasure (5):** Epic Fetus (168) **3**, Cursed Eye (316) **2**, The Ludovico Technique
(329) **7**, Marked (394) **8**, Fruit Cake (418) **5**.

**Shop (30):** The Ladder (60), The Battery (63), 9 Volt (116), Mom's Purse (139), Mom's Key
(199), Sharp Plug (205), BFFS! (247), Hive Mind (248), There's Options (249), Starter Deck
(251), Little Baggy (252), Black Candle (260), Broken Watch (337), Car Battery (356),
Restock (376), Pay To Play (380), Chaos (402), Spider Mod (403, familiar), More Options
(414), Sack Head (424), Night Light (425), Jar of Flies (434, active), Tarot Cloth (451),
Smelter (479, active), Poke Go (505), Broken Modem (514), Jumper Cables (520), Coupon (521,
active), Schoolbag (534), Blanket (535).

**Devil (11):** Dead Cat (81, familiar), Guppy's Tail (134), Goat Head
(215), Contract from Below (241), Missing Page 2 (262), Maw Of The Void (399), Athame (408),
Cambion Conception (412), Black Powder (420), My Shadow (433), Death's List (530).

**Angel (6):** Trinity Shield (243), Spear Of Destiny (400), Immaculate Conception (413),
Circle of Protection (423), Glyph of Balance (464), Eucharist (499).

**Secret (4):** 1up! (11, familiar), Missing No. (258), Eye of Greed (450), Dad's Ring
(546). **Golden chest (1):** IV Bag (135, active). **Demon beggar (1):** Little Horn
(503). **No pool (7):** Skatole (9), Key Piece 1 and 2 (238, 239, familiars), The Polaroid
(327), The Negative (328), Broken Shovel (550, active; 551).

### Collectibles that pick up but assert in some path

| item | where (`isaac.h`) |
|---|---|
| The Virus (13) | 20462, 20484, 23759, 28376 |
| Lucky Foot (46) | 12444, 12880, slot prize 12228-12231, fly/trinket RNG 12571-12572 |
| Dr. Fetus (52), Sacred Heart (182), Strange Attractor (315) | 14519 |
| Magneto (53) | the pickup pull 10893-10895 |
| Money = Power (109) | coin change 9641-9642 |
| The Jar (290) | the active swap 9969 |
| Eve's Mascara (310) | 2721 |
| Breath of Life (326) | active use 14576 |
| Deep Pockets (416) | 9675 |
| Succubus (417) | 13675 |
| Compound Fracture (453), Jacob's Ladder (494) | their tear flags in collisions 2650-2651 |
| Anti-Gravity (222), Cricket's Body (224), Proptosis (261), Strange Attractor (315), Mysterious Liquid (317), Godhead (331), Continuum (369), Sulfuric Acid (463), Technology Zero (524), Pop! (529), Trisagion (533), Flat Stone (540) | their tear flags' Entity_Tear::Update branches: `is_tear_update` |
| Mom's Contacts (110), Iron Bar (201), Mom's Perfume (228), Abaddon (230), Fire Mind (257), Dark Matter (259), Pisces (309), 8 Inch Nails (359), Eye of Belial (462) | their tears' hit effects (freeze, confusion, fear, burn, knockback, Belial's): `is_tear_hit` |
| Lil Delirium (519) | missing bodies 25153 |
| Cube of Meat (73), Ball of Bandages (207) | a fourth copy (level 4) 25098; Ball of Bandages' level 2 charm tear in `is_tear_hit` |
| timed actives: The Candle (164), Red Candle (289), Butter Bean (294), The Boomerang (338), Glass Cannon (352), Wait What? (484), Brown Nugget (504), Sharp Straw (507) | `is_active_item_slot` 14331, active control 14567 |
| actives in general | the use whitelist 14583-14587 allows 105, 45, 133, 35, 37 |
| weapon types (the 0x100 cache: Brimstone, Technology, Mom's Knife, Dr. Fetus, Epic Fetus, Ludovico, Ipecac, Tiny Planet, ...) | `is_evaluate_items` 14210 |

Temporary effects whose stat blocks assert while one is active (the item's, card's or
pill's effect, not the item held): Spoon Bender (3), My Reflection (5), Magic Mushroom
(12), Transcendence (20), The Bible (33), Book of Belial (34), Kamikaze (40), Mom's Pad
(41), Bob's Rotten Head (42), The Hourglass (66), My Little Unicorn (77),
The Nail (83), Mom's Contacts (110), Ouija Board (115), Razor
Blade (126), Speed Ball (143), Telepathy For Dummies (192), Anemic (214), Death's Touch
(237), Fire Mind (257), Proptosis (261), Unicorn Stump (298), Mysterious Liquid (317), The
Wiz (358), Milk! (436), the trinket effects of Red Patch and Bat Wing, and the null items 41
and 42: the `is_evaluate_*` asserts.

### Trinkets that assert on pickup (`IS_TRINKET_UNPORTED`, 26)

AAA Battery (3), Broken Remote (4) **1**, Cartridge (8) **1**, Callus (14), Mom's Toenail
(16), Paper Clip (19) **1**, Missing Poster (23), Mysterious Candy (25), Red Patch (40),
Isaac's Fork (46), A Missing Page (48), Tick (53), Cain's Eye (59), Cracked Dice (67) **1**,
Faded Polaroid (69), Endless Nameless (79), Golden Horse Shoe (82), Fish Tail (94), Tonsil
(97), Super Ball (99) **1**, Crow Heart (107), Bat Wing (118), Stem Cell (119), Butter!
(122) **2**, Door Stop (124) **1**, Extension Cord (125) **1**. Census 24 also met the
bulbs (100, 101) and trinkets 57 and 84 in other asserts: ported trinkets whose effects
reach unported paths.

### Pickups, chests and machines

| what | where (`isaac.h`) |
|---|---|
| red, spiked and mimic chests; the mimic's morph | `is_pickup_collision` 11400-11402; `is_pickup_update` 11072 |
| locked and eternal chests | `is_pickup_collision` 11409-11410 |
| Broken Shovel's pickup | 11412-11414 |
| lucky penny, coin trinkets | 11355-11361 |
| Keeper's hearts | shop init 10769, free hearts 10908 |
| item magnet, trinket pull and duplication | 10891-10895, 10911, 10929 |
| devil deal prices, special trinket prices, the challenge room's ambush | 11586, 11551, 11162 |
| shop pickups past kind 10 | 10420, 10834 |
| restock machine (variant 10), Mom's dressing table (12), Greed donation machine (11) | 12198, 12696; 11949, 12738, 12742; 12042, 12086, 12655 |
| slot and beggar payouts: per-trinket RNG, Pretty Fly, unlocked payouts, Lucky Foot, blood donation, fly payouts | 11934, 11982, 11997, 12242, 12466, 12507, 12809, 12310, 12404, 12231, 12444, 12572 |
| slot machines restored on re-entering a room | `is_room_restore_state` 30297 |

### Enemies by floor

Share of each floor's normal-room weight whose NPCs all have an AI in the sim (an upper
bound: AI dispatch, not every branch), and the largest gaps (type.variant, share of room
weight), as of 31 October: the progress sections above list what has been ported since.

| floor | ported | largest gaps |
|---|---:|---|
| Basement | 99.99% | Blue Gaper 297 (0.01%) |
| Cellar | 99.26% | Spit 61.1 (0.62%), Mega Clotty 282 (0.10%) |
| Burning Basement | 99.99% | Blue Gaper 297 |
| Caves | 96.41% | Tumor 229 (2.05%), Dank Squirt 220.1, Gaping Maw 235, Gurgling 237, Swarmer 91, Stone Grimace 42, Mr. Maw 35, Psychic Maw 26.2, Fat Sack 209 |
| Catacombs | 95.62% | Teratoma Small 73.1 (0.87%), Tumor 229 (0.87%), Spit 61.1, Blister 303, Dank Squirt 220.1, Mr. Maw 35, Stone Grimace 42, Fat Sack 209, Gurgling 237, Pooter 14.2 |
| Flooded Caves | 89.47% | Mr. Mine 311 (6.62%), Tumor 229 (1.80%), Cross Stone Shooter 202.10 (1.16%), Dank Squirt 220.1, Psychic Maw 26.2, Mr. Red Maw 35.2, Gurgling 237 |
| Depths | 55.38% | Death's Head 212 (6.52%), Mr. Maw 35 (4.31%), Rage Creep 241 (3.78%), Fat Sack 209 (3.36%), Black Bony 277 (3.26%), Blister 303 (3.05%), Baby 38 (2.52%), Wizoob 219 (2.42%), Lil' Haunt 260.10 (2.31%), Gaping Maw 235 (2.10%) |
| Necropolis | 47.69% | Death's Head 212 (6.86%), Heart 92 (5.00%), Mask 93 (4.89%), Hanger 90 (3.75%), Cross Stone Shooter 202.10 (3.54%), Blister 303, Rage Creep 241, Black Bony 277, Fat Sack 209, Lil' Haunt 260.10 |
| Dank Depths | 54.56% | Death's Head 212 (5.27%), Black Bony 277 (3.81%), Tar Boy 307 (3.56%), Rage Creep 241 (3.51%), Gush 309 (3.12%), Fat Sack 209, Blister 303, Dank Squirt 220.1, Baby 38, Wizoob 219 |
| Womb | 47.82% | Eye 60 (5.01%), Lump 56 (4.79%), Meatball 290 (3.79%), Homunculus 228 (3.79%), Swinger 216 (3.67%), MemBrain 57 (3.17%), Gurgling 237, Mega Clotty 282, Flesh Death's Head 286, Cod Worm 221 |
| Utero | 43.65% | Swinger 216 (5.21%), Lump 56 (4.30%), Homunculus 228, Meatball 290, Eye 60, Gurgling 237, Mama Guts 57.1, MemBrain 57, Flesh Death's Head 286, Mega Clotty 282 |
| Scarred Womb | 45.15% | Leper 310 (6.70%), Lump 56, Eye 60, Swinger 216, Homunculus 228, Meatball 290, MemBrain 57, Gurgling 237, Mega Clotty 282, Flesh Death's Head 286 |
| Sheol | 47.29% | Begotten 251 (6.14%), Cross Stone Shooter 202.10, Wizoob 219, Red Ghost 285, Camillo Jr. 230, Bloodshot Eye 60.1, Evil Twin 53.1, Lil' Haunt 260.10, Black Bony 277, The Fallen 81 |
| Cathedral | 46.51% | Wizoob 219 (7.99%), Angelic Baby 38.1 (7.03%), Cross Stone Shooter 202.10, Psy Tumor 253, Lil' Haunt 260.10, Psychic Maw 26.2, Death's Head 212, Greed 50, Red Ghost 285, Hanger 90 |
| Dark Room | 49.36% | The Husk 67.1, Dank Death's Head 212.1, The Fallen 81, Death 66, Big Horn 411, The Stain 401, Red Ghost 285, The Adversary 268, Begotten 251 |
| Chest | 47.96% | The Stain 401, Chub 28, The Forsaken 403, Polycephalus 269, Super Greed 50.1, Loki 69, The Husk 67.1, War 65, Pestilence 64 |
| Void (pooled) | 67.81% | Death's Head, Cross Stone Shooter, Eye, Rage Creep, Wizoob, Lump, Black Bony, Tumor, Mr. Maw, Mega Clotty |

Partly ported AIs (an identity assert inside): Pooter variant 2 (14), Psychic Maw (26.2),
Dank Squirt (220.1), Cross Stone Shooter (202.10), the Gurglings' subtype 2 (237), The
Husk (67.1), Scolex and The Frail (62.1, 62.2), Fistula variant 1 (71-73: Teratoma's
walkers), Vis variant 22 (39/49), Little Horn and Rag Man variants (404, 405), Pitfall
variant 3 (291), `is_ai_swarmer`'s Swarmer (91) and Camillo Jr. (230).

### Bosses by floor

| floor | ported | not ported |
|---|---|---|
| 1 | Monstro, Duke of Flies, Fistula, Larry Jr., Pin, Famine, Gemini, Steven, Blighted Ovum, Headless Horseman, Widow, Gurdy, Gurdy Jr., Gurgling, Turdling, Dingle, Dangle, Dark One, Little Horn, Rag Man, The Hollow, The Haunt, Mega Fatty, Mega Maw, The Forsaken | The Fallen, Loki; partly: The Haunt (subtype 2), Mega Fatty (subtypes 1 and 2) |
| 2 | as floor 1 | as floor 1, plus Peep |
| 3-4 | Gurdy, Gurdy Jr., Gurgling, Dangle, Pin, Dark One, Little Horn, Rag Man, The Hollow, Headless Horseman, The Wretched, Mega Fatty, Mega Maw, The Forsaken | Chub, C.H.A.D., The Carrion Queen, Peep, Pestilence, Heart of Infamy, Polycephalus, The Adversary, The Stain, The Fallen, Big Horn, Rag Mega; partly: The Husk, The Frail |
| 5 | Monstro II, Gish, Dingle, Larry Jr., Headless Horseman | War, Loki, Lokii, The Bloat, Mask of Infamy, The Gate, The Cage, The Adversary, Brownie, Sisters Vis, The Fallen; partly: The Husk |
| 6 | | **Mom** |
| 7 | Blastocyst, Teratoma, Gurdy Jr., Larry Jr., Headless Horseman | Death, Conquest, Lokii, The Bloat, Daddy Long Legs, Triachnid, Mama Gurdy, Mr. Fred, Sisters Vis, The Matriarch, The Fallen; partly: Scolex, The Husk |
| 8 | | **Mom's Heart, It Lives** |
| 9 (Blue Womb) | | ??? (102.2), Hush |
| 10 | | Satan, Isaac |
| 11 | | ???, The Lamb (and Mega Satan) |
| 12 (Void) | | Delirium |

Sin and miniboss rooms: Gluttony, Envy, Wrath, Lust, Sloth, Pride and their Super
versions, Ultra Pride, Splasher and Vis are ported; Krampus, Greed, Super Greed and Ultra
Pride's baby are not.

### What stops progression outright

- The trapdoor asserts for a next stage of 10 or more (34887-34905): Sheol and Cathedral
  cannot be reached.
- The boss-clear reward asserts on floor 6 and from floor 8 (11660-11671): Mom's and the
  Womb's bosses end the run when beaten.
- The Boss Rush door (9043-9061), the Blue Womb door (9064-9084), the Void door
  (9087-9099) and the devil/angel door on a won roll (9030-9039) assert.
- The trapdoor rejects the Void trapdoor and the Void/Blue Womb holes (8784-8792, 8816).
- L-shaped rooms: some geometry helpers assert for shapes 9-12 (566, 4728, 7799-7808,
  10009).

### Other systems (assert groups)

| group | sites | main ones |
|---|---:|---|
| weapons and tear collisions | 8 | split tears and lasers 2650-2651; splash variants 2694; spectral tears on the grid 2765; the weapon block 14210; the fire-direction camera 16607 |
| lasers | 3 | Vis sisters' laser target 4886, 5038; homing lasers 5034 |
| familiars | 13 | multishot, laser and blue-fly shots 24617-24621; other AIs 24865; inits 25027; trinket and effect flies 25158-25160 |
| effects | 5 | bomb and spike rocks' blast 14983; Crispy's fire 21250; Monstro II's effect 23956 |
| grid and doors | 20 | the lucky rock 7186; the dungeon rock's trapdoor 7197; statues 7278; white poop 7642; stairs and gravity 8780, 8899 |
| player and items | 32 | Swallowed Penny 3427; heart stats and golden hearts 9353, 9366; Schoolbag 9976, 14333; transformation effects 14271; Battery and charge trinkets 14300-14301; active uses and shop rerolls 14490, 14536 |
| rooms and level | 32 | challenge devil chance 8983; the devil door 9039; Boss Rush, Blue Womb, Void doors; Womb and Cathedral endings 11660-11671; special grid layouts 30152-30156 |
| status effects | 3 | poop confusion 6762; farts and poison 7023; Little Horn's charmed and confused targets 27982 |
| pickups and slots | 31 | the table above |
| NPCs and bosses | 26 | the dispatch's default 22364; champion death spawns 22423, 22481; the partly ported AIs above |

## Known differences that are not unported content

- The frame the player dies on differs (sound and RNG of the death sequence). Training
  ends the episode on that frame, so it matters only for what plays on past it: the
  revive items (Ankh, Lazarus' Rags, Judas' Shadow, Broken Ankh, Guppy's Collar; 1up! and
  Dead Cat) cannot be verified until the death sequence matches the game, which makes it
  their first step; until then a lethal hit that TriggerDeath would revive asserts.
- Rarely, attack flies the Duke spawns into its body are pushed out a few float bits
  differently (an entity collision order case: seen with Ball of Bandages and with Ghost
  Pepper's flames present, never in a plain Duke fight; probably a freed entity slot the
  game reuses and the sim does not).
- Little Horn of subtype 2 draws one MT value more in the sim than in the game when it
  dies (devil-room23, angel-room23 and -26 on `isaac-port-devil`).
- In tear-blasts seed 4 a feared and confused Gusher's EvadeTarget finds a path in the
  sim where the game's finds none (its pathfinder's found flag and last cell), 90 frames
  into the statuses; not traced down.
- A pedestal taken while the previous item is still held (two stacked pedestals,
  items-cains-eye seed 3): the sim flushes the new item on the next update, the game at
  the end of its own Pickup animation. The forced Play restarts the item animation on an
  invisible frame and the sim's keyframe-table visibility sees the 1 -> 0 drop; the game's
  GetNullFrame probably still returns the last ANM2::Update's (visible) frame.
- floor16f's late training logged 4.3 collectibles per episode against floor17's 1.2. Not
  an exploit: a census of its policy gained 3.1 per episode, all distinct (Stem Cells,
  MEAT!, Breakfast, Jesus Juice, ...), none twice and none lost. It skipped treasure rooms
  and lived longer (45% of its episodes faulted against floor17's 80%), and floor17's
  faults often fall on the treasure item itself, which then never counts.
- A hit and a stacked pedestal's touch in one frame (items-libra seed 2, an attack fly):
  the sim takes the pedestal at once, its hit having reset the item ANM2 first; the game
  waits until its item flush's 30-frame ItemHoldCooldown ends, so its pedestal check
  probably comes before the fly's hit in that frame's collision order.
- Re-entering a room whose first visit spawned wall bugs (effect 0x44, the decorations of
  Room::Init's first-visit block; seed 3 of `walkthrough1` and of `walkthrough-xray`):
  Room::SaveState keeps the live ones (Room::ShouldSaveEntity: a decoration without a
  spawner) and RestoreState spawns them again, which the sim does not, since its wall bugs
  are cosmetic and never saved. Modelling them needs their update (the crawl along the
  walls, its draws, the death by a dead tear within 1); gameplay is not affected.
