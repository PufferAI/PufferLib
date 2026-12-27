#ifndef OSRS_WORLD_RENDER_ADMIN_H
#define OSRS_WORLD_RENDER_ADMIN_H

/* Admin / Spectator Panel & Interactive 2D Gielinor World Map for the OSRS World viewer.
   Included by world_render_play.h after PlayState and helper declarations. */

enum {
    WMAP_SURF_RX0 = 18, WMAP_SURF_RY0 = 39, WMAP_SURF_RX1 = 61, WMAP_SURF_RY1 = 65,
    WMAP_UG_RX0   = 25, WMAP_UG_RY0   = 140, WMAP_UG_RX1   = 61, WMAP_UG_RY1   = 163,
    WMAP_STEP     = 2,
    ADMIN_BAR_H   = 30,
    ADMIN_PANEL_W = 262,
};

typedef struct {
    const char* name;
    int x, y;
    int underground;
} WorldMapLabel;

static const WorldMapLabel WMAP_LABELS[] = {
    {"Lumbridge", 3222, 3218, 0},
    {"Draynor", 3092, 3244, 0},
    {"Varrock", 3212, 3428, 0},
    {"Grand Exchange", 3165, 3487, 0},
    {"Falador", 2965, 3380, 0},
    {"Edgeville", 3087, 3496, 0},
    {"Al Kharid", 3293, 3174, 0},
    {"Barbarian Village", 3082, 3420, 0},
    {"Port Sarim", 3023, 3208, 0},
    {"Taverley", 2895, 3455, 0},
    {"Catherby", 2813, 3447, 0},
    {"Seers' Village", 2725, 3485, 0},
    {"Ardougne", 2662, 3305, 0},
    {"Yanille", 2606, 3093, 0},
    {"Gnome Stronghold", 2465, 3440, 0},
    {"Canifis", 3496, 3488, 0},
    {"Barrows", 3565, 3306, 0},
    {"Wilderness", 3150, 3720, 0},
    {"Karamja", 2918, 3150, 0},
    {"Zeah / Kourend", 1638, 3673, 0},
    {"Edgeville Dungeon", 3096, 9876, 1},
    {"Varrock Sewers", 3237, 9858, 1},
    {"Taverley Dungeon", 2884, 9798, 1},
    {"Brimhaven Dungeon", 2710, 9564, 1},
    {"Wizard's Tower Bsmt", 3104, 9576, 1},
    {"Lumbridge Swamp Caves", 3168, 9572, 1},
    {"Revenant Caves", 3200, 10150, 1},
    {"Slayer Catacombs", 1665, 10048, 1},
};

static const struct { const char* label; double tick_ms; } PLAY_SPEEDS[] = {
    {"0.25x", 600.0 / 0.25}, {"0.5x", 600.0 / 0.5}, {"1x", 600.0}, {"2x", 600.0 / 2},
    {"4x", 600.0 / 4}, {"8x", 600.0 / 8}, {"16x", 600.0 / 16}, {"MAX", 0.0},
};
enum { PLAY_SPEED_COUNT = sizeof(PLAY_SPEEDS) / sizeof(*PLAY_SPEEDS) };

static void wmap_layer_build(WorldMapLayer* l, WorldScene* scene, const OsrsWorldStatic* s, int rx0, int ry0, int rx1, int ry1) {
    int sp = WORLD_SQUARE / WMAP_STEP;
    int w = (rx1 - rx0 + 1) * sp;
    int h = (ry1 - ry0 + 1) * sp;
    uint32_t* px = (uint32_t*)malloc((size_t)w * (size_t)h * sizeof(uint32_t));
    if (!px) world_abort("world_map: pixel buffer allocation failed");
    world_bake_overview_map(scene->entities.src, rx0, ry0, rx1, ry1, WMAP_STEP, 0, px);
    /* Crisp wall & building edge overlay from static collision flags. */
    for (int py = 0; py < h; py++) {
        int wy = (ry1 + 1) * WORLD_SQUARE - 1 - py * WMAP_STEP;
        uint32_t* row = px + (size_t)py * (size_t)w;
        for (int sx = 0; sx < w; sx++) {
            int wx = rx0 * WORLD_SQUARE + sx * WMAP_STEP;
            uint32_t fl = osrs_world_flags(s, (uint32_t)wx, (uint32_t)wy, 0);
            if (fl == OSRS_WORLD_UNALLOCATED) continue;
            if (fl & OSRS_WORLD_WALL_BITS) {
                row[sx] = 0xFFEAEAEAu;
            } else if ((fl & OSRS_WORLD_ROOF) && (fl & OSRS_WORLD_LOC)) {
                uint32_t c = row[sx];
                uint32_t r = ((c & 0xFFu) * 3u + 160u) >> 2;
                uint32_t g = (((c >> 8) & 0xFFu) * 3u + 145u) >> 2;
                uint32_t b = (((c >> 16) & 0xFFu) * 3u + 125u) >> 2;
                row[sx] = 0xFF000000u | (b << 16) | (g << 8) | r;
            }
        }
    }
    Image img = {.data = px, .width = w, .height = h, .mipmaps = 1, .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
    l->tex = LoadTextureFromImage(img);
    SetTextureFilter(l->tex, TEXTURE_FILTER_BILINEAR);
    free(px);
    l->rx0 = rx0, l->ry0 = ry0, l->rx1 = rx1, l->ry1 = ry1;
    l->ready = 1;
}

static void wmap_free(WorldMapOverlay* m) {
    if (m->surf.ready) UnloadTexture(m->surf.tex), m->surf.ready = 0;
    if (m->ug.ready) UnloadTexture(m->ug.tex), m->ug.ready = 0;
}

static WorldMapLayer* wmap_ensure_layer(WorldMapOverlay* m, WorldScene* scene, const OsrsWorldStatic* s) {
    WorldMapLayer* layer = m->underground ? &m->ug : &m->surf;
    if (!layer->ready) {
        if (m->underground) wmap_layer_build(&m->ug, scene, s, WMAP_UG_RX0, WMAP_UG_RY0, WMAP_UG_RX1, WMAP_UG_RY1);
        else wmap_layer_build(&m->surf, scene, s, WMAP_SURF_RX0, WMAP_SURF_RY0, WMAP_SURF_RX1, WMAP_SURF_RY1);
    }
    return layer;
}

static void wmap_open(WorldMapOverlay* m, WorldScene* scene, const OsrsWorldStatic* s, float cam_tx, float cam_ty) {
    m->underground = cam_ty >= 6400.0f ? 1 : 0;
    wmap_ensure_layer(m, scene, s);
    m->cx = cam_tx;
    m->cy = cam_ty;
    if (m->zoom < 0.5f) m->zoom = 1.6f;
    m->open = 1;
}

static void admin_toggle_map(PlayState* ps) {
    if (ps->wmap.open) ps->wmap.open = 0;
    else wmap_open(&ps->wmap, ps->scene, ps->s, ps->cam.tx, ps->cam.ty);
}

static int admin_btn(const OsrsFont* font, Rectangle r, const char* label, int active, int mx, int my, int lclick, Color active_bg) {
    int hov = mx >= r.x && mx < r.x + r.width && my >= r.y && my < r.y + r.height;
    Color bg = active ? active_bg : hov ? (Color){68, 60, 46, 240} : (Color){38, 33, 25, 228};
    Color brd = active ? (Color){245, 206, 98, 255} : hov ? (Color){185, 165, 125, 255} : (Color){106, 94, 72, 220};
    DrawRectangleRec(r, bg);
    DrawRectangleLinesEx(r, 1.0f, brd);
    osrs_font_draw_centered(font, label, (int)(r.x + r.width * 0.5f), (int)(r.y + r.height * 0.5f + 4.0f),
                            active ? (Color){255, 240, 160, 255} : (Color){230, 222, 200, 255}, OSRS_TEXT_SHADOWED);
    return hov && lclick;
}

static const char* admin_agent_controller(const PlayState* ps, uint32_t agent) {
    const PlayWorldSlot* sl = &ps->worlds[ps->cur_world];
    if (sl->pol_agents) return TextFormat("P%u", sl->pol_agents[agent].policy_idx);
    return WBOT_KIND_NAME[sl->bots[agent].kind];
}

static const char* admin_agent_action_str(const PlayState* ps, uint32_t agent) {
    const WorldAgent* a = &ps->w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE) return "dying";
    const PlayWorldSlot* sl = &ps->worlds[ps->cur_world];
    if (sl->bots && sl->bots[agent].doing && sl->bots[agent].doing[0]) return sl->bots[agent].doing;
    if (sl->pol_agents) {
        const WorldPolicyAgent* pa = &sl->pol_agents[agent];
        const char* act = "idle";
        if (a->modal != WORLD_MODAL_NONE) {
            static const char* const MODS[] = {"none", "bank", "shop", "ge", "trade", "dialog", "make", "build", "slayer", "lock", "Death's Office", "Grave"};
            act = world_death_intro_active(a) ? (a->cold->death_intro == WORLD_DEATH_INTRO_LEAVE ? "leave Office" : "first loss") : MODS[a->modal];
        } else if (pa->last_actions[WHEAD_SPELL] > 0) act = "spell";
        else if (pa->last_actions[WHEAD_EAT] > 0) act = "eat";
        else if (pa->last_actions[WHEAD_DRINK] > 0) act = "drink";
        else if (pa->last_actions[WHEAD_EQUIP] > 0) act = "equip";
        else if (pa->last_actions[WHEAD_INV] > 0) act = "inv";
        else if (pa->last_actions[WHEAD_PRIMARY] > 0) {
            int p = pa->last_actions[WHEAD_PRIMARY];
            if (p < WACT_FAR) act = "walk";
            else if (p < WACT_NPC) act = "far";
            else if (p < WACT_PLAYER) act = "npc";
            else if (p < WACT_LOC) act = "player";
            else if (p < WACT_OBJ) act = "loc";
            else if (p < WACT_GRAVE) act = "obj";
            else act = "grave";
        } else if (a->route_i < a->route_n) act = "walking";
        return TextFormat("V=%.1f %s", pa->last_value, act);
    }
    return a->route_i < a->route_n ? "walking" : "idle";
}

static void admin_fmt_wealth(const PlayState* ps, uint32_t agent, char* out, size_t cap) {
    uint64_t gp = ps->worlds[ps->cur_world].life[agent].marks.wealth;
    if (gp >= 10000000ull) snprintf(out, cap, "%lluM", (unsigned long long)(gp / 1000000ull));
    else if (gp >= 100000ull) snprintf(out, cap, "%lluk", (unsigned long long)(gp / 1000ull));
    else if (gp >= 1000ull) snprintf(out, cap, "%.1fk", (double)gp / 1000.0);
    else snprintf(out, cap, "%llu", (unsigned long long)gp);
}

static void admin_cycle_agent(PlayState* ps, int direction) {
    uint32_t count = ps->w->agent_count;
    admin_select_agent(ps, (ps->inspected_agent + count + direction) % count, 1);
}
static void admin_jump_camera(PlayState* ps, float wx, float wy, int plane, int detach_free);
static void admin_switch_world(PlayState* ps, int world_idx);
static void admin_set_speed(PlayState* ps, int new_idx);

/* Draws & handles the top Admin control bar. Returns 1 if mouse click was consumed. */
static int admin_draw_top_bar(PlayState* ps, int mx, int my, int lclick) {
    const OsrsFont* f11 = &ps->scene->ui.fonts[OSRS_FONT_P11];
    int bar_w = (int)play_minimap_rect().x - 62;
    if (bar_w < 680) bar_w = 680;
    int over_bar = mx >= 0 && mx < bar_w && my >= 0 && my < ADMIN_BAR_H;

    DrawRectangle(0, 0, bar_w, ADMIN_BAR_H, (Color){22, 19, 14, 224});
    DrawLine(0, ADMIN_BAR_H - 1, bar_w, ADMIN_BAR_H - 1, (Color){122, 106, 76, 235});

    int x = 6;
    const int y = 4, h = 22;
    int consumed = 0;

    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 50, (float)h}, ps->admin_panel ? "Panel-" : "Panel+", ps->admin_panel, mx, my, lclick,
                  (Color){84, 68, 36, 245})) {
        ps->admin_panel = !ps->admin_panel;
        consumed = 1;
    }
    x += 54;

    /* World switcher pills (W301..W30N). */
    int max_pills = ps->world_count < 6 ? ps->world_count : 6;
    for (int wi = 0; wi < max_pills; wi++) {
        char lbl[16];
        snprintf(lbl, sizeof(lbl), "W%d", 301 + wi);
        if (admin_btn(f11, (Rectangle){(float)x, (float)y, 38, (float)h}, lbl, wi == ps->cur_world, mx, my, lclick, (Color){52, 86, 112, 245})) {
            admin_switch_world(ps, wi);
            consumed = 1;
        }
        x += 40;
    }
    if (ps->world_count > max_pills) {
        if (admin_btn(f11, (Rectangle){(float)x, (float)y, 24, (float)h}, ">", 0, mx, my, lclick, (Color){52, 86, 112, 245})) {
            admin_switch_world(ps, (ps->cur_world + 1) % ps->world_count);
            consumed = 1;
        }
        x += 26;
    }
    x += 4;

    /* Pause / Step / Speed controls (default 1x = 600ms/tick). */
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 30, (float)h}, ps->paused ? ">" : "||", ps->paused, mx, my, lclick, (Color){132, 54, 42, 245})) {
        ps->paused = !ps->paused;
        consumed = 1;
    }
    x += 32;
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 30, (float)h}, ">|", 0, mx, my, lclick, (Color){84, 68, 36, 245})) {
        ps->paused = 1;
        ps->step_once = 1;
        consumed = 1;
    }
    x += 34;

    for (int s = 0; s < PLAY_SPEED_COUNT; s++) {
        int bw = (s < 2 || s == PLAY_SPEED_COUNT - 1) ? 34 : 26;
        if (admin_btn(f11, (Rectangle){(float)x, (float)y, (float)bw, (float)h}, PLAY_SPEEDS[s].label, s == ps->speed_idx, mx, my, lclick,
                      s == PLAY_SPEED_COUNT - 1 ? (Color){138, 72, 28, 245} : (Color){54, 92, 52, 245})) {
            admin_set_speed(ps, s);
            consumed = 1;
        }
        x += bw + 2;
    }
    x += 2;

    /* Fast-forward jump buttons (+1k / +10k ticks) and Server Reset (tick 0). */
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 32, (float)h}, "+1k", ps->pending_ff_ticks > 0, mx, my, lclick, (Color){120, 82, 26, 245})) {
        ps->pending_ff_ticks += 1000u;
        consumed = 1;
    }
    x += 34;
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 36, (float)h}, "+10k", ps->pending_ff_ticks >= 1000u, mx, my, lclick, (Color){120, 82, 26, 245})) {
        ps->pending_ff_ticks += 10000u;
        consumed = 1;
    }
    x += 38;
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 30, (float)h}, "Rst", 0, mx, my, lclick, (Color){132, 54, 42, 245})) {
        play_reset_server(ps);
        consumed = 1;
    }
    x += 34;

    /* Camera Follow vs Free-Cam pill. */
    char cam_lbl[32];
    if (ps->cam_free) snprintf(cam_lbl, sizeof(cam_lbl), "Free(WASD)");
    else snprintf(cam_lbl, sizeof(cam_lbl), "Follow a%u", ps->inspected_agent);
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 76, (float)h}, cam_lbl, !ps->cam_free, mx, my, lclick, (Color){44, 88, 76, 245})) {
        if (ps->cam_free) admin_select_agent(ps, ps->inspected_agent, 1);
        else ps->cam_free = 1;
        consumed = 1;
    }
    x += 80;

    /* Plane P0..P3 switcher. */
    for (int p = 0; p < 4; p++) {
        char pl[8];
        snprintf(pl, sizeof(pl), "P%d", p);
        if (admin_btn(f11, (Rectangle){(float)x, (float)y, 22, (float)h}, pl, ps->cam.plane == p, mx, my, lclick, (Color){84, 68, 36, 245})) {
            admin_jump_camera(ps, ps->cam.tx, ps->cam.ty, p, 1);
            consumed = 1;
        }
        x += 24;
    }
    x += 4;

    /* 2D Map toggle & 3D Labels toggle. */
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 48, (float)h}, "Map(M)", ps->wmap.open, mx, my, lclick, (Color){112, 82, 34, 245})) {
        admin_toggle_map(ps);
        consumed = 1;
    }
    x += 52;
    if (admin_btn(f11, (Rectangle){(float)x, (float)y, 44, (float)h}, "Tags", ps->show_labels, mx, my, lclick, (Color){84, 68, 36, 245})) {
        ps->show_labels = !ps->show_labels;
        consumed = 1;
    }
    x += 50;

    /* Compact tick / server-life readout. */
    if (x + 86 < bar_w) {
        const char* clk = ps->cfg.life_ticks > 0
            ? TextFormat("t:%u/%u", ps->w->tick, ps->cfg.life_ticks)
            : TextFormat("t:%u %dfps", ps->w->tick, GetFPS());
        Color cc = (ps->cfg.life_ticks > 0 && ps->w->tick >= ps->cfg.life_ticks)
            ? (Color){255, 224, 96, 255} : (Color){206, 214, 178, 255};
        osrs_font_draw(f11, clk, x, 19, cc, OSRS_TEXT_SHADOWED);
    }
    return consumed || (over_bar && lclick);
}

/* Draws & handles the collapsible Left Agent Roster & Inspector panel. Returns 1 if mouse was over panel. */
static int admin_draw_roster(PlayState* ps, int mx, int my, int lclick, float wheel) {
    if (!ps->admin_panel) return 0;
    const OsrsFont* f11 = &ps->scene->ui.fonts[OSRS_FONT_P11];
    const OsrsFont* b12 = &ps->scene->ui.fonts[OSRS_FONT_B12];

    int px = 6, py = ADMIN_BAR_H + 6;
    int pw = ADMIN_PANEL_W;
    int ph = WORLD_SCENE_H - py - 12;
    if (ph < 220) ph = 220;
    int over = mx >= px && mx < px + pw && my >= py && my < py + ph;

    DrawRectangle(px, py, pw, ph, (Color){24, 20, 15, 224});
    DrawRectangleLines(px, py, pw, ph, (Color){126, 108, 76, 240});

    /* Header: World info + Prev/Next agent buttons. */
    DrawRectangle(px + 1, py + 1, pw - 2, 26, (Color){38, 32, 23, 240});
    osrs_font_draw(b12, TextFormat("World %d  (%u agents)", 301 + ps->cur_world, ps->w->agent_count), px + 8, py + 18,
                   (Color){255, 212, 92, 255}, OSRS_TEXT_SHADOWED);
    if (admin_btn(f11, (Rectangle){(float)(px + pw - 66), (float)(py + 4), 30, 18}, "Prev", 0, mx, my, lclick, (Color){84, 68, 36, 245})) {
        admin_cycle_agent(ps, -1);
    }
    if (admin_btn(f11, (Rectangle){(float)(px + pw - 34), (float)(py + 4), 30, 18}, "Next", 0, mx, my, lclick, (Color){84, 68, 36, 245})) {
        admin_cycle_agent(ps, 1);
    }

    /* Scrollable agent list + shared Global GE status strip above the Inspector footer. */
    int card_h = 114;
    int ge_h = 18;
    int list_y = py + 30;
    int list_h = ph - 34 - card_h - ge_h;
    int row_h = 34;
    int max_vis = list_h / row_h;
    if (max_vis < 1) max_vis = 1;
    int max_scroll = (int)ps->w->agent_count - max_vis;
    if (max_scroll < 0) max_scroll = 0;
    if (over && wheel != 0.0f) {
        ps->roster_scroll -= (int)lroundf(wheel);
        if (ps->roster_scroll < 0) ps->roster_scroll = 0;
        if (ps->roster_scroll > max_scroll) ps->roster_scroll = max_scroll;
    }

    BeginScissorMode(px + 2, list_y, pw - 4, list_h);
    for (int idx = ps->roster_scroll; idx < (int)ps->w->agent_count; idx++) {
        int ry = list_y + (idx - ps->roster_scroll) * row_h;
        if (ry >= list_y + list_h) break;
        const WorldAgent* a = &ps->w->agents[idx];
        int sel = (uint32_t)idx == ps->inspected_agent;
        int hov = mx >= px + 4 && mx < px + pw - 4 && my >= ry && my < ry + row_h - 2 && my < list_y + list_h;
        Color bg = sel ? (Color){68, 56, 32, 240} : hov ? (Color){48, 42, 31, 230} : (Color){32, 27, 20, 215};
        Color brd = sel ? (Color){245, 206, 98, 255} : (Color){74, 65, 50, 200};
        DrawRectangle(px + 4, ry, pw - 8, row_h - 2, bg);
        DrawRectangleLines(px + 4, ry, pw - 8, row_h - 2, brd);

        int tot = world_total_level(&a->p);
        char gpbuf[16];
        admin_fmt_wealth(ps, (uint32_t)idx, gpbuf, sizeof(gpbuf));
        const char* controller = admin_agent_controller(ps, (uint32_t)idx);
        Color dot_col = sel ? YELLOW : (Color){90, 215, 255, 255};
        DrawCircle(px + 13, ry + 10, 4.0f, dot_col);
        osrs_font_draw(f11, TextFormat("a%d %s", idx, controller), px + 22, ry + 13, sel ? YELLOW : WHITE, OSRS_TEXT_SHADOWED);
        osrs_font_draw(f11, TextFormat("L%d Avail: %s gp", tot, gpbuf), px + pw - 112, ry + 13, (Color){196, 232, 160, 255}, OSRS_TEXT_SHADOWED);

        const char* doing = admin_agent_action_str(ps, (uint32_t)idx);
        osrs_font_draw(f11, TextFormat("HP:%d/%d (%d,%d,%d) %.16s", a->p.current[OSRS_SKILL_HITPOINTS], a->p.base[OSRS_SKILL_HITPOINTS],
                                       a->p.x, a->p.y, a->plane, doing),
                       px + 10, ry + 27, (Color){184, 176, 156, 255}, 0);
        if (hov && lclick) admin_select_agent(ps, (uint32_t)idx, 1);
    }
    EndScissorMode();

    int ge_y = py + ph - card_h - ge_h;
    DrawRectangle(px + 1, ge_y, pw - 2, ge_h, (Color){34, 29, 20, 238});
    DrawLine(px + 4, ge_y, px + pw - 4, ge_y, (Color){126, 108, 76, 220});
    osrs_font_draw(f11, TextFormat("Global GE: %u active player offers", wm_active_offer_count(ps->market)),
                   px + 8, ge_y + 12, (Color){255, 212, 92, 255}, OSRS_TEXT_SHADOWED);

    /* Bottom live Inspector Detail Card for ps->inspected_agent. */
    int cy = py + ph - card_h;
    DrawLine(px + 4, cy, px + pw - 4, cy, (Color){126, 108, 76, 220});
    const WorldAgent* ia = &ps->w->agents[ps->inspected_agent];
    char gpbuf[16];
    admin_fmt_wealth(ps, ps->inspected_agent, gpbuf, sizeof(gpbuf));
    uint32_t qp = osrs_quest_points(ia->quest);
    int tot = world_total_level(&ia->p);
    osrs_font_draw(b12, TextFormat("Inspecting a%u (%s)", ps->inspected_agent, admin_agent_controller(ps, ps->inspected_agent)),
                   px + 8, cy + 16, YELLOW, OSRS_TEXT_SHADOWED);
    osrs_font_draw(f11, TextFormat("Pos: (%d, %d, p%d)   Tot: %d   QP: %u", ia->p.x, ia->p.y, ia->plane, tot, qp),
                   px + 8, cy + 32, (Color){225, 220, 200, 255}, OSRS_TEXT_SHADOWED);
    osrs_font_draw(f11, TextFormat("HP:%d/%d  Pray:%d/%d  Run:%d%%  Avail: %s gp",
                                   ia->p.current[OSRS_SKILL_HITPOINTS], ia->p.base[OSRS_SKILL_HITPOINTS],
                                   ia->p.current[OSRS_SKILL_PRAYER], ia->p.base[OSRS_SKILL_PRAYER],
                                   ia->p.run_energy / OSRS_RUN_ENERGY_UNITS_PER_PERCENT, gpbuf),
                   px + 8, cy + 47, (Color){200, 225, 190, 255}, OSRS_TEXT_SHADOWED);
    osrs_font_draw(f11, TextFormat("Kills:%u  Deaths:%u  GE:%u  Trades:%u",
                                   ps->w->tally[ps->inspected_agent].kills, ps->w->tally[ps->inspected_agent].deaths,
                                   ps->w->tally[ps->inspected_agent].ge_offers, ps->w->tally[ps->inspected_agent].trades),
                   px + 8, cy + 62, (Color){185, 205, 225, 255}, OSRS_TEXT_SHADOWED);
    const char* doing = admin_agent_action_str(ps, ps->inspected_agent);
    osrs_font_draw(f11, TextFormat("Action: %.32s", doing), px + 8, cy + 77, (Color){240, 210, 140, 255}, OSRS_TEXT_SHADOWED);

    if (admin_btn(f11, (Rectangle){(float)(px + 8), (float)(cy + 86), 76, 20}, "Follow (F)", !ps->cam_free, mx, my, lclick, (Color){44, 88, 76, 245}))
        admin_select_agent(ps, ps->inspected_agent, 1);
    if (admin_btn(f11, (Rectangle){(float)(px + 88), (float)(cy + 86), 80, 20}, "Free Cam", ps->cam_free, mx, my, lclick, (Color){84, 68, 36, 245}))
        ps->cam_free = 1;
    if (admin_btn(f11, (Rectangle){(float)(px + 172), (float)(cy + 86), 82, 20}, "2D Map (M)", ps->wmap.open, mx, my, lclick, (Color){112, 82, 34, 245})) {
        admin_toggle_map(ps);
    }
    return over;
}

typedef struct {
    uint32_t id;
    float score;
    float wx, wy;
} AdminTagCand;

static int admin_tag_cand_cmp(const void* a, const void* b) {
    const AdminTagCand* ca = (const AdminTagCand*)a;
    const AdminTagCand* cb = (const AdminTagCand*)b;
    if (ca->score < cb->score) return -1;
    if (ca->score > cb->score) return 1;
    return ca->id < cb->id ? -1 : ca->id > cb->id ? 1 : 0;
}

static inline void admin_entity_interp_xy(const WorldViewEntity* e, float frac, float* out_x, float* out_y) {
    float tx = (float)osrs_world_tile_x(e->tile), ty = (float)osrs_world_tile_y(e->tile);
    float px = (float)osrs_world_tile_x(e->prev_tile), py = (float)osrs_world_tile_y(e->prev_tile);
    if (osrs_world_tile_plane(e->prev_tile) != osrs_world_tile_plane(e->tile) ||
        fabsf(tx - px) > 2.0f || fabsf(ty - py) > 2.0f) {
        px = tx;
        py = ty;
    }
    *out_x = px + (tx - px) * frac + 0.5f;
    *out_y = py + (ty - py) * frac + 0.5f;
}

static inline int admin_tag_was_visible(const PlayState* ps, uint32_t id) {
    for (int i = 0; i < ps->tag_vis_n; i++) {
        if (ps->tag_vis_ids[i] == id) return 1;
    }
    return 0;
}

/* Draws floating 3D tags above players on the camera plane within 32 tiles using the same sub-tick frac
   interpolation as 3D models, with visibility hysteresis and deterministic ID tie-breaking to eliminate
   overlap blinking. */
static int admin_draw_3d_labels(PlayState* ps, Camera3D cam, int mx, int my, int lclick, float frac) {
    if (!ps->show_labels) { ps->tag_vis_n = 0; return -1; }
    const OsrsFont* f11 = &ps->scene->ui.fonts[OSRS_FONT_P11];
    enum { TAG_CAND_CAP = 64 };
    int picked = -1;
    Rectangle placed[PLAY_TAG_MAX_OTHER + 1];
    int placed_n = 0;
    int cam_ix = (int)floorf(ps->cam.tx);
    int cam_iy = (int)floorf(ps->cam.ty);
    int cam_plane = ps->cam.plane;

    AdminTagCand selected;
    int has_selected = 0;
    AdminTagCand cands[TAG_CAND_CAP];
    int cand_n = 0;
    int worst_i = 0;
    float worst_score = -1e30f;

    for (int i = 0; i < ps->scene->view_count; i++) {
        const WorldViewEntity* e = &ps->scene->view[i];
        if (e->kind != WORLD_VIEW_PLAYER || e->id >= ps->w->agent_count) continue;
        int ex = (int)osrs_world_tile_x(e->tile);
        int ey = (int)osrs_world_tile_y(e->tile);
        int ep = (int)osrs_world_tile_plane(e->tile);
        if (ep != cam_plane) continue;
        int adx = abs(ex - cam_ix), ady = abs(ey - cam_iy);
        if ((adx > ady ? adx : ady) > 32) continue;
        float wx, wy;
        admin_entity_interp_xy(e, frac, &wx, &wy);
        if (e->id == ps->inspected_agent) {
            selected = (AdminTagCand){e->id, 0, wx, wy};
            has_selected = 1;
            continue;
        }
        float dx = wx - ps->cam.tx;
        float dy = wy - ps->cam.ty;
        float d2 = dx * dx + dy * dy;
        /* Hysteresis bonus for tags drawn last frame prevents nearby peers from alternating on overlap. */
        float score = d2 - (admin_tag_was_visible(ps, e->id) ? 9.0f : 0.0f);
        if (cand_n < TAG_CAND_CAP) {
            cands[cand_n] = (AdminTagCand){e->id, score, wx, wy};
            if (score > worst_score) { worst_score = score; worst_i = cand_n; }
            cand_n++;
        } else if (score < worst_score) {
            cands[worst_i] = (AdminTagCand){e->id, score, wx, wy};
            worst_score = cands[0].score;
            worst_i = 0;
            for (int k = 1; k < TAG_CAND_CAP; k++) {
                if (cands[k].score > worst_score) { worst_score = cands[k].score; worst_i = k; }
            }
        }
    }

    if (cand_n > 1) qsort(cands, (size_t)cand_n, sizeof(AdminTagCand), admin_tag_cand_cmp);

    /* Scoring has consumed last frame's IDs. Record this frame in placement order. */
    int other_drawn = 0;
    for (int step = -has_selected; step < cand_n && other_drawn < PLAY_TAG_MAX_OTHER; step++) {
        int is_sel = step < 0;
        const AdminTagCand* tag = is_sel ? &selected : &cands[step];
        float wx = tag->wx, wy = tag->wy;
        const WorldAgent* a = &ps->w->agents[tag->id];
        const WorldRegionBake* b = world_stream_region(&ps->scene->stream, (int)floorf(wx), (int)floorf(wy));
        if (!b) continue;
        float gh = world_bake_ground(b, wx, wy, cam_plane);
        Vector2 sp;
        if (!world_project_screen((Vector3){wx, gh + 2.25f, -wy}, cam, &sp)) continue;
        const char* txt = TextFormat("a%u %s L%d", tag->id, admin_agent_controller(ps, tag->id), world_total_level(&a->p));
        int tw = osrs_font_width(f11, txt);
        Rectangle r = {floorf(sp.x - tw * 0.5f) - 4.0f, floorf(sp.y) - 12.0f, (float)(tw + 8), 16.0f};
        Rectangle pad_r = {r.x - 2.0f, r.y - 2.0f, r.width + 4.0f, r.height + 4.0f};
        if (!is_sel) {
            int overlap = 0;
            for (int p = 0; p < placed_n; p++) {
                if (CheckCollisionRecs(pad_r, placed[p])) { overlap = 1; break; }
            }
            if (overlap) continue;
            other_drawn++;
        }
        ps->tag_vis_ids[placed_n] = tag->id;
        placed[placed_n++] = pad_r;
        DrawRectangleRec(r, is_sel ? (Color){44, 34, 14, 215} : (Color){16, 16, 18, 175});
        if (is_sel) DrawRectangleLinesEx(r, 1.0f, (Color){245, 206, 98, 235});
        osrs_font_draw_centered(f11, txt, (int)floorf(sp.x), (int)floorf(sp.y), is_sel ? YELLOW : (Color){190, 235, 255, 255}, OSRS_TEXT_SHADOWED);
        if (lclick && mx >= r.x && mx < r.x + r.width && my >= r.y && my < r.y + r.height) picked = (int)tag->id;
    }
    ps->tag_vis_n = placed_n;
    return picked;
}

/* Draws & handles the full interactive 2D Gielinor World Map overlay (M). Returns 1 while open (consumes all input). */
static int admin_draw_world_map(PlayState* ps, int mx, int my, int lclick, int rclick, float wheel) {
    WorldMapOverlay* m = &ps->wmap;
    if (!m->open) return 0;

    const OsrsFont* f11 = &ps->scene->ui.fonts[OSRS_FONT_P11];
    const OsrsFont* b12 = &ps->scene->ui.fonts[OSRS_FONT_B12];

    int pad = 28;
    int ox = pad, oy = ADMIN_BAR_H + 10;
    int ow = WORLD_SCENE_W - pad * 2;
    int oh = WORLD_SCENE_H - oy - 24;
    int hdr_h = 30;
    Rectangle vp = {(float)(ox + 4), (float)(oy + hdr_h), (float)(ow - 8), (float)(oh - hdr_h - 26)};

    DrawRectangle(0, 0, WORLD_SCENE_W, WORLD_SCENE_H, (Color){0, 0, 0, 145});
    DrawRectangle(ox, oy, ow, oh, (Color){26, 22, 16, 248});
    DrawRectangleLines(ox, oy, ow, oh, (Color){185, 158, 98, 255});
    DrawRectangle(ox + 1, oy + 1, ow - 2, hdr_h - 2, (Color){40, 34, 24, 255});

    osrs_font_draw(b12, TextFormat("Gielinor 2D World Map - World %d (%s)  |  Click anywhere to jump, click dot to follow",
                                   301 + ps->cur_world, m->underground ? "Underground" : "Surface"),
                   ox + 10, oy + 20, (Color){255, 220, 108, 255}, OSRS_TEXT_SHADOWED);

    int bx = ox + ow - 328;
    if (admin_btn(f11, (Rectangle){(float)bx, (float)(oy + 4), 72, 22}, "Surface", !m->underground, mx, my, lclick, (Color){54, 92, 52, 245})) {
        m->underground = 0;
        m->cx = 3165.0f, m->cy = 3380.0f;
        lclick = 0;
    }
    bx += 76;
    if (admin_btn(f11, (Rectangle){(float)bx, (float)(oy + 4), 86, 22}, "Underground", m->underground, mx, my, lclick, (Color){82, 58, 108, 245})) {
        m->underground = 1;
        m->cx = 3100.0f, m->cy = 9800.0f;
        lclick = 0;
    }
    bx += 90;
    if (admin_btn(f11, (Rectangle){(float)bx, (float)(oy + 4), 60, 22}, "Fit All", 0, mx, my, lclick, (Color){84, 68, 36, 245})) {
        WorldMapLayer* fl = wmap_ensure_layer(m, ps->scene, ps->s);
        m->cx = (float)(fl->rx0 + fl->rx1 + 1) * 32.0f;
        m->cy = (float)(fl->ry0 + fl->ry1 + 1) * 32.0f;
        m->zoom = 1.0f;
        lclick = 0;
    }
    bx += 64;
    if (admin_btn(f11, (Rectangle){(float)bx, (float)(oy + 4), 46, 22}, "Cam", 0, mx, my, lclick, (Color){44, 88, 76, 245})) {
        m->underground = ps->cam.ty >= 6400.0f ? 1 : 0;
        m->cx = ps->cam.tx, m->cy = ps->cam.ty;
        if (m->zoom < 2.2f) m->zoom = 2.2f;
        lclick = 0;
    }
    bx += 50;
    if (admin_btn(f11, (Rectangle){(float)bx, (float)(oy + 4), 42, 22}, "Close", 0, mx, my, lclick, (Color){132, 54, 42, 245})) {
        m->open = 0;
        return 1;
    }

    if (rclick || IsKeyPressed(KEY_ESCAPE)) {
        m->open = 0;
        return 1;
    }

    WorldMapLayer* layer = wmap_ensure_layer(m, ps->scene, ps->s);
    float base_sx = vp.width / (float)layer->tex.width;
    float base_sy = vp.height / (float)layer->tex.height;
    float base_scale = base_sx < base_sy ? base_sx : base_sy;
    float px_per_tile = (base_scale * m->zoom) / (float)WMAP_STEP;

    int in_vp = mx >= vp.x && mx < vp.x + vp.width && my >= vp.y && my < vp.y + vp.height;
    float hover_wx = m->cx + ((float)mx - (vp.x + vp.width * 0.5f)) / px_per_tile;
    float hover_wy = m->cy - ((float)my - (vp.y + vp.height * 0.5f)) / px_per_tile;

    /* Zoom around cursor with mouse wheel. */
    if (in_vp && wheel != 0.0f) {
        float nz = m->zoom * (wheel > 0 ? 1.22f : 1.0f / 1.22f);
        if (nz < 0.85f) nz = 0.85f;
        if (nz > 14.0f) nz = 14.0f;
        float new_ppt = (base_scale * nz) / (float)WMAP_STEP;
        m->cx = hover_wx - ((float)mx - (vp.x + vp.width * 0.5f)) / new_ppt;
        m->cy = hover_wy + ((float)my - (vp.y + vp.height * 0.5f)) / new_ppt;
        m->zoom = nz;
        px_per_tile = new_ppt;
    }

    /* Pan map with middle/right drag or WASD/arrows. */
    if (in_vp && (IsMouseButtonPressed(MOUSE_BUTTON_MIDDLE) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT))) {
        m->dragging = 1;
        m->drag_prev = (Vector2){(float)mx, (float)my};
    }
    if (m->dragging) {
        if (IsMouseButtonDown(MOUSE_BUTTON_MIDDLE) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
            m->cx -= ((float)mx - m->drag_prev.x) / px_per_tile;
            m->cy += ((float)my - m->drag_prev.y) / px_per_tile;
            m->drag_prev = (Vector2){(float)mx, (float)my};
        } else {
            m->dragging = 0;
        }
    }
    float pan_tiles = 420.0f * GetFrameTime() / (px_per_tile > 0.01f ? px_per_tile : 0.01f);
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP)) m->cy += pan_tiles;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN)) m->cy -= pan_tiles;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) m->cx -= pan_tiles;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) m->cx += pan_tiles;

    float min_wx = (float)(layer->rx0 * WORLD_SQUARE), max_wx = (float)((layer->rx1 + 1) * WORLD_SQUARE);
    float min_wy = (float)(layer->ry0 * WORLD_SQUARE), max_wy = (float)((layer->ry1 + 1) * WORLD_SQUARE);
    if (m->cx < min_wx) m->cx = min_wx;
    if (m->cx > max_wx) m->cx = max_wx;
    if (m->cy < min_wy) m->cy = min_wy;
    if (m->cy > max_wy) m->cy = max_wy;

    /* Draw baked real-cache map texture inside viewport scissor. */
    BeginScissorMode((int)vp.x, (int)vp.y, (int)vp.width, (int)vp.height);
    DrawRectangleRec(vp, m->underground ? (Color){10, 12, 16, 255} : (Color){20, 38, 62, 255});

    float dst_x = vp.x + vp.width * 0.5f + (min_wx - m->cx) * px_per_tile;
    float dst_y = vp.y + vp.height * 0.5f - (max_wy - m->cy) * px_per_tile;
    float dst_w = (max_wx - min_wx) * px_per_tile;
    float dst_h = (max_wy - min_wy) * px_per_tile;
    DrawTexturePro(layer->tex, (Rectangle){0, 0, (float)layer->tex.width, (float)layer->tex.height}, (Rectangle){dst_x, dst_y, dst_w, dst_h},
                   (Vector2){0, 0}, 0.0f, WHITE);

    /* Landmark labels with crisp dark pill backdrop so text stays legible over white city walls. */
    for (size_t i = 0; i < sizeof(WMAP_LABELS) / sizeof(*WMAP_LABELS); i++) {
        if (WMAP_LABELS[i].underground != m->underground) continue;
        float sx = vp.x + vp.width * 0.5f + ((float)WMAP_LABELS[i].x - m->cx) * px_per_tile;
        float sy = vp.y + vp.height * 0.5f - ((float)WMAP_LABELS[i].y - m->cy) * px_per_tile;
        if (sx < vp.x - 60 || sx > vp.x + vp.width + 60 || sy < vp.y - 16 || sy > vp.y + vp.height + 16) continue;
        int tw = osrs_font_width(f11, WMAP_LABELS[i].name);
        DrawRectangle((int)sx - tw / 2 - 3, (int)sy - 10, tw + 6, 13, (Color){14, 12, 10, 168});
        osrs_font_draw_centered(f11, WMAP_LABELS[i].name, (int)sx, (int)sy, (Color){255, 244, 198, 245}, OSRS_TEXT_SHADOWED);
    }

    /* Current 3D camera viewport box. */
    if ((ps->cam.ty >= 6400.0f) == m->underground) {
        float cam_sx = vp.x + vp.width * 0.5f + (ps->cam.tx - m->cx) * px_per_tile;
        float cam_sy = vp.y + vp.height * 0.5f - (ps->cam.ty - m->cy) * px_per_tile;
        float box_r = (float)ps->scene->stream.draw_radius * px_per_tile;
        if (box_r < 8.0f) box_r = 8.0f;
        DrawRectangleLinesEx((Rectangle){cam_sx - box_r, cam_sy - box_r, box_r * 2.0f, box_r * 2.0f}, 1.5f, (Color){255, 255, 255, 190});
        DrawCircleLines((int)cam_sx, (int)cam_sy, 4.0f, WHITE);
    }

    /* All live agents in the active World as fast interactive dots (population heatmap when > 64 agents; tags only for <= 64, inspected, or hovered). */
    int hov_agent = -1;
    float best_d2 = 144.0f;
    uint32_t n_agents = ps->w->agent_count;
    int draw_all_tags = n_agents <= 64;
    float dot_rad = n_agents > 256 ? 2.5f : n_agents > 64 ? 3.2f : 4.2f;
    float vp_cx = vp.x + vp.width * 0.5f;
    float vp_cy = vp.y + vp.height * 0.5f;
    float x_min = vp.x - 10.0f, x_max = vp.x + vp.width + 10.0f;
    float y_min = vp.y - 10.0f, y_max = vp.y + vp.height + 10.0f;
    for (uint32_t i = 0; i < n_agents; i++) {
        const WorldAgent* a = &ps->w->agents[i];
        if (!a->placed || ((a->p.y >= 6400) != m->underground)) continue;
        float ax = vp_cx + ((float)a->p.x + 0.5f - m->cx) * px_per_tile;
        float ay = vp_cy - ((float)a->p.y + 0.5f - m->cy) * px_per_tile;
        if (ax < x_min || ax > x_max || ay < y_min || ay > y_max) continue;
        if (in_vp) {
            float dx = (float)mx - ax, dy = (float)my - ay;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; hov_agent = (int)i; }
        }
        if (i == ps->inspected_agent) continue;
        Color fill = (Color){56, 214, 255, 225};
        if (draw_all_tags) {
            DrawCircle((int)ax, (int)ay, dot_rad + 1.1f, (Color){12, 12, 12, 235});
            DrawCircle((int)ax, (int)ay, dot_rad, fill);
            osrs_font_draw(f11, TextFormat("a%u", i), (int)(ax + dot_rad + 3.0f), (int)(ay + 4.0f), WHITE, OSRS_TEXT_SHADOWED);
        } else {
            DrawCircle((int)ax, (int)ay, dot_rad, fill);
        }
    }
    if (ps->inspected_agent < n_agents) {
        const WorldAgent* sa = &ps->w->agents[ps->inspected_agent];
        if (sa->placed && ((sa->p.y >= 6400) == m->underground)) {
            float ax = vp_cx + ((float)sa->p.x + 0.5f - m->cx) * px_per_tile;
            float ay = vp_cy - ((float)sa->p.y + 0.5f - m->cy) * px_per_tile;
            if (ax >= x_min && ax <= x_max && ay >= y_min && ay <= y_max) {
                float rad = 6.0f;
                DrawCircleLines((int)ax, (int)ay, rad + 4.0f, (Color){255, 224, 96, 220});
                DrawCircle((int)ax, (int)ay, rad + 1.2f, (Color){12, 12, 12, 235});
                DrawCircle((int)ax, (int)ay, rad, (Color){255, 220, 48, 255});
                osrs_font_draw(f11, TextFormat("a%u", ps->inspected_agent), (int)(ax + rad + 3.0f), (int)(ay + 4.0f), YELLOW, OSRS_TEXT_SHADOWED);
            }
        }
    }
    if (!draw_all_tags && hov_agent >= 0 && (uint32_t)hov_agent != ps->inspected_agent) {
        const WorldAgent* ha = &ps->w->agents[hov_agent];
        float ax = vp_cx + ((float)ha->p.x + 0.5f - m->cx) * px_per_tile;
        float ay = vp_cy - ((float)ha->p.y + 0.5f - m->cy) * px_per_tile;
        DrawCircle((int)ax, (int)ay, dot_rad + 1.5f, WHITE);
        osrs_font_draw(f11, TextFormat("a%d", hov_agent), (int)(ax + 7.0f), (int)(ay + 4.0f), WHITE, OSRS_TEXT_SHADOWED);
    }

    EndScissorMode();
    DrawRectangleLinesEx(vp, 1.0f, (Color){130, 114, 82, 230});

    /* Footer coordinates & hover tooltip. */
    int fy = oy + oh - 7;
    if (hov_agent >= 0) {
        const WorldAgent* ha = &ps->w->agents[hov_agent];
        char gpbuf[16];
        admin_fmt_wealth(ps, (uint32_t)hov_agent, gpbuf, sizeof(gpbuf));
        osrs_font_draw(f11, TextFormat("Click to follow a%d (%s) - Total %d  HP %d/%d  Available wealth: %s gp  at (%d, %d, p%d)",
                                       hov_agent, admin_agent_controller(ps, (uint32_t)hov_agent), world_total_level(&ha->p),
                                       ha->p.current[OSRS_SKILL_HITPOINTS], ha->p.base[OSRS_SKILL_HITPOINTS], gpbuf, ha->p.x, ha->p.y, ha->plane),
                       ox + 10, fy, YELLOW, OSRS_TEXT_SHADOWED);
    } else if (in_vp) {
        osrs_font_draw(f11, TextFormat("Tile (%d, %d, p0)   Zoom %.1fx   |   Left-click: jump camera   Right/Middle-drag: pan   Wheel: zoom",
                                       (int)floorf(hover_wx), (int)floorf(hover_wy), m->zoom),
                       ox + 10, fy, (Color){215, 212, 196, 255}, OSRS_TEXT_SHADOWED);
    }

    /* Click-to-follow agent OR click-anywhere-to-jump 3D camera! */
    if (in_vp && lclick) {
        if (hov_agent >= 0) {
            admin_select_agent(ps, (uint32_t)hov_agent, 1);
            if (!IsKeyDown(KEY_LEFT_SHIFT) && !IsKeyDown(KEY_RIGHT_SHIFT)) m->open = 0;
        } else {
            int tx = (int)floorf(hover_wx), ty = (int)floorf(hover_wy);
            if (tx < (int)min_wx) tx = (int)min_wx;
            if (tx >= (int)max_wx) tx = (int)max_wx - 1;
            if (ty < (int)min_wy) ty = (int)min_wy;
            if (ty >= (int)max_wy) ty = (int)max_wy - 1;
            admin_jump_camera(ps, (float)tx + 0.5f, (float)ty + 0.5f, 0, 1);
            if (!IsKeyDown(KEY_LEFT_SHIFT) && !IsKeyDown(KEY_RIGHT_SHIFT)) m->open = 0;
        }
    }
    return 1;
}

#endif
