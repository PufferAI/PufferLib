#ifndef WORLD_RENDER_IFACE_H
#define WORLD_RENDER_IFACE_H

#include "world_render_ui.h"

/* Binders: one per interface, a port of the cs2 that builds its dynamic children, from the state the sim owns. Group and
   component ids and every coordinate come from osrs-dumps interface/<name>.if3 and the named cs2 procs. */

enum {
    WORLD_IFACE_BANKMAIN = 12,
    WORLD_IFACE_GE_OFFERS = 465,
    WORLD_IFACE_CHAT_LEFT = 231,
    WORLD_IFACE_CHAT_RIGHT = 217,
    WORLD_IFACE_CHATMENU = 219,
    WORLD_IFACE_SHOPMAIN = 300,
    WORLD_IFACE_SKILLMULTI = 270,
    WORLD_IFACE_QUESTLIST = 399,
    WORLD_BANK_COLUMNS = 8,
};

typedef struct {
    const uint16_t* obj;
    const uint32_t* qty;
    int count, capacity;
} WorldUiBank;

/* bankmain_init + bankmain_build with tabs off: steelborder frame, title, slot counts, 8 columns at x = 51 + col * (36 + gap),
   gap = (width - 51 - 35 - 8 * 36) / 7, rows 36 apart from y = 2 (script509). The scrollbar is not built. */
static inline WorldUiTree* world_iface_bank(WorldUi* ui, const WorldUiBank* b) {
    WorldUiTree* t = world_ui_tree(ui, WORLD_IFACE_BANKMAIN);
    world_ui_steelborder(ui, t, 2, "");
    world_ui_set_text(t, 3, "The Bank of Gielinor");
    world_ui_com(t, 5)->text = world_ui_strf(t, "%d", b->count);
    world_ui_com(t, 8)->text = world_ui_strf(t, "%d", b->capacity);
    world_ui_hide(t, 10, 1);
    OsrsUiComponent* items = world_ui_com(t, 12);
    items->width = 460, items->height = 39, items->width_mode = WORLD_UI_SIZE_ABS, items->height_mode = WORLD_UI_SIZE_MINUS;
    int gap = (460 - 51 - 35 - WORLD_BANK_COLUMNS * 36) / (WORLD_BANK_COLUMNS - 1);
    for (int i = 0; i < b->count; i++) {
        WorldUiNode* n = world_ui_item(t, 12, b->obj[i], b->qty[i], 51 + i % WORLD_BANK_COLUMNS * (36 + gap), 2 + i / WORLD_BANK_COLUMNS * 36);
        n->c.shadow_color = 0x333333;
    }
    return t;
}

typedef enum { WORLD_GE_BUY, WORLD_GE_SELL } WorldGeSide;

typedef struct {
    WorldGeSide side;
    uint16_t obj;
    const char* name;
    uint32_t qty;
    uint64_t price, guide, fee;
} WorldUiGeOffer;

static const char* world_ui_spaced(WorldUiTree* t, uint64_t v) {
    char digits[32], out[48];
    int n = snprintf(digits, sizeof(digits), "%llu", (unsigned long long)v), k = 0;
    for (int i = 0; i < n; i++) {
        if (i && (n - i) % 3 == 0) out[k++] = ',';
        out[k++] = digits[i];
    }
    out[k] = 0;
    return world_ui_strf(t, "%s", out);
}

static void world_ui_ge_button(WorldUi* ui, WorldUiTree* t, int x, int y, const char* label) {
    world_ui_graphic(ui, t, 26, "ge_icons,4", x, y, 0, 0, 35, 35, 0, 0, 0);
    if (label[0]) world_ui_text(t, 26, label, x, y, 35, 35, WORLD_UI_FONT_P11, 0xff981f, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
}

static void world_ui_ge_textbox(WorldUi* ui, WorldUiTree* t, int x, int y, int w) {
    world_ui_graphic(ui, t, 26, "ge_textbackdrop,1", x + 4, y, 0, 0, w - 8, 20, 0, 0, 1);
    world_ui_graphic(ui, t, 26, "ge_textbackdrop,0", x, y, 0, 0, 4, 20, 0, 0, 0);
    world_ui_graphic(ui, t, 26, "ge_textbackdrop,2", x + w - 4, y, 0, 0, 4, 20, 0, 0, 0);
}

static void world_ui_ge_box(WorldUiTree* t, int x, int y, int w, int h) {
    world_ui_rect(t, 26, x + 1, y + 1, w, h, 0x5a5245, 0, 0);
    world_ui_rect(t, 26, x, y, w, h, 0x383023, 0, 0);
}

/* ge_offers_init + ge_offers_setup_init/initboxes + ge_offers_setup_draw, desktop layout (setup width 472, inset 3). */
static inline WorldUiTree* world_iface_ge_setup(WorldUi* ui, const WorldUiGeOffer* o) {
    WorldUiTree* t = world_ui_tree(ui, WORLD_IFACE_GE_OFFERS);
    world_ui_steelborder(ui, t, 2, "Grand Exchange");
    world_ui_hide(t, 5, 1);
    world_ui_hide(t, 26, 0);
    const int in = 3, w = 472 - 2 * in, left = 212, right = w - left;
    world_ui_ge_box(t, in, 0, 150, 91);
    world_ui_ge_box(t, in, 25, 150, 66);
    world_ui_text(t, 26, o->side == WORLD_GE_BUY ? "Buy offer" : "Sell offer", in, 2, 150, 23, WORLD_UI_FONT_B12, 0xff981f, OSRS_TEXT_ALIGN_CENTER,
                  OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_graphic(ui, t, 26, "ge_itembackdrop,0", in + 55, 31, 0, 0, 40, 36, 0, 0, 0);
    WorldUiNode* icon = world_ui_item(t, 26, o->obj, 1, in + (150 - 36) / 2, 33);
    icon->c.shadow_color = 0x333333;
    world_ui_ge_box(t, in + 149, 0, w - 149, 91);
    world_ui_text(t, 26, o->name, in + 149 + 10, 2, w - 149 - 20, 23, WORLD_UI_FONT_B12, 0xff981f, OSRS_TEXT_ALIGN_START, OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_ge_box(t, in, 93, left + 1, 76);
    world_ui_text(t, 26, "Quantity:", in, 95, left + 1, 23, WORLD_UI_FONT_B12, 0xff981f, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_ge_textbox(ui, t, in + 30, 118, left + 1 - 60);
    world_ui_text(t, 26, world_ui_spaced(t, o->qty), in, 118, left + 1, 20, WORLD_UI_FONT_P11, 0xffb83f, OSRS_TEXT_ALIGN_CENTER,
                  OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_ge_box(t, in + left, 93, right, 76);
    world_ui_text(t, 26, "Price per item:", in + left, 95, right, 23, WORLD_UI_FONT_B12, 0xff981f, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_ge_textbox(ui, t, in + left + 30, 118, right - 60);
    world_ui_text(t, 26, world_ui_strf(t, "%s coins", world_ui_spaced(t, o->price)), in + left, 118, right, 20, WORLD_UI_FONT_P11, 0xffb83f,
                  OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_ge_textbox(ui, t, 30, 172, 472 - 60);
    const char* total = o->side == WORLD_GE_SELL
        ? world_ui_strf(t, "%s coins <col=9f9f9f>(%s - %s)</col>", world_ui_spaced(t, o->price * o->qty - o->fee), world_ui_spaced(t, o->price * o->qty),
                        world_ui_spaced(t, o->fee))
        : world_ui_strf(t, "%s coins", world_ui_spaced(t, o->price * o->qty));
    world_ui_text(t, 26, total, 0, 172, 472, 20, WORLD_UI_FONT_B12, 0xffffff, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
    world_ui_graphic(ui, t, 26, "ge_smallicons,4", in + 5, 119, 0, 0, 20, 18, 0, 0, 0);
    world_ui_graphic(ui, t, 26, "ge_smallicons,5", in + left - 25, 119, 0, 0, 20, 18, 0, 0, 0);
    world_ui_graphic(ui, t, 26, "ge_smallicons,4", in + left + 5, 119, 0, 0, 20, 18, 0, 0, 0);
    world_ui_graphic(ui, t, 26, "ge_smallicons,5", in + w - 25, 119, 0, 0, 20, 18, 0, 0, 0);
    static const char* const qty_labels[5] = {"+1", "+10", "+100", "+1K", "..."};
    for (int k = 0; k < 5; k++) world_ui_ge_button(ui, t, in + 7 + 41 * k, 136, qty_labels[k]);
    static const char* const price_labels[6] = {"-5%", "", "...", "+5%", "-X%", "+X%"};
    static const int price_dx[6] = {41, 82, 123, 164, 0, 205};
    for (int k = 0; k < 6; k++) world_ui_ge_button(ui, t, in + left + 7 + price_dx[k], 136, price_labels[k]);
    world_ui_graphic(ui, t, 26, "ge_smallicons,0", in + left + 7 + 82 + 7, 136 + 8, 0, 0, 20, 18, 0, 0, 0);
    world_ui_com(t, 28)->text = world_ui_strf(t, "Guide price:<br>%s coins", world_ui_spaced(t, o->guide));
    world_ui_text(t, 30, "<col=ffffff>Confirm</col>", 0, 0, 152, 40, WORLD_UI_FONT_B12, 0xff981f, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 1);
    return t;
}

/* chat_left / chat_right page: speaker name, text, "Click here to continue" (chatbox_keyinput_init). The chathead model is not drawn. */
static inline WorldUiTree* world_iface_chat_page(WorldUi* ui, int npc_side, const char* name, const char* text) {
    WorldUiTree* t = world_ui_tree(ui, npc_side ? WORLD_IFACE_CHAT_LEFT : WORLD_IFACE_CHAT_RIGHT);
    world_ui_set_text(t, 4, name);
    world_ui_set_text(t, 5, "Click here to continue");
    world_ui_set_text(t, 6, text);
    return t;
}

/* chatbox_multi_init: "Select an Option" and 2..5 options at the desktop offsets. */
static inline WorldUiTree* world_iface_chatmenu(WorldUi* ui, const char* const* options, int n) {
    static const int y2[2] = {40, 72}, y3[3] = {34, 58, 82}, y4[4] = {27, 47, 67, 87}, y5[5] = {28, 44, 60, 76, 92};
    static const int* const ys[6] = {NULL, NULL, y2, y3, y4, y5};
    static const int hs[6] = {0, 0, 24, 20, 20, 16};
    static const int title_y[6] = {0, 0, 10, 10, 10, 10};
    assert(n >= 2 && n <= 5);
    WorldUiTree* t = world_ui_tree(ui, WORLD_IFACE_CHATMENU);
    world_ui_text(t, 1, "Select an Option", 0, title_y[n], 479, 20, WORLD_UI_FONT_Q8, 0x800000, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 0);
    for (int k = 0; k < n; k++)
        world_ui_text(t, 1, options[k], 0, ys[n][k], 479, hs[n], WORLD_UI_FONT_Q8, 0x000000, OSRS_TEXT_ALIGN_CENTER, OSRS_TEXT_ALIGN_CENTER, 0);
    return t;
}

#endif
