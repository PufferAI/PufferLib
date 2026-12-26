#ifndef OSRS_WORLD_GE_FIXTURE_H
#define OSRS_WORLD_GE_FIXTURE_H

#include "ocean/osrs/tests/world_env_fixture.h"

/** Fund the last player's standing order. Confirmation takes the escrow; only the market can fill it. */
static void seed_ge_offer(Env* env, uint16_t slot, WmSide side, uint16_t obj, uint32_t qty, uint32_t price) {
    World* w = env->world;
    WorldEcon* e = &env->econ;
    if (env->num_agents < 2) world_abort("GE fixture: missing counterparty");
    uint32_t peer = (uint32_t)env->num_agents - 1;
    const WmSlot* order = wm_slot(&e->ge, peer, slot);
    if (order->state != WM_SLOT_EMPTY) world_abort("GE fixture: counterparty slot occupied");
    OsrsObjInventory* inv = &w->agents[peer].inv;
    if (side == WM_BUY) {
        if (!we_inv_add_cash(inv, wm_buy_escrow(price, qty))) world_abort("GE fixture: buyer cannot hold coins");
        we_ge_op(e, w, peer, &(WeButton){WE_GE_OPEN_BUY, slot, 0});
        we_ge_op(e, w, peer, &(WeButton){WE_GE_SEARCH, 0, obj});
    } else {
        uint16_t stock = obj;
        if (!osrs_obj_has(obj, OSRS_OBJ_STACKABLE) && qty > (uint32_t)osrs_obj_inv_free_slots(inv)) stock = osrs_obj_cert_link(obj);
        if (stock == OSRS_OBJ_NONE || !osrs_obj_inv_add(inv, stock, qty)) world_abort("GE fixture: seller cannot hold items");
        uint16_t i = 0;
        while (i < OSRS_INVENTORY_SIZE && inv->obj[i] != stock) i++;
        we_ge_op(e, w, peer, &(WeButton){WE_GE_OPEN_SELL, i, 0});
    }
    we_ge_op(e, w, peer, &(WeButton){WE_GE_QTY, 0, qty});
    we_ge_op(e, w, peer, &(WeButton){WE_GE_PRICE, 0, price});
    we_ge_op(e, w, peer, &(WeButton){WE_GE_CONFIRM, 0, 0});
    if (order->state != (side == WM_BUY ? WM_SLOT_BUY : WM_SLOT_SELL) || order->item != wm_item_of_obj(obj) || order->qty != qty || order->price != price)
        world_abort("GE fixture: counterparty offer did not open");
}

#endif
