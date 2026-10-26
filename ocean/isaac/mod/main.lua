-- PufferLib bridge for The Binding of Isaac: Afterbirth+ (needs --luadebug for sockets).
-- Connects to a controller on 127.0.0.1:$PUFFER_PORT (default 47100) and runs the game
-- in lockstep with it: at every sync point the mod sends one message and blocks until
-- the controller answers with commands ending in ".". The game thread is parked
-- inside Lua meanwhile, so the controller may also read the process memory.
--
-- Sync points: "F gameframe isaacframe" after every game update (MC_POST_UPDATE), and
-- when enabled ("sync" command bits) "P isaacframe" after every player update (60 Hz,
-- bit 1), "B initseed type variant" before and "A initseed" after every NPC update (bit 2),
-- and "U initseed type" after every tear (bit 4), projectile (bit 8), effect (bit 16),
-- pickup (bit 32), familiar (bit 64), bomb (bit 128), laser (bit 256) or knife
-- (bit 512) update, "I initseed variant" after every effect's Init (bit 1024), and
-- "R isaacframe" after every render (MC_POST_RENDER, bit 2048; render draws from the MT
-- too). Bracketing every update this way gives each one's exact before/after state,
-- global MT included.
-- Commands: "held MASK" (ButtonAction bits 0..11 held from the next input read),
-- "exec CMD" (console), "lua CODE" (runs CODE, answers "R ok result" when it returns a
-- value), "sync BITS", "." ends the reply.
local mod = RegisterMod("puffer", 1)
local ok, socket = pcall(require, "socket")
local port = tonumber(os.getenv and os.getenv("PUFFER_PORT") or "") or 47100
local conn = nil
local held = 0
local pressed_at = {}
local sync_bits = 0

local function connect()
    if not ok or conn then return end
    local c = socket.tcp()
    c:settimeout(0.05)
    if c:connect("127.0.0.1", port) then
        c:setoption("tcp-nodelay", true)
        c:settimeout(60)
        conn = c
        Isaac.DebugString("puffer: connected to " .. port)
    else
        c:close()
    end
end
connect()

local function set_held(mask)
    local frame = Isaac.GetFrameCount() + 1
    for a = 0, 11 do
        local bit = 1 << a
        if mask & bit ~= 0 and held & bit == 0 then
            pressed_at[a] = frame
        end
    end
    held = mask
end

local function exchange(msg)
    if not conn then return end
    if not conn:send(msg .. "\n.\n") then conn = nil return end
    while true do
        local l = conn:receive("*l")
        if not l then
            conn = nil
            held = 0
            return
        end
        if l == "." then return end
        local cmd, arg = l:match("^(%S+)%s?(.*)$")
        if cmd == "held" then
            set_held(tonumber(arg))
        elseif cmd == "exec" then
            Isaac.ExecuteCommand(arg)
        elseif cmd == "sync" then
            sync_bits = tonumber(arg)
        elseif cmd == "lua" then
            local f, err = load(arg)
            local okf, res = false, err
            if f then okf, res = pcall(f) end
            if res ~= nil then
                conn:send("R " .. tostring(okf) .. " " .. tostring(res):gsub("\n", "\\n") .. "\n")
            end
        end
    end
end

mod:AddCallback(ModCallbacks.MC_POST_UPDATE, function()
    exchange("F " .. Game():GetFrameCount() .. " " .. Isaac.GetFrameCount())
end)
mod:AddCallback(ModCallbacks.MC_POST_RENDER, function()
    if not conn and Isaac.GetFrameCount() % 60 == 0 then connect() end
    if sync_bits & 2048 ~= 0 then exchange("R " .. Isaac.GetFrameCount()) end
end)
mod:AddCallback(ModCallbacks.MC_POST_PLAYER_UPDATE, function(_, p)
    if sync_bits & 1 ~= 0 then exchange("P " .. Isaac.GetFrameCount()) end
end)
mod:AddCallback(ModCallbacks.MC_PRE_NPC_UPDATE, function(_, n)
    if sync_bits & 2 ~= 0 then exchange("B " .. n.InitSeed .. " " .. n.Type .. " " .. n.Variant) end
end)
mod:AddCallback(ModCallbacks.MC_NPC_UPDATE, function(_, n)
    if sync_bits & 2 ~= 0 then exchange("A " .. n.InitSeed) end
end)
local function on_update(bit, kind)
    return function(_, e)
        if sync_bits & bit ~= 0 then exchange("U " .. e.InitSeed .. " " .. kind) end
    end
end
mod:AddCallback(ModCallbacks.MC_POST_TEAR_UPDATE, on_update(4, 2))
mod:AddCallback(ModCallbacks.MC_POST_PROJECTILE_UPDATE, on_update(8, 9))
mod:AddCallback(ModCallbacks.MC_POST_EFFECT_UPDATE, on_update(16, 1000))
mod:AddCallback(ModCallbacks.MC_POST_PICKUP_UPDATE, on_update(32, 5))
mod:AddCallback(ModCallbacks.MC_FAMILIAR_UPDATE, on_update(64, 3))
mod:AddCallback(ModCallbacks.MC_POST_BOMB_UPDATE, on_update(128, 4))
mod:AddCallback(ModCallbacks.MC_POST_LASER_UPDATE, on_update(256, 7))
mod:AddCallback(ModCallbacks.MC_POST_KNIFE_UPDATE, on_update(512, 8))
mod:AddCallback(ModCallbacks.MC_POST_EFFECT_INIT, function(_, e)
    if sync_bits & 1024 ~= 0 then exchange("I " .. e.InitSeed .. " " .. e.Variant) end
end)
mod:AddCallback(ModCallbacks.MC_INPUT_ACTION, function(_, ent, hook, action)
    if not conn or action > 11 then return nil end
    local bit = 1 << action
    if hook == InputHook.IS_ACTION_PRESSED then
        return held & bit ~= 0
    elseif hook == InputHook.IS_ACTION_TRIGGERED then
        return held & bit ~= 0 and pressed_at[action] == Isaac.GetFrameCount()
    end
    return held & bit ~= 0 and 1.0 or 0.0
end)
