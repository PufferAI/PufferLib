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
-- value), "sync BITS", "viz ..." (isaac_watch.py's overlay, below; the recorder never sends
-- it, so a recording draws nothing), "." ends the reply.
local mod = RegisterMod("puffer", 1)
local ok, socket = pcall(require, "socket")
local port = tonumber(os.getenv and os.getenv("PUFFER_PORT") or "") or 47100
local conn = nil
local held = 0
local pressed_at = {}
local sync_bits = 0
local viz_err = false

-- The watcher's overlay: "viz X Y M S U MOVE SHOOT USE VALUE H", the policy's last decision,
-- drawn at every render in a 72x178-point panel whose top left is (X, Y) (the watcher puts it
-- on the right edge: the game's render points are the window's pixels over its integer
-- scale). M, S and U are the 9 movement, 5 shooting and 4 use probabilities (one hex digit
-- each, in 15ths; movement none, left, right, up, down, up-left, up-right, down-left,
-- down-right; shooting none, left, right, up, down; use none, bomb, active item, pill/card,
-- a masked one 0), MOVE, SHOOT and USE the sampled indices, VALUE the critic's estimate (its
-- last 64 are plotted), H every recurrent unit's state (one hex digit each, v / (v + 1), 256
-- per layer).
local viz, vals = nil, {}
local px, zero, BG, SEL, LINE, greens, reds, blues, heat, cells =
    nil, nil, nil, nil, nil, {}, {}, {}, {}, {}
local MOVE_CELL = {{1, 1}, {0, 1}, {2, 1}, {1, 0}, {1, 2}, {0, 0}, {2, 0}, {0, 2}, {2, 2}}
local SHOOT_CELL = {{1, 1}, {0, 1}, {2, 1}, {1, 0}, {1, 2}}
local X0, Y0 = nil, nil

local function viz_set(arg)
    local x, y, m, s, u, am, as, au, v, h =
        arg:match("^(%d+) (%d+) (%x+) (%x+) (%x+) (%d+) (%d+) (%d+) (%S+) (%x*)$")
    if not viz then Isaac.DebugString("puffer: viz " .. (m and "parsed" or "unparsed")) end
    if not m then return end
    x, y = tonumber(x), tonumber(y)
    if x ~= X0 or y ~= Y0 then
        -- the two 16x16 heatmaps' cell positions (2x2 points each)
        X0, Y0 = x, y
        for l = 0, 1 do
            for i = 0, 255 do
                cells[l * 256 + i + 1] = Vector(X0 + l * 34 + (i % 16) * 2,
                    Y0 + 104 + (i // 16) * 2)
            end
        end
    end
    local t = {move = {}, shoot = {}, use = {}, hidden = {}, am = tonumber(am) + 1,
        as = tonumber(as) + 1, au = tonumber(au) + 1, value = tonumber(v) or 0}
    for i = 1, #m do t.move[i] = tonumber(m:sub(i, i), 16) end
    for i = 1, #s do t.shoot[i] = tonumber(s:sub(i, i), 16) end
    for i = 1, #u do t.use[i] = tonumber(u:sub(i, i), 16) end
    for i = 1, #h do t.hidden[i] = tonumber(h:sub(i, i), 16) end
    viz = t
    vals[#vals + 1] = t.value
    if #vals > 64 then table.remove(vals, 1) end
end

local function viz_init()
    px = Sprite()
    px:Load("gfx/puffer_px.anm2", true)
    px:Play("Idle", true)
    zero = Vector(0, 0)
    BG = Color(0, 0, 0, 0.55, 0, 0, 0)
    SEL = Color(1, 0.85, 0.2, 1, 0, 0, 0)
    LINE = Color(0.4, 0.8, 1, 0.9, 0, 0, 0)
    for q = 0, 15 do
        local f = q / 15
        greens[q] = Color(0.08, 0.12 + 0.88 * f, 0.08, 0.95, 0, 0, 0)
        reds[q] = Color(0.12 + 0.88 * f, 0.08, 0.08, 0.95, 0, 0, 0)
        blues[q] = Color(0.08, 0.15 + 0.6 * f, 0.15 + 0.85 * f, 0.95, 0, 0, 0)
        heat[q] = Color(f, f * f, 0.25 * (1 - f), 1, 0, 0, 0)
    end
end

local function rect(x, y, w, h, c)
    px.Scale = Vector(w / 8, h / 8)
    px.Color = c
    px:Render(Vector(x, y), zero, zero)
end

local function viz_render()
    if not px then viz_init() end
    local t = viz
    rect(X0 - 4, Y0 - 4, 72, 178, BG)
    Isaac.RenderText("move", X0, Y0 - 3, 1, 1, 1, 0.9)
    Isaac.RenderText("shoot", X0 + 36, Y0 - 3, 1, 1, 1, 0.9)
    for k = 1, 9 do
        local c = MOVE_CELL[k]
        local x, y = X0 + c[1] * 10, Y0 + 10 + c[2] * 10
        if k == t.am then rect(x - 1, y - 1, 11, 11, SEL) end
        rect(x, y, 9, 9, greens[t.move[k] or 0])
    end
    for k = 1, 5 do
        local c = SHOOT_CELL[k]
        local x, y = X0 + 36 + c[1] * 10, Y0 + 10 + c[2] * 10
        if k == t.as then rect(x - 1, y - 1, 11, 11, SEL) end
        rect(x, y, 9, 9, reds[t.shoot[k] or 0])
    end
    -- use: none, bomb, active item, pill/card
    Isaac.RenderText("use", X0, Y0 + 42, 1, 1, 1, 0.9)
    for k = 1, 4 do
        local x = X0 + 22 + (k - 1) * 12
        if k == t.au then rect(x - 1, Y0 + 43, 11, 11, SEL) end
        rect(x, Y0 + 44, 9, 9, blues[t.use[k] or 0])
    end
    Isaac.RenderText(string.format("value %.2f", t.value), X0, Y0 + 56, 1, 1, 1, 0.9)
    local lo, hi = math.huge, -math.huge
    for i = 1, #vals do
        if vals[i] < lo then lo = vals[i] end
        if vals[i] > hi then hi = vals[i] end
    end
    local span = math.max(hi - lo, 0.05)
    for i = 1, #vals do
        local hgt = 1 + math.floor(19 * (vals[i] - lo) / span)
        rect(X0 + i - 1, Y0 + 88 - hgt, 1, hgt, LINE)
    end
    Isaac.RenderText("hidden", X0, Y0 + 92, 1, 1, 1, 0.9)
    px.Scale = Vector(0.25, 0.25)
    for i = 1, math.min(#t.hidden, 512) do
        px.Color = heat[t.hidden[i]]
        px:Render(cells[i], zero, zero)
    end
end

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
        elseif cmd == "viz" then
            viz_set(arg)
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
    if viz then
        local okr, err = pcall(viz_render)
        if not okr and not viz_err then
            viz_err = true
            Isaac.DebugString("puffer: overlay failed: " .. tostring(err))
        end
    end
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
