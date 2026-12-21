using Microsoft.Xna.Framework;
using Microsoft.Xna.Framework.Graphics;
using Microsoft.Xna.Framework.Input;
using System;
using System.IO;
using Terraria;
using Terraria.GameContent;
using Terraria.GameInput;
using Terraria.ID;
using Terraria.ModLoader;

namespace LuminitePolicy;

public sealed class LuminitePolicy : Mod
{
}

public sealed class LuminitePolicySystem : ModSystem
{
    public static ModKeybind TogglePolicyKey { get; private set; }
    public static ModKeybind ToggleGreedyKey { get; private set; }
    public static ModKeybind ReloadPolicyKey { get; private set; }

    public override void Load()
    {
        TogglePolicyKey = KeybindLoader.RegisterKeybind(Mod, "TogglePolicy", Keys.F6);
        ToggleGreedyKey = KeybindLoader.RegisterKeybind(Mod, "ToggleGreedy", Keys.OemOpenBrackets);
        ReloadPolicyKey = KeybindLoader.RegisterKeybind(Mod, "ReloadPolicy", Keys.OemCloseBrackets);
    }

    public override void Unload()
    {
        TogglePolicyKey = null;
        ToggleGreedyKey = null;
        ReloadPolicyKey = null;
    }

    private bool _prevF6;
    private bool _prevBracketL;
    private bool _prevBracketR;

    public override void PostUpdateInput()
    {
        if (Main.gameMenu || Main.LocalPlayer == null || !Main.LocalPlayer.active)
            return;
        if (Main.drawingPlayerChat || Main.editSign || Main.editChest || Main.blockInput)
            return;

        var mp = Main.LocalPlayer.GetModPlayer<LuminitePolicyPlayer>();
        var ks = Keyboard.GetState();
        bool f6 = ks.IsKeyDown(Keys.F6);
        bool bl = ks.IsKeyDown(Keys.OemOpenBrackets);
        bool br = ks.IsKeyDown(Keys.OemCloseBrackets);

        bool toggleTrig = (TogglePolicyKey?.JustPressed == true) || (f6 && !_prevF6);
        bool greedyTrig = (ToggleGreedyKey?.JustPressed == true) || (bl && !_prevBracketL);
        bool reloadTrig = (ReloadPolicyKey?.JustPressed == true) || (br && !_prevBracketR);

        _prevF6 = f6;
        _prevBracketL = bl;
        _prevBracketR = br;

        if (reloadTrig) mp.HandleReloadKey();
        if (greedyTrig) mp.HandleGreedyKey();
        if (toggleTrig) mp.HandleToggleKey();
    }

    public override void PostDrawInterface(SpriteBatch spriteBatch)
    {
        if (Main.gameMenu || Main.LocalPlayer == null || !Main.LocalPlayer.active)
            return;

        var mp = Main.LocalPlayer.GetModPlayer<LuminitePolicyPlayer>();
        string text;
        Color color;
        if (!string.IsNullOrEmpty(mp.StatusError))
        {
            text = $"PUFFER POLICY: NO WEIGHTS ({mp.StatusError}) | ]:Reload";
            color = Color.Orange;
        }
        else if (mp.PolicyEnabled)
        {
            int msCount = System.Numerics.BitOperations.PopCount(mp.Milestones);
            int[] a = mp.LastActions;
            text = $"PUFFER POLICY: ON ({(mp.GreedyMode ? "GREEDY" : "SAMPLE")}) | V={mp.LastValue:+0.00;-0.00} | MS={msCount}/20 | ACT=[{a[0]},{a[1]},{a[2]},{a[3]},{a[4]},{a[5]}] | F6:Stop";
            color = Color.Cyan;
        }
        else
        {
            text = $"PUFFER POLICY: READY ({Path.GetFileName(mp.LoadedPath)}) | F6:Start [:Mode ]:Reload";
            color = Color.LightGray;
        }

        Utils.DrawBorderString(spriteBatch, text, new Vector2(18f, Main.screenHeight - 34f), color, 0.85f);
    }
}

public sealed class LuminitePolicyPlayer : ModPlayer
{
    private const int GridW = 21;
    private const int GridH = 15;
    private const int FrameSkip = 4;
    private const int MemSlots = 7;

    // Exact feet-anchored reach offsets from luminite prog_env.c (k_pg_aim).
    private static readonly (int dx, int dy)[] AimOffsets =
    {
        ( 1, -1), ( 2, -1), (-1, -1), (-2, -1),
        ( 0,  0), ( 1,  0), (-1,  0),
        ( 1, -2), (-1, -2), ( 2, -2), (-2, -2),
        ( 0, -4), ( 1, -3), (-1, -3),
        ( 3, -1), (-3, -1),
    };

    // Exact craft slot 1..12 candidate item IDs from luminite prog_env.c.
    private static readonly int[][] CraftCandidates =
    {
        Array.Empty<int>(),                                             // 0: noop
        new int[] { ItemID.WorkBench },                                 // 1: workbench (36)
        new int[] { ItemID.Torch },                                     // 2: torch (8)
        new int[] { ItemID.Furnace },                                   // 3: furnace (33)
        new int[] { ItemID.WoodenSword },                               // 4: wood sword (24)
        new int[] { ItemID.WoodenBow },                                 // 5: wood bow (39)
        new int[] { ItemID.WoodenArrow },                               // 6: wood arrow (40)
        new int[] { ItemID.WoodPlatform },                              // 7: platform (94)
        new int[] { ItemID.IronBar, ItemID.LeadBar, ItemID.SilverBar,
                    ItemID.TungstenBar, ItemID.GoldBar, ItemID.PlatinumBar,
                    ItemID.CopperBar, ItemID.TinBar },                  // 8: metal bar
        new int[] { ItemID.IronAnvil, ItemID.LeadAnvil },               // 9: anvil
        new int[] { ItemID.IronPickaxe, ItemID.LeadPickaxe,
                    ItemID.SilverPickaxe, ItemID.TungstenPickaxe,
                    ItemID.GoldPickaxe, ItemID.PlatinumPickaxe },       // 10: metal pick
        new int[] { 727, 728, 729, 89, 80, 76, 687, 688, 689,
                    90, 81, 77, 690, 691, 692, 91, 82, 78,
                    693, 694, 695, 92, 83, 79, 696, 697, 698 },         // 11: armor
        new int[] { ItemID.SlimeCrown, ItemID.SuspiciousLookingEye,
                    ItemID.WormFood, ItemID.BloodySpine },              // 12: boss summon
    };

    private static readonly int[] HotbarPromoteItems =
    {
        ItemID.WorkBench, ItemID.Furnace, ItemID.IronAnvil, ItemID.LeadAnvil,
        ItemID.IronPickaxe, ItemID.LeadPickaxe, ItemID.SilverPickaxe, ItemID.TungstenPickaxe,
        ItemID.GoldPickaxe, ItemID.PlatinumPickaxe, ItemID.NightmarePickaxe, ItemID.DeathbringerPickaxe,
        ItemID.WoodenSword, ItemID.WoodenBow, ItemID.Torch, ItemID.WoodPlatform,
        ItemID.LifeCrystal, ItemID.SlimeCrown, ItemID.SuspiciousLookingEye,
        ItemID.WormFood, ItemID.BloodySpine, ItemID.Abeemination,
    };

    public bool PolicyEnabled { get; private set; }
    public bool GreedyMode { get; private set; } = true;
    public float LastValue { get; private set; }
    public uint Milestones { get; private set; }
    public string LoadedPath { get; private set; } = "";
    public string StatusError { get; private set; } = "";
    public int[] LastActions => _act;

    private TerrariaPolicyNet _net;
    private readonly float[] _obs = new float[TerrariaPolicyNet.ObsSize];
    private readonly int[] _act = new int[TerrariaPolicyNet.NumHeads];
    private readonly bool[] _memValid = new bool[MemSlots];
    private readonly int[] _memX = new int[MemSlots];
    private readonly int[] _memY = new int[MemSlots];
    private int _subtick;
    private int _policySteps;
    private bool _needReset = true;
    private int _recipeRefreshTimer;

    public static string DefaultPolicyPath =>
        Path.Combine(Main.SavePath, "LuminitePolicy", "policy.bin");

    public void TryLoadPolicy(bool announce)
    {
        string envPath = Environment.GetEnvironmentVariable("PUFFER_TERRARIA_POLICY");
        string[] candidates =
        {
            envPath ?? "",
            DefaultPolicyPath,
            Path.Combine(Main.SavePath, "policy.bin"),
        };

        string found = null;
        foreach (string c in candidates)
        {
            if (!string.IsNullOrWhiteSpace(c) && File.Exists(c))
            {
                found = c;
                break;
            }
        }

        if (found == null)
        {
            _net = null;
            LoadedPath = "";
            StatusError = $"Place checkpoint at {DefaultPolicyPath}";
            if (announce && Main.netMode == NetmodeID.SinglePlayer)
                Main.NewText($"[PufferLib] No policy.bin found. Copy a checkpoint to: {DefaultPolicyPath}", Color.Orange);
            return;
        }

        try
        {
            _net = TerrariaPolicyNet.Load(found);
            LoadedPath = found;
            StatusError = "";
            _needReset = true;
            if (announce && Main.netMode == NetmodeID.SinglePlayer)
            {
                string msg = $"[PufferLib] Loaded {Path.GetFileName(found)} (hidden={_net.Hidden}, layers={_net.Layers}, weights={_net.WeightCount}). Press F6 to toggle.";
                Main.NewText(msg, Color.Cyan);
                Mod.Logger.Info(msg);
            }
        }
        catch (Exception ex)
        {
            _net = null;
            LoadedPath = "";
            StatusError = ex.Message;
            if (announce && Main.netMode == NetmodeID.SinglePlayer)
                Main.NewText($"[PufferLib] Load failed: {ex.Message}", Color.Red);
        }
    }

    public override void OnEnterWorld()
    {
        PolicyEnabled = false;
        ResetEpisodeTracking();
        TryLoadPolicy(announce: true);
        var keys = LuminitePolicySystem.TogglePolicyKey?.GetAssignedKeys();
        string keyStr = (keys != null && keys.Count > 0) ? string.Join(",", keys) : "none";
        Mod.Logger.Info($"[PufferLib] OnEnterWorld hasFocus={Main.hasFocus} TogglePolicyKey=[{keyStr}]");
    }

    private void ResetEpisodeTracking()
    {
        Array.Clear(_memValid, 0, _memValid.Length);
        Array.Clear(_act, 0, _act.Length);
        Milestones = 0;
        _subtick = 0;
        _policySteps = 0;
        _needReset = true;
        _recipeRefreshTimer = 0;
    }

    public void HandleReloadKey() => TryLoadPolicy(announce: true);

    public void HandleGreedyKey()
    {
        GreedyMode = !GreedyMode;
        string msg = $"[PufferLib] Sampling mode: {(GreedyMode ? "GREEDY" : "STOCHASTIC")}";
        Main.NewText(msg, Color.LightSkyBlue);
        Mod.Logger.Info(msg);
    }

    public void HandleToggleKey()
    {
        if (_net == null) TryLoadPolicy(announce: false);
        if (_net == null)
        {
            Main.NewText($"[PufferLib] {StatusError}", Color.Orange);
            return;
        }
        PolicyEnabled = !PolicyEnabled;
        if (PolicyEnabled) ResetEpisodeTracking();
        string msg = $"[PufferLib] Policy {(PolicyEnabled ? "ENABLED" : "DISABLED")} at pos=({Player.position.X:F1},{Player.position.Y:F1})";
        Main.NewText(msg, PolicyEnabled ? Color.LimeGreen : Color.Silver);
        Mod.Logger.Info(msg);
    }

    public override void SetControls()
    {
        if (Player.whoAmI != Main.myPlayer || !PolicyEnabled || _net == null)
            return;

        if (Player.dead)
        {
            _needReset = true;
            return;
        }

        if (_subtick == 0)
        {
            if (_recipeRefreshTimer <= 0)
            {
                Recipe.FindRecipes();
                _recipeRefreshTimer = 2;
            }
            else
            {
                _recipeRefreshTimer--;
            }

            UpdateMilestones(Player);
            BuildObs(Player, _obs);
            _net.Step(_obs, _needReset, GreedyMode, useActionMask: true, _act, out float val);
            LastValue = val;
            _needReset = false;
            _policySteps++;
            if (_policySteps == 1 || _policySteps % 30 == 0)
            {
                Mod.Logger.Info($"[PufferLib] step={_policySteps} mode={(GreedyMode ? "GREEDY" : "SAMPLE")} V={val:+0.000;-0.000} act=[{_act[0]},{_act[1]},{_act[2]},{_act[3]},{_act[4]},{_act[5]}] pos=({Player.position.X:F1},{Player.position.Y:F1})");
            }

            if (_act[5] >= 1 && _act[5] <= 12)
            {
                TryCraftSlot(Player, _act[5]);
                PromoteCarriedItems(Player);
            }
        }

        // Apply discrete actions legally through Terraria's native control flags.
        Player.controlLeft = _act[0] == 1;
        Player.controlRight = _act[0] == 2;
        Player.controlJump = _act[1] == 1;
        Player.controlDown = _act[1] == 2;
        Player.controlUseItem = _act[2] == 1;
        Player.controlUseTile = _act[2] == 2;

        int px = (int)MathF.Floor((Player.position.X + Player.width * 0.5f) / 16f);
        int floorY = (int)MathF.Floor((Player.position.Y + Player.height) / 16f);
        var (adx, ady) = AimOffsets[Math.Clamp(_act[3], 0, AimOffsets.Length - 1)];
        int targetWorldX = (px + adx) * 16 + 8;
        int targetWorldY = (floorY + ady) * 16 + 8;
        Main.mouseX = Math.Clamp(targetWorldX - (int)Main.screenPosition.X, 0, Math.Max(1, Main.screenWidth - 1));
        Main.mouseY = Math.Clamp(targetWorldY - (int)Main.screenPosition.Y, 0, Math.Max(1, Main.screenHeight - 1));

        if (Player.itemAnimation == 0)
            Player.selectedItem = Math.Clamp(_act[4], 0, 9);

        _subtick = (_subtick + 1) % FrameSkip;
    }

    private void TryCraftSlot(Player p, int slot)
    {
        if (slot < 1 || slot >= CraftCandidates.Length) return;
        int recipeIdx = FindAvailableRecipeIndex(slot);
        if (recipeIdx < 0) return;

        Recipe rec = Main.recipe[recipeIdx];
        Item crafted = rec.createItem.Clone();
        crafted.Prefix(-1);
        rec.Create();
        p.GetItem(p.whoAmI, crafted, GetItemSettings.InventoryEntityToPlayerInventorySettings);
        Recipe.FindRecipes();
    }

    private static int FindAvailableRecipeIndex(int slot)
    {
        if (slot < 1 || slot >= CraftCandidates.Length) return -1;
        int[] cands = CraftCandidates[slot];
        int limit = Math.Min(Main.numAvailableRecipes, Main.availableRecipe.Length);
        foreach (int itemId in cands)
        {
            for (int i = 0; i < limit; i++)
            {
                int r = Main.availableRecipe[i];
                if (r >= 0 && r < Main.recipe.Length && Main.recipe[r].createItem.type == itemId)
                    return r;
            }
        }
        return -1;
    }

    private static void PromoteCarriedItems(Player p)
    {
        foreach (int itemId in HotbarPromoteItems)
        {
            bool inHotbar = false;
            for (int i = 0; i < 10; i++)
            {
                if (p.inventory[i].type == itemId && p.inventory[i].stack > 0)
                {
                    inHotbar = true;
                    break;
                }
            }
            if (inHotbar) continue;

            int src = -1;
            for (int i = 10; i < 50; i++)
            {
                if (p.inventory[i].type == itemId && p.inventory[i].stack > 0)
                {
                    src = i;
                    break;
                }
            }
            if (src < 0) continue;

            int dst = -1;
            for (int i = 3; i < 10; i++)
            {
                if (p.inventory[i].type <= ItemID.None || p.inventory[i].stack <= 0)
                {
                    dst = i;
                    break;
                }
            }
            if (dst < 0) continue;

            (p.inventory[dst], p.inventory[src]) = (p.inventory[src], p.inventory[dst]);
        }
    }

    private void UpdateMilestones(Player p)
    {
        int wood = CountItem(p, ItemID.Wood);
        int stone = CountItem(p, ItemID.StoneBlock);
        int ore = CountOre(p);
        int bars = CountBars(p);
        if (wood >= 1) Milestones |= 1u << 0;
        if (wood >= 10) Milestones |= 1u << 1;
        if (CountItem(p, ItemID.WorkBench) > 0) Milestones |= 1u << 2;
        if (TileNear(p, TileID.WorkBenches, 16)) Milestones |= 1u << 3;
        if (stone >= 20) Milestones |= 1u << 4;
        if (ore >= 1) Milestones |= 1u << 5;
        if (CountItem(p, ItemID.Torch) > 0) Milestones |= 1u << 6;
        if (CountItem(p, ItemID.Furnace) > 0) Milestones |= 1u << 7;
        if (CountItem(p, ItemID.WoodenSword) > 0) Milestones |= 1u << 8;
        if (TileNear(p, TileID.Furnaces, 16)) Milestones |= 1u << 10;
        if (bars >= 1) Milestones |= 1u << 11;
        if (CountItem(p, ItemID.IronAnvil) > 0 || CountItem(p, ItemID.LeadAnvil) > 0) Milestones |= 1u << 12;
        if (TileNear(p, TileID.Anvils, 16)) Milestones |= 1u << 13;
    }

    private void BuildObs(Player p, float[] obs)
    {
        float cx = p.position.X + p.width * 0.5f;
        float cy = p.position.Y + p.height * 0.5f;
        int tx = (int)(cx / 16f);
        int ty = (int)(cy / 16f);
        int o = 0;

        int[] viewD2 = { -1, -1, -1, -1, -1, -1, -1 };
        int[] viewX = new int[MemSlots];
        int[] viewY = new int[MemSlots];

        // [0..314]: 15x21 material-encoded tile grid
        for (int j = 0; j < GridH; j++)
        {
            for (int i = 0; i < GridW; i++)
            {
                int gx = tx - GridW / 2 + i;
                int gy = ty - GridH / 2 + j;
                float code = EncodeTile(gx, gy);
                obs[o++] = code;
                int ms = MemSlot(code);
                if (ms >= 0 && gx >= 0 && gy >= 0 && gx < Main.maxTilesX && gy < Main.maxTilesY)
                {
                    int d2 = (gx - tx) * (gx - tx) + (gy - ty) * (gy - ty);
                    if (viewD2[ms] < 0 || d2 < viewD2[ms])
                    {
                        viewD2[ms] = d2;
                        viewX[ms] = gx;
                        viewY[ms] = gy;
                    }
                    if (code == 0.70f && (viewD2[6] < 0 || d2 < viewD2[6]))
                    {
                        viewD2[6] = d2;
                        viewX[6] = gx;
                        viewY[6] = gy;
                    }
                }
            }
        }

        // Update explored-map memory
        for (int k = 0; k < MemSlots; k++)
        {
            if (_memValid[k] && !MemMatch(EncodeTile(_memX[k], _memY[k]), k))
                _memValid[k] = false;
            if (viewD2[k] >= 0)
            {
                int mdx = _memX[k] - tx;
                int mdy = _memY[k] - ty;
                if (!_memValid[k] || viewD2[k] < mdx * mdx + mdy * mdy)
                {
                    _memX[k] = viewX[k];
                    _memY[k] = viewY[k];
                    _memValid[k] = true;
                }
            }
        }

        // [315..327]: Player state (13 floats)
        obs[o++] = Clamp(p.velocity.X / 8f, -2f, 2f);
        obs[o++] = Clamp(p.velocity.Y / 8f, -2f, 2f);
        obs[o++] = p.statLifeMax2 > 0 ? (float)p.statLife / p.statLifeMax2 : 0f;
        obs[o++] = p.direction;
        obs[o++] = p.velocity.Y == 0f ? 1f : 0f;
        obs[o++] = p.itemAnimation > 0 ? 1f : 0f;
        obs[o++] = Clamp(p.itemAnimation / 30f, 0f, 1f);
        obs[o++] = p.releaseUseItem ? 1f : 0f;
        obs[o++] = p.selectedItem / 9f;
        obs[o++] = Clamp(((cy / 16f) - (float)Main.worldSurface) / 100f, -2f, 4f);
        obs[o++] = Main.dayTime ? 1f : 0f;
        obs[o++] = MathF.Sin((float)(Main.time / 54000.0 * Math.PI));
        obs[o++] = MathF.Cos((float)(Main.time / 54000.0 * Math.PI));

        // [328..357]: 6 nearest local NPCs
        float[] bestD = { 1e9f, 1e9f, 1e9f, 1e9f, 1e9f, 1e9f };
        int[] bestI = { -1, -1, -1, -1, -1, -1 };
        for (int i = 0; i < Main.maxNPCs; i++)
        {
            NPC n = Main.npc[i];
            if (!n.active) continue;
            float dx = n.position.X + n.width * 0.5f - cx;
            float dy = n.position.Y + n.height * 0.5f - cy;
            float d = MathF.Sqrt(dx * dx + dy * dy);
            for (int k = 0; k < 6; k++)
            {
                if (d < bestD[k])
                {
                    for (int m = 5; m > k; m--) { bestD[m] = bestD[m - 1]; bestI[m] = bestI[m - 1]; }
                    bestD[k] = d;
                    bestI[k] = i;
                    break;
                }
            }
        }
        for (int k = 0; k < 6; k++)
        {
            if (bestI[k] >= 0 && bestD[k] < 800f)
            {
                NPC n = Main.npc[bestI[k]];
                obs[o++] = (n.position.X + n.width * 0.5f - cx) / 800f;
                obs[o++] = (n.position.Y + n.height * 0.5f - cy) / 800f;
                obs[o++] = Clamp(n.velocity.X / 8f, -2f, 2f);
                obs[o++] = Clamp(n.velocity.Y / 8f, -2f, 2f);
                bool hostile = !n.friendly && !n.townNPC && n.catchItem == 0 && n.lifeMax > 1;
                obs[o++] = hostile ? (n.lifeMax > 0 ? (float)n.life / n.lifeMax : 1f) : -0.5f;
            }
            else
            {
                obs[o++] = 0f; obs[o++] = 0f; obs[o++] = 0f; obs[o++] = 0f; obs[o++] = 0f;
            }
        }

        // [358..375]: 6 nearest dropped items
        float[] ibestD = { 1e9f, 1e9f, 1e9f, 1e9f, 1e9f, 1e9f };
        int[] ibestI = { -1, -1, -1, -1, -1, -1 };
        for (int i = 0; i < Main.maxItems; i++)
        {
            Item it = Main.item[i];
            if (!it.active) continue;
            float dx = it.position.X - cx;
            float dy = it.position.Y - cy;
            float d = MathF.Sqrt(dx * dx + dy * dy);
            for (int k = 0; k < 6; k++)
            {
                if (d < ibestD[k])
                {
                    for (int m = 5; m > k; m--) { ibestD[m] = ibestD[m - 1]; ibestI[m] = ibestI[m - 1]; }
                    ibestD[k] = d;
                    ibestI[k] = i;
                    break;
                }
            }
        }
        for (int k = 0; k < 6; k++)
        {
            if (ibestI[k] >= 0 && ibestD[k] < 800f)
            {
                Item it = Main.item[ibestI[k]];
                obs[o++] = (it.position.X - cx) / 800f;
                obs[o++] = (it.position.Y - cy) / 800f;
                obs[o++] = ItemDropCategory(it.type);
            }
            else
            {
                obs[o++] = 0f; obs[o++] = 0f; obs[o++] = 0f;
            }
        }

        // [376..395]: 10 hotbar slots
        for (int k = 0; k < 10; k++)
        {
            Item it = p.inventory[k];
            obs[o++] = HotbarCategory(it);
            obs[o++] = (it.type > ItemID.None && it.stack > 0) ? Clamp(it.stack / 99f, 0f, 1f) : 0f;
        }

        // [396..404]: 9 material totals
        float wood = CountItem(p, ItemID.Wood);
        float stone = CountItem(p, ItemID.StoneBlock);
        float dirt = CountItem(p, ItemID.DirtBlock);
        float gel = CountItem(p, ItemID.Gel);
        float ore = CountOre(p);
        float bars = CountBars(p);
        float torches = CountItem(p, ItemID.Torch);
        float bench = CountItem(p, ItemID.WorkBench);
        float furnace = CountItem(p, ItemID.Furnace);
        obs[o++] = wood / (wood + 50f);
        obs[o++] = stone / (stone + 50f);
        obs[o++] = dirt / (dirt + 50f);
        obs[o++] = gel / (gel + 20f);
        obs[o++] = ore / (ore + 20f);
        obs[o++] = bars / (bars + 10f);
        obs[o++] = torches / (torches + 20f);
        obs[o++] = bench / (bench + 2f);
        obs[o++] = furnace / (furnace + 2f);

        // [405..414]: craftable recipes 1..10
        for (int k = 1; k <= 10; k++)
            obs[o++] = FindAvailableRecipeIndex(k) >= 0 ? 1f : 0f;

        // [415..430]: explored-map memory slots 0..5 (16 floats)
        for (int k = 0; k < 6; k++)
        {
            bool v = _memValid[k];
            obs[o++] = v ? Clamp((_memX[k] - tx) / 100f, -1f, 1f) : 0f;
            obs[o++] = v ? Clamp((_memY[k] - ty) / 100f, -1f, 1f) : 0f;
            if (k < 4) obs[o++] = v ? 1f : 0f;
        }

        // [431..432]: craftable recipes 11..12
        for (int k = 11; k <= 12; k++)
            obs[o++] = FindAvailableRecipeIndex(k) >= 0 ? 1f : 0f;

        // [433..452]: 20 self-history milestone bits
        for (int k = 0; k < 20; k++)
            obs[o++] = ((Milestones >> k) & 1u) != 0 ? 1f : 0f;

        // [453..457]: Iron/Lead block (5 floats)
        float ironOre = CountItem(p, ItemID.IronOre) + CountItem(p, ItemID.LeadOre);
        float ironBars = CountItem(p, ItemID.IronBar) + CountItem(p, ItemID.LeadBar);
        bool iv = _memValid[6];
        obs[o++] = ironOre / (ironOre + 15f);
        obs[o++] = ironBars / (ironBars + 10f);
        obs[o++] = iv ? Clamp((_memX[6] - tx) / 100f, -1f, 1f) : 0f;
        obs[o++] = iv ? Clamp((_memY[6] - ty) / 100f, -1f, 1f) : 0f;
        obs[o++] = iv ? 1f : 0f;
    }

    private static float Clamp(float v, float lo, float hi) => v < lo ? lo : (v > hi ? hi : v);

    private static float EncodeTile(int x, int y)
    {
        if (x < 0 || y < 0 || x >= Main.maxTilesX || y >= Main.maxTilesY)
            return 1.00f;
        Tile tile = Main.tile[x, y];
        if (tile.HasTile)
        {
            ushort t = tile.TileType;
            if (t == TileID.Stone) return 0.35f;
            if (t == TileID.Trees) return 0.45f;
            if (t == TileID.Containers || t == TileID.Heart || t == TileID.DemonAltar) return 0.55f;
            if (t == TileID.Iron || t == TileID.Lead) return 0.70f;
            if (t == TileID.Copper || t == TileID.Tin || t == TileID.Silver ||
                t == TileID.Tungsten || t == TileID.Gold || t == TileID.Platinum) return 0.65f;
            if (t == TileID.WorkBenches) return 0.75f;
            if (t == TileID.Furnaces) return 0.85f;
            if (t == TileID.Anvils) return 0.95f;
            if (t < Main.tileSolid.Length && Main.tileSolid[t])
            {
                if (Main.tileSolidTop[t]) return 0.25f;
                return IsSoftTile(t) ? 0.15f : 1.00f;
            }
            return 0.08f;
        }
        if (tile.LiquidAmount > 0)
            return tile.LiquidType == LiquidID.Lava ? -0.80f : -0.40f;
        return 0.00f;
    }

    private static bool IsSoftTile(ushort t) => t switch
    {
        0 or 2 or 23 or 30 or 40 or 53 or 59 or 60 or 70 or 109 or 147 or 199 or 477 or 492 => true,
        _ => false,
    };

    private static int MemSlot(float code)
    {
        if (code == 0.75f) return 0;
        if (code == 0.85f) return 1;
        if (code == 0.95f) return 2;
        if (code == 0.65f || code == 0.70f) return 3;
        if (code == 0.35f) return 4;
        if (code == 0.55f) return 5;
        return -1;
    }

    private static bool MemMatch(float code, int slot) =>
        slot == 6 ? code == 0.70f : MemSlot(code) == slot;

    private static int CountItem(Player p, int type)
    {
        int n = 0;
        for (int i = 0; i < 58; i++)
            if (p.inventory[i].type == type && p.inventory[i].stack > 0)
                n += p.inventory[i].stack;
        return n;
    }

    private static int CountOre(Player p) =>
        CountItem(p, ItemID.CopperOre) + CountItem(p, ItemID.TinOre) +
        CountItem(p, ItemID.IronOre) + CountItem(p, ItemID.LeadOre) +
        CountItem(p, ItemID.SilverOre) + CountItem(p, ItemID.TungstenOre) +
        CountItem(p, ItemID.GoldOre) + CountItem(p, ItemID.PlatinumOre);

    private static int CountBars(Player p) =>
        CountItem(p, ItemID.CopperBar) + CountItem(p, ItemID.TinBar) +
        CountItem(p, ItemID.IronBar) + CountItem(p, ItemID.LeadBar) +
        CountItem(p, ItemID.SilverBar) + CountItem(p, ItemID.TungstenBar) +
        CountItem(p, ItemID.GoldBar) + CountItem(p, ItemID.PlatinumBar);

    private static bool TileNear(Player p, ushort tileType, int radius)
    {
        int px = (int)((p.position.X + p.width * 0.5f) / 16f);
        int py = (int)((p.position.Y + p.height) / 16f);
        for (int dy = -radius; dy <= radius; dy++)
        {
            for (int dx = -radius; dx <= radius; dx++)
            {
                int x = px + dx, y = py + dy;
                if (x >= 0 && y >= 0 && x < Main.maxTilesX && y < Main.maxTilesY)
                {
                    Tile t = Main.tile[x, y];
                    if (t.HasTile && t.TileType == tileType) return true;
                }
            }
        }
        return false;
    }

    private static float ItemDropCategory(int t)
    {
        if (t == ItemID.Wood) return 0.2f;
        if (t == ItemID.CopperOre || t == ItemID.TinOre || t == ItemID.IronOre || t == ItemID.LeadOre ||
            t == ItemID.SilverOre || t == ItemID.TungstenOre || t == ItemID.GoldOre || t == ItemID.PlatinumOre)
            return 0.4f;
        if (t == ItemID.StoneBlock) return 0.6f;
        if (t == ItemID.Gel) return 0.8f;
        if (t >= ItemID.CopperCoin && t <= ItemID.PlatinumCoin) return 0.9f;
        return 1.0f;
    }

    private static float HotbarCategory(Item it)
    {
        int t = it.type;
        if (t <= 0 || it.stack <= 0) return 0.0f;
        if (it.pick > 0) return 0.2f;
        if (it.axe > 0) return 0.3f;
        if (t == ItemID.Wood) return 0.4f;
        if (it.headSlot > 0 || it.bodySlot > 0 || it.legSlot > 0) return 0.45f;
        if (t == ItemID.StoneBlock) return 0.5f;
        if (t == ItemID.SlimeCrown || t == ItemID.SuspiciousLookingEye ||
            t == ItemID.WormFood || t == ItemID.BloodySpine || t == ItemID.Abeemination) return 0.55f;
        if (t == ItemID.DirtBlock) return 0.6f;
        if (t == ItemID.LifeCrystal) return 0.65f;
        if (t == ItemID.Torch) return 0.7f;
        if (t == ItemID.WorkBench) return 0.8f;
        if (t == ItemID.Furnace) return 0.9f;
        if (t == ItemID.IronAnvil || t == ItemID.LeadAnvil) return 0.95f;
        if (it.damage > 0) return 0.1f;
        return 1.0f;
    }
}
