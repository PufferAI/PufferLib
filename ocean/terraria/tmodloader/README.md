# Running a PufferLib Terraria Checkpoint in Real Steam Terraria (tModLoader 1.4.4)

`LuminitePolicy` is a pure-C# tModLoader 1.4.4 mod that loads any PufferLib 5.0 Terraria `.bin` checkpoint directly in the real Steam game (no native `.so`/`.dylib`/`.dll` build needed). It encodes the same 458-float observation from live Terraria state (`Main.tile`, `Player`, `Main.npc`, `Main.item`, `Main.recipe`), runs the exact `TerrariaNet` tile-embedding + MinGRU forward pass with action masking, and drives the player legally through `ModPlayer.SetControls()`.

## Prerequisites

- Steam **Terraria** and **tModLoader** (1.4.4, free on Steam).
- A trained checkpoint from PufferLib 5.0 (`checkpoints/terraria/<run>/<step>.bin`, e.g. `1,087,616` floats / 4.2 MB for `hidden=256, layers=2`).
- Launch tModLoader once so it creates its save folder (`ModSources/` and `tModLoader.targets`).

## Setup (4 Steps)

### 1. Locate your tModLoader save directory

| OS | `TML_SAVE` path |
| --- | --- |
| Linux | `~/.local/share/Terraria/tModLoader` |
| macOS | `~/Library/Application Support/Terraria/tModLoader` |
| Windows | `%USERPROFILE%\Documents\My Games\Terraria\tModLoader` |

### 2. Copy the mod into `ModSources/`

```bash
# Linux example (swap TML_SAVE for macOS/Windows above):
TML_SAVE="$HOME/.local/share/Terraria/tModLoader"
mkdir -p "$TML_SAVE/ModSources" "$TML_SAVE/LuminitePolicy"
cp -r ocean/terraria/tmodloader/LuminitePolicy "$TML_SAVE/ModSources/"
```

### 3. Copy your trained PufferLib `.bin` checkpoint

```bash
cp checkpoints/terraria/<run>/<step>.bin "$TML_SAVE/LuminitePolicy/policy.bin"
```

Alternatively, point `PUFFER_TERRARIA_POLICY=/abs/path/to/checkpoint.bin` in your environment before launching tModLoader.

### 4. Build the mod and watch it play

1. Launch **tModLoader** from Steam.
2. Open **Workshop -> Develop Mods -> LuminitePolicy -> Build + Reload**.
   (CLI alternative without opening the menu, using tModLoader's bundled .NET 8 SDK:
   `dotnet build "$TML_SAVE/ModSources/LuminitePolicy/LuminitePolicy.csproj"`.)
3. Enter any singleplayer **Small** world with a fresh character (Copper Shortsword, Pickaxe, Axe in hotbar slots 0..2).
4. Press **`F8`** to hand control to the trained policy.

## In-Game Controls

| Key | Action |
| --- | --- |
| `F8` | Toggle policy control ON / OFF (resets recurrent MinGRU state on start) |
| `F9` | Toggle Greedy argmax vs Stochastic softmax sampling |
| `F10` | Hot-reload `policy.bin` from disk without restarting tModLoader |

The bottom-left HUD displays policy state, predicted value `V(o, h)`, milestone count, and the 6 discrete action heads `[move, vert, use, aim, hotbar, craft]`.
