# Custom VizDoom scenarios

Need a custom scenario? Drop additional `.cfg` (and matching `.wad`) files here to override or add scenarios beyond the ones bundled with the `vizdoom` pip package.

At runtime the server (`server.py`) resolves scenarios in this order:

1. `/app/scenarios/<SCENARIO>` (this directory inside the container)
2. `vizdoom.scenarios_path/<SCENARIO>` (the package's bundled scenarios)

Several scenarios ship ready to go. Set `SCENARIO=...` in `.env` to pick one. Start with `basic.cfg`. A single room with one enemy, it is the best smoke test you have for confirming the whole stack is wired up before you move on to anything harder. The rest:

- `defend_the_center.cfg`
- `defend_the_line.cfg`
- `deadly_corridor.cfg`
- `health_gathering.cfg`
- `my_way_home.cfg`
- `predict_position.cfg`
- `take_cover.cfg`

The upstream docs cover what each one rewards and how its map is laid out. See <https://vizdoom.farama.org/main/environments/default.html> for details.

## The `full_game` mode

`SCENARIO=full_game` (or `full_game.cfg`) is special. It is **not** a `.cfg`. Instead, the server plays the actual Freedoom levels bundled with the `vizdoom` pip package, starting on `MAP01`, with an episode timeout so a stuck agent eventually restarts. Use it to watch the agent attempt a real level rather than a constrained scenario. The code is the `full_game` branch in `server.py`.
