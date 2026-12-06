# Replay fixture provenance

Both files are unmodified copies of public test assets from the `boxcars` repository
(<https://github.com/nickbabcock/boxcars>, MIT-licensed project by Nick Babcock), directory
`assets/replays/good/`. They were downloaded on 2026-12-06 from the commit that was `master` HEAD
at that time:

- commit: `2aaaf5489f9f4d9fcff7ed75934ca05a718db2f0` (committer date 2026-11-15T17:25:16Z)

| File | Source URL | Bytes | SHA-256 |
|---|---|---|---|
| `AcceptedHonorDuel.replay` | https://raw.githubusercontent.com/nickbabcock/boxcars/2aaaf5489f9f4d9fcff7ed75934ca05a718db2f0/assets/replays/good/AcceptedHonorDuel.replay | 1192649 | `547d49f32310f14194c34612031745e95c238f77e7688ad0bc62091c694a138f` |
| `00bb.replay` | https://raw.githubusercontent.com/nickbabcock/boxcars/2aaaf5489f9f4d9fcff7ed75934ca05a718db2f0/assets/replays/good/00bb.replay | 1210867 | `999cc381fa29dad9c002e0a0f0e6c494a1019f441a1dff6f497f2baa7fc646b9` |

Total: 2,403,516 bytes. The SHA-256 values are re-checked by
`tests/replay_frames_fixtures.rs::corpus_extraction_over_fixture_dir`.

## Content (decoded by `parse_replay_frames`, boxcars 0.13.1)

| File | Header date | Build | Net version | Map | MatchType | TeamSize | Network playlist id | Score | Network frames | Players with cars |
|---|---|---|---|---|---|---|---|---|---|---|
| `AcceptedHonorDuel.replay` | 2026-09-24 22-40-49 | 260918.75141.528314 | 12 | cs_day_p | Online | 2 | 11 | 3–2 | 10123 | 4 |
| `00bb.replay` | 2020-10-29 14-30-23 | 201009.60705.295428 | 10 | TrainStation_Dawn_P | Online | 3 | 13 | 4–2 | 8175 | 6 |

Both are online Soccar matches between human players: the header `PlayerStats` entries all have
`bBot = false`. One `00bb` player, "Outcast", appears in the network data but not in the header
`PlayerStats`, so its bot flag is unknown. The playlist id is the raw
`ProjectX.GRI_X:ReplicatedGamePlaylist` value; no name mapping is asserted here.

Selection: 10 candidate files from the same directory were decoded first. Excluded were
legacy-encoding replays (`002c`, `3d07e`: net version 0/absent), Hoops (`4742`), Rumble (`rl-255`),
private matches (`rl-256`, `EquippedTitleStatValue`) and the 2.4 MB `ClearedHonorDuel`, which would
exceed the 3 MB fixture budget.

The replays contain the in-game display names of the players, as published in the upstream
repository. Online platform ids are decoded into `PlayerTrack::online_id` but are not printed by
the tests.
