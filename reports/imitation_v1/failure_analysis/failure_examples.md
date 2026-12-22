# BC Failure Analysis (bc_n500_seed0.zip on `test`)



Outcome counts across 120 maps: {'goal': 81, 'trap': 3, 'hazard': 2, 'timeout': 34}



### Failure 1: `static_maze_test_static_maze_f0059_v00` (static_maze)
- **Reason**: `timeout` | **Steps**: 100 (A*: 7) | **Revisit ratio**: 0.95 | **Has key**: False
- **Last 12 actions**: `['UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN']`
```text
# # # # # # # # # #
# . . . . . . . . #
# # . . # . . . # #
# . . . # . . . # #
# # # . . . . . . #
# . . . . . # . . #
# G . # A . . . . #
# . . . . . # . . #
# . # . . # . . . #
# # # # # # # # # #
```

### Failure 2: `static_maze_test_static_maze_f0059_v01` (static_maze)
- **Reason**: `timeout` | **Steps**: 100 (A*: 9) | **Revisit ratio**: 0.96 | **Has key**: False
- **Last 12 actions**: `['LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT', 'LEFT']`
```text
# # # # # # # # # #
# . . . . . . . . #
# # . . # . . . # #
# . . . # . . . # #
# # # . . . . . . #
# . . . . . # . . #
# . . # . . . . . #
# G . . . . # . . #
# . # . . # A . . #
# # # # # # # # # #
```

### Failure 3: `static_maze_test_static_maze_f0059_v02` (static_maze)
- **Reason**: `timeout` | **Steps**: 100 (A*: 8) | **Revisit ratio**: 0.92 | **Has key**: False
- **Last 12 actions**: `['UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN', 'UP', 'DOWN']`
```text
# # # # # # # # # #
# . . . . . . . . #
# # . . # . . . # #
# . . . # . . . # #
# # # . . . . . G #
# . . . . A # . . #
# . . # . . . . . #
# . . . . . # . . #
# . . . . # . . . #
# # # # # # # # # #
```

### Failure 4: `static_maze_test_static_maze_f0060_v02` (static_maze)
- **Reason**: `timeout` | **Steps**: 100 (A*: 8) | **Revisit ratio**: 0.96 | **Has key**: False
- **Last 12 actions**: `['RIGHT', 'LEFT', 'RIGHT', 'LEFT', 'RIGHT', 'LEFT', 'RIGHT', 'LEFT', 'RIGHT', 'LEFT', 'RIGHT', 'LEFT']`
```text
# # # # # # # # # #
# . . . . . . . . #
# . . . . . . G . #
# # # . # # # # # #
# . . . . . . A . #
# . . . . . . . . #
# . # # # . # # # #
# . . . . . . . . #
# . . . . . . . . #
# # # # # # # # # #
```
