# snake

C++17 Snake with two modes: Stockfish (a cycle-based solver that clears any `n x n` board, `n` from 2 to 200) and a small DQN trained from scratch (10x10).

## build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Raylib 5.5 is already under `third_party/`.

## run

```sh
./build/snake
./build/snake --board 16
./build/snake --board 100
./build/snake --bench 1000
./build/snake --pure --watch
```

Controls are on the right panel (`N`, `Space`, `V`, `E`, `R`, `Esc`).
