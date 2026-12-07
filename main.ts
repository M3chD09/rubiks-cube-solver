import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';

const ALL = Array.from({ length: 18 }, (_, move) => move);
const PHASE2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const FACE = ALL.map(move => (move / 3) | 0);
const INVERSE = ALL.map(move => FACE[move] * 3 + 2 - move % 3);
const ENTER = ALL.filter(move => !PHASE2.includes(move));
const TURNS = ALL.map(move => new Cube().turn(move));
const TWISTS = 2187;
const FLIPS = 2048;
const SLICES = 495;
const PERMUTATIONS = 40320;
const COMBINATIONS = 70;
const INITIAL_WORK = 2_000_000;
const FALLBACK_WORK = 14_000_000;
// These limits are in counted search operations, including rejected candidates.
const SET_IMPROVEMENT_WORK = 1_080_000_000;
const WIDE_WORK = 17_000_000;
const QUICK_BRIDGE_WORK = 38_000_000;
const REFINE_WORK = 61_000_000;
const EXTENDED_BRIDGE_WORK = 350_000_000;
const STAGGERED_BRIDGE_WORK = 32_000_000;
const OFFSET_BRIDGE_WORK = 350_000_000;
const BALANCED_BRIDGE_WORK = 34_000_000;
const RESCUE_BRIDGE_WORK = 120_000_000;
const POLISH_WORK = 1_500_000;
const FULL_SCORE_LENGTH = 14;

// Turns of opposite faces commute. Keep just one order for adjacent opposite faces.
function continuations(moves) {
  return Array.from({ length: 7 }, (_, last) => Uint8Array.from(moves.filter(move =>
    FACE[move] !== last && (last < 3 || last === 6 || FACE[move] !== last - 3))));
}

const NEXT1 = continuations(ALL);
const NEXT_FACE = Array.from({ length: 6 }, (_, face) => ALL.filter(move => FACE[move] !== face));
const NEXT_ENTER = continuations(ENTER);
const NEXT2 = continuations(PHASE2).map(moves => Uint8Array.from(moves, move => PHASE2.indexOf(move)));
const NEXT2_FACE = PHASE2.map(move => FACE[move]);

const POPCOUNT = new Uint8Array(1 << 12);
for (let mask = 1; mask < POPCOUNT.length; mask++) POPCOUNT[mask] = POPCOUNT[mask >> 1] + (mask & 1);

function rankPermutation(values, size) {
  let rank = 0;
  let used = 0;
  for (let i = 0; i < size; i++) {
    const bit = 1 << values[i];
    rank = rank * (size - i) + values[i] - POPCOUNT[used & (bit - 1)];
    used |= bit;
  }
  return rank;
}

function unrankPermutation(rank, values) {
  for (let i = values.length - 1; i >= 0; i--) {
    const base = values.length - i;
    values[i] = rank % base;
    rank = (rank / base) | 0;
    for (let j = i + 1; j < values.length; j++) if (values[j] >= values[i]) values[j]++;
  }
}

function inversePermutationRanks(size, count) {
  const inverse = new Uint16Array(count);
  const forward = new Uint8Array(size);
  const back = new Uint8Array(size);
  for (let rank = 0; rank < count; rank++) {
    unrankPermutation(rank, forward);
    for (let pos = 0; pos < size; pos++) back[forward[pos]] = pos;
    inverse[rank] = rankPermutation(back, size);
  }
  return inverse;
}

const SLICE_MASKS = [];
const MASK_RANK = new Uint16Array(1 << 12);
for (let mask = 0; mask < MASK_RANK.length; mask++) {
  if (POPCOUNT[mask] !== 4) continue;
  MASK_RANK[mask] = SLICE_MASKS.length;
  SLICE_MASKS.push(mask);
}
const SOLVED_SLICE = MASK_RANK[0xf00];

function edgeGroup(edges, first) {
  let mask = 0;
  const perm = [];
  for (let pos = 0; pos < edges.length; pos++) {
    const piece = edges[pos] - first;
    if (piece < 0 || piece >= 4) continue;
    mask |= 1 << pos;
    perm.push(piece);
  }
  return MASK_RANK[mask] * 24 + rankPermutation(perm, 4);
}

function rankOrientation(values, base) {
  let rank = 0;
  for (let i = 0; i < values.length - 1; i++) rank = rank * base + values[i];
  return rank;
}

function orientationMoves(size, base, pieces, orientation) {
  const table = new Uint16Array(size * 18);
  const values = new Uint8Array(TURNS[0][pieces].length);
  for (let index = 0; index < size; index++) {
    let sum = 0;
    let digits = index;
    for (let i = values.length - 2; i >= 0; i--) {
      values[i] = digits % base;
      digits = (digits / base) | 0;
      sum += values[i];
    }
    values[values.length - 1] = (base - sum % base) % base;
    for (const move of ALL) {
      const turn = TURNS[move];
      let next = 0;
      for (let i = 0; i < values.length - 1; i++) {
        next = next * base + (values[turn[pieces][i]] + turn[orientation][i]) % base;
      }
      table[index * 18 + move] = next;
    }
  }
  return table;
}

function groupMoves() {
  const group = new Uint16Array(SLICES * 24 * 18);
  const slice = new Uint16Array(SLICES * 18);
  const perm = new Uint8Array(4);
  const next = new Uint8Array(4);
  const source = new Uint8Array(4);
  for (let index = 0; index < SLICES; index++) {
    const mask = SLICE_MASKS[index];
    for (const move of ALL) {
      let movedMask = 0;
      let count = 0;
      for (let pos = 0; pos < 12; pos++) {
        const from = 1 << TURNS[move].ep[pos];
        if ((mask & from) === 0) continue;
        movedMask |= 1 << pos;
        source[count++] = POPCOUNT[mask & (from - 1)];
      }
      const destination = MASK_RANK[movedMask];
      slice[index * 18 + move] = destination;
      for (let p = 0; p < 24; p++) {
        unrankPermutation(p, perm);
        for (let i = 0; i < 4; i++) next[i] = perm[source[i]];
        group[(index * 24 + p) * 18 + move] = destination * 24 + rankPermutation(next, 4);
      }
    }
  }
  return { group, slice };
}

function pairedDistances(a, b, sizeB, moveCount, goalA = 0, goalB = 0) {
  const distance = new Uint8Array(a.length / moveCount * sizeB).fill(255);
  const queue = new Uint32Array(distance.length);
  queue[0] = goalA * sizeB + goalB;
  distance[queue[0]] = 0;
  let write = 1;
  for (let read = 0; read < write; read++) {
    const state = queue[read];
    const offsetA = ((state / sizeB) | 0) * moveCount;
    const offsetB = (state % sizeB) * moveCount;
    const depth = distance[state] + 1;
    for (let move = 0; move < moveCount; move++) {
      const next = a[offsetA + move] * sizeB + b[offsetB + move];
      if (distance[next] !== 255) continue;
      distance[next] = depth;
      queue[write++] = next;
    }
  }
  return distance;
}

const SUFFIX_LENGTH = 7;
const SUFFIX_KEY_BITS = 10;
const SUFFIX_FILTER_MASK = (1 << 24) - 1;
const YAW_FACE = [0, 2, 4, 3, 5, 1];
const YAW_MOVES = [ALL];
for (let yaw = 1; yaw < 4; yaw++) YAW_MOVES.push(YAW_MOVES[yaw - 1].map(move => YAW_FACE[FACE[move]] * 3 + move % 3));

function yawOrientations(size, base, length) {
  const tables = Array.from({ length: 4 }, () => new Uint16Array(size));
  const values = new Uint8Array(length);
  for (let state = 0; state < size; state++) {
    let digits = state;
    let sum = 0;
    for (let i = length - 2; i >= 0; i--) {
      values[i] = digits % base;
      sum += values[i];
      digits = (digits / base) | 0;
    }
    values[length - 1] = (base - sum % base) % base;
    for (let yaw = 0; yaw < 4; yaw++) {
      let next = 0;
      for (let i = 0; i < length - 1; i++) next = next * base + values[(i & ~3) + ((i - yaw) & 3)];
      tables[yaw][state] = next;
    }
  }
  return tables;
}

function makePhase1Canonical() {
  const twists = yawOrientations(TWISTS, 3, 8);
  const flips = yawOrientations(FLIPS, 2, 12);
  const slices = Array.from({ length: 4 }, () => new Uint16Array(SLICES));
  const sliceFlip = new Uint16Array(SLICES);
  for (let i = 0; i < SLICES; i++) {
    const mask = SLICE_MASKS[i];
    for (let yaw = 0; yaw < 4; yaw++) {
      let next = 0;
      for (let pos = 0; pos < 12; pos++) if (mask & (1 << pos)) next |= 1 << ((pos & ~3) + ((pos + yaw) & 3));
      slices[yaw][i] = MASK_RANK[next];
    }
    // A quarter yaw interchanges the R/L and F/B sticker conventions for
    // middle-layer edges. Flip the rank bits where exactly one of piece and
    // position is in that layer.
    for (let pos = 0; pos < 11; pos++) if ((mask ^ 0xf00) & (1 << pos)) sliceFlip[i] |= 1 << (10 - pos);
  }
  // Most corner orientations pick a unique yaw before the edges are compared.
  const uniqueYaw = new Int8Array(TWISTS).fill(-1);
  const leastTwist = new Uint16Array(TWISTS);
  for (let twist = 0; twist < TWISTS; twist++) {
    let minimum = TWISTS;
    for (let yaw = 0; yaw < 4; yaw++) {
      const candidate = twists[yaw][twist];
      if (candidate === minimum) uniqueYaw[twist] = -1;
      if (candidate < minimum) {
        minimum = candidate;
        uniqueYaw[twist] = yaw;
      }
    }
    leastTwist[twist] = minimum;
  }
  return (twist, flip, slice) => {
    const yaw = uniqueYaw[twist];
    if (yaw >= 0) {
      const s = slices[yaw][slice];
      const f = flips[yaw][flip] ^ ((yaw & 1) ? sliceFlip[s] : 0);
      return ((leastTwist[twist] * FLIPS + f) * SLICES + s) * 4 + yaw;
    }
    let bestTwist = twist;
    let bestRest = flip * SLICES + slice;
    let rotation = 0;
    for (let yaw = 1; yaw < 4; yaw++) {
      const t = twists[yaw][twist];
      if (t > bestTwist) continue;
      const s = slices[yaw][slice];
      const f = flips[yaw][flip] ^ ((yaw & 1) ? sliceFlip[s] : 0);
      const rest = f * SLICES + s;
      if (t === bestTwist && rest >= bestRest) continue;
      bestTwist = t;
      bestRest = rest;
      rotation = yaw;
    }
    return (bestTwist * FLIPS * SLICES + bestRest) * 4 + rotation;
  };
}

function suffixHash(key) {
  // This is a bijection on 32-bit keys. The bucket and low bits together identify the state.
  return Math.imul(key ^ (key >>> 16), 0x9e3779b1) >>> 0;
}

function phase1Suffixes(twistMove, flipMove, sliceMove, length, canonical) {
  const terminal = [3, 5];
  const previous = Array.from({ length: 6 }, (_, face) => ALL.filter(move =>
    FACE[move] !== face && FACE[move] !== face + 3));
  const beforeTerminal = ALL.filter(move => FACE[move] !== FACE[terminal[0]]);
  let counts = [1, 1, 1, 1, 1, 1];
  for (let depth = 0; depth < length - 2; depth++) {
    counts = previous.map(moves => moves.reduce((sum, move) => sum + counts[FACE[move]], 0));
  }
  const size = terminal.length * beforeTerminal.reduce((sum, move) => sum + counts[FACE[move]], 0);
  const keyBits = SUFFIX_KEY_BITS + 2 * (SUFFIX_LENGTH - length);
  const keyMask = (1 << keyBits) - 1;
  const bucketCount = 2 ** (32 - keyBits);
  const buckets = new Uint32Array(bucketCount + 1);
  const keys = new Uint16Array(size);
  const words = new Uint32Array(size);
  const occupied = new Uint8Array((SUFFIX_FILTER_MASK + 1) / 8);
  // The seven-turn table needs a second filter to keep most misses out of the buckets.
  const upperOccupied = length === SUFFIX_LENGTH ? new Uint8Array(occupied.length) : null;
  // Keep keys in traversal order so the fill pass only has to replay the words.
  const hashes = new Uint32Array(size);
  const rotations = new Uint8Array(Math.ceil(size / 4));
  let row = 0;

  function index(twist, flip, slice, left, last) {
    const t = twist * 18;
    const f = flip * 18;
    const s = slice * 18;
    const moves = last === 6 ? terminal : left === length - 1 ? beforeTerminal : previous[last];
    if (left === 1) {
      for (const move of moves) {
        const back = INVERSE[move];
        const representative = canonical(twistMove[t + back], flipMove[f + back], sliceMove[s + back]);
        const key = suffixHash((representative / 4) >>> 0);
        hashes[row] = key;
        rotations[row >>> 2] |= (representative & 3) << ((row & 3) * 2);
        row++;
        buckets[key >>> keyBits]++;
        const bit = key & SUFFIX_FILTER_MASK;
        occupied[bit >>> 3] |= 1 << (bit & 7);
        if (upperOccupied) upperOccupied[key >>> 11] |= 1 << ((key >>> 8) & 7);
      }
      return;
    }
    for (const move of moves) {
      const back = INVERSE[move];
      index(twistMove[t + back], flipMove[f + back], sliceMove[s + back], left - 1, FACE[move]);
    }
  }

  function fill(left, last, word) {
    const moves = last === 6 ? terminal : left === length - 1 ? beforeTerminal : previous[last];
    const prefix = word * 18;
    if (left === 1) {
      for (const move of moves) {
        const key = hashes[row];
        const rotation = (rotations[row >>> 2] >>> ((row & 3) * 2)) & 3;
        const slot = --buckets[key >>> keyBits];
        keys[slot] = key & keyMask;
        words[slot] = (prefix + move) * 4 + rotation;
        row++;
      }
      return;
    }
    for (const move of moves) fill(left - 1, FACE[move], prefix + move);
  }

  // A yaw around U/D can send any terminal quarter turn to R or R'. Keep
  // that terminal move fixed when ordering commuting opposite turns.
  index(0, 0, SOLVED_SLICE, length, 6);
  for (let i = 1; i < bucketCount; i++) buckets[i] += buckets[i - 1];
  buckets[bucketCount] = size;
  row = 0;
  fill(length, 6, 0);
  return { buckets, keys, words, occupied, upperOccupied, keyBits, keyMask };
}

function phase2Tables(group) {
  const cornerAll = new Uint16Array(PERMUTATIONS * 18);
  const corner = new Uint16Array(PERMUTATIONS * 10);
  const edge = new Uint16Array(PERMUTATIONS * 10);
  const edgeCombination = new Uint8Array(PERMUTATIONS);
  const combination = new Uint8Array(COMBINATIONS * 10);
  const slice = new Uint8Array(24 * 10);
  const merge = new Uint16Array((COMBINATIONS * 24) ** 2);
  const perm = new Uint8Array(8);
  const next = new Uint8Array(8);

  for (let rank = 0; rank < PERMUTATIONS; rank++) {
    unrankPermutation(rank, perm);
    const first = edgeGroup(perm, 0);
    const second = edgeGroup(perm, 4);
    edgeCombination[rank] = (first / 24) | 0;
    merge[first * COMBINATIONS * 24 + second] = rank;
    for (const move of ALL) {
      for (let pos = 0; pos < 8; pos++) next[pos] = perm[TURNS[move].cp[pos]];
      cornerAll[rank * 18 + move] = rankPermutation(next, 8);
    }
    for (let m = 0; m < PHASE2.length; m++) {
      const move = PHASE2[m];
      corner[rank * 10 + m] = cornerAll[rank * 18 + move];
      for (let pos = 0; pos < 8; pos++) next[pos] = perm[TURNS[move].ep[pos]];
      edge[rank * 10 + m] = rankPermutation(next, 8);
    }
  }
  for (let state = 0; state < COMBINATIONS; state++) {
    for (let m = 0; m < PHASE2.length; m++) combination[state * 10 + m] = (group[state * 24 * 18 + PHASE2[m]] / 24) | 0;
  }
  for (let p = 0; p < 24; p++) {
    for (let m = 0; m < PHASE2.length; m++) slice[p * 10 + m] = group[(SOLVED_SLICE * 24 + p) * 18 + PHASE2[m]] % 24;
  }
  return {
    cornerAll, corner, edge, edgeCombination, slice, merge,
    cornerSlice: pairedDistances(corner, slice, 24, 10),
    edgeSlice: pairedDistances(edge, slice, 24, 10),
    cornerCombination: pairedDistances(corner, combination, COMBINATIONS, 10),
  };
}

const PHASE2_RADIUS = 7;
const PHASE2_HASH_MASK = (1 << 21) - 1;

function phase2Key(cp, ep, sp) {
  return (cp * PERMUTATIONS + ep) * 24 + sp + 1;
}

function phase2Slot(key) {
  const low = key >>> 0;
  const high = (key / 0x100000000) | 0;
  return Math.imul(low ^ (low >>> 16) ^ (high * 0x5bd1e995), 0x9e3779b1) & PHASE2_HASH_MASK;
}

function shortPhase2Distances(corner, edge, slice) {
  const keys = new Float64Array(PHASE2_HASH_MASK + 1);
  const distances = new Uint8Array(keys.length);
  const queue = new Float64Array(keys.length / 2);
  let write = 0;

  function insert(key, depth) {
    let slot = phase2Slot(key);
    while (keys[slot] !== 0) {
      if (keys[slot] === key) return;
      slot = (slot + 1) & PHASE2_HASH_MASK;
    }
    if (write === queue.length) throw new Error('phase-two distance table is too small');
    keys[slot] = key;
    distances[slot] = depth;
    queue[write++] = key;
  }

  insert(1, 0);
  let read = 0;
  for (let depth = 1; depth <= PHASE2_RADIUS; depth++) {
    const end = write;
    while (read < end) {
      const state = queue[read++] - 1;
      const permutations = (state / 24) | 0;
      const cp = ((permutations / PERMUTATIONS) | 0) * 10;
      const ep = (permutations % PERMUTATIONS) * 10;
      const sp = (state % 24) * 10;
      for (let m = 0; m < 10; m++) insert(phase2Key(corner[cp + m], edge[ep + m], slice[sp + m]), depth);
    }
  }

  return (cp, ep, sp) => {
    const key = phase2Key(cp, ep, sp);
    let slot = phase2Slot(key);
    while (keys[slot] !== 0) {
      if (keys[slot] === key) return distances[slot];
      slot = (slot + 1) & PHASE2_HASH_MASK;
    }
    return PHASE2_RADIUS + 1;
  };
}

// Cycle the x, y and z axes. Turning a relabelled face uses the same turn power.
const NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const RIGHT = [[1, 0, 0], [0, 0, -1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0]];
const DOWN = [[0, 0, 1], [0, -1, 0], [0, -1, 0], [0, 0, -1], [0, -1, 0], [0, -1, 0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const rotateVector = ([x, y, z]) => [z, x, y];
const ROTATED_FACE = NORMAL.map(normal => NORMAL.findIndex(face => dot(rotateVector(normal), face) === 1));
const ROTATED_FACELET = Array.from({ length: 54 }, (_, i) => {
  const from = (i / 9) | 0;
  const to = ROTATED_FACE[from];
  const row = ((i % 9) / 3) | 0;
  const col = i % 3;
  const direction = rotateVector(RIGHT[from].map((axis, j) => axis * (col - 1) + DOWN[from][j] * (row - 1)));
  return to * 9 + (dot(direction, DOWN[to]) + 1) * 3 + dot(direction, RIGHT[to]) + 1;
});

function rotate(cube) {
  const facelets = cube.toFacelets();
  const rotated = [];
  for (let i = 0; i < facelets.length; i++) rotated[ROTATED_FACELET[i]] = FACES[ROTATED_FACE[FACES.indexOf(facelets[i])]];
  return Cube.fromFacelets(rotated.join(''));
}

function invert(cube) {
  const inverse = new Cube();
  for (let i = 0; i < 8; i++) {
    inverse.cp[cube.cp[i]] = i;
    inverse.co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inverse.ep[cube.ep[i]] = i;
    inverse.eo[cube.ep[i]] = cube.eo[i];
  }
  return inverse;
}

function coordinates(cube, reverse, moveMap, tail) {
  const middle = edgeGroup(cube.ep, 8);
  return {
    reverse, moveMap, middle, tail,
    twist: rankOrientation(cube.co, 3), flip: rankOrientation(cube.eo, 2),
    slice: (middle / 24) | 0, corner: rankPermutation(cube.cp, 8),
    first: edgeGroup(cube.ep, 0), second: edgeGroup(cube.ep, 4),
  };
}

function plainViews(cube) {
  const result = [];
  let moveMap = ALL.slice();
  for (let axis = 0; axis < 3; axis++) {
    for (const reverse of [false, true]) {
      const state = reverse ? invert(cube) : cube;
      result.push({ state, reverse, moveMap });
    }
    cube = rotate(cube);
    moveMap = ALL.map(move => moveMap[ROTATED_FACE.indexOf(FACE[move]) * 3 + move % 3]);
  }
  return result;
}

// A left multiplication by a short prefix adds that prefix to the end of the solution.
// A tail starting with a phase-two move can instead leave that move in phase two.
const TAILS = [[], ENTER.map(move => ({ tail: [move], prefix: TURNS[move] }))];
for (let length = 2; length <= 3; length++) {
  const tails = [];
  for (const { tail, prefix } of TAILS[length - 1]) {
    for (const move of NEXT1[FACE[tail[tail.length - 1]]]) {
      const extended = prefix.clone().cornerMultiply(TURNS[move]).edgeMultiply(TURNS[move]);
      tails.push({ tail: [...tail, move], prefix: extended });
    }
  }
  TAILS.push(tails);
}

function views(cube, maxTail) {
  const plain = plainViews(cube);
  const layers = [plain.map(({ state, reverse, moveMap }) => coordinates(state, reverse, moveMap, []))];
  for (let length = 1; length <= maxTail; length++) {
    const layer = [];
    for (const { state, reverse, moveMap } of plain) {
      for (const { tail, prefix } of TAILS[length]) {
        const premoved = prefix.clone().cornerMultiply(state).edgeMultiply(state);
        layer.push(coordinates(premoved, reverse, moveMap, tail));
      }
    }
    layers.push(layer);
  }
  return layers;
}

function rightOrientations(size, base, permutation, offset) {
  const table = new Uint16Array(size);
  const values = new Uint8Array(permutation.length);
  for (let state = 0; state < size; state++) {
    let digits = state;
    let sum = 0;
    for (let i = values.length - 2; i >= 0; i--) {
      values[i] = digits % base;
      sum += values[i];
      digits = (digits / base) | 0;
    }
    values[values.length - 1] = (base - sum % base) % base;
    let next = 0;
    for (let i = 0; i < values.length - 1; i++) next = next * base + (values[permutation[i]] + offset[i]) % base;
    table[state] = next;
  }
  return table;
}

function rightPhase1(cube) {
  const slice = Uint16Array.from(SLICE_MASKS, mask => {
    let next = 0;
    for (let pos = 0; pos < 12; pos++) if (mask & (1 << cube.ep[pos])) next |= 1 << pos;
    return MASK_RANK[next];
  });
  return { slice, twist: rightOrientations(TWISTS, 3, cube.cp, cube.co), flip: rightOrientations(FLIPS, 2, cube.ep, cube.eo) };
}

function suffixTurnMasks(orientationMove, sliceMove, distance) {
  const masks = new Uint32Array(distance.length);
  for (let orientation = 0; orientation < orientationMove.length / 18; orientation++) {
    for (let s = 0; s < SLICES; s++) {
      let mask = 0;
      for (const move of ALL) {
        const back = INVERSE[move];
        const t1 = orientationMove[orientation * 18 + back];
        const s1 = sliceMove[s * 18 + back];
        if (distance[t1 * SLICES + s1] <= SUFFIX_LENGTH) mask |= 1 << move;
      }
      masks[orientation * SLICES + s] = mask;
    }
  }
  return masks;
}

function makeSolver() {
  const twistMove = orientationMoves(TWISTS, 3, 'cp', 'co');
  const flipMove = orientationMoves(FLIPS, 2, 'ep', 'eo');
  const { group, slice: sliceMove } = groupMoves();
  const twistSlice = pairedDistances(twistMove, sliceMove, SLICES, 18, 0, SOLVED_SLICE);
  const flipSlice = pairedDistances(flipMove, sliceMove, SLICES, 18, 0, SOLVED_SLICE);
  const twistFlip = pairedDistances(twistMove, flipMove, FLIPS, 18);
  const twistRetreat = suffixTurnMasks(twistMove, sliceMove, twistSlice);
  const flipRetreat = suffixTurnMasks(flipMove, sliceMove, flipSlice);
  const canonical = makePhase1Canonical();
  const suffixes = phase1Suffixes(twistMove, flipMove, sliceMove, SUFFIX_LENGTH, canonical);
  const bridgeSix = phase1Suffixes(twistMove, flipMove, sliceMove, 6, canonical);
  const bridgeFive = phase1Suffixes(twistMove, flipMove, sliceMove, 5, canonical);
  const { cornerAll, corner, edge, edgeCombination, slice, merge, cornerSlice, edgeSlice, cornerCombination } = phase2Tables(group);
  const shortPhase2 = shortPhase2Distances(corner, edge, slice);
  const inverse8 = inversePermutationRanks(8, PERMUTATIONS);
  const inverse4 = inversePermutationRanks(4, 24);
  const cornerMinimum = new Uint8Array(PERMUTATIONS).fill(255);
  for (let cp = 0; cp < PERMUTATIONS; cp++) {
    for (let sp = 0; sp < 24; sp++) cornerMinimum[cp] = Math.min(cornerMinimum[cp], cornerSlice[cp * 24 + sp]);
  }

  const path = new Uint8Array(32);
  let current;
  let best;
  let bestLength;
  let remaining;
  let firstSolution;
  let lengthLimit;

  function depth2(cp, ep, sp, left, depth, last) {
    if (left === 0) return (cp | ep | sp) === 0;
    if (left <= PHASE2_RADIUS && shortPhase2(cp, ep, sp) > left) {
      remaining -= 4;
      return false;
    }
    const next = NEXT2[last];
    remaining -= next.length;
    if (remaining < 0) return false;
    const c = cp * 10;
    const e = ep * 10;
    const s = sp * 10;
    for (let i = 0; i < next.length; i++) {
      const move = next[i];
      const c1 = corner[c + move];
      const s1 = slice[s + move];
      if (cornerSlice[c1 * 24 + s1] >= left) continue;
      const e1 = edge[e + move];
      if (edgeSlice[e1 * 24 + s1] >= left || cornerCombination[c1 * COMBINATIONS + edgeCombination[e1]] >= left) continue;
      path[depth] = PHASE2[move];
      if (depth2(c1, e1, s1, left - 1, depth + 1, NEXT2_FACE[move])) return true;
      if (remaining < 0) return false;
    }
    return false;
  }

  function finish(depth, last) {
    // A subgroup hit has an extra cost. Count it even when the phase-two bounds reject it.
    remaining -= 32 + depth * 6;
    if (remaining < 0) return;
    let cp = current.corner;
    let sp = current.middle;
    for (let i = 0; i < depth; i++) {
      const move = path[i];
      cp = cornerAll[cp * 18 + move];
      sp = group[sp * 18 + move];
    }
    sp %= 24;
    let lower = cornerSlice[cp * 24 + sp];
    if (depth + lower >= lengthLimit) return;
    let a = current.first;
    let b = current.second;
    for (let i = 0; i < depth; i++) {
      const move = path[i];
      a = group[a * 18 + move];
      b = group[b * 18 + move];
    }
    const ep = merge[a * COMBINATIONS * 24 + b];
    lower = Math.max(lower, edgeSlice[ep * 24 + sp], cornerCombination[cp * COMBINATIONS + edgeCombination[ep]]);
    if (lower <= PHASE2_RADIUS && depth + lower < lengthLimit) lower = Math.max(lower, shortPhase2(cp, ep, sp));
    for (let left = lower; depth + left < lengthLimit && remaining >= 0; left++) {
      if (!depth2(cp, ep, sp, left, depth, firstSolution ? 6 : last)) continue;
      const moves = [];
      for (let i = 0; i < depth + left; i++) appendMove(moves, path[i]);
      for (const move of current.tail) appendMove(moves, move);
      if (moves.length >= bestLength) return;
      best = moves.map(move => current.moveMap[move]);
      if (current.reverse) best = best.reverse().map(move => INVERSE[move]);
      bestLength = best.length;
      lengthLimit = bestLength - current.tail.length;
      return;
    }
  }

  function appendMove(moves, move) {
    const face = FACE[move];
    let index = moves.length - 1;
    if (FACE[moves[index]] % 3 === face % 3 && FACE[moves[index]] !== face) index--;
    const previous = moves[index];
    if (FACE[previous] !== face) {
      moves.push(move);
      return;
    }
    const power = (previous % 3 + move % 3 + 2) % 4;
    if (power === 0) moves.splice(index, 1);
    else moves[index] = face * 3 + power - 1;
  }

  function joinSuffix(twist, flip, sliceIndex, depth, last) {
    const { buckets, keys, words, occupied, keyBits, keyMask } = suffixes;
    const representative = canonical(twist, flip, sliceIndex);
    const key = suffixHash((representative / 4) >>> 0);
    const bit = key & SUFFIX_FILTER_MASK;
    remaining -= 10;
    if ((occupied[bit >>> 3] & (1 << (bit & 7))) === 0) return;
    if ((suffixes.upperOccupied[key >>> 11] & (1 << ((key >>> 8) & 7))) === 0) return;
    const bucket = key >>> keyBits;
    const end = buckets[bucket + 1];
    const start = buckets[bucket];
    remaining -= end - start;
    for (let i = start; i < end && remaining >= 0; i++) {
      if (keys[i] !== (key & keyMask)) continue;
      const rotation = YAW_MOVES[(words[i] - representative) & 3];
      let word = words[i] >>> 2;
      const face = FACE[rotation[word % 18]];
      if (face === last) continue;
      for (let j = 0; j < SUFFIX_LENGTH; j++) {
        path[depth + j] = rotation[word % 18];
        word = (word / 18) | 0;
      }
      finish(depth + SUFFIX_LENGTH, FACE[path[depth + SUFFIX_LENGTH - 1]]);
      if ((firstSolution && best) || depth + SUFFIX_LENGTH >= lengthLimit) return;
    }
  }

  function depth1(twist, flip, sliceIndex, left, depth, last) {
    if (left === 0) {
      finish(depth, last);
      return;
    }
    if (left === SUFFIX_LENGTH) {
      joinSuffix(twist, flip, sliceIndex, depth, last);
      return;
    }
    const next = left === 1 ? NEXT_ENTER[last] : NEXT1[last];
    remaining -= next.length;
    if (remaining < 0) return;
    const t = twist * 18;
    const f = flip * 18;
    const s = sliceIndex * 18;
    for (let i = 0; i < next.length; i++) {
      const move = next[i];
      const s1 = sliceMove[s + move];
      const t1 = twistMove[t + move];
      if (twistSlice[t1 * SLICES + s1] >= left) continue;
      const f1 = flipMove[f + move];
      if (flipSlice[f1 * SLICES + s1] >= left || twistFlip[t1 * FLIPS + f1] >= left) continue;
      path[depth] = move;
      depth1(t1, f1, s1, left - 1, depth + 1, FACE[move]);
      if (remaining < 0 || (firstSolution && best) || depth + left >= lengthLimit) return;
    }
  }

  function lowerBound(view) {
    const { twist, flip, slice } = view;
    return Math.max(twistSlice[twist * SLICES + slice], flipSlice[flip * SLICES + slice], twistFlip[twist * FLIPS + flip]);
  }

  function search(view, depth) {
    current = view;
    lengthLimit = bestLength - view.tail.length;
    if (depth < lengthLimit && depth >= lowerBound(view)) depth1(view.twist, view.flip, view.slice, depth, 0, 6);
  }

  function searchPrefix(view, depth, move) {
    current = view;
    lengthLimit = bestLength - view.tail.length;
    if (depth >= lengthLimit) return;
    const twist = twistMove[view.twist * 18 + move];
    const flip = flipMove[view.flip * 18 + move];
    const slice = sliceMove[view.slice * 18 + move];
    remaining -= 1;
    if (twistSlice[twist * SLICES + slice] >= depth || flipSlice[flip * SLICES + slice] >= depth || twistFlip[twist * FLIPS + flip] >= depth) return;
    path[0] = move;
    depth1(twist, flip, slice, depth - 1, 1, FACE[move]);
  }

  function firstAnswer(view) {
    for (let depth = lowerBound(view); !best && remaining >= 0 && depth <= 12; depth++) search(view, depth);
  }

  function seed(cube) {
    if (cube.isSolved()) return [];
    const byTailLength = views(cube, 0);
    const original = byTailLength[0][0];
    best = null;
    bestLength = 25;
    firstSolution = true;
    for (const view of byTailLength[0]) {
      remaining = INITIAL_WORK;
      firstAnswer(view);
      if (best) break;
    }
    if (!best) {
      // Use the full phase-one and phase-two diameter bounds if the quick pass failed.
      bestLength = 31;
      remaining = FALLBACK_WORK;
      firstAnswer(original);
    }
    if (!best) throw new Error('no solution found');
    return best;
  }

  function* candidateSearches(byTailLength, maxDepth) {
    for (let depth = 0; depth <= maxDepth; depth++) {
      const count = depth < 13 ? 1 : 24;
      for (let batch = 0; batch < count; batch++) {
        for (let tailLength = 0; tailLength < byTailLength.length; tailLength++) {
          const layer = byTailLength[tailLength];
          const d1 = depth - tailLength;
          const start = Math.ceil(layer.length * batch / count);
          const end = Math.ceil(layer.length * (batch + 1) / count);
          for (let i = start; i < end; i++) {
            const view = layer[i];
            if (d1 < lowerBound(view)) continue;
            if (d1 < 11) {
              yield { view, d1, move: -1 };
            } else {
              for (const move of ALL) yield { view, d1, move };
            }
          }
        }
      }
    }
  }

  function* longerTails(cube) {
    const plain = plainViews(cube);
    // Stream four-turn tails across all axes. A fixed sample at five turns
    // covers additional parts of the search without materializing a large tree.
    for (const depth of [8, 9, 10]) {
      for (const { tail, prefix } of TAILS[3]) {
        for (const next of NEXT1[FACE[tail[2]]]) {
          const four = [...tail, next];
          const composed = prefix.clone().cornerMultiply(TURNS[next]).edgeMultiply(TURNS[next]);
          for (const { state, reverse, moveMap } of plain) {
            const premoved = composed.clone().cornerMultiply(state).edgeMultiply(state);
            yield { view: coordinates(premoved, reverse, moveMap, four), d1: depth, move: -1 };
          }
          if (depth === 8 || (tail[0] + tail[1] * 3 + tail[2] * 5 + next) % 5 !== 0) continue;
          for (const last of NEXT1[FACE[next]]) {
            const five = [...four, last];
            const extended = composed.clone().cornerMultiply(TURNS[last]).edgeMultiply(TURNS[last]);
            for (const { state, reverse, moveMap } of plain) {
              const premoved = extended.clone().cornerMultiply(state).edgeMultiply(state);
              yield { view: coordinates(premoved, reverse, moveMap, five), d1: depth - 1, move: -1 };
            }
          }
        }
      }
    }
  }

  function learn(cube, maxTail = 3, maxDepth = 16) {
    return candidateSearches(views(cube, maxTail), maxDepth);
  }

  function* deepViews(cube) {
    for (const view of views(cube, 0)[0].reverse()) {
      for (let move = 17; move >= 0; move--) yield { view, d1: 13, move };
    }
  }

  function refine(cube, incumbent, allowance) {
    const initial = improve(deepViews(cube), incumbent, Math.min(65_000_000, allowance), 18);
    if (initial.moves.length < 19 || initial.spent >= allowance) return initial;
    let answer = initial.moves;
    let spent = initial.spent;
    const pool = [answer];
    firstSolution = true;
    for (const view of views(cube, 0)[0]) {
      const work = Math.min(500_000, allowance - spent);
      if (work <= 0) break;
      best = null;
      bestLength = 25;
      remaining = work;
      firstAnswer(view);
      spent += work - Math.max(0, remaining);
      if (best) pool.push(best);
    }
    firstSolution = false;
    // Combine openings and endings from independently solved orientations.
    // Search the middle in all three axes, bounding its length by the cost
    // of both fixed ends. Reassemble only complete middle solutions.
    for (const [p, t] of [[3, 3], [4, 2], [2, 4], [4, 4], [5, 3], [3, 5]]) {
      const seen = new Set();
      for (const opening of pool) for (const ending of pool) {
        const work = Math.min(240_000, allowance - spent);
        if (work <= 0) return { moves: answer, spent };
        const prefix = opening.slice(0, p), tail = ending.slice(-t);
        const key = `${prefix}/${tail}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const state = new Cube().apply(tail).cornerMultiply(cube).edgeMultiply(cube).apply(prefix);
        best = null;
        bestLength = answer.length - p - t;
        remaining = work;
        const roots = views(state, 0)[0];
        for (let d = 0; d < bestLength && remaining > 0; d++) {
          for (const view of roots) {
            if (remaining <= 0) break;
            search(view, d);
          }
        }
        spent += work - Math.max(0, remaining);
        if (best) {
          const moves = [];
          for (const m of [...prefix, ...best, ...tail]) appendMove(moves, m);
          answer = moves;
        }
      }
    }
    return { moves: answer, spent };
  }

  function improve(candidates, incumbent, allowance, target) {
    if (allowance <= 0 || incumbent.length <= target) return { moves: incumbent, spent: 0 };
    best = incumbent;
    bestLength = incumbent.length;
    firstSolution = false;
    remaining = allowance;
    while (remaining > 0 && bestLength > target) {
      const job = candidates.next();
      if (job.done) break;
      const { view, d1, move } = job.value;
      remaining -= 1;
      if (d1 + view.tail.length >= bestLength) continue;
      if (move === -1) search(view, d1);
      else searchPrefix(view, d1, move);
    }
    return { moves: best, spent: allowance - Math.max(0, remaining) };
  }

  function polish(incumbent, allowance) {
    let moves = incumbent;
    let spent = 0;
    // Re-solve overlapping sections with the outside moves fixed. The original
    // section is a valid incumbent, including when this pass reaches its work limit.
    for (let trim = 2; trim <= 6 && spent < allowance && moves.length > 15; trim++) {
      for (let left = 0; left <= trim && spent < allowance; left++) {
        const right = moves.length - trim + left;
        const section = moves.slice(left, right);
        const state = new Cube().apply(section.slice().reverse().map(move => INVERSE[move]));
        const result = improve(learn(state, 1, 12), section, Math.min(650_000, allowance - spent), 0);
        spent += result.spent;
        if (result.moves.length === section.length) continue;
        const combined = [];
        for (const move of [...moves.slice(0, left), ...result.moves, ...moves.slice(right)]) appendMove(combined, move);
        moves = combined;
      }
    }
    return { moves, spent };
  }

  const identity = new Cube();
  const prefixCorner = new Uint8Array(8);
  const prefixEdge = new Uint8Array(12);
  const tailCorner = new Uint8Array(8);
  const tailEdge = new Uint8Array(12);
  const joined = new Uint8Array(12);
  const scratch = new Uint8Array(12);
  const bridgeTail = new Uint8Array(8);

  function permute(target, start, moves, length, corners) {
    target.set(start);
    for (let i = 0; i < length; i++) {
      const turn = TURNS[moves[i]];
      const positions = corners ? turn.cp : turn.ep;
      for (let pos = 0; pos < target.length; pos++) scratch[pos] = target[positions[pos]];
      for (let pos = 0; pos < target.length; pos++) target[pos] = scratch[pos];
    }
  }

  function bridge(cube, incumbent, allowance, plan = 'quick') {
    const extended = plan === 'extended' || plan === 'offset';
    let target = 16;
    if (plan === 'quick') target = Math.min(18, incumbent.length - 1);
    else if (extended || plan === 'staggered' || plan === 'rescue') target = incumbent.length - 1;
    if (allowance <= 0 || incumbent.length <= 16) return { moves: incumbent, spent: 0 };
    best = incumbent;
    bestLength = best.length;
    remaining = allowance;
    let orientation;
    let transformed;
    let prefixLength;
    let extend;

    function forceHalfTurn(cp, ep, sp, distance, face, reverse) {
      if (reverse) {
        cp = inverse8[cp];
        ep = inverse8[ep];
        sp = inverse4[sp];
      }
      const turn = PHASE2.indexOf(face * 3 + 1);
      const c = corner[cp * 10 + turn];
      const e = edge[ep * 10 + turn];
      const s = slice[sp * 10 + turn];
      remaining -= 8;
      path[prefixLength] = PHASE2[turn];
      if (shortPhase2(c, e, s) !== distance - 1 || !depth2(c, e, s, distance - 1, prefixLength + 1, 6)) return false;
      if (reverse) path.subarray(prefixLength, prefixLength + distance).reverse();
      if (reverse) for (let i = prefixLength; i < prefixLength + distance; i++) path[i] = INVERSE[path[i]];
      return true;
    }

    function match(table, tailLength, key, rotation, word, tailEnd = -1) {
      const maxPhase2 = Math.min(PHASE2_RADIUS, bestLength - prefixLength - tailLength);
      if (maxPhase2 < 0) return;
      const bit = key & SUFFIX_FILTER_MASK;
      remaining -= 2;
      if (!(table.occupied[bit >>> 3] & (1 << (bit & 7)))) return;
      if (table.upperOccupied && !(table.upperOccupied[key >>> 11] & (1 << ((key >>> 8) & 7)))) return;
      const bucket = key >>> table.keyBits;
      const start = table.buckets[bucket];
      const end = table.buckets[bucket + 1];
      remaining -= 5 + end - start;
      let cornersReady = false;
      let edgesReady = false;
      for (let slot = start; slot < end && remaining >= 0; slot++) {
        if (table.keys[slot] !== (key & table.keyMask)) continue;
        remaining -= 112;
        if (!cornersReady) {
          let prefix = word;
          for (let i = 0; i < prefixLength; i++) {
            path[i] = INVERSE[prefix % 18];
            prefix = (prefix / 18) | 0;
          }
          permute(prefixCorner, orientation.state.cp, path, prefixLength, true);
          cornersReady = true;
        }
        const encoded = table.words[slot];
        const map = YAW_MOVES[(encoded - rotation) & 3];
        let tailWord = encoded >>> 2;
        let j = tailLength - 1;
        if (tailEnd !== -1) {
          if (FACE[map[tailWord % 18]] === FACE[tailEnd]) continue;
          bridgeTail[j--] = tailEnd;
        }
        for (; j >= 0; j--) {
          bridgeTail[j] = INVERSE[map[tailWord % 18]];
          tailWord = (tailWord / 18) | 0;
        }
        permute(tailCorner, identity.cp, bridgeTail, tailLength, true);
        for (let pos = 0; pos < 8; pos++) joined[pos] = tailCorner[prefixCorner[pos]];
        const cp = rankPermutation(joined, 8);
        if (cornerMinimum[cp] > maxPhase2) continue;
        if (!edgesReady) {
          permute(prefixEdge, orientation.state.ep, path, prefixLength, false);
          edgesReady = true;
        }
        permute(tailEdge, identity.ep, bridgeTail, tailLength, false);
        for (let pos = 0; pos < 4; pos++) joined[pos] = tailEdge[prefixEdge[pos + 8]] - 8;
        const sp = rankPermutation(joined, 4);
        if (cornerSlice[cp * 24 + sp] > maxPhase2) continue;
        for (let pos = 0; pos < 8; pos++) joined[pos] = tailEdge[prefixEdge[pos]];
        const ep = rankPermutation(joined, 8);
        if (edgeSlice[ep * 24 + sp] > maxPhase2) continue;
        const distance = shortPhase2(cp, ep, sp);
        if (distance > maxPhase2) continue;
        if (distance > 0 && prefixLength + distance + tailLength === bestLength) {
          if (!forceHalfTurn(cp, ep, sp, distance, FACE[path[prefixLength - 1]], false) &&
              !forceHalfTurn(cp, ep, sp, distance, FACE[bridgeTail[0]], true)) continue;
        } else if (!depth2(cp, ep, sp, distance, prefixLength, 6)) continue;
        const moves = [];
        for (let i = 0; i < prefixLength + distance; i++) appendMove(moves, path[i]);
        for (let i = 0; i < tailLength; i++) appendMove(moves, bridgeTail[i]);
        if (moves.length >= bestLength) continue;
        best = moves.map(move => orientation.moveMap[move]);
        if (orientation.reverse) best = best.reverse().map(move => INVERSE[move]);
        bestLength = best.length;
        return;
      }
    }

    // If H is the phase-two subgroup, T C P lies in H exactly when
    // T and (C P)^-1 have the same phase-one coordinates. Enumerate P in
    // reverse and probe every short tail T with those coordinates together.
    function walk(twist, flip, sliceIndex, left, last, word) {
      if (left === 0) {
        const t = transformed.twist[twist];
        const f = transformed.flip[flip];
        const s = transformed.slice[sliceIndex];
        if (extend) {
          let next = twistRetreat[t * SLICES + s] & flipRetreat[f * SLICES + s];
          remaining -= 4;
          while (next !== 0 && remaining >= 0 && bestLength > target) {
            const bit = next & -next;
            next ^= bit;
            const move = 31 - Math.clz32(bit);
            const back = INVERSE[move];
            const t1 = twistMove[t * 18 + back];
            const f1 = flipMove[f * 18 + back];
            const s1 = sliceMove[s * 18 + back];
            remaining -= 3;
            if (twistFlip[t1 * FLIPS + f1] > SUFFIX_LENGTH) continue;
            const representative = canonical(t1, f1, s1);
            remaining -= 7;
            match(suffixes, 8, suffixHash((representative / 4) >>> 0), representative, word, move);
          }
          return;
        }
        remaining -= 3;
        if (twistSlice[t * SLICES + s] > SUFFIX_LENGTH || flipSlice[f * SLICES + s] > SUFFIX_LENGTH ||
            twistFlip[t * FLIPS + f] > SUFFIX_LENGTH) return;
        const representative = canonical(t, f, s);
        const key = suffixHash((representative / 4) >>> 0);
        remaining -= 7;
        if (prefixLength <= 5) match(bridgeFive, 5, key, representative, word);
        match(bridgeSix, 6, key, representative, word);
        match(suffixes, 7, key, representative, word);
        return;
      }
      const next = last === 6 ? ENTER : NEXT1[last];
      remaining -= next.length;
      const t = twist * 18;
      const f = flip * 18;
      const s = sliceIndex * 18;
      for (const move of next) {
        if (remaining < 0 || bestLength <= target) break;
        walk(twistMove[t + move], flipMove[f + move], sliceMove[s + move], left - 1, FACE[move], word * 18 + move);
      }
    }

    const orders = plainViews(cube).map(view => ({ view, transformed: rightPhase1(invert(view.state)) }));
    function scan(split = -1) {
      for (let second = 0; second < 15 && remaining >= 0 && bestLength > target; second++) {
        for (const first of ENTER) {
          const move = NEXT_FACE[FACE[first]][second];
          if (plan === 'extended' && (FACE[move] !== FACE[first] + 3 || move % 3 !== first % 3)) continue;
          const third = split < 0 ? -1 : NEXT1[FACE[move]][split];
          if (third === undefined) continue;
          if (plan === 'extended' && third % 3 !== 1) continue;
          if (plan === 'offset' && (FACE[third] !== FACE[move] + 3 || FACE[first] === FACE[third] ||
              move % 3 !== first % 3 || third % 3 !== first % 3)) continue;
          if (plan === 'balanced' && (third !== first || !PHASE2.includes(move))) continue;
          if (plan === 'rescue' && (FACE[move] % 3 !== 0 || move % 3 === 1)) continue;
          const twist = twistMove[twistMove[first] * 18 + move];
          const flip = flipMove[flipMove[first] * 18 + move];
          const sliceIndex = sliceMove[sliceMove[SOLVED_SLICE * 18 + first] * 18 + move];
          for (const order of orders) {
            if (remaining < 0 || bestLength <= target) break;
            orientation = order.view;
            transformed = order.transformed;
            if (split < 0) {
              walk(twist, flip, sliceIndex, prefixLength - 2, FACE[move], first * 18 + move);
              continue;
            }
            walk(twistMove[twist * 18 + third], flipMove[flip * 18 + third], sliceMove[sliceIndex * 18 + third],
              prefixLength - 3, FACE[third], (first * 18 + move) * 18 + third);
          }
        }
      }
    }
    if (plan === 'staggered') {
      // Move the subgroup block closer to one end before doing the longer splits.
      extend = true;
      for (const length of [4, 5]) {
        prefixLength = length;
        scan();
      }
    } else if (extended) {
      // Look for same-direction commuting quarter turns at the subgroup boundary
      // or one move farther out.
      prefixLength = 7;
      extend = true;
      for (let i = 0; i < 15 && remaining >= 0 && bestLength > target; i++) scan((i * 7) % 15);
    } else {
      if (plan === 'quick') {
        for (const [length, expandedTail] of [[3, false], [4, false], [5, false], [3, true]]) {
          prefixLength = length;
          extend = expandedTail;
          scan();
        }
      }
      extend = false;
      prefixLength = 6;
      for (let i = 0; i < 15 && remaining >= 0 && bestLength > target; i++) scan((i * 7) % 15);
    }
    return { moves: best, spent: allowance - Math.max(0, remaining) };
  }

  return { seed, learn, longerTails, improve, polish, bridge, refine };
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const solver = makeSolver();
const instances = [];

function save(instance) {
  const { id, cube, moves } = instance;
  if (!cube.clone().apply(moves).isSolved()) throw new Error(`invalid solution for ${id}`);
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), `${moves.map(moveName).join(' ')}\n`);
}

for (let number = 1; number <= 10; number++) {
  const id = `i${String(number).padStart(3, '0')}`;
  const cube = Cube.fromFacelets(readFileSync(join(input, id, 'cube.txt'), 'utf8').trim());
  if (!cube) throw new Error(`${id}/cube.txt does not describe a cube`);
  const instance = { id, cube, moves: solver.seed(cube) };
  instances.push(instance);
  save(instance);
}

let setWork = SET_IMPROVEMENT_WORK;
function spend(instance, result) {
  setWork -= result.spent;
  if (result.moves.length === instance.moves.length) return;
  instance.moves = result.moves;
  save(instance);
}

for (const instance of instances) {
  if (instance.moves.length <= FULL_SCORE_LENGTH) continue;
  spend(instance, solver.improve(solver.learn(instance.cube), instance.moves, Math.min(WIDE_WORK, setWork), FULL_SCORE_LENGTH));
}

for (const instance of instances) {
  if (setWork <= 0 || instance.moves.length <= 16) continue;
  spend(instance, solver.improve(solver.longerTails(instance.cube), instance.moves, Math.min(setWork, 4_000_000), 16));
  if (instance.moves.length > 16) spend(instance, solver.polish(instance.moves, Math.min(setWork, POLISH_WORK)));
}

const harder = instances.filter(instance => instance.moves.length > 16).sort((a, b) => b.moves.length - a.moves.length);
const refinable = [];
for (const instance of harder) {
  const length = instance.moves.length;
  if (length < 19) continue;
  spend(instance, solver.bridge(instance.cube, instance.moves, Math.min(QUICK_BRIDGE_WORK, setWork)));
  if (instance.moves.length >= 19 && instance.moves.length < length) refinable.push(instance);
}

for (const instance of refinable) {
  spend(instance, solver.refine(instance.cube, instance.moves, Math.min(REFINE_WORK, setWork)));
}

const refined = refinable.filter(instance => instance.moves.length === 18);
let extendedWork = Math.min(EXTENDED_BRIDGE_WORK, setWork);
const longest = harder.filter(instance => instance.moves.length >= 19);
for (const instance of longest) {
  const allowance = Math.min(STAGGERED_BRIDGE_WORK, extendedWork);
  const result = solver.bridge(instance.cube, instance.moves, allowance, 'staggered');
  extendedWork -= result.spent;
  spend(instance, result);
}
const pending = longest.filter(instance => instance.moves.length >= 19);
for (const [index, instance] of pending.entries()) {
  const allowance = Math.floor(extendedWork / (pending.length - index));
  const result = solver.bridge(instance.cube, instance.moves, allowance, 'extended');
  extendedWork -= result.spent;
  spend(instance, result);
}

let offsetWork = Math.min(OFFSET_BRIDGE_WORK, setWork);
for (const [index, instance] of refined.entries()) {
  const allowance = Math.floor(offsetWork / (refined.length - index));
  const result = solver.bridge(instance.cube, instance.moves, allowance, 'offset');
  offsetWork -= result.spent;
  spend(instance, result);
}

const balanced = harder.filter(instance => instance.moves.length >= 18);
for (const [index, instance] of balanced.entries()) {
  const allowance = Math.min(BALANCED_BRIDGE_WORK, Math.floor(setWork / (balanced.length - index)));
  spend(instance, solver.bridge(instance.cube, instance.moves, allowance, 'balanced'));
}

const unresolved = harder.filter(instance => instance.moves.length >= 19);
for (const [index, instance] of unresolved.entries()) {
  const allowance = Math.min(RESCUE_BRIDGE_WORK, Math.floor(setWork / (unresolved.length - index)));
  spend(instance, solver.bridge(instance.cube, instance.moves, allowance, 'rescue'));
}
