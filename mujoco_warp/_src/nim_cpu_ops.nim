# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# CPU fast paths for the dense solver kernels.  Warp runs `wp.tile_*` kernels
# with a single lane on the CPU, so the dense BLAS-like kernels dominate a CPU
# step.  These equivalents are plain scalar loops spread across a small
# persistent worker pool.  All buffers are raw `wp.array` addresses passed from
# Python as uint64.

import std/atomics
import std/os
import std/cpuinfo
import std/locks
import std/math
import std/strutils
import std/typedthreads

import nimpy

{.push checks: off.}

const
  Satisfied = 0'i32  # types.ConstraintState.SATISFIED
  Quadratic = 1'i32  # types.ConstraintState.QUADRATIC
  LinearNeg = 2'i32  # types.ConstraintState.LINEARNEG
  LinearPos = 3'i32  # types.ConstraintState.LINEARPOS
  MaxPoolThreads = 64
  JRowMax = 256  # stack row buffer bound for the Newton H build
  AlphaNoiseEps = 8.0'f32 * 1.1920929e-07'f32
  MjMaxVal = 1.0e10'f32
  MjMinMu = 1.0e-5'f32
  OverflowNeFc = 1'i32  # types.OverflowType.NEFC (1 << 0)
  OverflowNjmaxNnz = 2'i32  # types.OverflowType.NJMAX_NNZ (1 << 1)
  OverflowBroadphase = 4'i32  # types.OverflowType.BROADPHASE (1 << 2)
  OverflowNarrowphase = 8'i32  # types.OverflowType.NARROWPHASE (1 << 3)
  OverflowIterations = 512'i32  # types.OverflowType.ITERATIONS (1 << 9)
  OverflowLsIterations = 1024'i32  # types.OverflowType.LS_ITERATIONS (1 << 10)
  WorkerSpinIters = 24000
  MainSpinIters = 64000

when defined(arm64) or defined(aarch64):
  type
    Float32x4 {.importc: "float32x4_t", header: "<arm_neon.h>", bycopy.} = object
    Uint32x4 {.importc: "uint32x4_t", header: "<arm_neon.h>", bycopy.} = object

  proc vld1q_f32(p: ptr float32): Float32x4 {.importc: "vld1q_f32", header: "<arm_neon.h>".}
  proc vst1q_f32(p: ptr float32, v: Float32x4) {.importc: "vst1q_f32", header: "<arm_neon.h>".}
  proc vdupq_n_f32(x: float32): Float32x4 {.importc: "vdupq_n_f32", header: "<arm_neon.h>".}
  proc vaddq_f32(a, b: Float32x4): Float32x4 {.importc: "vaddq_f32", header: "<arm_neon.h>".}
  proc vsubq_f32(a, b: Float32x4): Float32x4 {.importc: "vsubq_f32", header: "<arm_neon.h>".}
  proc vmulq_f32(a, b: Float32x4): Float32x4 {.importc: "vmulq_f32", header: "<arm_neon.h>".}
  proc vcleq_f32(a, b: Float32x4): Uint32x4 {.importc: "vcleq_f32", header: "<arm_neon.h>".}
  proc vmaxvq_u32(a: Uint32x4): uint32 {.importc: "vmaxvq_u32", header: "<arm_neon.h>".}
  proc vreinterpretq_u32_f32(a: Float32x4): Uint32x4 {.importc: "vreinterpretq_u32_f32", header: "<arm_neon.h>".}
  proc vorrq_u32(a, b: Uint32x4): Uint32x4 {.importc: "vorrq_u32", header: "<arm_neon.h>".}

template cpuRelax() =
  when defined(arm64) or defined(aarch64):
    {.emit: "__asm__ volatile(\"yield\" ::: \"memory\");".}
  elif defined(amd64) or defined(i386):
    {.emit: "__builtin_ia32_pause();".}

type
  Job = proc(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.}

  Pool = object
    lock: Lock
    work, done: Cond
    job: Job
    arg: pointer
    nthreads: int
    generation: Atomic[int]
    remaining: Atomic[int]
    parked: Atomic[int]
    mainParked: Atomic[int]
    nextTask: Atomic[int]
    stop: Atomic[bool]

  Worker = object
    pool: ptr Pool
    tid: int

var
  pool: ptr Pool = nil
  workers: seq[Worker]
  threads: seq[Thread[ptr Worker]]
  numThreads = 0

func toPtr[T](address: uint64): ptr UncheckedArray[T] {.inline.} =
  cast[ptr UncheckedArray[T]](address)

proc claimTask(): int {.inline, gcsafe.} =
  pool.nextTask.fetchAdd(1, moRelaxed)

proc scratch(buf: var seq[float32], n: int): ptr UncheckedArray[float32] {.inline.} =
  if buf.len < n:
    buf.setLen(n)
  result = cast[ptr UncheckedArray[float32]](addr buf[0])
  zeroMem(result, n * sizeof(float32))

proc scratchNoZero(buf: var seq[float32], n: int): ptr UncheckedArray[float32] {.inline.} =
  if buf.len < n:
    buf.setLen(n)
  result = cast[ptr UncheckedArray[float32]](addr buf[0])

proc scratchIntNoZero(buf: var seq[int32], n: int): ptr UncheckedArray[int32] {.inline.} =
  if buf.len < n:
    buf.setLen(n)
  result = cast[ptr UncheckedArray[int32]](addr buf[0])

func at(p: ptr UncheckedArray[float32], i: int): ptr UncheckedArray[float32] {.inline.} =
  cast[ptr UncheckedArray[float32]](addr p[i])

proc workerLoop(w: ptr Worker) {.thread.} =
  let p = w.pool
  var seen = 0
  while true:
    var g = p.generation.load(moAcquire)
    if g == seen:
      var spins = 0
      while spins < WorkerSpinIters:
        cpuRelax()
        g = p.generation.load(moAcquire)
        if g != seen:
          break
        inc spins
      if g == seen:
        discard p.parked.fetchAdd(1, moSequentiallyConsistent)
        acquire(p.lock)
        while p.generation.load(moSequentiallyConsistent) == seen and not p.stop.load(moAcquire):
          wait(p.work, p.lock)
        discard p.parked.fetchSub(1, moSequentiallyConsistent)
        let stopped = p.stop.load(moAcquire)
        g = p.generation.load(moAcquire)
        release(p.lock)
        if stopped:
          return
    if p.stop.load(moAcquire):
      return
    seen = g
    let (job, arg, nthreads) = (p.job, p.arg, p.nthreads)

    job(arg, w.tid, nthreads)

    if p.remaining.fetchSub(1, moSequentiallyConsistent) == 1:
      if p.mainParked.load(moSequentiallyConsistent) != 0:
        acquire(p.lock)
        signal(p.done)
        release(p.lock)

proc initPool() =
  pool = create(Pool)
  initLock(pool.lock)
  initCond(pool.work)
  initCond(pool.done)
  pool.generation.store(0, moRelaxed)
  pool.remaining.store(0, moRelaxed)
  pool.parked.store(0, moRelaxed)
  pool.mainParked.store(0, moRelaxed)
  pool.nextTask.store(0, moRelaxed)
  pool.stop.store(false, moRelaxed)
  numThreads = max(1, min(MaxPoolThreads, countProcessors()))
  # MUJOCO_WARP_NIM_THREADS caps the pool (debugging/testing); default = all cores
  let envThreads = getEnv("MUJOCO_WARP_NIM_THREADS")
  if envThreads.len > 0:
    try:
      let n = parseInt(envThreads)
      if n >= 1:
        numThreads = min(MaxPoolThreads, n)
    except ValueError:
      discard
  let nBg = max(0, numThreads - 1)
  workers.setLen(nBg)
  threads.setLen(nBg)  # POSIX createThread passes `addr`, so the handles must outlive the workers
  for idx in 0 ..< nBg:
    workers[idx] = Worker(pool: pool, tid: idx + 1)
    createThread(threads[idx], workerLoop, addr workers[idx])

proc runJob(job: Job, arg: pointer, nTasks = MaxPoolThreads) =
  if nTasks <= 0:
    return
  if pool == nil:
    initPool()
  if nTasks == 1 or numThreads <= 1:
    pool.nextTask.store(0, moRelaxed)
    job(arg, 0, 1)
    return
  let nActive = min(numThreads, nTasks)
  if nActive <= 1:
    pool.nextTask.store(0, moRelaxed)
    job(arg, 0, 1)
    return
  let nBg = numThreads - 1
  pool.job = job
  pool.arg = arg
  pool.nthreads = numThreads
  pool.nextTask.store(0, moRelaxed)
  pool.remaining.store(nBg, moRelaxed)
  discard pool.generation.fetchAdd(1, moSequentiallyConsistent)
  if pool.parked.load(moSequentiallyConsistent) > 0:
    acquire(pool.lock)
    broadcast(pool.work)
    release(pool.lock)

  job(arg, 0, numThreads)

  var spins = 0
  while pool.remaining.load(moAcquire) > 0:
    if spins < MainSpinIters:
      cpuRelax()
      inc spins
    else:
      discard pool.mainParked.fetchAdd(1, moSequentiallyConsistent)
      acquire(pool.lock)
      while pool.remaining.load(moSequentiallyConsistent) > 0:
        wait(pool.done, pool.lock)
      discard pool.mainParked.fetchSub(1, moSequentiallyConsistent)
      release(pool.lock)
      break

func choleskyFactorizeEnv(
  a: ptr UncheckedArray[float32], n, stride: int, rowEndOut: ptr UncheckedArray[int32]
) {.inline.} =
  ## Register-blocked upper Cholesky A = UᵀU with exact [firstRow..i] x [i..rowEnd] envelope.
  var firstRow {.noinit.}: array[512, int32]
  if n <= 512:
    for i in 0 ..< n:
      firstRow[i] = int32(i)
      rowEndOut[i] = int32(i + 1)
    for i in 0 ..< n:
      let pi = cast[ptr UncheckedArray[float32]](addr a[i * stride])
      var maxJ = i + 1
      for j in (i + 1) ..< n:
        if pi[j] != 0.0'f32:
          maxJ = j + 1
          if int32(i) < firstRow[j]:
            firstRow[j] = int32(i)
      rowEndOut[i] = int32(maxJ)

    for i in 0 ..< n:
      let pi = cast[ptr UncheckedArray[float32]](addr a[i * stride])
      let kStart = int(firstRow[i])
      var endI = int(rowEndOut[i])
      for k in kStart ..< i:
        if a[k * stride + i] != 0.0'f32:
          let ek = int(rowEndOut[k])
          if ek > endI:
            endI = ek
      rowEndOut[i] = int32(endI)

      when defined(arm64) or defined(aarch64):
        var sBase = i
        while sBase < endI:
          let sLen = min(32, endI - sBase)
          let nVec = sLen shr 2
          let rem = sLen and 3
          let tOff = sBase + (nVec shl 2)
          var r0, r1, r2, r3, r4, r5, r6, r7 {.noinit.}: Float32x4
          var s0, s1, s2 = 0.0'f32
          if nVec > 0: r0 = vld1q_f32(addr pi[sBase])
          if nVec > 1: r1 = vld1q_f32(addr pi[sBase + 4])
          if nVec > 2: r2 = vld1q_f32(addr pi[sBase + 8])
          if nVec > 3: r3 = vld1q_f32(addr pi[sBase + 12])
          if nVec > 4: r4 = vld1q_f32(addr pi[sBase + 16])
          if nVec > 5: r5 = vld1q_f32(addr pi[sBase + 20])
          if nVec > 6: r6 = vld1q_f32(addr pi[sBase + 24])
          if nVec > 7: r7 = vld1q_f32(addr pi[sBase + 28])
          if rem > 0: s0 = pi[tOff]
          if rem > 1: s1 = pi[tOff + 1]
          if rem > 2: s2 = pi[tOff + 2]

          for k in kStart ..< i:
            let pk = cast[ptr UncheckedArray[float32]](addr a[k * stride])
            let uki = pk[i]
            if uki == 0.0'f32 or int(rowEndOut[k]) <= sBase:
              continue
            let ukiVec = vdupq_n_f32(uki)
            if nVec > 0: r0 = vsubq_f32(r0, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase])))
            if nVec > 1: r1 = vsubq_f32(r1, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 4])))
            if nVec > 2: r2 = vsubq_f32(r2, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 8])))
            if nVec > 3: r3 = vsubq_f32(r3, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 12])))
            if nVec > 4: r4 = vsubq_f32(r4, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 16])))
            if nVec > 5: r5 = vsubq_f32(r5, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 20])))
            if nVec > 6: r6 = vsubq_f32(r6, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 24])))
            if nVec > 7: r7 = vsubq_f32(r7, vmulq_f32(ukiVec, vld1q_f32(addr pk[sBase + 28])))
            if rem > 0: s0 = s0 - uki * pk[tOff]
            if rem > 1: s1 = s1 - uki * pk[tOff + 1]
            if rem > 2: s2 = s2 - uki * pk[tOff + 2]

          if nVec > 0: vst1q_f32(addr pi[sBase], r0)
          if nVec > 1: vst1q_f32(addr pi[sBase + 4], r1)
          if nVec > 2: vst1q_f32(addr pi[sBase + 8], r2)
          if nVec > 3: vst1q_f32(addr pi[sBase + 12], r3)
          if nVec > 4: vst1q_f32(addr pi[sBase + 16], r4)
          if nVec > 5: vst1q_f32(addr pi[sBase + 20], r5)
          if nVec > 6: vst1q_f32(addr pi[sBase + 24], r6)
          if nVec > 7: vst1q_f32(addr pi[sBase + 28], r7)
          if rem > 0: pi[tOff] = s0
          if rem > 1: pi[tOff + 1] = s1
          if rem > 2: pi[tOff + 2] = s2
          sBase += 32
      else:
        for k in kStart ..< i:
          let pk = cast[ptr UncheckedArray[float32]](addr a[k * stride])
          let uki = pk[i]
          if uki == 0.0'f32:
            continue
          let lim = min(endI, int(rowEndOut[k]))
          for j in i ..< lim:
            pi[j] = pi[j] - uki * pk[j]

      let uii = sqrt(pi[i])
      pi[i] = uii
      let inv = 1.0'f32 / uii
      var j = i + 1
      when defined(arm64) or defined(aarch64):
        let invVec = vdupq_n_f32(inv)
        while j + 4 <= endI:
          vst1q_f32(addr pi[j], vmulq_f32(vld1q_f32(addr pi[j]), invVec))
          j += 4
      while j < endI:
        pi[j] = pi[j] * inv
        inc j
    return

  for i in 0 ..< n:
    let pi = cast[ptr UncheckedArray[float32]](addr a[i * stride])
    for k in 0 ..< i:
      let pk = cast[ptr UncheckedArray[float32]](addr a[k * stride])
      let uki = pk[i]
      if uki == 0.0'f32:
        continue
      var j = i
      when defined(arm64) or defined(aarch64):
        let ukiVec = vdupq_n_f32(uki)
        while j + 4 <= n:
          let piv = vld1q_f32(addr pi[j])
          let pkv = vld1q_f32(addr pk[j])
          vst1q_f32(addr pi[j], vsubq_f32(piv, vmulq_f32(ukiVec, pkv)))
          j += 4
      while j < n:
        pi[j] = pi[j] - uki * pk[j]
        inc j
    let uii = sqrt(pi[i])
    pi[i] = uii
    let inv = 1.0'f32 / uii
    var j = i + 1
    when defined(arm64) or defined(aarch64):
      let invVec = vdupq_n_f32(inv)
      while j + 4 <= n:
        vst1q_f32(addr pi[j], vmulq_f32(vld1q_f32(addr pi[j]), invVec))
        j += 4
    while j < n:
      pi[j] = pi[j] * inv
      inc j

func choleskyFactorize(a: ptr UncheckedArray[float32], n, stride: int) {.inline.} =
  var rowEndTmp {.noinit.}: array[512, int32]
  choleskyFactorizeEnv(a, n, stride, cast[ptr UncheckedArray[int32]](addr rowEndTmp[0]))

func choleskySolveEnv(
  a: ptr UncheckedArray[float32], n, stride: int, x: ptr UncheckedArray[float32],
  rowEnd: ptr UncheckedArray[int32],
) {.inline.} =
  ## In-place solve UᵀUx = b exploiting rowEnd envelope with 4-wide NEON forward pass.
  if n <= 512 and rowEnd != nil:
    for k in 0 ..< n:
      let pk = cast[ptr UncheckedArray[float32]](addr a[k * stride])
      let xk = x[k] / pk[k]
      x[k] = xk
      if xk == 0.0'f32:
        continue
      let endK = int(rowEnd[k])
      var i = k + 1
      when defined(arm64) or defined(aarch64):
        let xkVec = vdupq_n_f32(xk)
        while i + 4 <= endK:
          let xv = vld1q_f32(addr x[i])
          let pkv = vld1q_f32(addr pk[i])
          vst1q_f32(addr x[i], vsubq_f32(xv, vmulq_f32(pkv, xkVec)))
          i += 4
      while i < endK:
        x[i] = x[i] - pk[i] * xk
        inc i
    for i in countdown(n - 1, 0):
      let pi = cast[ptr UncheckedArray[float32]](addr a[i * stride])
      let endI = int(rowEnd[i])
      var s = x[i]
      for k in (i + 1) ..< endI:
        s -= pi[k] * x[k]
      x[i] = s / pi[i]
    return

  for k in 0 ..< n:
    let pk = cast[ptr UncheckedArray[float32]](addr a[k * stride])
    let xk = x[k] / pk[k]
    x[k] = xk
    if xk == 0.0'f32:
      continue
    var i = k + 1
    when defined(arm64) or defined(aarch64):
      let xkVec = vdupq_n_f32(xk)
      while i + 4 <= n:
        let xv = vld1q_f32(addr x[i])
        let pkv = vld1q_f32(addr pk[i])
        vst1q_f32(addr x[i], vsubq_f32(xv, vmulq_f32(pkv, xkVec)))
        i += 4
    while i < n:
      x[i] = x[i] - pk[i] * xk
      inc i
  for i in countdown(n - 1, 0):
    let pi = cast[ptr UncheckedArray[float32]](addr a[i * stride])
    var s = x[i]
    for k in (i + 1) ..< n:
      s -= pi[k] * x[k]
    x[i] = s / pi[i]

func choleskySolve(a: ptr UncheckedArray[float32], n, stride: int, x: ptr UncheckedArray[float32]) {.inline.} =
  choleskySolveEnv(a, n, stride, x, nil)

# Tree LDLᵀ for the upper-triangle H layout used by the Newton worker:
# H = U D Uᵀ, U[i, d] lives at a[i * stride + d] for ancestor i.
func treeFactorize(a: ptr UncheckedArray[float32], n, stride: int,
                   parent, descPtr, descIdx: ptr UncheckedArray[int32]) {.inline.} =
  for d in countdown(n - 1, 0):
    let dRow = d * stride
    var diag = a[dRow + d]
    for t in descPtr[d] ..< descPtr[d + 1]:
      let q = int(descIdx[t])
      let u = a[dRow + q]
      diag -= u * u * a[q * stride + q]
    a[dRow + d] = diag
    var i = int(parent[d])
    while i >= 0:
      let iRow = i * stride
      var u = a[iRow + d]
      for t in descPtr[d] ..< descPtr[d + 1]:
        let q = int(descIdx[t])
        u -= a[iRow + q] * a[q * stride + q] * a[dRow + q]
      a[iRow + d] = u / diag
      i = int(parent[i])

func treeSolve(a: ptr UncheckedArray[float32], n, stride: int,
               parent, descPtr, descIdx: ptr UncheckedArray[int32],
               b, x, work: ptr UncheckedArray[float32]) {.inline.} =
  for i in countdown(n - 1, 0):
    var s = b[i]
    for t in descPtr[i] ..< descPtr[i + 1]:
      let q = int(descIdx[t])
      s -= a[i * stride + q] * work[q]
    work[i] = s
  for i in 0 ..< n:
    work[i] = work[i] / a[i * stride + i]
  for d in 0 ..< n:
    var v = work[d]
    var i = int(parent[d])
    while i >= 0:
      v -= a[i * stride + d] * x[i]
      i = int(parent[i])
    x[d] = v

func denseRowsAreChains(j: ptr UncheckedArray[float32], jBase, nv, nvPad, nefc: int,
                        anc: ptr UncheckedArray[int8], depth: ptr UncheckedArray[int32]): bool =
  ## True when every active row's nonzero dofs lie on one root-to-leaf dof chain.
  for r in 0 ..< nefc:
    var deepest = -1
    var maxDepth = -1
    for i in 0 ..< nv:
      if j[jBase + r * nvPad + i] != 0.0'f32 and int(depth[i]) > maxDepth:
        maxDepth = int(depth[i])
        deepest = i
    if deepest < 0:
      continue
    for i in 0 ..< nv:
      if i != deepest and j[jBase + r * nvPad + i] != 0.0'f32 and anc[deepest * nv + i] == 0:
        return false
  true

# H = M + JᵀDJ, dense per world, upper triangle only (Cholesky reads upper).

type
  JtdaJArgs = object
    nworld, nvPad, njmax, nC: int
    mColind, mHinitI, nefc: ptr UncheckedArray[int32]
    M, J, D, H: ptr UncheckedArray[float32]
    state: ptr UncheckedArray[int32]
    done: ptr UncheckedArray[bool]

proc jtdaJWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr JtdaJArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    if a.done[w]:
      continue

    let hOff = w * a.nvPad * a.nvPad
    zeroMem(at(a.H, hOff), a.nvPad * a.nvPad * sizeof(float32))

    # densify the upper triangle of M: CSR (row=mHinitI, col=mColind) -> (col, row)
    let mOff = w * a.nC
    for e in 0 ..< a.nC:
      let col = int(a.mColind[e])
      let row = int(a.mHinitI[e])
      a.H[hOff + col * a.nvPad + row] += a.M[mOff + e]

    let n = min(int(a.nefc[w]), a.njmax)
    let jOff = w * a.njmax * a.nvPad
    let dOff = w * a.njmax
    for k in 0 ..< n:
      if a.state[dOff + k] != Quadratic:
        continue
      let dk = a.D[dOff + k]
      if dk == 0.0'f32:
        continue
      let jk = jOff + k * a.nvPad
      for i in 0 ..< a.nvPad:
        let ji = dk * a.J[jk + i]
        if ji == 0.0'f32:
          continue
        let hRow = hOff + i * a.nvPad
        for jj in i ..< a.nvPad:
          a.H[hRow + jj] += ji * a.J[jk + jj]

proc jtdaJDense*(
  nworld, nvPad, njmax, nC: int,
  mColind, mHinitI, nefc: uint64,
  M, J, D: uint64,
  state, done, H: uint64,
): void {.exportpy: "jtda_j_dense".} =
  var args = JtdaJArgs(
    nworld: nworld, nvPad: nvPad, njmax: njmax, nC: nC,
    mColind: toPtr[int32](mColind), mHinitI: toPtr[int32](mHinitI), nefc: toPtr[int32](nefc),
    M: toPtr[float32](M), J: toPtr[float32](J), D: toPtr[float32](D),
    state: toPtr[int32](state), done: toPtr[bool](done), H: toPtr[float32](H),
  )
  runJob(jtdaJWorker, addr args, nworld)

# Cholesky factorize ctx.h (nv x nv upper) and solve for the Newton search direction.

var hCopyBuf {.threadvar.}: seq[float32]
var jSparseBuf {.threadvar.}: seq[float32]

type
  CholeskySolveArgs = object
    nworld, nv, nvPad: int
    skipNoflip, skipUnchanged, hasHfactor: bool
    grad, H, hfactor, search, searchDot, newtonDecrement: ptr UncheckedArray[float32]
    changed, quadChanged: ptr UncheckedArray[int32]
    done: ptr UncheckedArray[bool]

proc choleskySolveWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr CholeskySolveArgs](arg)
  let hc = if a.hasHfactor: nil else: scratchNoZero(hCopyBuf, a.nv * a.nvPad)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    if a.done[w]:
      continue
    if a.skipNoflip and a.changed[w] == 0:
      continue

    let hOff = w * a.nvPad * a.nvPad
    let factorPtr =
      if a.hasHfactor:
        at(a.hfactor, hOff)
      else:
        hc
    let needFactor = (not a.hasHfactor) or (not a.skipUnchanged) or (a.quadChanged == nil) or (a.quadChanged[w] > 0)
    if needFactor:
      for i in 0 ..< a.nv:
        let rowOff = i * a.nvPad + i
        copyMem(addr factorPtr[rowOff], addr a.H[hOff + rowOff], (a.nv - i) * sizeof(float32))
      choleskyFactorize(factorPtr, a.nv, a.nvPad)

    let gradOff = w * a.nvPad
    let xw = at(a.search, w * a.nv)
    for i in 0 ..< a.nv:
      xw[i] = a.grad[gradOff + i]
    choleskySolve(factorPtr, a.nv, a.nvPad, xw)

    var sd = 0.0'f32
    var nd = 0.0'f32
    for i in 0 ..< a.nv:
      let xi = xw[i]
      sd += xi * xi
      nd += a.grad[gradOff + i] * xi
      xw[i] = -xi
    a.searchDot[w] = sd
    a.newtonDecrement[w] = nd

proc choleskySolveDense*(
  nworld, nv, nvPad, skipNoflip: int,
  grad, H, changed, done, search, searchDot, newtonDecrement: uint64,
  hfactor: uint64 = 0,
  skipUnchanged: int = 0,
  quadChanged: uint64 = 0,
): void {.exportpy: "cholesky_solve_dense".} =
  var args = CholeskySolveArgs(
    nworld: nworld, nv: nv, nvPad: nvPad,
    skipNoflip: skipNoflip != 0,
    skipUnchanged: skipUnchanged != 0,
    hasHfactor: hfactor != 0,
    grad: toPtr[float32](grad), H: toPtr[float32](H), hfactor: toPtr[float32](hfactor),
    changed: toPtr[int32](changed), quadChanged: toPtr[int32](quadChanged), done: toPtr[bool](done),
    search: toPtr[float32](search), searchDot: toPtr[float32](searchDot),
    newtonDecrement: toPtr[float32](newtonDecrement),
  )
  runJob(choleskySolveWorker, addr args, nworld)

# Dense block Cholesky factorize+solve for the smooth inertia tiles.

var blkBuf {.threadvar.}: seq[float32]

type
  BlockCholeskySolveArgs = object
    nworld, ntiles, size, area, nC, nY, nL: int
    blkAdr, elemid, qldBlockAdr: ptr UncheckedArray[int32]
    M, Y, X, L: ptr UncheckedArray[float32]

proc blockCholeskySolveWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr BlockCholeskySolveArgs](arg)
  let bx = scratchNoZero(blkBuf, a.area)
  let nTasks = a.nworld * a.ntiles
  while true:
    let task = claimTask()
    if task >= nTasks:
      break
    let w = task div a.ntiles
    let blk = task mod a.ntiles
    let start = int(a.blkAdr[blk])

    let mOff = w * a.nC
    let ebase = blk * a.area
    for s in 0 ..< a.area:
      let idx = int(a.elemid[ebase + s])
      bx[s] = if idx < a.nC: a.M[mOff + idx] else: 0.0'f32

    choleskyFactorize(bx, a.size, a.size)

    let lOff = w * a.nL + int(a.qldBlockAdr[start])
    copyMem(addr a.L[lOff], addr bx[0], a.area * sizeof(float32))

    let xyOff = w * a.nY + start
    let xw = at(a.X, xyOff)
    for i in 0 ..< a.size:
      xw[i] = a.Y[xyOff + i]
    choleskySolve(bx, a.size, a.size, xw)

proc blockCholeskyFactorizeSolve*(
  nworld, ntiles, size, area, nC, nv, qldLen: int,
  blkAdr, elemid, qldBlockAdr: uint64,
  M, Y, X, L: uint64,
): void {.exportpy: "block_cholesky_factorize_solve".} =
  var args = BlockCholeskySolveArgs(
    nworld: nworld, ntiles: ntiles, size: size, area: area, nC: nC, nY: nv, nL: qldLen,
    blkAdr: toPtr[int32](blkAdr), elemid: toPtr[int32](elemid), qldBlockAdr: toPtr[int32](qldBlockAdr),
    M: toPtr[float32](M), Y: toPtr[float32](Y), X: toPtr[float32](X), L: toPtr[float32](L),
  )
  runJob(blockCholeskySolveWorker, addr args, nworld * ntiles)

# Contact Jacobian rows for the dense (non-flex) path.
# One thread per world walks the contact rows and writes J rows plus J @ qvel.

var jacProjBuf {.threadvar.}: seq[float32]

type
  ContactJacArgs = object
    nworld, nv, nvPad, njmax, nbody, nEfcAddr: int
    elliptic: bool
    bodyIsdofancestor, bodyRootid, geomBodyid: ptr UncheckedArray[int32]
    ne, nf, nl, nefc: ptr UncheckedArray[int32]
    qvel, subtreeCom, cdof: ptr UncheckedArray[float32]
    efcAddress, efcId, contactDim, contactGeom: ptr UncheckedArray[int32]
    contactPos, contactFrame, contactFriction: ptr UncheckedArray[float32]
    J, jqvel: ptr UncheckedArray[float32]

proc contactJacWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ContactJacArgs](arg)
  let nv = a.nv
  let nvPad = a.nvPad
  let proj = scratch(jacProjBuf, nvPad * 6)
  let jp0 = at(proj, 0 * nvPad)
  let jp1 = at(proj, 1 * nvPad)
  let jp2 = at(proj, 2 * nvPad)
  let jr0 = at(proj, 3 * nvPad)
  let jr1 = at(proj, 4 * nvPad)
  let jr2 = at(proj, 5 * nvPad)

  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    let estart = int(a.ne[w]) + int(a.nf[w]) + int(a.nl[w])
    let eend = min(int(a.nefc[w]), a.njmax)
    var prevConid = -1
    var condim = 0

    for efcid in estart ..< eend:
      let conid = int(a.efcId[w * a.njmax + efcid])

      if conid != prevConid:
        prevConid = conid
        condim = int(a.contactDim[conid])

        let b1 = int(a.geomBodyid[int(a.contactGeom[conid * 2])])
        let b2 = int(a.geomBodyid[int(a.contactGeom[conid * 2 + 1])])
        let r1 = int(a.bodyRootid[b1]) * 3
        let r2 = int(a.bodyRootid[b2]) * 3
        let pOff = conid * 3
        let comOff = w * a.nbody * 3
        let off1x = a.contactPos[pOff + 0] - a.subtreeCom[comOff + r1 + 0]
        let off1y = a.contactPos[pOff + 1] - a.subtreeCom[comOff + r1 + 1]
        let off1z = a.contactPos[pOff + 2] - a.subtreeCom[comOff + r1 + 2]
        let off2x = a.contactPos[pOff + 0] - a.subtreeCom[comOff + r2 + 0]
        let off2y = a.contactPos[pOff + 1] - a.subtreeCom[comOff + r2 + 1]
        let off2z = a.contactPos[pOff + 2] - a.subtreeCom[comOff + r2 + 2]

        let f0x = a.contactFrame[conid * 9 + 0]
        let f0y = a.contactFrame[conid * 9 + 1]
        let f0z = a.contactFrame[conid * 9 + 2]
        let f1x = a.contactFrame[conid * 9 + 3]
        let f1y = a.contactFrame[conid * 9 + 4]
        let f1z = a.contactFrame[conid * 9 + 5]
        let f2x = a.contactFrame[conid * 9 + 6]
        let f2y = a.contactFrame[conid * 9 + 7]
        let f2z = a.contactFrame[conid * 9 + 8]
        let needRot = condim > 3

        for i in 0 ..< nv:
          let aff1 = a.bodyIsdofancestor[b1 * nvPad + i] != 0
          let aff2 = a.bodyIsdofancestor[b2 * nvPad + i] != 0
          if not aff1 and not aff2:
            jp0[i] = 0.0'f32
            jp1[i] = 0.0'f32
            jp2[i] = 0.0'f32
            if needRot:
              jr0[i] = 0.0'f32
              jr1[i] = 0.0'f32
              jr2[i] = 0.0'f32
            continue
          let cOff = (w * nv + i) * 6
          let ax = a.cdof[cOff + 0]
          let ay = a.cdof[cOff + 1]
          let az = a.cdof[cOff + 2]
          let lx = a.cdof[cOff + 3]
          let ly = a.cdof[cOff + 4]
          let lz = a.cdof[cOff + 5]
          var jpx = 0.0'f32
          var jpy = 0.0'f32
          var jpz = 0.0'f32
          var jrx = 0.0'f32
          var jry = 0.0'f32
          var jrz = 0.0'f32
          if aff2:
            jpx += lx + (ay * off2z - az * off2y)
            jpy += ly + (az * off2x - ax * off2z)
            jpz += lz + (ax * off2y - ay * off2x)
            jrx += ax
            jry += ay
            jrz += az
          if aff1:
            jpx -= lx + (ay * off1z - az * off1y)
            jpy -= ly + (az * off1x - ax * off1z)
            jpz -= lz + (ax * off1y - ay * off1x)
            jrx -= ax
            jry -= ay
            jrz -= az
          jp0[i] = jpx * f0x + jpy * f0y + jpz * f0z
          jp1[i] = jpx * f1x + jpy * f1y + jpz * f1z
          jp2[i] = jpx * f2x + jpy * f2y + jpz * f2z
          if needRot:
            jr0[i] = jrx * f0x + jry * f0y + jrz * f0z
            jr1[i] = jrx * f1x + jry * f1y + jrz * f1z
            jr2[i] = jrx * f2x + jry * f2y + jrz * f2z

      let eaddr = int(a.efcAddress[conid * a.nEfcAddr])
      let dimid = efcid - eaddr
      let jOff = (w * a.njmax + efcid) * nvPad
      let qvOff = w * nv

      var jq = 0.0'f32
      if a.elliptic:
        let src =
          case dimid
          of 0: jp0
          of 1: jp1
          of 2: jp2
          of 3: jr0
          of 4: jr1
          else: jr2
        for i in 0 ..< nv:
          let jij = src[i]
          a.J[jOff + i] = jij
          jq += jij * a.qvel[qvOff + i]
      else:
        if condim <= 1:
          for i in 0 ..< nv:
            let jij = jp0[i]
            a.J[jOff + i] = jij
            jq += jij * a.qvel[qvOff + i]
        else:
          let dimid2 = dimid div 2 + 1
          let frii = a.contactFriction[conid * 5 + dimid2 - 1]
          let sign = frii * (1.0'f32 - 2.0'f32 * float32(dimid and 1))
          let tang =
            case dimid2
            of 1: jp1
            of 2: jp2
            of 3: jr0
            of 4: jr1
            else: jr2
          for i in 0 ..< nv:
            let jij = jp0[i] + sign * tang[i]
            a.J[jOff + i] = jij
            jq += jij * a.qvel[qvOff + i]
      if nv < nvPad:
        zeroMem(addr a.J[jOff + nv], (nvPad - nv) * sizeof(float32))

      a.jqvel[w * a.njmax + efcid] = jq

proc contactJacDense*(
  nworld, nv, nvPad, njmax, nbody, nEfcAddr, elliptic: int,
  bodyIsdofancestor, bodyRootid, geomBodyid, ne, nf, nl, nefc, qvel, subtreeCom, cdof: uint64,
  efcAddress, efcId, contactDim, contactGeom, contactPos, contactFrame, contactFriction: uint64,
  J, jqvel: uint64,
): void {.exportpy: "contact_jac_dense".} =
  var args = ContactJacArgs(
    nworld: nworld, nv: nv, nvPad: nvPad, njmax: njmax, nbody: nbody, nEfcAddr: nEfcAddr,
    elliptic: elliptic != 0,
    bodyIsdofancestor: toPtr[int32](bodyIsdofancestor), bodyRootid: toPtr[int32](bodyRootid),
    geomBodyid: toPtr[int32](geomBodyid), ne: toPtr[int32](ne), nf: toPtr[int32](nf), nl: toPtr[int32](nl),
    nefc: toPtr[int32](nefc), qvel: toPtr[float32](qvel), subtreeCom: toPtr[float32](subtreeCom),
    cdof: toPtr[float32](cdof), efcAddress: toPtr[int32](efcAddress), efcId: toPtr[int32](efcId),
    contactDim: toPtr[int32](contactDim), contactGeom: toPtr[int32](contactGeom),
    contactPos: toPtr[float32](contactPos), contactFrame: toPtr[float32](contactFrame),
    contactFriction: toPtr[float32](contactFriction), J: toPtr[float32](J), jqvel: toPtr[float32](jqvel),
  )
  runJob(contactJacWorker, addr args, nworld)

# Iterative linesearch for dense pyramidal constraints.

type
  Vec3f = array[3, float32]

func safeDiv(x, y: float32): float32 {.inline.} =
  x / (if y != 0.0'f32: y else: 1.0e-15'f32)

func inBracket(x, y: Vec3f): bool {.inline.} =
  (x[1] < y[1] and y[1] < 0.0'f32) or (x[1] > y[1] and y[1] > 0.0'f32)

func evalFrictionlossPt(x, f, rf, jv, d: float32): Vec3f {.inline.} =
  if (-rf < x) and (x < rf):
    let jvD = jv * d
    [0.5'f32 * d * x * x, jvD * x, jv * jvD]
  elif x <= -rf:
    [f * (-0.5'f32 * rf - x), -f * jv, 0.0'f32]
  else:
    [f * (-0.5'f32 * rf + x), f * jv, 0.0'f32]

func evalFrictionlossCost(x, f, rf, d: float32): float32 {.inline.} =
  if (-rf < x) and (x < rf):
    0.5'f32 * d * x * x
  elif x <= -rf:
    f * (-0.5'f32 * rf - x)
  else:
    f * (-0.5'f32 * rf + x)

type
  LinesearchIterativeArgs = object
    nworld, nv, nvPad, njmax, lsIterations: int
    nTol, nLsTol, nMeaninertia: int
    qfrcSmoothStride, qaccStride, maStride: int
    fuseJv, incremental: bool
    optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32]
    ne, nf, nefc: ptr UncheckedArray[int32]
    qfrcSmooth, efcJ, efcD, efcFrictionloss: ptr UncheckedArray[float32]
    searchUnchanged, done, lsExhausted: ptr UncheckedArray[bool]
    jaref, search, searchDot, mv, jv: ptr UncheckedArray[float32]
    qacc, efcMa, improvement, alpha: ptr UncheckedArray[float32]
    overflow: ptr UncheckedArray[int32]

proc linesearchPyramidalWorld(
  w, jBase, nv, nvPad, njmax, lsIterations: int,
  nTol, nLsTol, nMeaninertia, qfrcSmoothStride, qaccStride, maStride: int,
  fuseJv, incremental: bool,
  optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32],
  neArr, nfArr, nefcArr: ptr UncheckedArray[int32],
  qfrcSmooth, efcJ, efcD, efcFrictionloss: ptr UncheckedArray[float32],
  searchUnchanged, lsExhausted: ptr UncheckedArray[bool],
  jaref, search, searchDot, mv, jv: ptr UncheckedArray[float32],
  qacc, efcMa, improvement, alpha: ptr UncheckedArray[float32],
  overflow: ptr UncheckedArray[int32],
) {.inline.} =
  if true:
    let ne = int(neArr[w])
    let nf = int(nfArr[w])
    let nefc = min(njmax, int(nefcArr[w]))
    let efcOff = w * njmax
    let sOff = w * nv
    let mvOff = w * nv
    let maOff = w * maStride
    let qsOff = w * qfrcSmoothStride
    let qaOff = w * qaccStride

    if fuseJv:
      let recomputeJv = if incremental: not searchUnchanged[w] else: true
      if recomputeJv:
        let jWorldOff = jBase
        for efcid in 0 ..< nefc:
          let jRow = jWorldOff + efcid * nvPad
          var jvVal = 0.0'f32
          for i in 0 ..< nv:
            jvVal += efcJ[jRow + i] * search[sOff + i]
          jv[efcOff + efcid] = jvVal

    let tolerance = optTolerance[w mod nTol]
    let lsTolerance = optLsTolerance[w mod nLsTol]
    let snorm = sqrt(searchDot[w])
    let meaninertia = statMeaninertia[w mod nMeaninertia]
    let scale = meaninertia * float32(nv)
    let gtol = max(tolerance * lsTolerance * snorm * scale, 1.0e-6'f32)

    var gauss1 = 0.0'f32
    var gauss2 = 0.0'f32
    for i in 0 ..< nv:
      let s = search[sOff + i]
      gauss1 += s * (efcMa[maOff + i] - qfrcSmooth[qsOff + i])
      gauss2 += 0.5'f32 * s * mv[mvOff + i]

    for efcid in 0 ..< ne:
      let jvVal = jv[efcOff + efcid]
      let jvD = jvVal * efcD[efcOff + efcid]
      gauss1 += jvD * jaref[efcOff + efcid]
      gauss2 += 0.5'f32 * jvVal * jvD

    var rows0 = 0.0'f32
    var rows1 = 0.0'f32
    var rows2 = 0.0'f32
    let nenf = min(ne + nf, nefc)
    for efcid in ne ..< nenf:
      let d = efcD[efcOff + efcid]
      let f = efcFrictionloss[efcOff + efcid]
      let jr = jaref[efcOff + efcid]
      let jvVal = jv[efcOff + efcid]
      let rf = safeDiv(f, d)
      let pt = evalFrictionlossPt(jr, f, rf, jvVal, d)
      rows0 += pt[0]
      rows1 += pt[1]
      rows2 += pt[2]

    for efcid in nenf ..< nefc:
      let jr = jaref[efcOff + efcid]
      if jr < 0.0'f32:
        let d = efcD[efcOff + efcid]
        let jvVal = jv[efcOff + efcid]
        let jvD = jvVal * d
        rows0 += 0.5'f32 * d * jr * jr
        rows1 += jvD * jr
        rows2 += jvVal * jvD

    let p01 = gauss1 + rows1
    let p02 = 2.0'f32 * gauss2 + rows2
    let p0Delta: Vec3f = [0.0'f32, p01, p02]

    let q1Abs = sqrt(2.0'f32 * max(rows0, 0.0'f32) * max(rows2, 0.0'f32)) + abs(gauss1)
    let gtolAccept = max(gtol, AlphaNoiseEps * q1Abs)
    let noiseFloor =
      if incremental:
        AlphaNoiseEps * max(1.0'f32, safeDiv(q1Abs, p02))
      else:
        0.0'f32

    let loAlphaIn = -safeDiv(p01, p02)
    var loIn0 = loAlphaIn * (loAlphaIn * gauss2 + gauss1)
    var loIn1 = 2.0'f32 * loAlphaIn * gauss2 + gauss1
    var loIn2 = 2.0'f32 * gauss2

    for efcid in ne ..< nenf:
      let d = efcD[efcOff + efcid]
      let f = efcFrictionloss[efcOff + efcid]
      let jr = jaref[efcOff + efcid]
      let jvVal = jv[efcOff + efcid]
      let rf = safeDiv(f, d)
      let x = jr + loAlphaIn * jvVal
      let pt = evalFrictionlossPt(x, f, rf, jvVal, d)
      let c0 = evalFrictionlossCost(jr, f, rf, d)
      loIn0 += pt[0] - c0
      loIn1 += pt[1]
      loIn2 += pt[2]

    for efcid in nenf ..< nefc:
      let d = efcD[efcOff + efcid]
      let jr = jaref[efcOff + efcid]
      let jvVal = jv[efcOff + efcid]
      let x = jr + loAlphaIn * jvVal
      let quad0 = 0.5'f32 * d * jr * jr
      let cost0 = if jr < 0.0'f32: quad0 else: 0.0'f32
      if x < 0.0'f32:
        let offset = quad0 - cost0
        let jvD = jvVal * d
        let hess = jvVal * jvD
        let alphaH = loAlphaIn * hess
        loIn0 += loAlphaIn * (jvD * jr + 0.5'f32 * alphaH) + offset
        loIn1 += jvD * jr + alphaH
        loIn2 += hess
      else:
        loIn0 -= cost0

    let loIn: Vec3f = [loIn0, loIn1, loIn2]
    let initialConverged = abs(loIn[1]) < gtolAccept and loIn[0] < 0.0'f32
    var lsConverged = initialConverged
    var alphaVal = 0.0'f32
    var improvementVal = 0.0'f32

    if not initialConverged:
      let loLess = loIn[1] < p01
      var lo = if loLess: loIn else: p0Delta
      var loAlpha = if loLess: loAlphaIn else: 0.0'f32
      var hi = if loLess: p0Delta else: loIn
      var hiAlpha = if loLess: 0.0'f32 else: loAlphaIn

      for iter in 0 ..< lsIterations:
        let loNextAlpha = loAlpha - safeDiv(lo[1], lo[2])
        let hiNextAlpha = hiAlpha - safeDiv(hi[1], hi[2])
        let midAlpha = 0.5'f32 * (loAlpha + hiAlpha)

        let gHess = 2.0'f32 * gauss2
        let loAq2 = loNextAlpha * gauss2
        let hiAq2 = hiNextAlpha * gauss2
        let midAq2 = midAlpha * gauss2
        var loNext: Vec3f = [loNextAlpha * loAq2 + loNextAlpha * gauss1, 2.0'f32 * loAq2 + gauss1, gHess]
        var hiNext: Vec3f = [hiNextAlpha * hiAq2 + hiNextAlpha * gauss1, 2.0'f32 * hiAq2 + gauss1, gHess]
        var mid: Vec3f = [midAlpha * midAq2 + midAlpha * gauss1, 2.0'f32 * midAq2 + gauss1, gHess]

        for efcid in ne ..< nenf:
          let d = efcD[efcOff + efcid]
          let f = efcFrictionloss[efcOff + efcid]
          let jr = jaref[efcOff + efcid]
          let jvVal = jv[efcOff + efcid]
          let rf = safeDiv(f, d)
          let c0 = evalFrictionlossCost(jr, f, rf, d)
          let pLo = evalFrictionlossPt(jr + loNextAlpha * jvVal, f, rf, jvVal, d)
          let pHi = evalFrictionlossPt(jr + hiNextAlpha * jvVal, f, rf, jvVal, d)
          let pMid = evalFrictionlossPt(jr + midAlpha * jvVal, f, rf, jvVal, d)
          loNext[0] += pLo[0] - c0
          loNext[1] += pLo[1]
          loNext[2] += pLo[2]
          hiNext[0] += pHi[0] - c0
          hiNext[1] += pHi[1]
          hiNext[2] += pHi[2]
          mid[0] += pMid[0] - c0
          mid[1] += pMid[1]
          mid[2] += pMid[2]

        for efcid in nenf ..< nefc:
          let d = efcD[efcOff + efcid]
          let jr = jaref[efcOff + efcid]
          let jvVal = jv[efcOff + efcid]
          let xLo = jr + loNextAlpha * jvVal
          let xHi = jr + hiNextAlpha * jvVal
          let xMid = jr + midAlpha * jvVal
          let quad0 = 0.5'f32 * d * jr * jr
          let cost0 = if jr < 0.0'f32: quad0 else: 0.0'f32
          let offset = quad0 - cost0
          let jvD = jvVal * d
          let grad0 = jvD * jr
          let hess = jvVal * jvD
          if xLo < 0.0'f32:
            let ah = loNextAlpha * hess
            loNext[0] += loNextAlpha * (grad0 + 0.5'f32 * ah) + offset
            loNext[1] += grad0 + ah
            loNext[2] += hess
          else:
            loNext[0] -= cost0
          if xHi < 0.0'f32:
            let ah = hiNextAlpha * hess
            hiNext[0] += hiNextAlpha * (grad0 + 0.5'f32 * ah) + offset
            hiNext[1] += grad0 + ah
            hiNext[2] += hess
          else:
            hiNext[0] -= cost0
          if xMid < 0.0'f32:
            let ah = midAlpha * hess
            mid[0] += midAlpha * (grad0 + 0.5'f32 * ah) + offset
            mid[1] += grad0 + ah
            mid[2] += hess
          else:
            mid[0] -= cost0

        let convLo = abs(loNext[1]) < gtolAccept and loNext[0] < 0.0'f32
        let convHi = abs(hiNext[1]) < gtolAccept and hiNext[0] < 0.0'f32
        let convMid = abs(mid[1]) < gtolAccept and mid[0] < 0.0'f32
        let converged = convLo or convHi or convMid
        var swapLo = false
        var swapHi = false
        if converged:
          var convPt: Vec3f = [MjMaxVal, 0.0'f32, 0.0'f32]
          var convAlpha = 0.0'f32
          if convLo and loNext[0] < convPt[0]:
            convPt = loNext
            convAlpha = loNextAlpha
          if convHi and hiNext[0] < convPt[0]:
            convPt = hiNext
            convAlpha = hiNextAlpha
          if convMid and mid[0] < convPt[0]:
            convPt = mid
            convAlpha = midAlpha
          lo = convPt
          loAlpha = convAlpha
          hi = convPt
          hiAlpha = convAlpha
        else:
          let swapLoLoNext = inBracket(lo, loNext)
          if swapLoLoNext:
            lo = loNext
            loAlpha = loNextAlpha
          let swapLoMid = inBracket(lo, mid)
          if swapLoMid:
            lo = mid
            loAlpha = midAlpha
          let swapLoHiNext = inBracket(lo, hiNext)
          if swapLoHiNext:
            lo = hiNext
            loAlpha = hiNextAlpha
          swapLo = swapLoLoNext or swapLoMid or swapLoHiNext

          let swapHiHiNext = inBracket(hi, hiNext) or (hi[1] < 0.0'f32 and hiNext[1] > 0.0'f32)
          if swapHiHiNext:
            hi = hiNext
            hiAlpha = hiNextAlpha
          let swapHiMid = inBracket(hi, mid)
          if swapHiMid:
            hi = mid
            hiAlpha = midAlpha
          let swapHiLoNext = inBracket(hi, loNext)
          if swapHiLoNext:
            hi = loNext
            hiAlpha = loNextAlpha
          swapHi = swapHiHiNext or swapHiMid or swapHiLoNext

        let lsDone =
          converged or
          (not swapLo and not swapHi) or
          (lo[0] < 0.0'f32 and lo[1] < 0.0'f32 and lo[1] > -gtol) or
          (hi[0] < 0.0'f32 and hi[1] > 0.0'f32 and hi[1] < gtol)

        let improved = lo[0] < 0.0'f32 or hi[0] < 0.0'f32
        if improved:
          let loBetter = lo[0] < hi[0]
          alphaVal = if loBetter: loAlpha else: hiAlpha
          improvementVal = -(if loBetter: lo[0] else: hi[0])

        if lsDone:
          lsConverged = true
          break
    else:
      alphaVal = loAlphaIn
      improvementVal = -loIn[0]

    for i in 0 ..< nv:
      qacc[qaOff + i] += alphaVal * search[sOff + i]
      efcMa[maOff + i] += alphaVal * mv[mvOff + i]

    for efcid in 0 ..< nefc:
      jaref[efcOff + efcid] += alphaVal * jv[efcOff + efcid]

    improvement[w] = improvementVal
    alpha[w] = alphaVal
    if incremental:
      lsExhausted[w] = abs(alphaVal) < noiseFloor
    if not lsConverged:
      overflow[w] = overflow[w] or OverflowLsIterations

proc linesearchIterativeWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr LinesearchIterativeArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    if a.done[w]:
      continue
    linesearchPyramidalWorld(
      w, w * a.njmax * a.nvPad, a.nv, a.nvPad, a.njmax, a.lsIterations,
      a.nTol, a.nLsTol, a.nMeaninertia, a.qfrcSmoothStride, a.qaccStride, a.maStride,
      a.fuseJv, a.incremental,
      a.optTolerance, a.optLsTolerance, a.statMeaninertia,
      a.ne, a.nf, a.nefc,
      a.qfrcSmooth, a.efcJ, a.efcD, a.efcFrictionloss,
      a.searchUnchanged, a.lsExhausted,
      a.jaref, a.search, a.searchDot, a.mv, a.jv,
      a.qacc, a.efcMa, a.improvement, a.alpha,
      a.overflow,
    )

proc linesearchIterativeDense*(
  nworld, nv, nvPad, njmax, lsIterations, fuseJv, incremental: int,
  nTol, nLsTol, nMeaninertia, qfrcSmoothStride, qaccStride, maStride: int,
  optTolerance, optLsTolerance, statMeaninertia: uint64,
  ne, nf, nefc, qfrcSmooth, efcJ, efcD, efcFrictionloss: uint64,
  searchUnchanged, jaref, search, searchDot, mv, jv, done: uint64,
  qacc, efcMa, overflow, improvement, alpha, lsExhausted: uint64,
): void {.exportpy: "linesearch_iterative_dense".} =
  var args = LinesearchIterativeArgs(
    nworld: nworld, nv: nv, nvPad: nvPad, njmax: njmax, lsIterations: lsIterations,
    nTol: nTol, nLsTol: nLsTol, nMeaninertia: nMeaninertia,
    qfrcSmoothStride: qfrcSmoothStride, qaccStride: qaccStride, maStride: maStride,
    fuseJv: fuseJv != 0, incremental: incremental != 0,
    optTolerance: toPtr[float32](optTolerance), optLsTolerance: toPtr[float32](optLsTolerance),
    statMeaninertia: toPtr[float32](statMeaninertia),
    ne: toPtr[int32](ne), nf: toPtr[int32](nf), nefc: toPtr[int32](nefc),
    qfrcSmooth: toPtr[float32](qfrcSmooth), efcJ: toPtr[float32](efcJ),
    efcD: toPtr[float32](efcD), efcFrictionloss: toPtr[float32](efcFrictionloss),
    searchUnchanged: toPtr[bool](searchUnchanged), done: toPtr[bool](done),
    lsExhausted: toPtr[bool](lsExhausted),
    jaref: toPtr[float32](jaref), search: toPtr[float32](search),
    searchDot: toPtr[float32](searchDot), mv: toPtr[float32](mv), jv: toPtr[float32](jv),
    qacc: toPtr[float32](qacc), efcMa: toPtr[float32](efcMa),
    overflow: toPtr[int32](overflow), improvement: toPtr[float32](improvement),
    alpha: toPtr[float32](alpha),
  )
  runJob(linesearchIterativeWorker, addr args, nworld)

# Fused full-solve Newton worker for dense pyramidal constraints.

type
  NewtonSolveArgs = object
    nworld, nv, nvPad, njmax, nC, optIterations, lsIterations: int
    nTol, nLsTol, nMeaninertia: int
    qfrcSmoothStride, qaccSmoothStride, qaccWarmstartStride, qaccStride, qfrcConstraintStride, maStride: int
    warmstart, hasHfactor, tree: bool
    optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32]
    mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr: ptr UncheckedArray[int32]
    parent, descPtr, descIdx: ptr UncheckedArray[int32]
    anc: ptr UncheckedArray[int8]
    depth: ptr UncheckedArray[int32]
    sparse: bool
    jRowadr, jRownnz, jColind: ptr UncheckedArray[int32]
    jNnz: int
    ne, nf, nefc, solverNiter, overflow: ptr UncheckedArray[int32]
    M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint: ptr UncheckedArray[float32]
    efcJ, efcD, efcAref, efcFrictionloss, efcForce, efcMa: ptr UncheckedArray[float32]
    efcState, quadChangedIds, quadChangedCount, stateChangedCount: ptr UncheckedArray[int32]
    jaref, search, searchDot, mv, jv, grad, gradDot, newtonDecrement, gradScale: ptr UncheckedArray[float32]
    improvement, alpha, H, hfactor: ptr UncheckedArray[float32]
    searchUnchanged, done, lsExhausted: ptr UncheckedArray[bool]

func evalPyramidalRow(efcid, ne, nenf: int, jaref, d, f: float32): (float32, int32) {.inline.} =
  if efcid < ne:
    (-d * jaref, Quadratic)
  elif efcid < nenf:
    let rf = safeDiv(f, d)
    if jaref <= -rf:
      (f, LinearNeg)
    elif jaref >= rf:
      (-f, LinearPos)
    else:
      (-d * jaref, Quadratic)
  else:
    if jaref >= 0.0'f32:
      (0.0'f32, Satisfied)
    else:
      (-d * jaref, Quadratic)

var solverFltBuf {.threadvar.}: seq[float32]
var solverIntBuf {.threadvar.}: seq[int32]

proc linesearchPyramidalLocal(
  w, ne, nf, nefc, nv, lsIterations: int,
  nTol, nLsTol, nMeaninertia, qfrcSmoothStride, qaccStride, maStride: int,
  incremental, gaussAtEnd: bool,
  optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32],
  qfrcSmooth, efcD, efcFrictionloss: ptr UncheckedArray[float32],
  efcOff: int,
  jaref, search, mv, jv: ptr UncheckedArray[float32],
  searchDot: float32,
  qacc, efcMa: ptr UncheckedArray[float32],
  overflow: ptr UncheckedArray[int32],
  improvementOut, alphaOut: var float32,
  lsExhaustedOut: var bool,
) {.inline.} =
  let sMean = statMeaninertia[w mod nMeaninertia]
  let tolerance = optTolerance[w mod nTol]
  let lsTolerance = optLsTolerance[w mod nLsTol]
  let snorm = sqrt(searchDot)
  let scale = sMean * float32(nv)
  let gtol = max(tolerance * lsTolerance * snorm * scale, 1.0e-6'f32)
  let maOff = w * maStride
  let qsOff = w * qfrcSmoothStride
  let qaOff = w * qaccStride

  var gauss1 = 0.0'f32
  var gauss2 = 0.0'f32
  for i in 0 ..< nv:
    let s = search[i]
    gauss1 += s * (efcMa[maOff + i] - qfrcSmooth[qsOff + i])
    gauss2 += 0.5'f32 * s * mv[i]

  for efcid in 0 ..< ne:
    let jvVal = jv[efcid]
    let jvD = jvVal * efcD[efcOff + efcid]
    gauss1 += jvD * jaref[efcid]
    gauss2 += 0.5'f32 * jvVal * jvD

  var rows0 = 0.0'f32
  var rows1 = 0.0'f32
  var rows2 = 0.0'f32
  let nenf = min(ne + nf, nefc)
  for efcid in ne ..< nenf:
    let d = efcD[efcOff + efcid]
    let f = efcFrictionloss[efcOff + efcid]
    let jr = jaref[efcid]
    let jvVal = jv[efcid]
    let rf = safeDiv(f, d)
    let pt = evalFrictionlossPt(jr, f, rf, jvVal, d)
    rows0 += pt[0]
    rows1 += pt[1]
    rows2 += pt[2]

  for efcid in nenf ..< nefc:
    let jr = jaref[efcid]
    if jr < 0.0'f32:
      let d = efcD[efcOff + efcid]
      let jvVal = jv[efcid]
      let jvD = jvVal * d
      rows0 += 0.5'f32 * d * jr * jr
      rows1 += jvD * jr
      rows2 += jvVal * jvD

  let p01 = gauss1 + rows1
  let p02 = 2.0'f32 * gauss2 + rows2
  let p0Delta: Vec3f = [0.0'f32, p01, p02]

  let q1Abs = sqrt(2.0'f32 * max(rows0, 0.0'f32) * max(rows2, 0.0'f32)) + abs(gauss1)
  let gtolAccept = max(gtol, AlphaNoiseEps * q1Abs)
  let noiseFloor =
    if incremental:
      AlphaNoiseEps * max(1.0'f32, safeDiv(q1Abs, p02))
    else:
      0.0'f32

  let loAlphaIn = -safeDiv(p01, p02)
  let gLo0 =
    if gaussAtEnd:
      loAlphaIn * (loAlphaIn * gauss2) + loAlphaIn * gauss1 + 0.0'f32
    else:
      loAlphaIn * (loAlphaIn * gauss2 + gauss1)
  let gLo1 = 2.0'f32 * (loAlphaIn * gauss2) + gauss1
  let gLo2 = 2.0'f32 * gauss2
  var loIn0 = if gaussAtEnd: 0.0'f32 else: gLo0
  var loIn1 = if gaussAtEnd: 0.0'f32 else: gLo1
  var loIn2 = if gaussAtEnd: 0.0'f32 else: gLo2

  for efcid in ne ..< nenf:
    let d = efcD[efcOff + efcid]
    let f = efcFrictionloss[efcOff + efcid]
    let jr = jaref[efcid]
    let jvVal = jv[efcid]
    let rf = safeDiv(f, d)
    let x = jr + loAlphaIn * jvVal
    let pt = evalFrictionlossPt(x, f, rf, jvVal, d)
    let c0 = evalFrictionlossCost(jr, f, rf, d)
    loIn0 += pt[0] - c0
    loIn1 += pt[1]
    loIn2 += pt[2]

  for efcid in nenf ..< nefc:
    let d = efcD[efcOff + efcid]
    let jr = jaref[efcid]
    let jvVal = jv[efcid]
    let x = jr + loAlphaIn * jvVal
    let quad0 = 0.5'f32 * d * jr * jr
    let cost0 = if jr < 0.0'f32: quad0 else: 0.0'f32
    if x < 0.0'f32:
      let offset = quad0 - cost0
      let jvD = jvVal * d
      let hess = jvVal * jvD
      let alphaH = loAlphaIn * hess
      loIn0 += loAlphaIn * (jvD * jr + 0.5'f32 * alphaH) + offset
      loIn1 += jvD * jr + alphaH
      loIn2 += hess
    else:
      loIn0 -= cost0

  if gaussAtEnd:
    loIn0 = gLo0 + loIn0
    loIn1 = gLo1 + loIn1
    loIn2 = gLo2 + loIn2

  let loIn: Vec3f = [loIn0, loIn1, loIn2]
  let initialConverged = abs(loIn[1]) < gtolAccept and loIn[0] < 0.0'f32
  var lsConverged = initialConverged
  var alphaVal = 0.0'f32
  var improvementVal = 0.0'f32

  if not initialConverged:
    let loLess = loIn[1] < p01
    var lo = if loLess: loIn else: p0Delta
    var loAlpha = if loLess: loAlphaIn else: 0.0'f32
    var hi = if loLess: p0Delta else: loIn
    var hiAlpha = if loLess: 0.0'f32 else: loAlphaIn

    for iter in 0 ..< lsIterations:
      let loNextAlpha = loAlpha - safeDiv(lo[1], lo[2])
      let hiNextAlpha = hiAlpha - safeDiv(hi[1], hi[2])
      let midAlpha = 0.5'f32 * (loAlpha + hiAlpha)

      let gHess = 2.0'f32 * gauss2
      let loAq2 = loNextAlpha * gauss2
      let hiAq2 = hiNextAlpha * gauss2
      let midAq2 = midAlpha * gauss2
      let gLoNext: Vec3f = [loNextAlpha * loAq2 + loNextAlpha * gauss1, 2.0'f32 * loAq2 + gauss1, gHess]
      let gHiNext: Vec3f = [hiNextAlpha * hiAq2 + hiNextAlpha * gauss1, 2.0'f32 * hiAq2 + gauss1, gHess]
      let gMid: Vec3f = [midAlpha * midAq2 + midAlpha * gauss1, 2.0'f32 * midAq2 + gauss1, gHess]
      var loNext: Vec3f = if gaussAtEnd: [0.0'f32, 0.0'f32, 0.0'f32] else: gLoNext
      var hiNext: Vec3f = if gaussAtEnd: [0.0'f32, 0.0'f32, 0.0'f32] else: gHiNext
      var mid: Vec3f = if gaussAtEnd: [0.0'f32, 0.0'f32, 0.0'f32] else: gMid

      for efcid in ne ..< nenf:
        let d = efcD[efcOff + efcid]
        let f = efcFrictionloss[efcOff + efcid]
        let jr = jaref[efcid]
        let jvVal = jv[efcid]
        let rf = safeDiv(f, d)
        let c0 = evalFrictionlossCost(jr, f, rf, d)
        let pLo = evalFrictionlossPt(jr + loNextAlpha * jvVal, f, rf, jvVal, d)
        let pHi = evalFrictionlossPt(jr + hiNextAlpha * jvVal, f, rf, jvVal, d)
        let pMid = evalFrictionlossPt(jr + midAlpha * jvVal, f, rf, jvVal, d)
        loNext[0] += pLo[0] - c0
        loNext[1] += pLo[1]
        loNext[2] += pLo[2]
        hiNext[0] += pHi[0] - c0
        hiNext[1] += pHi[1]
        hiNext[2] += pHi[2]
        mid[0] += pMid[0] - c0
        mid[1] += pMid[1]
        mid[2] += pMid[2]

      for efcid in nenf ..< nefc:
        let d = efcD[efcOff + efcid]
        let jr = jaref[efcid]
        let jvVal = jv[efcid]
        let xLo = jr + loNextAlpha * jvVal
        let xHi = jr + hiNextAlpha * jvVal
        let xMid = jr + midAlpha * jvVal
        let quad0 = 0.5'f32 * d * jr * jr
        let cost0 = if jr < 0.0'f32: quad0 else: 0.0'f32
        let offset = quad0 - cost0
        let jvD = jvVal * d
        let grad0 = jvD * jr
        let hess = jvVal * jvD
        if xLo < 0.0'f32:
          let ah = loNextAlpha * hess
          loNext[0] += loNextAlpha * (grad0 + 0.5'f32 * ah) + offset
          loNext[1] += grad0 + ah
          loNext[2] += hess
        else:
          loNext[0] -= cost0
        if xHi < 0.0'f32:
          let ah = hiNextAlpha * hess
          hiNext[0] += hiNextAlpha * (grad0 + 0.5'f32 * ah) + offset
          hiNext[1] += grad0 + ah
          hiNext[2] += hess
        else:
          hiNext[0] -= cost0
        if xMid < 0.0'f32:
          let ah = midAlpha * hess
          mid[0] += midAlpha * (grad0 + 0.5'f32 * ah) + offset
          mid[1] += grad0 + ah
          mid[2] += hess
        else:
          mid[0] -= cost0

      if gaussAtEnd:
        loNext = [gLoNext[0] + loNext[0], gLoNext[1] + loNext[1], gLoNext[2] + loNext[2]]
        hiNext = [gHiNext[0] + hiNext[0], gHiNext[1] + hiNext[1], gHiNext[2] + hiNext[2]]
        mid = [gMid[0] + mid[0], gMid[1] + mid[1], gMid[2] + mid[2]]

      let convLo = abs(loNext[1]) < gtolAccept and loNext[0] < 0.0'f32
      let convHi = abs(hiNext[1]) < gtolAccept and hiNext[0] < 0.0'f32
      let convMid = abs(mid[1]) < gtolAccept and mid[0] < 0.0'f32
      let converged = convLo or convHi or convMid
      var swapLo = false
      var swapHi = false
      if converged:
        var convPt: Vec3f = [MjMaxVal, 0.0'f32, 0.0'f32]
        var convAlpha = 0.0'f32
        if convLo and loNext[0] < convPt[0]:
          convPt = loNext
          convAlpha = loNextAlpha
        if convHi and hiNext[0] < convPt[0]:
          convPt = hiNext
          convAlpha = hiNextAlpha
        if convMid and mid[0] < convPt[0]:
          convPt = mid
          convAlpha = midAlpha
        lo = convPt
        loAlpha = convAlpha
        hi = convPt
        hiAlpha = convAlpha
      else:
        let swapLoLoNext = inBracket(lo, loNext)
        if swapLoLoNext:
          lo = loNext
          loAlpha = loNextAlpha
        let swapLoMid = inBracket(lo, mid)
        if swapLoMid:
          lo = mid
          loAlpha = midAlpha
        let swapLoHiNext = inBracket(lo, hiNext)
        if swapLoHiNext:
          lo = hiNext
          loAlpha = hiNextAlpha
        swapLo = swapLoLoNext or swapLoMid or swapLoHiNext

        let swapHiHiNext = inBracket(hi, hiNext) or (hi[1] < 0.0'f32 and hiNext[1] > 0.0'f32)
        if swapHiHiNext:
          hi = hiNext
          hiAlpha = hiNextAlpha
        let swapHiMid = inBracket(hi, mid)
        if swapHiMid:
          hi = mid
          hiAlpha = midAlpha
        let swapHiLoNext = inBracket(hi, loNext)
        if swapHiLoNext:
          hi = loNext
          hiAlpha = loNextAlpha
        swapHi = swapHiHiNext or swapHiMid or swapHiLoNext

      let lsDone =
        converged or
        (not swapLo and not swapHi) or
        (lo[0] < 0.0'f32 and lo[1] < 0.0'f32 and lo[1] > -gtol) or
        (hi[0] < 0.0'f32 and hi[1] > 0.0'f32 and hi[1] < gtol)

      let improved = lo[0] < 0.0'f32 or hi[0] < 0.0'f32
      if improved:
        let loBetter = lo[0] < hi[0]
        alphaVal = if loBetter: loAlpha else: hiAlpha
        improvementVal = -(if loBetter: lo[0] else: hi[0])

      if lsDone:
        lsConverged = true
        break
  else:
    alphaVal = loAlphaIn
    improvementVal = -loIn[0]

  for i in 0 ..< nv:
    qacc[qaOff + i] += alphaVal * search[i]
    efcMa[maOff + i] += alphaVal * mv[i]

  for efcid in 0 ..< nefc:
    jaref[efcid] += alphaVal * jv[efcid]

  improvementOut = improvementVal
  alphaOut = alphaVal
  lsExhaustedOut = if incremental: abs(alphaVal) < noiseFloor else: false
  if not lsConverged:
    overflow[w] = overflow[w] or OverflowLsIterations

proc newtonSolveWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr NewtonSolveArgs](arg)
  let nv = a.nv
  let nvPad = a.nvPad
  let njmax = a.njmax
  let hScratch = scratchNoZero(hCopyBuf, 2 * nv * nvPad)
  let hLocal = hScratch
  let factorPtr = cast[ptr UncheckedArray[float32]](addr hScratch[nv * nvPad])
  let fltLocal = scratchNoZero(solverFltBuf, 2 * njmax + 3 * nv)
  let jarefL = fltLocal
  let jvL = at(fltLocal, njmax)
  let searchL = at(fltLocal, 2 * njmax)
  let mvL = at(fltLocal, 2 * njmax + nv)
  let gradL = at(fltLocal, 2 * njmax + 2 * nv)
  let intLocal = scratchIntNoZero(solverIntBuf, njmax + njmax + njmax * max(1, nv))
  let quadChangedL = intLocal
  let rowNnzL = cast[ptr UncheckedArray[int32]](addr intLocal[njmax])
  let rowColsL = cast[ptr UncheckedArray[int32]](addr intLocal[2 * njmax])

  while true:
    let w = claimTask()
    if w >= a.nworld:
      break

    var jrow {.noinit.}: array[JRowMax, float32]
    var treeWork {.noinit.}: array[JRowMax, float32]
    let treeWorkPtr = cast[ptr UncheckedArray[float32]](addr treeWork[0])

    let ne = int(a.ne[w])
    let nf = int(a.nf[w])
    let nefc = min(njmax, int(a.nefc[w]))
    let nenf = min(ne + nf, nefc)

    let qaOff = w * a.qaccStride
    let qasOff = w * a.qaccSmoothStride
    let qawOff = w * a.qaccWarmstartStride
    let qsOff = w * a.qfrcSmoothStride
    let qcOff = w * a.qfrcConstraintStride
    let maOff = w * a.maStride
    let mOff = w * a.nC
    let efcOff = w * njmax
    var jWorldOff = w * njmax * nvPad
    var jPtr = a.efcJ
    if a.sparse and nefc > 0:
      let jd = scratchNoZero(jSparseBuf, nefc * nvPad)
      let jW = w * a.jNnz
      for r in 0 ..< nefc:
        let row = r * nvPad
        zeroMem(addr jd[row], nvPad * sizeof(float32))
        let radr = int(a.jRowadr[w * njmax + r])
        let rn = int(a.jRownnz[w * njmax + r])
        for k in 0 ..< rn:
          jd[row + int(a.jColind[jW + radr + k])] = a.efcJ[jW + radr + k]
      jPtr = jd
      jWorldOff = 0

    for r in 0 ..< nefc:
      let jRow = jWorldOff + r * nvPad
      let cBase = r * nv
      var cnt = 0'i32
      for i in 0 ..< nv:
        if jPtr[jRow + i] != 0.0'f32:
          rowColsL[cBase + int(cnt)] = int32(i)
          inc cnt
      rowNnzL[r] = cnt

    let useTree = a.tree and nv <= JRowMax and a.parent != nil and a.anc != nil and a.depth != nil and
      denseRowsAreChains(jPtr, jWorldOff, nv, nvPad, nefc, a.anc, a.depth)

    if a.warmstart and int(a.nefc[w]) > 0:
      copyMem(addr a.qacc[qaOff], addr a.qaccWarmstart[qawOff], nv * sizeof(float32))
    else:
      copyMem(addr a.qacc[qaOff], addr a.qaccSmooth[qasOff], nv * sizeof(float32))

    var solverNiter = 0'i32
    var searchUnchanged = false
    var lsExhausted = false

    # Jaref = J @ qacc - aref
    for efcid in 0 ..< nefc:
      let jRow = jWorldOff + efcid * nvPad
      let rn = int(rowNnzL[efcid])
      let cBase = efcid * nv
      var jr = 0.0'f32
      for k in 0 ..< rn:
        let col = int(rowColsL[cBase + k])
        jr += jPtr[jRow + col] * a.qacc[qaOff + col]
      jarefL[efcid] = jr - a.efcAref[efcOff + efcid]

    # Ma = M @ qacc
    for i in 0 ..< nv:
      var acc = 0.0'f32
      let rStart = int(a.mMulmRowadr[i])
      let rEnd = int(a.mMulmRowadr[i + 1])
      for k in rStart ..< rEnd:
        acc += a.M[mOff + int(a.mMulmMadr[k])] * a.qacc[qaOff + int(a.mMulmCol[k])]
      a.efcMa[maOff + i] = acc

    # Initial constraint evaluation & qfrc_constraint = J^T @ force
    zeroMem(addr a.qfrcConstraint[qcOff], nv * sizeof(float32))
    for efcid in 0 ..< nefc:
      let d = a.efcD[efcOff + efcid]
      let f = if efcid >= ne and efcid < nenf: a.efcFrictionloss[efcOff + efcid] else: 0.0'f32
      let (force, state) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], d, f)
      a.efcForce[efcOff + efcid] = force
      a.efcState[efcOff + efcid] = state
      if force != 0.0'f32:
        let jRow = jWorldOff + efcid * nvPad
        let rn = int(rowNnzL[efcid])
        let cBase = efcid * nv
        for k in 0 ..< rn:
          let col = int(rowColsL[cBase + k])
          a.qfrcConstraint[qcOff + col] += force * jPtr[jRow + col]

    # Initial gradient & H = M + J^T D_quad J in thread-local L1 buffer
    var gDot = 0.0'f32
    for i in 0 ..< nv:
      let g = a.efcMa[maOff + i] - a.qfrcSmooth[qsOff + i] - a.qfrcConstraint[qcOff + i]
      gradL[i] = g
      gDot += g * g
    var gradScale = 1.0'f32

    zeroMem(hLocal, nv * nvPad * sizeof(float32))
    for e in 0 ..< a.nC:
      let mVal = a.M[mOff + e]
      if mVal != 0.0'f32:
        let col = int(a.mColind[e])
        let row = int(a.mHinitI[e])
        hLocal[col * nvPad + row] += mVal

    for efcid in 0 ..< nefc:
      if a.efcState[efcOff + efcid] != Quadratic:
        continue
      let dk = a.efcD[efcOff + efcid]
      if dk == 0.0'f32:
        continue
      let jk = jWorldOff + efcid * nvPad
      let rn = int(rowNnzL[efcid])
      let cBase = efcid * nv
      if rn <= JRowMax:
        for k in 0 ..< rn:
          jrow[k] = jPtr[jk + int(rowColsL[cBase + k])]
        for ki in 0 ..< rn:
          let ji = dk * jrow[ki]
          if ji == 0.0'f32:
            continue
          let hRow = int(rowColsL[cBase + ki]) * nvPad
          for kj in ki ..< rn:
            hLocal[hRow + int(rowColsL[cBase + kj])] += ji * jrow[kj]
      else:
        for ki in 0 ..< rn:
          let i = int(rowColsL[cBase + ki])
          let ji = dk * jPtr[jk + i]
          if ji == 0.0'f32:
            continue
          let hRow = i * nvPad
          for kj in ki ..< rn:
            let jj = int(rowColsL[cBase + kj])
            hLocal[hRow + jj] += ji * jPtr[jk + jj]

    var rowEndEnv {.noinit.}: array[512, int32]
    let rowEndPtr = cast[ptr UncheckedArray[int32]](addr rowEndEnv[0])
    for i in 0 ..< nv:
      let rowOff = i * nvPad + i
      copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
    if useTree:
      treeFactorize(factorPtr, nv, nvPad, a.parent, a.descPtr, a.descIdx)
    else:
      choleskyFactorizeEnv(factorPtr, nv, nvPad, rowEndPtr)

    for i in 0 ..< nv:
      searchL[i] = gradL[i]
    if useTree:
      treeSolve(factorPtr, nv, nvPad, a.parent, a.descPtr, a.descIdx, searchL, searchL, treeWorkPtr)
    else:
      choleskySolveEnv(factorPtr, nv, nvPad, searchL, rowEndPtr)

    var searchDot = 0.0'f32
    var newtonDecrement = 0.0'f32
    for i in 0 ..< nv:
      let xi = searchL[i]
      searchDot += xi * xi
      newtonDecrement += gradL[i] * xi
      searchL[i] = -xi

    let tolerance = a.optTolerance[w mod a.nTol]
    let meaninertia = a.statMeaninertia[w mod a.nMeaninertia]
    let invScale = 1.0'f32 / (meaninertia * float32(nv))

    for iter in 0 ..< a.optIterations:
      if not searchUnchanged:
        for i in 0 ..< nv:
          var acc = 0.0'f32
          let rStart = int(a.mMulmRowadr[i])
          let rEnd = int(a.mMulmRowadr[i + 1])
          for k in rStart ..< rEnd:
            acc += a.M[mOff + int(a.mMulmMadr[k])] * searchL[int(a.mMulmCol[k])]
          mvL[i] = acc
        for efcid in 0 ..< nefc:
          let jRow = jWorldOff + efcid * nvPad
          let rn = int(rowNnzL[efcid])
          let cBase = efcid * nv
          var jvVal = 0.0'f32
          for k in 0 ..< rn:
            let col = int(rowColsL[cBase + k])
            jvVal += jPtr[jRow + col] * searchL[col]
          jvL[efcid] = jvVal

      var improvement = 0.0'f32
      var alphaVal = 0.0'f32
      linesearchPyramidalLocal(
        w, ne, nf, nefc, nv, a.lsIterations,
        a.nTol, a.nLsTol, a.nMeaninertia, a.qfrcSmoothStride, a.qaccStride, a.maStride,
        true, false,
        a.optTolerance, a.optLsTolerance, a.statMeaninertia,
        a.qfrcSmooth, a.efcD, a.efcFrictionloss, efcOff,
        jarefL, searchL, mvL, jvL, searchDot,
        a.qacc, a.efcMa, a.overflow,
        improvement, alphaVal, lsExhausted,
      )

      var quadChanged = 0
      var stateChanged = if lsExhausted: 1'i32 else: 0'i32
      for efcid in 0 ..< nefc:
        let oldState = a.efcState[efcOff + efcid]
        let d = a.efcD[efcOff + efcid]
        let f = if efcid >= ne and efcid < nenf: a.efcFrictionloss[efcOff + efcid] else: 0.0'f32
        let (force, newState) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], d, f)
        a.efcForce[efcOff + efcid] = force
        a.efcState[efcOff + efcid] = newState
        if (oldState == Quadratic) != (newState == Quadratic):
          quadChangedL[quadChanged] = int32(efcid)
          inc quadChanged
        if oldState != newState:
          inc stateChanged

      if stateChanged == 0:
        searchUnchanged = true
        let sigma = gradScale
        let newSigma = sigma - alphaVal
        let ratio = if sigma != 0.0'f32: newSigma / sigma else: 0.0'f32
        let ratioSq = ratio * ratio
        gDot *= ratioSq
        newtonDecrement *= ratioSq
        gradScale = newSigma
      else:
        searchUnchanged = false
        gradScale = 1.0'f32
        zeroMem(addr a.qfrcConstraint[qcOff], nv * sizeof(float32))
        for efcid in 0 ..< nefc:
          let force = a.efcForce[efcOff + efcid]
          if force != 0.0'f32:
            let jRow = jWorldOff + efcid * nvPad
            let rn = int(rowNnzL[efcid])
            let cBase = efcid * nv
            for k in 0 ..< rn:
              let col = int(rowColsL[cBase + k])
              a.qfrcConstraint[qcOff + col] += force * jPtr[jRow + col]

        var gDotIter = 0.0'f32
        for i in 0 ..< nv:
          let g = a.efcMa[maOff + i] - a.qfrcSmooth[qsOff + i] - a.qfrcConstraint[qcOff + i]
          gradL[i] = g
          gDotIter += g * g
        gDot = gDotIter

        let earlyImpr = improvement * invScale
        let earlyGrad = sqrt(gDot) * invScale
        let earlyDone =
          (alphaVal == 0.0'f32) or
          (earlyImpr > 0.0'f32 and earlyImpr < tolerance) or
          (earlyGrad < tolerance)
        if earlyDone or int(solverNiter) + 1 == a.optIterations:
          solverNiter += 1
          if not earlyDone:
            a.overflow[w] = a.overflow[w] or OverflowIterations
          break

        if quadChanged > 0:
          for cIdx in 0 ..< quadChanged:
            let efcid = int(quadChangedL[cIdx])
            let d = a.efcD[efcOff + efcid]
            let dk = if a.efcState[efcOff + efcid] == Quadratic: d else: -d
            if dk == 0.0'f32:
              continue
            let jk = jWorldOff + efcid * nvPad
            let rn = int(rowNnzL[efcid])
            let cBase = efcid * nv
            if rn <= JRowMax:
              for k in 0 ..< rn:
                jrow[k] = jPtr[jk + int(rowColsL[cBase + k])]
              for ki in 0 ..< rn:
                let ji = dk * jrow[ki]
                if ji == 0.0'f32:
                  continue
                let hRow = int(rowColsL[cBase + ki]) * nvPad
                for kj in ki ..< rn:
                  hLocal[hRow + int(rowColsL[cBase + kj])] += ji * jrow[kj]
            else:
              for ki in 0 ..< rn:
                let i = int(rowColsL[cBase + ki])
                let ji = dk * jPtr[jk + i]
                if ji == 0.0'f32:
                  continue
                let hRow = i * nvPad
                for kj in ki ..< rn:
                  let jj = int(rowColsL[cBase + kj])
                  hLocal[hRow + jj] += ji * jPtr[jk + jj]
          for i in 0 ..< nv:
            let rowOff = i * nvPad + i
            copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
          if useTree:
            treeFactorize(factorPtr, nv, nvPad, a.parent, a.descPtr, a.descIdx)
          else:
            choleskyFactorizeEnv(factorPtr, nv, nvPad, rowEndPtr)

        for i in 0 ..< nv:
          searchL[i] = gradL[i]
        if useTree:
          treeSolve(factorPtr, nv, nvPad, a.parent, a.descPtr, a.descIdx, searchL, searchL, treeWorkPtr)
        else:
          choleskySolveEnv(factorPtr, nv, nvPad, searchL, rowEndPtr)

        var sdIter = 0.0'f32
        var ndIter = 0.0'f32
        for i in 0 ..< nv:
          let xi = searchL[i]
          sdIter += xi * xi
          ndIter += gradL[i] * xi
          searchL[i] = -xi
        searchDot = sdIter
        newtonDecrement = ndIter

      solverNiter += 1
      let impr = improvement * invScale
      let gradNorm = sqrt(gDot) * invScale
      let modelImpr = 0.5'f32 * newtonDecrement * invScale
      let isDone =
        (alphaVal == 0.0'f32) or
        (impr > 0.0'f32 and impr < tolerance) or
        (gradNorm < tolerance) or
        (modelImpr < tolerance)
      if isDone or int(solverNiter) == a.optIterations:
        if not isDone and int(solverNiter) == a.optIterations:
          a.overflow[w] = a.overflow[w] or OverflowIterations
        break

    a.solverNiter[w] = solverNiter
    for i in 0 ..< nv:
      a.qfrcConstraint[qcOff + i] = a.efcMa[maOff + i] - a.qfrcSmooth[qsOff + i] - gradScale * gradL[i]

proc newtonSolveDense*(
  nworld, nv, nvPad, njmax, nC, optIterations, lsIterations, warmstart: int,
  nTol, nLsTol, nMeaninertia: int,
  qfrcSmoothStride, qaccSmoothStride, qaccWarmstartStride, qaccStride, qfrcConstraintStride, maStride: int,
  optTolerance, optLsTolerance, statMeaninertia: uint64,
  mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr: uint64,
  ne, nf, nefc, solverNiter, overflow: uint64,
  M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint: uint64,
  efcJ, efcD, efcAref, efcFrictionloss, efcForce, efcMa, efcState: uint64,
  quadChangedIds, quadChangedCount, stateChangedCount: uint64,
  jaref, search, searchDot, mv, jv, grad, gradDot, newtonDecrement, gradScale: uint64,
  improvement, alpha, H, hfactor: uint64,
  searchUnchanged, done, lsExhausted: uint64,
  tree: int, parent, descPtr, descIdx, anc, depth: uint64,
  sparse: int, jRowadr, jRownnz, jColind: uint64, jNnz: int,
): void {.exportpy: "newton_solve_dense".} =
  var args = NewtonSolveArgs(
    nworld: nworld, nv: nv, nvPad: nvPad, njmax: njmax, nC: nC,
    optIterations: optIterations, lsIterations: lsIterations,
    nTol: nTol, nLsTol: nLsTol, nMeaninertia: nMeaninertia,
    qfrcSmoothStride: qfrcSmoothStride, qaccSmoothStride: qaccSmoothStride,
    qaccWarmstartStride: qaccWarmstartStride, qaccStride: qaccStride,
    qfrcConstraintStride: qfrcConstraintStride, maStride: maStride,
    warmstart: warmstart != 0, hasHfactor: hfactor != 0,
    optTolerance: toPtr[float32](optTolerance), optLsTolerance: toPtr[float32](optLsTolerance),
    statMeaninertia: toPtr[float32](statMeaninertia),
    mColind: toPtr[int32](mColind), mHinitI: toPtr[int32](mHinitI),
    mMulmRowadr: toPtr[int32](mMulmRowadr), mMulmCol: toPtr[int32](mMulmCol),
    mMulmMadr: toPtr[int32](mMulmMadr),
    ne: toPtr[int32](ne), nf: toPtr[int32](nf), nefc: toPtr[int32](nefc),
    solverNiter: toPtr[int32](solverNiter), overflow: toPtr[int32](overflow),
    M: toPtr[float32](M), qfrcSmooth: toPtr[float32](qfrcSmooth),
    qaccSmooth: toPtr[float32](qaccSmooth), qaccWarmstart: toPtr[float32](qaccWarmstart),
    qacc: toPtr[float32](qacc), qfrcConstraint: toPtr[float32](qfrcConstraint),
    efcJ: toPtr[float32](efcJ), efcD: toPtr[float32](efcD), efcAref: toPtr[float32](efcAref),
    efcFrictionloss: toPtr[float32](efcFrictionloss), efcForce: toPtr[float32](efcForce),
    efcMa: toPtr[float32](efcMa), efcState: toPtr[int32](efcState),
    quadChangedIds: toPtr[int32](quadChangedIds), quadChangedCount: toPtr[int32](quadChangedCount),
    stateChangedCount: toPtr[int32](stateChangedCount),
    jaref: toPtr[float32](jaref), search: toPtr[float32](search),
    searchDot: toPtr[float32](searchDot), mv: toPtr[float32](mv), jv: toPtr[float32](jv),
    grad: toPtr[float32](grad), gradDot: toPtr[float32](gradDot),
    newtonDecrement: toPtr[float32](newtonDecrement), gradScale: toPtr[float32](gradScale),
    improvement: toPtr[float32](improvement), alpha: toPtr[float32](alpha),
    H: toPtr[float32](H), hfactor: toPtr[float32](hfactor),
    searchUnchanged: toPtr[bool](searchUnchanged), done: toPtr[bool](done),
    lsExhausted: toPtr[bool](lsExhausted),
    tree: tree != 0, parent: toPtr[int32](parent),
    descPtr: toPtr[int32](descPtr), descIdx: toPtr[int32](descIdx),
    anc: toPtr[int8](anc), depth: toPtr[int32](depth),
    sparse: sparse != 0,
    jRowadr: toPtr[int32](jRowadr), jRownnz: toPtr[int32](jRownnz),
    jColind: toPtr[int32](jColind), jNnz: jNnz,
  )
  runJob(newtonSolveWorker, addr args, if nworld * nv >= 256: nworld else: 1)

# ==============================================================================
# Step pipeline fast paths: gravity, broadphase, contact rows, kinematics.
#
# Warp's CPU backend runs each kernel on a single lane, so these scalar loops
# spread over the worker pool are a large win.  Quaternions are w-first
# (index 0 = real part, matching `_src/math.py`), matrices are column-major
# with memory order `m[c * 3 + r]`.

const
  BpFlagsCap = 1 shl 24  # store one pass flag per (world, pair); above this, re-filter
  EfcUpdateChunk = 32
  MjMinVal = 1.0e-15'f32
  MjMinImp = 0.0001'f32
  MjMaxImp = 0.9999'f32
  DisableRefsafe = 4096'i32
  ContactConstraint = 1'i32  # types.ContactType.CONSTRAINT
  ConstraintContactFrictionless = 5'i32
  ConstraintContactPyramidal = 6'i32
  GeomTypeMesh = 7'i32
  JointTypeFree = 0'i32
  JointTypeBall = 1'i32
  JointTypeSlide = 2'i32
  JointTypeHinge = 3'i32
  SleepStatic = -1'i32
  SleepAsleep = 0'i32

type
  Quatf = array[4, float32]

func mulQuat(u, v: Quatf): Quatf {.inline.} =
  Quatf([
    u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
    u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
    u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
    u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
  ])

func rotVecQuat(vec: Vec3f, quat: Quatf): Vec3f {.inline.} =
  # mirrors math.rot_vec_quat operation-for-operation (2 * (dot * u), then k * vec, then 2 * s * cross)
  let s = quat[0]
  let u = [quat[1], quat[2], quat[3]]
  let du = u[0] * vec[0] + u[1] * vec[1] + u[2] * vec[2]
  let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
  let k0 = s * s - uu
  let cx = u[1] * vec[2] - u[2] * vec[1]
  let cy = u[2] * vec[0] - u[0] * vec[2]
  let cz = u[0] * vec[1] - u[1] * vec[0]
  let twoS = 2.0'f32 * s
  Vec3f([
    2.0'f32 * (du * u[0]) + k0 * vec[0] + twoS * cx,
    2.0'f32 * (du * u[1]) + k0 * vec[1] + twoS * cy,
    2.0'f32 * (du * u[2]) + k0 * vec[2] + twoS * cz,
  ])

proc fma32(a, b, c: float32): float32 {.importc: "fmaf", header: "<math.h>".}

func vadd(a, b: Vec3f): Vec3f {.inline.} =
  Vec3f([a[0] + b[0], a[1] + b[1], a[2] + b[2]])

func vsub(a, b: Vec3f): Vec3f {.inline.} =
  Vec3f([a[0] - b[0], a[1] - b[1], a[2] - b[2]])

func axisAngleToQuat(axis: Vec3f, angle: float32): Quatf {.inline.} =
  let s = sin(angle * 0.5'f32)
  let c = cos(angle * 0.5'f32)
  Quatf([c, axis[0] * s, axis[1] * s, axis[2] * s])

func normQuat(q: Quatf): Quatf {.inline.} =
  let l = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
  if l > 0.0'f32:
    let inv = 1.0'f32 / l
    return Quatf([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
  Quatf([0.0'f32, 0.0'f32, 0.0'f32, 1.0'f32])

func quatToMat(q: Quatf): array[9, float32] {.inline.} =
  let q00 = q[0] * q[0]
  let q01 = q[0] * q[1]
  let q02 = q[0] * q[2]
  let q03 = q[0] * q[3]
  let q11 = q[1] * q[1]
  let q12 = q[1] * q[2]
  let q13 = q[1] * q[3]
  let q22 = q[2] * q[2]
  let q23 = q[2] * q[3]
  let q33 = q[3] * q[3]
  [
    q00 + q11 - q22 - q33,
    2.0'f32 * (q12 - q03),
    2.0'f32 * (q13 + q02),
    2.0'f32 * (q12 + q03),
    q00 - q11 + q22 - q33,
    2.0'f32 * (q23 - q01),
    2.0'f32 * (q13 - q02),
    2.0'f32 * (q23 + q01),
    q00 - q11 - q22 + q33,
  ]

# ------------------------------------------------------------------------------
# Gravity / gravcomp forces (mirror of passive._gravity_force).

type
  GravityForceArgs = object
    nworld, nbody, nv, qfrcStride: int
    gravityWorlds: int
    gravcompWorlds, gravcompStride: int
    massWorlds, massStride: int
    xiposStride, comStride, cdofStride, isdofStride: int
    gravity, mass, gravcomp: ptr UncheckedArray[float32]
    xipos, subtreeCom, cdof, qfrcGravcomp: ptr UncheckedArray[float32]
    bodyRootid, bodyIsdofancestor: ptr UncheckedArray[int32]

proc gravityForceWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr GravityForceArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    let gOff = (w mod a.gravityWorlds) * 3
    let gx = a.gravity[gOff]
    let gy = a.gravity[gOff + 1]
    let gz = a.gravity[gOff + 2]
    let gcOff = (w mod a.gravcompWorlds) * a.gravcompStride
    let mOff = (w mod a.massWorlds) * a.massStride
    let xiOff = w * a.xiposStride
    let comOff = w * a.comStride
    let cdofOff = w * a.cdofStride
    let qOff = w * a.qfrcStride

    for b in 1 ..< a.nbody:
      let gravcomp = a.gravcomp[gcOff + b]
      if gravcomp == 0.0'f32:
        continue
      let mass = a.mass[mOff + b] * gravcomp
      let fx = -gx * mass
      let fy = -gy * mass
      let fz = -gz * mass
      let root = int(a.bodyRootid[b])
      let ox = a.xipos[xiOff + b * 3] - a.subtreeCom[comOff + root * 3]
      let oy = a.xipos[xiOff + b * 3 + 1] - a.subtreeCom[comOff + root * 3 + 1]
      let oz = a.xipos[xiOff + b * 3 + 2] - a.subtreeCom[comOff + root * 3 + 2]
      let isdofOff = b * a.isdofStride
      for d in 0 ..< a.nv:
        if a.bodyIsdofancestor[isdofOff + d] == 0:
          continue
        let c = cdofOff + d * 6
        let ax = a.cdof[c]
        let ay = a.cdof[c + 1]
        let az = a.cdof[c + 2]
        let jx = a.cdof[c + 3] + (ay * oz - az * oy)
        let jy = a.cdof[c + 4] + (az * ox - ax * oz)
        let jz = a.cdof[c + 5] + (ax * oy - ay * ox)
        a.qfrcGravcomp[qOff + d] += jx * fx + jy * fy + jz * fz

proc gravityForceDense*(
  nworld, nbody, nv, qfrcStride: int,
  gravityWorlds, gravcompWorlds, gravcompStride, massWorlds, massStride: int,
  xiposStride, comStride, cdofStride, isdofStride: int,
  gravity, mass, gravcomp: uint64,
  xipos, subtreeCom, cdof, qfrcGravcomp: uint64,
  bodyRootid, bodyIsdofancestor: uint64,
): void {.exportpy: "gravity_force_dense".} =
  var args = GravityForceArgs(
    nworld: nworld, nbody: nbody, nv: nv, qfrcStride: qfrcStride,
    gravityWorlds: gravityWorlds,
    gravcompWorlds: gravcompWorlds, gravcompStride: gravcompStride,
    massWorlds: massWorlds, massStride: massStride,
    xiposStride: xiposStride, comStride: comStride, cdofStride: cdofStride, isdofStride: isdofStride,
    gravity: toPtr[float32](gravity), mass: toPtr[float32](mass), gravcomp: toPtr[float32](gravcomp),
    xipos: toPtr[float32](xipos), subtreeCom: toPtr[float32](subtreeCom), cdof: toPtr[float32](cdof),
    qfrcGravcomp: toPtr[float32](qfrcGravcomp),
    bodyRootid: toPtr[int32](bodyRootid), bodyIsdofancestor: toPtr[int32](bodyIsdofancestor),
  )
  runJob(gravityForceWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# NxN broadphase (mirror of collision_driver._nxn_broadphase).
#
# Two passes: a parallel count per world, then a parallel fill emitting pairs in
# world-major order, which reproduces the serial Warp CPU ordering exactly.

type
  BroadphaseArgs = object
    nworld, npairs, naconmax, filter: int
    ngeom: int
    rboundWorlds, marginWorlds, gapWorlds, dataidWorlds, aabbWorlds: int
    awakeStride: int
    geomType, geomBodyid: ptr UncheckedArray[int32]
    geomDataid: ptr UncheckedArray[int32]
    geomAabb, geomRbound, geomMargin, geomGap: ptr UncheckedArray[float32]
    nxnPair, nxnPairid: ptr UncheckedArray[int32]
    geomXpos, geomXmat: ptr UncheckedArray[float32]
    bodyAwake, bodyAwakePrev: ptr UncheckedArray[int32]
    ncollision: ptr UncheckedArray[int32]
    counts: ptr UncheckedArray[int32]
    flags: ptr UncheckedArray[uint8]
    collisionPair, collisionPairid, collisionWorldid: ptr UncheckedArray[int32]
    checkMesh, enableSleep, incremental: bool

func matVec(m: array[9, float32], v: Vec3f): Vec3f {.inline.} =
  Vec3f([
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ])


func bpRbound(a: ptr BroadphaseArgs, w, geom: int): float32 {.inline.} =
  a.geomRbound[(w mod a.rboundWorlds) * a.ngeom + geom]

func bpMargin(a: ptr BroadphaseArgs, w, geom: int): float32 {.inline.} =
  a.geomMargin[(w mod a.marginWorlds) * a.ngeom + geom]

func bpGap(a: ptr BroadphaseArgs, w, geom: int): float32 {.inline.} =
  a.geomGap[(w mod a.gapWorlds) * a.ngeom + geom]

func bpXpos(a: ptr BroadphaseArgs, w, geom: int): Vec3f {.inline.} =
  let off = (w * a.ngeom + geom) * 3
  Vec3f([a.geomXpos[off], a.geomXpos[off + 1], a.geomXpos[off + 2]])

func bpXmat(a: ptr BroadphaseArgs, w, geom: int): array[9, float32] {.inline.} =
  let off = (w * a.ngeom + geom) * 9
  [
    a.geomXmat[off], a.geomXmat[off + 1], a.geomXmat[off + 2],
    a.geomXmat[off + 3], a.geomXmat[off + 4], a.geomXmat[off + 5],
    a.geomXmat[off + 6], a.geomXmat[off + 7], a.geomXmat[off + 8],
  ]

func bpSphereFilter(rbound1, rbound2, margin1, margin2: float32, xpos1, xpos2: Vec3f): bool {.inline.} =
  let bound = rbound1 + rbound2 + margin1 + margin2
  let dx = xpos2[0] - xpos1[0]
  let dy = xpos2[1] - xpos1[1]
  let dz = xpos2[2] - xpos1[2]
  dx * dx + dy * dy + dz * dz <= bound * bound

func bpAabbFilter(center1, center2, size1, size2: Vec3f, margin1, margin2: float32, xpos1, xpos2: Vec3f, xmat1, xmat2: array[9, float32]): bool {.inline.} =
  var c1 = matVec(xmat1, center1)
  c1[0] += xpos1[0]
  c1[1] += xpos1[1]
  c1[2] += xpos1[2]
  var c2 = matVec(xmat2, center2)
  c2[0] += xpos2[0]
  c2[1] += xpos2[1]
  c2[2] += xpos2[2]
  let margin = margin1 + margin2

  let signs = [-1.0'f32, 1.0'f32]
  var min1 = [MjMaxVal, MjMaxVal, MjMaxVal]
  var max1 = [-MjMaxVal, -MjMaxVal, -MjMaxVal]
  var min2 = [MjMaxVal, MjMaxVal, MjMaxVal]
  var max2 = [-MjMaxVal, -MjMaxVal, -MjMaxVal]
  for i in 0 ..< 2:
    for j in 0 ..< 2:
      for k in 0 ..< 2:
        let corner1 = Vec3f([signs[i] * size1[0], signs[j] * size1[1], signs[k] * size1[2]])
        let pos1 = matVec(xmat1, corner1)
        let corner2 = Vec3f([signs[i] * size2[0], signs[j] * size2[1], signs[k] * size2[2]])
        let pos2 = matVec(xmat2, corner2)
        for c in 0 ..< 3:
          if pos1[c] > max1[c]: max1[c] = pos1[c]
          if pos1[c] < min1[c]: min1[c] = pos1[c]
          if pos2[c] > max2[c]: max2[c] = pos2[c]
          if pos2[c] < min2[c]: min2[c] = pos2[c]

  for c in 0 ..< 3:
    if c1[c] + max1[c] + margin < c2[c] + min2[c]:
      return false
    if c2[c] + max2[c] + margin < c1[c] + min1[c]:
      return false
  true

func bpObbFilter(center1, center2, size1, size2: Vec3f, margin1, margin2: float32, xpos1, xpos2: Vec3f, xmat1, xmat2: array[9, float32]): bool {.inline.} =
  let margin = margin1 + margin2

  var xcenter = [Vec3f([0.0'f32, 0.0'f32, 0.0'f32]), Vec3f([0.0'f32, 0.0'f32, 0.0'f32])]
  xcenter[0] = matVec(xmat1, center1)
  xcenter[0][0] += xpos1[0]
  xcenter[0][1] += xpos1[1]
  xcenter[0][2] += xpos1[2]
  xcenter[1] = matVec(xmat2, center2)
  xcenter[1][0] += xpos2[0]
  xcenter[1][1] += xpos2[1]
  xcenter[1][2] += xpos2[2]

  # columns of each rotation matrix are the box axes
  var normal = [Vec3f([0.0'f32, 0.0'f32, 0.0'f32]), Vec3f([0.0'f32, 0.0'f32, 0.0'f32]),
                Vec3f([0.0'f32, 0.0'f32, 0.0'f32]), Vec3f([0.0'f32, 0.0'f32, 0.0'f32]),
                Vec3f([0.0'f32, 0.0'f32, 0.0'f32]), Vec3f([0.0'f32, 0.0'f32, 0.0'f32])]
  for k in 0 ..< 3:
    normal[k] = Vec3f([xmat1[k], xmat1[3 + k], xmat1[6 + k]])
    normal[3 + k] = Vec3f([xmat2[k], xmat2[3 + k], xmat2[6 + k]])

  var proj: array[2, float32]
  var radius: array[2, float32]
  for j in 0 ..< 2:
    for k in 0 ..< 3:
      let n = normal[3 * j + k]
      for i in 0 ..< 2:
        proj[i] = xcenter[i][0] * n[0] + xcenter[i][1] * n[1] + xcenter[i][2] * n[2]
        let size = if i == 0: size1 else: size2
        let na = normal[3 * i]
        let nb = normal[3 * i + 1]
        let nc = normal[3 * i + 2]
        radius[i] = abs(size[0] * (na[0] * n[0] + na[1] * n[1] + na[2] * n[2])) +
                    abs(size[1] * (nb[0] * n[0] + nb[1] * n[1] + nb[2] * n[2])) +
                    abs(size[2] * (nc[0] * n[0] + nc[1] * n[1] + nc[2] * n[2]))
      if radius[0] + radius[1] + margin < abs(proj[1] - proj[0]):
        return false
  true

func bpFilterPasses(a: ptr BroadphaseArgs, w, geom1, geom2: int): bool {.inline.} =
  let rbound1 = bpRbound(a, w, geom1)
  let rbound2 = bpRbound(a, w, geom2)
  let emargin1 = bpMargin(a, w, geom1) + bpGap(a, w, geom1)
  let emargin2 = bpMargin(a, w, geom2) + bpGap(a, w, geom2)
  let xpos1 = bpXpos(a, w, geom1)
  let xpos2 = bpXpos(a, w, geom2)

  if rbound1 == 0.0'f32 or rbound2 == 0.0'f32:
    if (a.filter and 1) != 0:  # BroadphaseFilter.PLANE
      if rbound1 == 0.0'f32:
        # plane normal = column 2 of xmat1, row-major memory: (mem[2], mem[5], mem[8])
        let xmat1 = bpXmat(a, w, geom1)
        let dist = (xpos2[0] - xpos1[0]) * xmat1[2] + (xpos2[1] - xpos1[1]) * xmat1[5] + (xpos2[2] - xpos1[2]) * xmat1[8]
        return dist <= rbound2 + emargin1 + emargin2
      else:
        let xmat2 = bpXmat(a, w, geom2)
        let dist = (xpos1[0] - xpos2[0]) * xmat2[2] + (xpos1[1] - xpos2[1]) * xmat2[5] + (xpos1[2] - xpos2[2]) * xmat2[8]
        return dist <= rbound1 + emargin1 + emargin2
  else:
    if (a.filter and 2) != 0:  # SPHERE
      if not bpSphereFilter(rbound1, rbound2, emargin1, emargin2, xpos1, xpos2):
        return false
    if (a.filter and 4) != 0 or (a.filter and 8) != 0:  # AABB / OBB
      let aabbId = w mod a.aabbWorlds
      let base1 = (aabbId * a.ngeom + geom1) * 6
      let base2 = (aabbId * a.ngeom + geom2) * 6
      let center1 = Vec3f([a.geomAabb[base1], a.geomAabb[base1 + 1], a.geomAabb[base1 + 2]])
      let size1 = Vec3f([a.geomAabb[base1 + 3], a.geomAabb[base1 + 4], a.geomAabb[base1 + 5]])
      let center2 = Vec3f([a.geomAabb[base2], a.geomAabb[base2 + 1], a.geomAabb[base2 + 2]])
      let size2 = Vec3f([a.geomAabb[base2 + 3], a.geomAabb[base2 + 4], a.geomAabb[base2 + 5]])
      if (a.filter and 4) != 0:
        let xmat1 = bpXmat(a, w, geom1)
        let xmat2 = bpXmat(a, w, geom2)
        if not bpAabbFilter(center1, center2, size1, size2, emargin1, emargin2, xpos1, xpos2, xmat1, xmat2):
          return false
      if (a.filter and 8) != 0:
        let xmat1 = bpXmat(a, w, geom1)
        let xmat2 = bpXmat(a, w, geom2)
        if not bpObbFilter(center1, center2, size1, size2, emargin1, emargin2, xpos1, xpos2, xmat1, xmat2):
          return false
  true

func bpPairPasses(a: ptr BroadphaseArgs, w, geom1, geom2, e: int): bool {.inline.} =
  if a.checkMesh:
    let type1 = a.geomType[geom1]
    let type2 = a.geomType[geom2]
    let dataidId = w mod a.dataidWorlds
    if (type1 == GeomTypeMesh and a.geomDataid[dataidId * a.ngeom + geom1] < 0) or
        (type2 == GeomTypeMesh and a.geomDataid[dataidId * a.ngeom + geom2] < 0):
      return false

  if a.enableSleep:
    let b1 = int(a.geomBodyid[geom1])
    let b2 = int(a.geomBodyid[geom2])
    let s1 = a.bodyAwake[w * a.awakeStride + b1]
    let s2 = a.bodyAwake[w * a.awakeStride + b2]
    if s1 == SleepAsleep and s2 == SleepAsleep:
      return false
    if (s1 == SleepAsleep and s2 == SleepStatic) or (s2 == SleepAsleep and s1 == SleepStatic):
      return false
    if a.incremental:
      let p1 = a.bodyAwakePrev[w * a.awakeStride + b1]
      let p2 = a.bodyAwakePrev[w * a.awakeStride + b2]
      let skippedPass1 =
        (p1 == SleepAsleep and p2 == SleepAsleep) or
        (p1 == SleepAsleep and p2 == SleepStatic) or
        (p2 == SleepAsleep and p1 == SleepStatic)
      if not skippedPass1:
        return false

  if bpFilterPasses(a, w, geom1, geom2):
    return true
  a.nxnPairid[e * 2 + 1] >= 0

proc bpCountWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr BroadphaseArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    var cnt = 0'i32
    if a.flags != nil:
      let fBase = w * a.npairs
      for e in 0 ..< a.npairs:
        let geom1 = int(a.nxnPair[e * 2])
        let geom2 = int(a.nxnPair[e * 2 + 1])
        if bpPairPasses(a, w, geom1, geom2, e):
          a.flags[fBase + e] = 1'u8
          inc cnt
        else:
          a.flags[fBase + e] = 0'u8
    else:
      for e in 0 ..< a.npairs:
        let geom1 = int(a.nxnPair[e * 2])
        let geom2 = int(a.nxnPair[e * 2 + 1])
        if bpPairPasses(a, w, geom1, geom2, e):
          inc cnt
    a.counts[w] = cnt

proc bpFillWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr BroadphaseArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    var cid = int(a.counts[w])
    let fBase = w * a.npairs
    for e in 0 ..< a.npairs:
      let geom1 = int(a.nxnPair[e * 2])
      let geom2 = int(a.nxnPair[e * 2 + 1])
      if a.flags != nil:
        if a.flags[fBase + e] == 0'u8:
          continue
      elif not bpPairPasses(a, w, geom1, geom2, e):
        continue
      if cid < a.naconmax:
        let type1 = a.geomType[geom1]
        let type2 = a.geomType[geom2]
        let p = cid * 2
        if type1 > type2:
          a.collisionPair[p] = int32(geom2)
          a.collisionPair[p + 1] = int32(geom1)
        else:
          a.collisionPair[p] = int32(geom1)
          a.collisionPair[p + 1] = int32(geom2)
        a.collisionPairid[p] = a.nxnPairid[e * 2]
        a.collisionPairid[p + 1] = a.nxnPairid[e * 2 + 1]
        a.collisionWorldid[cid] = int32(w)
      inc cid

proc nxnBroadphaseDense*(
  nworld, npairs, naconmax, filter, ngeom: int,
  rboundWorlds, marginWorlds, gapWorlds, dataidWorlds, aabbWorlds, awakeStride: int,
  checkMesh, enableSleep, incremental: int,
  geomType, geomBodyid, geomDataid: uint64,
  geomAabb, geomRbound, geomMargin, geomGap, nxnPair, nxnPairid: uint64,
  geomXpos, geomXmat, bodyAwake, bodyAwakePrev, ncollision: uint64,
  collisionPair, collisionPairid, collisionWorldid: uint64,
): void {.exportpy: "nxn_broadphase_dense".} =
  if nworld <= 0:
    return
  var args = BroadphaseArgs(
    nworld: nworld, npairs: npairs, naconmax: naconmax, filter: filter, ngeom: ngeom,
    rboundWorlds: rboundWorlds, marginWorlds: marginWorlds, gapWorlds: gapWorlds,
    dataidWorlds: dataidWorlds, aabbWorlds: aabbWorlds, awakeStride: awakeStride,
    checkMesh: checkMesh != 0, enableSleep: enableSleep != 0, incremental: incremental != 0,
    geomType: toPtr[int32](geomType), geomBodyid: toPtr[int32](geomBodyid), geomDataid: toPtr[int32](geomDataid),
    geomAabb: toPtr[float32](geomAabb), geomRbound: toPtr[float32](geomRbound),
    geomMargin: toPtr[float32](geomMargin), geomGap: toPtr[float32](geomGap),
    nxnPair: toPtr[int32](nxnPair), nxnPairid: toPtr[int32](nxnPairid),
    geomXpos: toPtr[float32](geomXpos), geomXmat: toPtr[float32](geomXmat),
    bodyAwake: toPtr[int32](bodyAwake), bodyAwakePrev: toPtr[int32](bodyAwakePrev),
    ncollision: toPtr[int32](ncollision), counts: nil, flags: nil,
    collisionPair: toPtr[int32](collisionPair), collisionPairid: toPtr[int32](collisionPairid),
    collisionWorldid: toPtr[int32](collisionWorldid),
  )
  var counts = newSeq[int32](nworld)
  args.counts = cast[ptr UncheckedArray[int32]](addr counts[0])
  var flags = newSeq[uint8]()
  if nworld * npairs <= BpFlagsCap:
    flags.setLen(nworld * npairs)
    args.flags = cast[ptr UncheckedArray[uint8]](addr flags[0])
  runJob(bpCountWorker, addr args, nworld)

  # exclusive prefix over worlds, continuing from the caller's running count
  let base = int(args.ncollision[0])
  var running = base
  for w in 0 ..< nworld:
    let c = int(args.counts[w])
    args.counts[w] = int32(running)
    running += c
  args.ncollision[0] = int32(running)

  runJob(bpFillWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Contact-row setup (mirror of constraint._efc_contact_init / _efc_contact_update,
# dense pyramidal path).  Contacts are emitted world-major, so the per-world
# ranges come from one serial scan; the efcid allocation then stays sequential
# within each world, matching the serial Warp ordering.

func kbimp(disableflags: int32, timestep: float32,
           solref: ptr UncheckedArray[float32], solrefOff: int,
           solimp: ptr UncheckedArray[float32], solimpOff: int,
           posImp: float32): (float32, float32, float32) {.inline.} =
  var timeconst = solref[solrefOff]
  let dampratio = solref[solrefOff + 1]
  var dmin = solimp[solimpOff]
  let dmax0 = solimp[solimpOff + 1]
  let widthRaw = solimp[solimpOff + 2]
  var mid = solimp[solimpOff + 3]
  var power = solimp[solimpOff + 4]

  if (disableflags and DisableRefsafe) == 0:
    timeconst = max(timeconst, 2.0'f32 * timestep)

  dmin = clamp(dmin, MjMinImp, MjMaxImp)
  let dmax = clamp(dmax0, MjMinImp, MjMaxImp)
  let width = max(MjMinVal, widthRaw)
  mid = clamp(mid, MjMinImp, MjMaxImp)
  power = max(1.0'f32, power)

  let dmaxSq = dmax * dmax
  var k: float32
  if solref[solrefOff] <= 0.0'f32:
    k = -solref[solrefOff] / max(MjMinVal, dmaxSq)
  else:
    k = 1.0'f32 / max(MjMinVal, dmaxSq * timeconst * timeconst * dampratio * dampratio)
  var b: float32
  if solref[solrefOff + 1] <= 0.0'f32:
    b = -solref[solrefOff + 1] / max(MjMinVal, dmax)
  else:
    b = 2.0'f32 / max(MjMinVal, dmax * timeconst)

  let impX = abs(posImp) / width
  var imp: float32
  if dmin == dmax or widthRaw <= MjMinVal:
    imp = 0.5'f32 * (dmin + dmax)
  elif impX <= 0.0'f32:
    imp = dmin
  elif impX >= 1.0'f32:
    imp = dmax
  elif power == 1.0'f32:
    imp = dmin + impX * (dmax - dmin)
  elif impX <= mid:
    let impY = (1.0'f32 / pow(mid, power - 1.0'f32)) * pow(impX, power)
    imp = clamp(dmin + impY * (dmax - dmin), dmin, dmax)
  else:
    let impY = 1.0'f32 - (1.0'f32 / pow(1.0'f32 - mid, power - 1.0'f32)) * pow(1.0'f32 - impX, power)
    imp = clamp(dmin + impY * (dmax - dmin), dmin, dmax)
  (k, b, imp)

type
  EfcContactInitArgs = object
    nworld, nacon, njmax, nmaxdim: int
    flgAdhesion, isElliptic: bool
    contactType, contactDim, contactWorldid, contactGeom: ptr UncheckedArray[int32]
    contactDist, contactIncludemargin, contactAdhesion: ptr UncheckedArray[float32]
    nefc: ptr UncheckedArray[int32]
    efcAddress: ptr UncheckedArray[int32]
    efcId: ptr UncheckedArray[int32]
    starts: ptr UncheckedArray[int32]

proc efcContactInitWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr EfcContactInitArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    let start = int(a.starts[w])
    let stop = int(a.starts[w + 1])
    if start >= stop:
      continue
    var base = int(a.nefc[w])
    for conid in start ..< stop:
      if (a.contactType[conid] and ContactConstraint) == 0:
        continue
      let condim = int(a.contactDim[conid])
      let pos = a.contactDist[conid] - a.contactIncludemargin[conid]
      let active =
        if a.flgAdhesion: (pos < 0.0'f32) or (a.contactAdhesion[conid] != 0.0'f32)
        else: pos < 0.0'f32
      if not active:
        continue
      let ndim = if a.isElliptic: condim else: (if condim == 1: 1 else: 2 * (condim - 1))
      let baseEfc = base
      base += ndim
      for dim in 0 ..< ndim:
        let efcid = baseEfc + dim
        if efcid >= a.njmax:
          a.efcAddress[conid * a.nmaxdim + dim] = -1'i32
        else:
          a.efcAddress[conid * a.nmaxdim + dim] = int32(efcid)
          a.efcId[w * a.njmax + efcid] = int32(conid)
    a.nefc[w] = int32(base)

proc efcContactInitDense*(
  nworld, nacon, njmax, nmaxdim: int,
  flgAdhesion, isElliptic: int,
  contactType, contactDim, contactWorldid, contactGeom: uint64,
  contactDist, contactIncludemargin, contactAdhesion: uint64,
  nefc, efcAddress, efcId: uint64,
): int {.exportpy: "efc_contact_init_dense".} =
  ## Returns 0 on success, 1 when the contact list is not world-major ordered
  ## (caller falls back to the Warp kernel).
  if nworld <= 0:
    return 1
  var args = EfcContactInitArgs(
    nworld: nworld, nacon: nacon, njmax: njmax, nmaxdim: nmaxdim,
    flgAdhesion: flgAdhesion != 0, isElliptic: isElliptic != 0,
    contactType: toPtr[int32](contactType), contactDim: toPtr[int32](contactDim),
    contactWorldid: toPtr[int32](contactWorldid), contactGeom: toPtr[int32](contactGeom),
    contactDist: toPtr[float32](contactDist), contactIncludemargin: toPtr[float32](contactIncludemargin),
    contactAdhesion: toPtr[float32](contactAdhesion),
    nefc: toPtr[int32](nefc), efcAddress: toPtr[int32](efcAddress), efcId: toPtr[int32](efcId),
    starts: nil,
  )

  var starts = newSeq[int32](nworld + 1)
  var prev = -1'i32
  for c in 0 ..< nacon:
    let cw = args.contactWorldid[c]
    if cw < prev or cw >= int32(nworld):
      return 1
    if cw != prev:
      for w in (int(prev) + 1) .. int(cw):
        starts[w] = int32(c)
      prev = cw
  for w in (int(prev) + 1) .. nworld:
    starts[w] = int32(nacon)
  args.starts = cast[ptr UncheckedArray[int32]](addr starts[0])

  runJob(efcContactInitWorker, addr args, nworld)
  0

type
  EfcContactUpdateArgs = object
    nacon, njmax, nmaxdim: int
    timestepWorlds, impratioWorlds, invweightWorlds, invweightStride: int
    disableflags: int32
    timestep, impratioInvsqrt: ptr UncheckedArray[float32]
    bodyInvweight0: ptr UncheckedArray[float32]
    geomBodyid: ptr UncheckedArray[int32]
    contactDim, contactWorldid, contactGeom, contactType: ptr UncheckedArray[int32]
    contactEfcAddress: ptr UncheckedArray[int32]
    efcJqvel: ptr UncheckedArray[float32]
    contactDist, contactIncludemargin, contactFriction: ptr UncheckedArray[float32]
    contactSolref, contactSolimp: ptr UncheckedArray[float32]
    efcType, efcId: ptr UncheckedArray[int32]
    efcD, efcAref, efcVel, efcPos, efcMargin, efcFrictionloss: ptr UncheckedArray[float32]

proc efcContactUpdateWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr EfcContactUpdateArgs](arg)
  while true:
    let chunk = claimTask()
    let chunkStart = chunk * EfcUpdateChunk
    if chunkStart >= a.nacon:
      break
    let chunkEnd = min(a.nacon, chunkStart + EfcUpdateChunk)
    for conid in chunkStart ..< chunkEnd:
      if (a.contactType[conid] and ContactConstraint) == 0:
        continue

      let condim = int(a.contactDim[conid])
      let worldid = int(a.contactWorldid[conid])
      let geom1 = int(a.contactGeom[conid * 2])
      let geom2 = int(a.contactGeom[conid * 2 + 1])
      let body1 = int(a.geomBodyid[geom1])
      let body2 = int(a.geomBodyid[geom2])

      let includemargin = a.contactIncludemargin[conid]
      let pos = a.contactDist[conid] - includemargin

      var invweight =
        a.bodyInvweight0[(worldid mod a.invweightWorlds) * a.invweightStride + body1 * 2] +
        a.bodyInvweight0[(worldid mod a.invweightWorlds) * a.invweightStride + body2 * 2]

      if condim > 1:
        let fri0 = a.contactFriction[conid * 5]
        invweight = invweight + fri0 * fri0 * invweight
        let impInv = a.impratioInvsqrt[worldid mod a.impratioWorlds]
        invweight = invweight * 2.0'f32 * fri0 * fri0 * impInv * impInv

      let efcType = if condim == 1: ConstraintContactFrictionless else: ConstraintContactPyramidal

      let timestep = a.timestep[worldid mod a.timestepWorlds]
      let (k, b, imp) = kbimp(
        a.disableflags, timestep,
        a.contactSolref, conid * 2, a.contactSolimp, conid * 5, pos)

      let ndim = if condim == 1: 1 else: 2 * (condim - 1)
      let efcOff = worldid * a.njmax
      for dimid in 0 ..< min(ndim, a.nmaxdim):
        let efcid = int(a.contactEfcAddress[conid * a.nmaxdim + dimid])
        if efcid < 0:
          continue
        let Jqvel = a.efcJqvel[efcOff + efcid]

        let D = 1.0'f32 / max(invweight * (1.0'f32 - imp) / imp, MjMinVal)
        let aref = -k * imp * pos - b * Jqvel

        a.efcD[efcOff + efcid] = D
        a.efcAref[efcOff + efcid] = aref
        a.efcVel[efcOff + efcid] = Jqvel
        a.efcPos[efcOff + efcid] = pos + includemargin
        a.efcMargin[efcOff + efcid] = includemargin
        a.efcFrictionloss[efcOff + efcid] = 0.0'f32
        a.efcType[efcOff + efcid] = efcType
        a.efcId[efcOff + efcid] = int32(conid)

proc efcContactUpdateDense*(
  nacon, njmax, nmaxdim: int,
  timestepWorlds, impratioWorlds, invweightWorlds, invweightStride: int,
  disableflags: int,
  timestep, impratioInvsqrt, bodyInvweight0, geomBodyid: uint64,
  contactDim, contactWorldid, contactGeom, contactType: uint64,
  contactEfcAddress, efcJqvel: uint64,
  contactDist, contactIncludemargin, contactFriction, contactSolref, contactSolimp: uint64,
  efcType, efcId: uint64,
  efcD, efcAref, efcVel, efcPos, efcMargin, efcFrictionloss: uint64,
): void {.exportpy: "efc_contact_update_dense".} =
  var args = EfcContactUpdateArgs(
    nacon: nacon, njmax: njmax, nmaxdim: nmaxdim,
    timestepWorlds: timestepWorlds, impratioWorlds: impratioWorlds,
    invweightWorlds: invweightWorlds, invweightStride: invweightStride,
    disableflags: int32(disableflags),
    timestep: toPtr[float32](timestep), impratioInvsqrt: toPtr[float32](impratioInvsqrt),
    bodyInvweight0: toPtr[float32](bodyInvweight0), geomBodyid: toPtr[int32](geomBodyid),
    contactDim: toPtr[int32](contactDim), contactWorldid: toPtr[int32](contactWorldid),
    contactGeom: toPtr[int32](contactGeom), contactType: toPtr[int32](contactType),
    contactEfcAddress: toPtr[int32](contactEfcAddress), efcJqvel: toPtr[float32](efcJqvel),
    contactDist: toPtr[float32](contactDist), contactIncludemargin: toPtr[float32](contactIncludemargin),
    contactFriction: toPtr[float32](contactFriction),
    contactSolref: toPtr[float32](contactSolref), contactSolimp: toPtr[float32](contactSolimp),
    efcType: toPtr[int32](efcType), efcId: toPtr[int32](efcId),
    efcD: toPtr[float32](efcD), efcAref: toPtr[float32](efcAref), efcVel: toPtr[float32](efcVel),
    efcPos: toPtr[float32](efcPos), efcMargin: toPtr[float32](efcMargin),
    efcFrictionloss: toPtr[float32](efcFrictionloss),
  )
  runJob(efcContactUpdateWorker, addr args, nacon)

# ------------------------------------------------------------------------------
# Forward kinematics (mirror of smooth.kinematics): branch walk, body matrices,
# inertial frames, geom and site local->global.  One job, four claim/barrier
# phases, so the dependent stages stay fused without extra wakeups.

type
  KinematicsArgs = object
    nworld, nbody, ngeom, nsite, nbranch, njnt: int
    qpos0Worlds, qpos0Stride: int
    bodyPosWorlds, bodyPosStride: int
    bodyQuatWorlds, bodyQuatStride: int
    jntPosWorlds, jntPosStride: int
    jntAxisWorlds, jntAxisStride: int
    bodyIposWorlds, bodyIposStride: int
    bodyIquatWorlds, bodyIquatStride: int
    geomPosWorlds, geomPosStride: int
    geomQuatWorlds, geomQuatStride: int
    sitePosWorlds, sitePosStride: int
    siteQuatWorlds, siteQuatStride: int
    nmocap: int
    qpos0: ptr UncheckedArray[float32]
    bodyParentid, bodyMocapid, bodyJntnum, bodyJntadr: ptr UncheckedArray[int32]
    jntType, jntQposadr: ptr UncheckedArray[int32]
    bodyBranches, bodyBranchStart: ptr UncheckedArray[int32]
    bodyRootid, bodyWeldid: ptr UncheckedArray[int32]
    geomBodyid, siteBodyid: ptr UncheckedArray[int32]
    bodyPos, bodyQuat, jntPos, jntAxis, bodyIpos, bodyIquat: ptr UncheckedArray[float32]
    geomPos, geomQuat, sitePos, siteQuat: ptr UncheckedArray[float32]
    qpos, mocapPos, mocapQuat: ptr UncheckedArray[float32]
    xpos, xquat, xanchor, xaxis, xmat, xipos, ximat: ptr UncheckedArray[float32]
    geomXpos, geomXmat, siteXpos, siteXmat: ptr UncheckedArray[float32]

func kgVec3(p: ptr UncheckedArray[float32], off: int): Vec3f {.inline.} =
  Vec3f([p[off], p[off + 1], p[off + 2]])

func kgQuat(p: ptr UncheckedArray[float32], off: int): Quatf {.inline.} =
  Quatf([p[off], p[off + 1], p[off + 2], p[off + 3]])

proc kinematicsWorldBranches(a: ptr KinematicsArgs, w: int) {.inline, gcsafe.} =
  let qposOff = w * a.qpos0Stride
  let qp0Base = if a.qpos0Worlds == 1: 0 else: (w mod a.qpos0Worlds) * a.qpos0Stride
  let bpBase = if a.bodyPosWorlds == 1: 0 else: (w mod a.bodyPosWorlds) * a.bodyPosStride
  let bqBase = if a.bodyQuatWorlds == 1: 0 else: (w mod a.bodyQuatWorlds) * a.bodyQuatStride
  let jpBase = if a.jntPosWorlds == 1: 0 else: (w mod a.jntPosWorlds) * a.jntPosStride
  let jnBase = if a.jntAxisWorlds == 1: 0 else: (w mod a.jntAxisWorlds) * a.jntAxisStride
  let wbBase = w * a.nbody
  let wjBase = w * a.njnt

  for branch in 0 ..< a.nbranch:
    let start = int(a.bodyBranchStart[branch])
    let stop = int(a.bodyBranchStart[branch + 1])

    for i in start ..< stop:
      let bodyid = int(a.bodyBranches[i])
      let jntadr0 = int(a.bodyJntadr[bodyid])
      let jntnum = int(a.bodyJntnum[bodyid])

      if jntnum == 1 and a.jntType[jntadr0] == JointTypeFree:
        let qadr = int(a.jntQposadr[jntadr0])
        let xp = kgVec3(a.qpos, qposOff + qadr)
        let xq = normQuat(kgQuat(a.qpos, qposOff + qadr + 3))
        let xo = (wbBase + bodyid) * 3
        a.xpos[xo] = xp[0]
        a.xpos[xo + 1] = xp[1]
        a.xpos[xo + 2] = xp[2]
        let qo = (wbBase + bodyid) * 4
        a.xquat[qo] = xq[0]
        a.xquat[qo + 1] = xq[1]
        a.xquat[qo + 2] = xq[2]
        a.xquat[qo + 3] = xq[3]
        let jo = (wjBase + jntadr0) * 3
        a.xanchor[jo] = xp[0]
        a.xanchor[jo + 1] = xp[1]
        a.xanchor[jo + 2] = xp[2]
        let jnOff = jnBase + jntadr0 * 3
        a.xaxis[jo] = a.jntAxis[jnOff]
        a.xaxis[jo + 1] = a.jntAxis[jnOff + 1]
        a.xaxis[jo + 2] = a.jntAxis[jnOff + 2]
        continue

      let pid = int(a.bodyParentid[bodyid])
      let mocapid = int(a.bodyMocapid[bodyid])
      var xp: Vec3f
      var xq: Quatf
      if mocapid >= 0:
        xp = kgVec3(a.mocapPos, (w * a.nmocap + mocapid) * 3)
        xq = kgQuat(a.mocapQuat, (w * a.nmocap + mocapid) * 4)
      else:
        xp = kgVec3(a.bodyPos, bpBase + bodyid * 3)
        xq = kgQuat(a.bodyQuat, bqBase + bodyid * 4)

      if pid >= 0:
        let pOff = wbBase + pid
        let parentQ = kgQuat(a.xquat, pOff * 4)
        let parentP = kgVec3(a.xpos, pOff * 3)
        let rot = rotVecQuat(xp, parentQ)
        xp = Vec3f([rot[0] + parentP[0], rot[1] + parentP[1], rot[2] + parentP[2]])
        xq = mulQuat(parentQ, xq)

      var jntadr = jntadr0
      for _ in 0 ..< jntnum:
        let qadr = int(a.jntQposadr[jntadr])
        let jntType = a.jntType[jntadr]
        let jnOff = jnBase + jntadr * 3
        let jpOff = jpBase + jntadr * 3
        let jntAxis = kgVec3(a.jntAxis, jnOff)
        let jntPos = kgVec3(a.jntPos, jpOff)
        let xanchor = vadd(rotVecQuat(jntPos, xq), xp)
        let xaxis = rotVecQuat(jntAxis, xq)

        if jntType == JointTypeBall:
          let qloc = normQuat(kgQuat(a.qpos, qposOff + qadr))
          xq = mulQuat(xq, qloc)
          xp = vsub(xanchor, rotVecQuat(jntPos, xq))
        elif jntType == JointTypeSlide:
          let disp = a.qpos[qposOff + qadr] - a.qpos0[qp0Base + qadr]
          xp = Vec3f([xp[0] + xaxis[0] * disp, xp[1] + xaxis[1] * disp, xp[2] + xaxis[2] * disp])
        elif jntType == JointTypeHinge:
          let q0 = a.qpos0[qp0Base + qadr]
          let qloc = axisAngleToQuat(jntAxis, a.qpos[qposOff + qadr] - q0)
          xq = mulQuat(xq, qloc)
          xp = vsub(xanchor, rotVecQuat(jntPos, xq))

        let jxOff = (wjBase + jntadr) * 3
        a.xanchor[jxOff] = xanchor[0]
        a.xanchor[jxOff + 1] = xanchor[1]
        a.xanchor[jxOff + 2] = xanchor[2]
        a.xaxis[jxOff] = xaxis[0]
        a.xaxis[jxOff + 1] = xaxis[1]
        a.xaxis[jxOff + 2] = xaxis[2]
        inc jntadr

      xq = normQuat(xq)
      let xo = (wbBase + bodyid) * 3
      a.xpos[xo] = xp[0]
      a.xpos[xo + 1] = xp[1]
      a.xpos[xo + 2] = xp[2]
      let qo = (wbBase + bodyid) * 4
      a.xquat[qo] = xq[0]
      a.xquat[qo + 1] = xq[1]
      a.xquat[qo + 2] = xq[2]
      a.xquat[qo + 3] = xq[3]

proc kinematicsWorldBodies(a: ptr KinematicsArgs, w: int) {.inline, gcsafe.} =
  let biBase = if a.bodyIposWorlds == 1: 0 else: (w mod a.bodyIposWorlds) * a.bodyIposStride
  let biqBase = if a.bodyIquatWorlds == 1: 0 else: (w mod a.bodyIquatWorlds) * a.bodyIquatStride
  let wbBase = w * a.nbody
  for bodyid in 0 ..< a.nbody:
    let wb = wbBase + bodyid
    let q = kgQuat(a.xquat, wb * 4)
    let p = kgVec3(a.xpos, wb * 3)
    let m = quatToMat(q)
    let mo = wb * 9
    for i in 0 ..< 9:
      a.xmat[mo + i] = m[i]
    let ipos = kgVec3(a.bodyIpos, biBase + bodyid * 3)
    let iquat = kgQuat(a.bodyIquat, biqBase + bodyid * 4)
    let xi = vadd(rotVecQuat(ipos, q), p)
    let xio = wb * 3
    a.xipos[xio] = xi[0]
    a.xipos[xio + 1] = xi[1]
    a.xipos[xio + 2] = xi[2]
    let im = quatToMat(mulQuat(q, iquat))
    for i in 0 ..< 9:
      a.ximat[mo + i] = im[i]

proc kinematicsWorldGeoms(a: ptr KinematicsArgs, w: int) {.inline, gcsafe.} =
  let gpBase = if a.geomPosWorlds == 1: 0 else: (w mod a.geomPosWorlds) * a.geomPosStride
  let gqBase = if a.geomQuatWorlds == 1: 0 else: (w mod a.geomQuatWorlds) * a.geomQuatStride
  let wbBase = w * a.nbody
  let wgBase = w * a.ngeom
  for geomid in 0 ..< a.ngeom:
    let bodyid = int(a.geomBodyid[geomid])
    if a.bodyWeldid[bodyid] == 0 and a.bodyMocapid[int(a.bodyRootid[bodyid])] == -1:
      continue
    let wb = wbBase + bodyid
    let xq = kgQuat(a.xquat, wb * 4)
    let xp = kgVec3(a.xpos, wb * 3)
    let gpos = kgVec3(a.geomPos, gpBase + geomid * 3)
    let gquat = kgQuat(a.geomQuat, gqBase + geomid * 4)
    let gp = vadd(rotVecQuat(gpos, xq), xp)
    let wg = wgBase + geomid
    let go = wg * 3
    a.geomXpos[go] = gp[0]
    a.geomXpos[go + 1] = gp[1]
    a.geomXpos[go + 2] = gp[2]
    let gm = quatToMat(mulQuat(xq, gquat))
    let gmo = wg * 9
    for i in 0 ..< 9:
      a.geomXmat[gmo + i] = gm[i]

proc kinematicsWorldSites(a: ptr KinematicsArgs, w: int) {.inline, gcsafe.} =
  let spBase = if a.sitePosWorlds == 1: 0 else: (w mod a.sitePosWorlds) * a.sitePosStride
  let sqBase = if a.siteQuatWorlds == 1: 0 else: (w mod a.siteQuatWorlds) * a.siteQuatStride
  let wbBase = w * a.nbody
  let wsBase = w * a.nsite
  for siteid in 0 ..< a.nsite:
    let bodyid = int(a.siteBodyid[siteid])
    let wb = wbBase + bodyid
    let xq = kgQuat(a.xquat, wb * 4)
    let xp = kgVec3(a.xpos, wb * 3)
    let spos = kgVec3(a.sitePos, spBase + siteid * 3)
    let squat = kgQuat(a.siteQuat, sqBase + siteid * 4)
    let sp = vadd(rotVecQuat(spos, xq), xp)
    let ws = wsBase + siteid
    let so = ws * 3
    a.siteXpos[so] = sp[0]
    a.siteXpos[so + 1] = sp[1]
    a.siteXpos[so + 2] = sp[2]
    let sm = quatToMat(mulQuat(xq, squat))
    let smo = ws * 9
    for i in 0 ..< 9:
      a.siteXmat[smo + i] = sm[i]

proc kinematicsWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr KinematicsArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      kinematicsWorldBranches(a, w)
      kinematicsWorldBodies(a, w)
      kinematicsWorldGeoms(a, w)
      kinematicsWorldSites(a, w)

proc kinematicsDense*(
  nworld, nbody, ngeom, nsite, nbranch, njnt, nmocap: int,
  qpos0Worlds, qpos0Stride: int,
  bodyPosWorlds, bodyPosStride, bodyQuatWorlds, bodyQuatStride: int,
  jntPosWorlds, jntPosStride, jntAxisWorlds, jntAxisStride: int,
  bodyIposWorlds, bodyIposStride, bodyIquatWorlds, bodyIquatStride: int,
  geomPosWorlds, geomPosStride, geomQuatWorlds, geomQuatStride: int,
  sitePosWorlds, sitePosStride, siteQuatWorlds, siteQuatStride: int,
  qpos0: uint64,
  bodyParentid, bodyMocapid, bodyJntnum, bodyJntadr, jntType, jntQposadr: uint64,
  bodyBranches, bodyBranchStart, bodyRootid, bodyWeldid, geomBodyid, siteBodyid: uint64,
  bodyPos, bodyQuat, jntPos, jntAxis, bodyIpos, bodyIquat: uint64,
  geomPos, geomQuat, sitePos, siteQuat: uint64,
  qpos, mocapPos, mocapQuat: uint64,
  xpos, xquat, xanchor, xaxis, xmat, xipos, ximat: uint64,
  geomXpos, geomXmat, siteXpos, siteXmat: uint64,
): void {.exportpy: "kinematics_dense".} =
  var args = KinematicsArgs(
    nworld: nworld, nbody: nbody, ngeom: ngeom, nsite: nsite, nbranch: nbranch, njnt: njnt,
    qpos0Worlds: qpos0Worlds, qpos0Stride: qpos0Stride,
    bodyPosWorlds: bodyPosWorlds, bodyPosStride: bodyPosStride,
    bodyQuatWorlds: bodyQuatWorlds, bodyQuatStride: bodyQuatStride,
    jntPosWorlds: jntPosWorlds, jntPosStride: jntPosStride,
    jntAxisWorlds: jntAxisWorlds, jntAxisStride: jntAxisStride,
    bodyIposWorlds: bodyIposWorlds, bodyIposStride: bodyIposStride,
    bodyIquatWorlds: bodyIquatWorlds, bodyIquatStride: bodyIquatStride,
    geomPosWorlds: geomPosWorlds, geomPosStride: geomPosStride,
    geomQuatWorlds: geomQuatWorlds, geomQuatStride: geomQuatStride,
    sitePosWorlds: sitePosWorlds, sitePosStride: sitePosStride,
    siteQuatWorlds: siteQuatWorlds, siteQuatStride: siteQuatStride,
    nmocap: nmocap,
    qpos0: toPtr[float32](qpos0),
    bodyParentid: toPtr[int32](bodyParentid), bodyMocapid: toPtr[int32](bodyMocapid),
    bodyJntnum: toPtr[int32](bodyJntnum), bodyJntadr: toPtr[int32](bodyJntadr),
    jntType: toPtr[int32](jntType), jntQposadr: toPtr[int32](jntQposadr),
    bodyBranches: toPtr[int32](bodyBranches), bodyBranchStart: toPtr[int32](bodyBranchStart),
    bodyRootid: toPtr[int32](bodyRootid), bodyWeldid: toPtr[int32](bodyWeldid),
    geomBodyid: toPtr[int32](geomBodyid), siteBodyid: toPtr[int32](siteBodyid),
    bodyPos: toPtr[float32](bodyPos), bodyQuat: toPtr[float32](bodyQuat),
    jntPos: toPtr[float32](jntPos), jntAxis: toPtr[float32](jntAxis),
    bodyIpos: toPtr[float32](bodyIpos), bodyIquat: toPtr[float32](bodyIquat),
    geomPos: toPtr[float32](geomPos), geomQuat: toPtr[float32](geomQuat),
    sitePos: toPtr[float32](sitePos), siteQuat: toPtr[float32](siteQuat),
    qpos: toPtr[float32](qpos), mocapPos: toPtr[float32](mocapPos), mocapQuat: toPtr[float32](mocapQuat),
    xpos: toPtr[float32](xpos), xquat: toPtr[float32](xquat), xanchor: toPtr[float32](xanchor),
    xaxis: toPtr[float32](xaxis), xmat: toPtr[float32](xmat), xipos: toPtr[float32](xipos),
    ximat: toPtr[float32](ximat), geomXpos: toPtr[float32](geomXpos), geomXmat: toPtr[float32](geomXmat),
    siteXpos: toPtr[float32](siteXpos), siteXmat: toPtr[float32](siteXmat),
  )
  runJob(kinematicsWorker, addr args, nworld * (nbranch + nbody + ngeom + nsite))

# ------------------------------------------------------------------------------
# Subtree CoM, composite inertia, dof axes and body velocities (mirror of
# smooth.com_pos / _cinert / _cdof / com_vel).  Body ids are topologically
# ordered, so the tree accumulation runs per world with no cross-thread writes.

type
  ComPosArgs = object
    nworld, nbody, njnt, nlevels: int
    massWorlds, massStride: int
    inertiaWorlds, inertiaStride: int
    subtreemassWorlds, subtreemassStride: int
    xiposStride, ximatStride, comStride, xmatStride, xanchorStride, xaxisStride: int
    cinertStride, cdofStride: int
    bodyParentid, bodyRootid, jntType, jntDofadr, jntBodyid: ptr UncheckedArray[int32]
    bodyTree: ptr UncheckedArray[int32]
    treeOffsets: ptr UncheckedArray[int32]
    bodyMass, bodyInertia, bodySubtreemass: ptr UncheckedArray[float32]
    xipos, ximat, subtreeCom, xmat, xanchor, xaxis: ptr UncheckedArray[float32]
    cinert, cdof: ptr UncheckedArray[float32]

proc comPosWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ComPosArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let comOff = w * a.comStride
      let xiOff = w * a.xiposStride
      let mOff = (w mod a.massWorlds) * a.massStride
      let smOff = (w mod a.subtreemassWorlds) * a.subtreemassStride

      # subtree_com: mass-weighted xipos, accumulated up the tree, then normalized
      for b in 0 ..< a.nbody:
        let mass = a.bodyMass[mOff + b]
        for c in 0 ..< 3:
          a.subtreeCom[comOff + b * 3 + c] = a.xipos[xiOff + b * 3 + c] * mass

      for level in countdown(a.nlevels - 1, 0):
        for idx in int(a.treeOffsets[level]) ..< int(a.treeOffsets[level + 1]):
          let b = int(a.bodyTree[idx])
          if b == 0:
            continue
          let p = int(a.bodyParentid[b])
          for c in 0 ..< 3:
            a.subtreeCom[comOff + p * 3 + c] += a.subtreeCom[comOff + b * 3 + c]

      for b in 0 ..< a.nbody:
        let mass = a.bodySubtreemass[smOff + b]
        if mass != 0.0'f32:
          for c in 0 ..< 3:
            a.subtreeCom[comOff + b * 3 + c] /= mass

      # composite inertia in the subtree CoM frame
      for b in 0 ..< a.nbody:
        let iOff = (w mod a.inertiaWorlds) * a.inertiaStride + b * 3
        let memOff = w * a.ximatStride + b * 9
        let m0 = a.ximat[memOff]
        let m1 = a.ximat[memOff + 1]
        let m2 = a.ximat[memOff + 2]
        let m3 = a.ximat[memOff + 3]
        let m4 = a.ximat[memOff + 4]
        let m5 = a.ximat[memOff + 5]
        let m6 = a.ximat[memOff + 6]
        let m7 = a.ximat[memOff + 7]
        let m8 = a.ximat[memOff + 8]
        let d0 = a.bodyInertia[iOff]
        let d1 = a.bodyInertia[iOff + 1]
        let d2 = a.bodyInertia[iOff + 2]
        let mass = a.bodyMass[mOff + b]
        let root = int(a.bodyRootid[b])
        let dif0 = a.xipos[xiOff + b * 3] - a.subtreeCom[comOff + root * 3]
        let dif1 = a.xipos[xiOff + b * 3 + 1] - a.subtreeCom[comOff + root * 3 + 1]
        let dif2 = a.xipos[xiOff + b * 3 + 2] - a.subtreeCom[comOff + root * 3 + 2]

        # tmp = mat * diag(inert) * mat^T.  Warp's matrix product uses `muladd`, i.e.
        # fmaf, so the products fuse; mirror that for bit-exact results.  M[i][k] = mem[i * 3 + k]
        let a00 = fma32(m0, d0, 0.0'f32)
        let a01 = fma32(m1, d1, 0.0'f32)
        let a02 = fma32(m2, d2, 0.0'f32)
        let a10 = fma32(m3, d0, 0.0'f32)
        let a11 = fma32(m4, d1, 0.0'f32)
        let a12 = fma32(m5, d2, 0.0'f32)
        let a20 = fma32(m6, d0, 0.0'f32)
        let a21 = fma32(m7, d1, 0.0'f32)
        let a22 = fma32(m8, d2, 0.0'f32)
        var res: array[10, float32]
        res[0] = fma32(a02, m2, fma32(a01, m1, fma32(a00, m0, 0.0'f32)))
        res[1] = fma32(a12, m5, fma32(a11, m4, fma32(a10, m3, 0.0'f32)))
        res[2] = fma32(a22, m8, fma32(a21, m7, fma32(a20, m6, 0.0'f32)))
        res[3] = fma32(a02, m5, fma32(a01, m4, fma32(a00, m3, 0.0'f32)))
        res[4] = fma32(a02, m8, fma32(a01, m7, fma32(a00, m6, 0.0'f32)))
        res[5] = fma32(a12, m8, fma32(a11, m7, fma32(a10, m6, 0.0'f32)))
        res[0] += mass * (dif1 * dif1 + dif2 * dif2)
        res[1] += mass * (dif0 * dif0 + dif2 * dif2)
        res[2] += mass * (dif0 * dif0 + dif1 * dif1)
        res[3] -= mass * dif0 * dif1
        res[4] -= mass * dif0 * dif2
        res[5] -= mass * dif1 * dif2
        res[6] = mass * dif0
        res[7] = mass * dif1
        res[8] = mass * dif2
        res[9] = mass
        let ciOff = w * a.cinertStride + b * 10
        for c in 0 ..< 10:
          a.cinert[ciOff + c] = res[c]

      # dof axes in the subtree CoM frame
      for j in 0 ..< a.njnt:
        let bodyid = int(a.jntBodyid[j])
        let dofid = int(a.jntDofadr[j])
        let axisOff = w * a.xaxisStride + j * 3
        let xax0 = a.xaxis[axisOff]
        let xax1 = a.xaxis[axisOff + 1]
        let xax2 = a.xaxis[axisOff + 2]
        let memOff = w * a.xmatStride + bodyid * 9
        # xmat = transpose(xmat_in): row i of the body rotation lives at mem[i], mem[i+3], mem[i+6]
        let row0 = [a.xmat[memOff], a.xmat[memOff + 3], a.xmat[memOff + 6]]
        let row1 = [a.xmat[memOff + 1], a.xmat[memOff + 4], a.xmat[memOff + 7]]
        let row2 = [a.xmat[memOff + 2], a.xmat[memOff + 5], a.xmat[memOff + 8]]
        let root = int(a.bodyRootid[bodyid])
        let ancOff = w * a.xanchorStride + j * 3
        let off0 = a.subtreeCom[comOff + root * 3] - a.xanchor[ancOff]
        let off1 = a.subtreeCom[comOff + root * 3 + 1] - a.xanchor[ancOff + 1]
        let off2 = a.subtreeCom[comOff + root * 3 + 2] - a.xanchor[ancOff + 2]
        let cdo = w * a.cdofStride + dofid * 6
        let jntType = a.jntType[j]
        if jntType == JointTypeFree:
          for i in 0 ..< 3:
            let base = cdo + i * 6
            for c in 0 ..< 6:
              a.cdof[base + c] = 0.0'f32
            a.cdof[base + 3 + i] = 1.0'f32
          for i in 0 ..< 3:
            let row = if i == 0: row0 elif i == 1: row1 else: row2
            let base = cdo + (3 + i) * 6
            a.cdof[base] = row[0]
            a.cdof[base + 1] = row[1]
            a.cdof[base + 2] = row[2]
            a.cdof[base + 3] = row[1] * off2 - row[2] * off1
            a.cdof[base + 4] = row[2] * off0 - row[0] * off2
            a.cdof[base + 5] = row[0] * off1 - row[1] * off0
        elif jntType == JointTypeBall:
          for i in 0 ..< 3:
            let row = if i == 0: row0 elif i == 1: row1 else: row2
            let base = cdo + i * 6
            a.cdof[base] = row[0]
            a.cdof[base + 1] = row[1]
            a.cdof[base + 2] = row[2]
            a.cdof[base + 3] = row[1] * off2 - row[2] * off1
            a.cdof[base + 4] = row[2] * off0 - row[0] * off2
            a.cdof[base + 5] = row[0] * off1 - row[1] * off0
        elif jntType == JointTypeSlide:
          a.cdof[cdo] = 0.0'f32
          a.cdof[cdo + 1] = 0.0'f32
          a.cdof[cdo + 2] = 0.0'f32
          a.cdof[cdo + 3] = xax0
          a.cdof[cdo + 4] = xax1
          a.cdof[cdo + 5] = xax2
        else:  # hinge
          a.cdof[cdo] = xax0
          a.cdof[cdo + 1] = xax1
          a.cdof[cdo + 2] = xax2
          a.cdof[cdo + 3] = xax1 * off2 - xax2 * off1
          a.cdof[cdo + 4] = xax2 * off0 - xax0 * off2
          a.cdof[cdo + 5] = xax0 * off1 - xax1 * off0

proc smoothComPosDense*(
  nworld, nbody, njnt, nlevels: int,
  massWorlds, massStride, inertiaWorlds, inertiaStride, subtreemassWorlds, subtreemassStride: int,
  xiposStride, ximatStride, comStride, xmatStride, xanchorStride, xaxisStride, cinertStride, cdofStride: int,
  bodyParentid, bodyRootid, jntType, jntDofadr, jntBodyid, bodyTree, treeOffsets: uint64,
  bodyMass, bodyInertia, bodySubtreemass: uint64,
  xipos, ximat, subtreeCom, xmat, xanchor, xaxis, cinert, cdof: uint64,
): void {.exportpy: "smooth_com_pos_dense".} =
  var args = ComPosArgs(
    nworld: nworld, nbody: nbody, njnt: njnt, nlevels: nlevels,
    massWorlds: massWorlds, massStride: massStride,
    inertiaWorlds: inertiaWorlds, inertiaStride: inertiaStride,
    subtreemassWorlds: subtreemassWorlds, subtreemassStride: subtreemassStride,
    xiposStride: xiposStride, ximatStride: ximatStride, comStride: comStride,
    xmatStride: xmatStride, xanchorStride: xanchorStride, xaxisStride: xaxisStride,
    cinertStride: cinertStride, cdofStride: cdofStride,
    bodyParentid: toPtr[int32](bodyParentid), bodyRootid: toPtr[int32](bodyRootid),
    jntType: toPtr[int32](jntType), jntDofadr: toPtr[int32](jntDofadr), jntBodyid: toPtr[int32](jntBodyid),
    bodyTree: toPtr[int32](bodyTree), treeOffsets: toPtr[int32](treeOffsets),
    bodyMass: toPtr[float32](bodyMass), bodyInertia: toPtr[float32](bodyInertia),
    bodySubtreemass: toPtr[float32](bodySubtreemass),
    xipos: toPtr[float32](xipos), ximat: toPtr[float32](ximat), subtreeCom: toPtr[float32](subtreeCom),
    xmat: toPtr[float32](xmat), xanchor: toPtr[float32](xanchor), xaxis: toPtr[float32](xaxis),
    cinert: toPtr[float32](cinert), cdof: toPtr[float32](cdof),
  )
  runJob(comPosWorker, addr args, nworld)

# Body spatial velocities and cdof time derivatives.

type
  ComVelArgs = object
    nworld, nbranch: int
    qvelStride, cdofStride, cvelStride, cdofDotStride: int
    bodyParentid, bodyJntnum, bodyJntadr, bodyDofadr, jntType: ptr UncheckedArray[int32]
    bodyBranches, bodyBranchStart: ptr UncheckedArray[int32]
    qvel, cdof, cvel, cdofDot: ptr UncheckedArray[float32]

func mcross(u: array[6, float32], v: array[6, float32]): array[6, float32] {.inline.} =
  array[6, float32]([
    u[1] * v[2] - u[2] * v[1],
    u[2] * v[0] - u[0] * v[2],
    u[0] * v[1] - u[1] * v[0],
    u[4] * v[2] - u[5] * v[1] + (u[1] * v[5] - u[2] * v[4]),
    u[5] * v[0] - u[3] * v[2] + (u[2] * v[3] - u[0] * v[5]),
    u[3] * v[1] - u[4] * v[0] + (u[0] * v[4] - u[1] * v[3]),
  ])

proc comVelWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ComVelArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let cvOff = w * a.cvelStride
      let cdOff = w * a.cdofStride
      let cddOff = w * a.cdofDotStride
      let qvOff = w * a.qvelStride
      for c in 0 ..< 6:
        a.cvel[cvOff + c] = 0.0'f32

      for branch in 0 ..< a.nbranch:
        for i in int(a.bodyBranchStart[branch]) ..< int(a.bodyBranchStart[branch + 1]):
          let bodyid = int(a.bodyBranches[i])
          let pid = int(a.bodyParentid[bodyid])
          var cv: array[6, float32]
          for c in 0 ..< 6:
            cv[c] = a.cvel[cvOff + pid * 6 + c]
          var dofid = int(a.bodyDofadr[bodyid])
          let jntid = int(a.bodyJntadr[bodyid])
          let jntnum = int(a.bodyJntnum[bodyid])
          if jntnum == 0:
            for c in 0 ..< 6:
              a.cvel[cvOff + bodyid * 6 + c] = cv[c]
            continue

          for j in jntid ..< jntid + jntnum:
            let jntType = a.jntType[j]
            if jntType == JointTypeFree:
              for k in 0 ..< 3:
                let q = a.qvel[qvOff + dofid + k]
                for c in 0 ..< 6:
                  cv[c] += a.cdof[cdOff + (dofid + k) * 6 + c] * q
              for c in 0 ..< 6:
                a.cdofDot[cddOff + dofid * 6 + c] = 0.0'f32
                a.cdofDot[cddOff + (dofid + 1) * 6 + c] = 0.0'f32
                a.cdofDot[cddOff + (dofid + 2) * 6 + c] = 0.0'f32
              for k in 3 ..< 6:
                var cdo: array[6, float32]
                for c in 0 ..< 6:
                  cdo[c] = a.cdof[cdOff + (dofid + k) * 6 + c]
                let res = mcross(cv, cdo)
                for c in 0 ..< 6:
                  a.cdofDot[cddOff + (dofid + k) * 6 + c] = res[c]
              for k in 3 ..< 6:
                let q = a.qvel[qvOff + dofid + k]
                for c in 0 ..< 6:
                  cv[c] += a.cdof[cdOff + (dofid + k) * 6 + c] * q
              dofid += 6
            elif jntType == JointTypeBall:
              for k in 0 ..< 3:
                var cdo: array[6, float32]
                for c in 0 ..< 6:
                  cdo[c] = a.cdof[cdOff + (dofid + k) * 6 + c]
                let res = mcross(cv, cdo)
                for c in 0 ..< 6:
                  a.cdofDot[cddOff + (dofid + k) * 6 + c] = res[c]
              for k in 0 ..< 3:
                let q = a.qvel[qvOff + dofid + k]
                for c in 0 ..< 6:
                  cv[c] += a.cdof[cdOff + (dofid + k) * 6 + c] * q
              dofid += 3
            else:
              var cdo: array[6, float32]
              for c in 0 ..< 6:
                cdo[c] = a.cdof[cdOff + dofid * 6 + c]
              let res = mcross(cv, cdo)
              for c in 0 ..< 6:
                a.cdofDot[cddOff + dofid * 6 + c] = res[c]
              let q = a.qvel[qvOff + dofid]
              for c in 0 ..< 6:
                cv[c] += cdo[c] * q
              dofid += 1

          for c in 0 ..< 6:
            a.cvel[cvOff + bodyid * 6 + c] = cv[c]

proc smoothComVelDense*(
  nworld, nbranch: int,
  qvelStride, cdofStride, cvelStride, cdofDotStride: int,
  bodyParentid, bodyJntnum, bodyJntadr, bodyDofadr, jntType, bodyBranches, bodyBranchStart: uint64,
  qvel, cdof, cvel, cdofDot: uint64,
): void {.exportpy: "smooth_com_vel_dense".} =
  var args = ComVelArgs(
    nworld: nworld, nbranch: nbranch,
    qvelStride: qvelStride, cdofStride: cdofStride, cvelStride: cvelStride, cdofDotStride: cdofDotStride,
    bodyParentid: toPtr[int32](bodyParentid), bodyJntnum: toPtr[int32](bodyJntnum),
    bodyJntadr: toPtr[int32](bodyJntadr), bodyDofadr: toPtr[int32](bodyDofadr), jntType: toPtr[int32](jntType),
    bodyBranches: toPtr[int32](bodyBranches), bodyBranchStart: toPtr[int32](bodyBranchStart),
    qvel: toPtr[float32](qvel), cdof: toPtr[float32](cdof), cvel: toPtr[float32](cvel),
    cdofDot: toPtr[float32](cdofDot),
  )
  runJob(comVelWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Position/velocity advance (mirror of forward._next_position / _next_velocity)
# and applied-force mapping (support._apply_ft).

type
  AdvanceArgs = object
    nworld, njnt, nv: int
    timestepWorlds: int
    qposStride, qvelStride, qaccStride, qvelInStride: int
    timestep: ptr UncheckedArray[float32]
    jntType, jntQposadr, jntDofadr: ptr UncheckedArray[int32]
    qpos, qvel, qvelIn, qacc: ptr UncheckedArray[float32]

func quatIntegrate(q: Quatf, v: Vec3f, dt: float32): Quatf {.inline.} =
  let vlen = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
  var vn = Vec3f([0.0'f32, 0.0'f32, 0.0'f32])
  if vlen > 0.0'f32:
    vn = Vec3f([v[0] / vlen, v[1] / vlen, v[2] / vlen])
  let angle = dt * vlen
  let qRes = axisAngleToQuat(vn, angle)
  normQuat(mulQuat(normQuat(q), qRes))

proc advanceWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr AdvanceArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let dt = a.timestep[w mod a.timestepWorlds]
      let qpOff = w * a.qposStride
      let qvOff = w * a.qvelStride
      let qviOff = w * a.qvelInStride
      let qaOff = w * a.qaccStride

      # velocity first: Euler integrates positions with the updated qvel
      for dof in 0 ..< a.nv:
        a.qvel[qvOff + dof] += a.qacc[qaOff + dof] * dt

      for jnt in 0 ..< a.njnt:
        let jnttype = a.jntType[jnt]
        let qadr = int(a.jntQposadr[jnt])
        let dadr = int(a.jntDofadr[jnt])

        if jnttype == JointTypeFree:
          let vx = a.qvelIn[qviOff + dadr] * dt
          let vy = a.qvelIn[qviOff + dadr + 1] * dt
          let vz = a.qvelIn[qviOff + dadr + 2] * dt
          a.qpos[qpOff + qadr] += vx
          a.qpos[qpOff + qadr + 1] += vy
          a.qpos[qpOff + qadr + 2] += vz

          let q = Quatf([
            a.qpos[qpOff + qadr + 3], a.qpos[qpOff + qadr + 4],
            a.qpos[qpOff + qadr + 5], a.qpos[qpOff + qadr + 6],
          ])
          let vang = Vec3f([
            a.qvelIn[qviOff + dadr + 3], a.qvelIn[qviOff + dadr + 4], a.qvelIn[qviOff + dadr + 5],
          ])
          let qn = quatIntegrate(q, vang, dt)
          a.qpos[qpOff + qadr + 3] = qn[0]
          a.qpos[qpOff + qadr + 4] = qn[1]
          a.qpos[qpOff + qadr + 5] = qn[2]
          a.qpos[qpOff + qadr + 6] = qn[3]
        elif jnttype == JointTypeBall:
          let q = Quatf([
            a.qpos[qpOff + qadr], a.qpos[qpOff + qadr + 1],
            a.qpos[qpOff + qadr + 2], a.qpos[qpOff + qadr + 3],
          ])
          let vang = Vec3f([a.qvelIn[qviOff + dadr], a.qvelIn[qviOff + dadr + 1], a.qvelIn[qviOff + dadr + 2]])
          let qn = quatIntegrate(q, vang, dt)
          a.qpos[qpOff + qadr] = qn[0]
          a.qpos[qpOff + qadr + 1] = qn[1]
          a.qpos[qpOff + qadr + 2] = qn[2]
          a.qpos[qpOff + qadr + 3] = qn[3]
        else:
          a.qpos[qpOff + qadr] += dt * a.qvelIn[qviOff + dadr]

proc advanceDense*(
  nworld, njnt, nv, timestepWorlds: int,
  qposStride, qvelStride, qaccStride, qvelInStride: int,
  timestep: uint64,
  jntType, jntQposadr, jntDofadr: uint64,
  qpos, qvel, qvelIn, qacc: uint64,
): void {.exportpy: "advance_dense".} =
  var args = AdvanceArgs(
    nworld: nworld, njnt: njnt, nv: nv, timestepWorlds: timestepWorlds,
    qposStride: qposStride, qvelStride: qvelStride, qaccStride: qaccStride, qvelInStride: qvelInStride,
    timestep: toPtr[float32](timestep),
    jntType: toPtr[int32](jntType), jntQposadr: toPtr[int32](jntQposadr), jntDofadr: toPtr[int32](jntDofadr),
    qpos: toPtr[float32](qpos), qvel: toPtr[float32](qvel), qvelIn: toPtr[float32](qvelIn),
    qacc: toPtr[float32](qacc),
  )
  runJob(advanceWorker, addr args, nworld)

# Applied forces: map body forces to dof space via the dof's subtree.

type
  ApplyFtArgs = object
    nworld, nbody, nv, nvPad: int
    flgAdd: bool
    xiposStride, comStride, cdofStride, ftStride, qfrcStride, isdofStride: int
    xipos, subtreeCom, cdof, ft, qfrc: ptr UncheckedArray[float32]
    bodyParentid, bodyRootid, dofBodyid: ptr UncheckedArray[int32]

proc applyFtWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ApplyFtArgs](arg)
  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    let ftOff = w * a.ftStride
    var nz = 0
    for b in 0 ..< a.nbody:
      var any = false
      for c in 0 ..< 6:
        if a.ft[ftOff + b * 6 + c] != 0.0'f32:
          any = true
          break
      if any:
        nz += 1
    if nz == 0:
      if not a.flgAdd:
        for dof in 0 ..< a.nv:
          a.qfrc[w * a.qfrcStride + dof] = 0.0'f32
      continue

    let cdofOff = w * a.cdofStride
    let xiOff = w * a.xiposStride
    let comOff = w * a.comStride
    let qfOff = w * a.qfrcStride
    for dof in 0 ..< a.nv:
      var accumul = 0.0'f32
      let c0 = a.cdof[cdofOff + dof * 6]
      let c1 = a.cdof[cdofOff + dof * 6 + 1]
      let c2 = a.cdof[cdofOff + dof * 6 + 2]
      let c3 = a.cdof[cdofOff + dof * 6 + 3]
      let c4 = a.cdof[cdofOff + dof * 6 + 4]
      let c5 = a.cdof[cdofOff + dof * 6 + 5]
      let dofbodyid = int(a.dofBodyid[dof])
      for b in 0 ..< a.nbody:
        var zero = true
        for c in 0 ..< 6:
          if a.ft[ftOff + b * 6 + c] != 0.0'f32:
            zero = false
            break
        if zero:
          continue
        # body b is in the subtree of dofbodyid iff dofbodyid is an ancestor-or-self of b
        var p = b
        while p != 0 and p != dofbodyid:
          p = int(a.bodyParentid[p])
        if p == 0:
          continue
        let root = int(a.bodyRootid[b])
        let ox = a.xipos[xiOff + b * 3] - a.subtreeCom[comOff + root * 3]
        let oy = a.xipos[xiOff + b * 3 + 1] - a.subtreeCom[comOff + root * 3 + 1]
        let oz = a.xipos[xiOff + b * 3 + 2] - a.subtreeCom[comOff + root * 3 + 2]
        # cross(rotational_cdof, offset)
        let cx = c1 * oz - c2 * oy
        let cy = c2 * ox - c0 * oz
        let cz = c0 * oy - c1 * ox
        # jac = (lin, ang) = (c3..c5, c0..c2)
        accumul +=
          c3 * a.ft[ftOff + b * 6] + c4 * a.ft[ftOff + b * 6 + 1] + c5 * a.ft[ftOff + b * 6 + 2] +
          c0 * a.ft[ftOff + b * 6 + 3] + c1 * a.ft[ftOff + b * 6 + 4] + c2 * a.ft[ftOff + b * 6 + 5] +
          cx * a.ft[ftOff + b * 6] + cy * a.ft[ftOff + b * 6 + 1] + cz * a.ft[ftOff + b * 6 + 2]
      if a.flgAdd:
        a.qfrc[qfOff + dof] += accumul
      else:
        a.qfrc[qfOff + dof] = accumul

proc applyFtDense*(
  nworld, nbody, nv, nvPad: int,
  flgAdd: int,
  xiposStride, comStride, cdofStride, ftStride, qfrcStride: int,
  xipos, subtreeCom, cdof, ft, qfrc: uint64,
  bodyParentid, bodyRootid, dofBodyid: uint64,
): void {.exportpy: "apply_ft_dense".} =
  var args = ApplyFtArgs(
    nworld: nworld, nbody: nbody, nv: nv, nvPad: nvPad, flgAdd: flgAdd != 0,
    xiposStride: xiposStride, comStride: comStride, cdofStride: cdofStride,
    ftStride: ftStride, qfrcStride: qfrcStride,
    xipos: toPtr[float32](xipos), subtreeCom: toPtr[float32](subtreeCom), cdof: toPtr[float32](cdof),
    ft: toPtr[float32](ft), qfrc: toPtr[float32](qfrc),
    bodyParentid: toPtr[int32](bodyParentid), bodyRootid: toPtr[int32](bodyRootid),
    dofBodyid: toPtr[int32](dofBodyid),
  )
  runJob(applyFtWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Actuation fast paths (joint transmissions to scalar dofs, fixed gains, no bias
# or activation dynamics).  Mirrors smooth._transmission, forward._actuator_velocity,
# forward._actuator_force and forward._qfrc_actuator for that subset; the Python
# side falls back to the Warp kernels otherwise.

type
  TransmissionArgs = object
    nworld, nu: int
    gearWorlds, gearStride: int
    qposStride: int
    lengthStride, momentStride, rowNnzStride, rowAdrStride, colindStride: int
    trnid, jntDofadr, jntQposadr: ptr UncheckedArray[int32]
    gear, qpos, actuatorLength, actuatorMoment: ptr UncheckedArray[float32]
    momentRownnz, momentRowadr, momentColind: ptr UncheckedArray[int32]

proc transmissionWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr TransmissionArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let qpOff = w * a.qposStride
      let gwOff = (w mod a.gearWorlds) * a.gearStride
      let lenOff = w * a.lengthStride
      let rnOff = w * a.rowNnzStride
      let raOff = w * a.rowAdrStride
      let colOff = w * a.colindStride
      let momOff = w * a.momentStride
      for actid in 0 ..< a.nu:
        let jntid = int(a.trnid[actid * 2])
        let vadr = int(a.jntDofadr[jntid])
        let qadr = int(a.jntQposadr[jntid])
        let gear0 = a.gear[gwOff + actid * 6]
        a.actuatorLength[lenOff + actid] = a.qpos[qpOff + qadr] * gear0
        a.momentRownnz[rnOff + actid] = 1'i32
        a.momentRowadr[raOff + actid] = int32(actid)
        a.momentColind[colOff + actid] = int32(vadr)
        a.actuatorMoment[momOff + actid] = gear0

proc transmissionDense*(
  nworld, nu, gearWorlds, gearStride, qposStride: int,
  lengthStride, momentStride, rowNnzStride, rowAdrStride, colindStride: int,
  trnid, jntDofadr, jntQposadr, gear, qpos: uint64,
  actuatorLength, actuatorMoment, momentRownnz, momentRowadr, momentColind: uint64,
): void {.exportpy: "transmission_dense".} =
  var args = TransmissionArgs(
    nworld: nworld, nu: nu, gearWorlds: gearWorlds, gearStride: gearStride, qposStride: qposStride,
    lengthStride: lengthStride, momentStride: momentStride, rowNnzStride: rowNnzStride,
    rowAdrStride: rowAdrStride, colindStride: colindStride,
    trnid: toPtr[int32](trnid), jntDofadr: toPtr[int32](jntDofadr), jntQposadr: toPtr[int32](jntQposadr),
    gear: toPtr[float32](gear), qpos: toPtr[float32](qpos),
    actuatorLength: toPtr[float32](actuatorLength), actuatorMoment: toPtr[float32](actuatorMoment),
    momentRownnz: toPtr[int32](momentRownnz), momentRowadr: toPtr[int32](momentRowadr),
    momentColind: toPtr[int32](momentColind),
  )
  runJob(transmissionWorker, addr args, nworld)

type
  ActuatorVelocityArgs = object
    nworld, nu: int
    qvelStride, actuatorVelocityStride: int
    rowNnzStride, rowAdrStride, colindStride, momentStride: int
    momentRownnz, momentRowadr, momentColind: ptr UncheckedArray[int32]
    actuatorMoment, qvel, actuatorVelocity: ptr UncheckedArray[float32]

proc actuatorVelocityWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ActuatorVelocityArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let qvOff = w * a.qvelStride
      let avOff = w * a.actuatorVelocityStride
      let rnOff = w * a.rowNnzStride
      let raOff = w * a.rowAdrStride
      let colOff = w * a.colindStride
      let momOff = w * a.momentStride
      for actid in 0 ..< a.nu:
        let rownnz = int(a.momentRownnz[rnOff + actid])
        let rowadr = int(a.momentRowadr[raOff + actid])
        var vel = 0.0'f32
        for i in 0 ..< rownnz:
          let sparseid = rowadr + i
          let colind = int(a.momentColind[colOff + sparseid])
          vel += a.actuatorMoment[momOff + sparseid] * a.qvel[qvOff + colind]
        a.actuatorVelocity[avOff + actid] = vel

proc actuatorVelocityDense*(
  nworld, nu, qvelStride, actuatorVelocityStride: int,
  rowNnzStride, rowAdrStride, colindStride, momentStride: int,
  momentRownnz, momentRowadr, momentColind: uint64,
  actuatorMoment, qvel, actuatorVelocity: uint64,
): void {.exportpy: "actuator_velocity_dense".} =
  var args = ActuatorVelocityArgs(
    nworld: nworld, nu: nu,
    qvelStride: qvelStride, actuatorVelocityStride: actuatorVelocityStride,
    rowNnzStride: rowNnzStride, rowAdrStride: rowAdrStride,
    colindStride: colindStride, momentStride: momentStride,
    momentRownnz: toPtr[int32](momentRownnz), momentRowadr: toPtr[int32](momentRowadr),
    momentColind: toPtr[int32](momentColind),
    actuatorMoment: toPtr[float32](actuatorMoment), qvel: toPtr[float32](qvel),
    actuatorVelocity: toPtr[float32](actuatorVelocity),
  )
  runJob(actuatorVelocityWorker, addr args, nworld)

type
  ActuatorForceArgs = object
    nworld, nu, nv, actuatorForceStride: int
    clampCtrl: bool
    gravityEnabled: bool
    ctrlWorlds, ctrlRangeWorlds, gainWorlds, gainStride: int
    forceRangeWorlds, forceRangeStride: int
    actFrcRangeWorlds, actFrcRangeStride: int
    ctrlStride, ctrlRangeStride, forceStride, qfrcStride, gravcompStride, qvelStride: int
    rowNnzStride, rowAdrStride, colindStride, momentStride: int
    ctrladr: ptr UncheckedArray[int32]
    trnid: ptr UncheckedArray[int32]
    dofJntid, jntActgravcomp: ptr UncheckedArray[int32]
    ctrllimited, forcelimited, jntActfrclimited: ptr UncheckedArray[bool]
    ctrl, ctrlRange, gainprm, forcerange, jntActfrcrange: ptr UncheckedArray[float32]
    actuatorMoment, actuatorVelocity, actuatorForce, qfrcActuator, qfrcGravcomp: ptr UncheckedArray[float32]
    momentRownnz, momentRowadr, momentColind: ptr UncheckedArray[int32]
    qfrcActuatorStride: int

proc actuatorForceWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr ActuatorForceArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let awOff = w * a.actuatorForceStride
      let qfOff = a.qfrcActuatorStride
      let rnOff = w * a.rowNnzStride
      let raOff = w * a.rowAdrStride
      let colOff = w * a.colindStride
      let momOff = w * a.momentStride
      let crOff = (w mod a.ctrlRangeWorlds) * a.ctrlRangeStride
      let grOff = (w mod a.gainWorlds) * a.gainStride
      let frOff = (w mod a.forceRangeWorlds) * a.forceRangeStride
      # forces first (accumulated into a zeroed qfrc_actuator)
      for actid in 0 ..< a.nu:
        let uadr = int(a.ctrladr[actid])
        var ctrl = a.ctrl[(w mod a.ctrlWorlds) * a.ctrlStride + uadr]
        if a.ctrllimited[uadr] and not a.clampCtrl:
          let lo = a.ctrlRange[crOff + uadr * 2]
          let hi = a.ctrlRange[crOff + uadr * 2 + 1]
          if ctrl < lo: ctrl = lo
          elif ctrl > hi: ctrl = hi
        var force = a.gainprm[grOff + actid * 10] * ctrl
        if a.forcelimited[actid]:
          let lo = a.forcerange[frOff + actid * 2]
          let hi = a.forcerange[frOff + actid * 2 + 1]
          if force < lo: force = lo
          elif force > hi: force = hi
        a.actuatorForce[w * a.forceStride + actid] = force

        let rownnz = int(a.momentRownnz[rnOff + actid])
        let rowadr = int(a.momentRowadr[raOff + actid])
        for i in 0 ..< rownnz:
          let sparseid = rowadr + i
          let colind = int(a.momentColind[colOff + sparseid])
          a.qfrcActuator[w * qfOff + colind] += a.actuatorMoment[momOff + sparseid] * force

      # gravcomp + joint actuator force limits
      let arOff = (w mod a.actFrcRangeWorlds) * a.actFrcRangeStride
      for dof in 0 ..< a.nv:
        let jntid = int(a.dofJntid[dof])
        var qfrc = a.qfrcActuator[w * qfOff + dof]
        if a.gravityEnabled and a.jntActgravcomp[jntid] != 0:
          qfrc += a.qfrcGravcomp[w * a.gravcompStride + dof]
        if a.jntActfrclimited[jntid]:
          let lo = a.jntActfrcrange[arOff + jntid * 2]
          let hi = a.jntActfrcrange[arOff + jntid * 2 + 1]
          if qfrc < lo: qfrc = lo
          elif qfrc > hi: qfrc = hi
        a.qfrcActuator[w * qfOff + dof] = qfrc

proc actuatorForceDense*(
  nworld, nu, nv, clampCtrl, gravityEnabled: int,
  ctrlWorlds, ctrlRangeWorlds, gainWorlds, gainStride, forceRangeWorlds, forceRangeStride: int,
  actFrcRangeWorlds, actFrcRangeStride: int,
  ctrlStride, ctrlRangeStride, forceStride, qfrcStride, gravcompStride, qvelStride: int,
  rowNnzStride, rowAdrStride, colindStride, momentStride: int,
  ctrladr, trnid, ctrllimited, forcelimited, dofJntid, jntActgravcomp, jntActfrclimited: uint64,
  ctrl, ctrlRange, gainprm, forcerange, jntActfrcrange: uint64,
  actuatorMoment, actuatorVelocity, actuatorForce, qfrcActuator, qfrcGravcomp: uint64,
  momentRownnz, momentRowadr, momentColind: uint64,
): void {.exportpy: "actuator_force_dense".} =
  var args = ActuatorForceArgs(
    nworld: nworld, nu: nu, nv: nv, actuatorForceStride: forceStride,
    clampCtrl: clampCtrl != 0, gravityEnabled: gravityEnabled != 0,
    ctrlWorlds: ctrlWorlds, ctrlRangeWorlds: ctrlRangeWorlds, gainWorlds: gainWorlds, gainStride: gainStride,
    forceRangeWorlds: forceRangeWorlds, forceRangeStride: forceRangeStride,
    actFrcRangeWorlds: actFrcRangeWorlds, actFrcRangeStride: actFrcRangeStride,
    ctrlStride: ctrlStride, ctrlRangeStride: ctrlRangeStride, forceStride: forceStride,
    qfrcStride: qfrcStride, gravcompStride: gravcompStride, qvelStride: qvelStride,
    ctrladr: toPtr[int32](ctrladr), trnid: toPtr[int32](trnid),
    ctrllimited: toPtr[bool](ctrllimited), forcelimited: toPtr[bool](forcelimited),
    dofJntid: toPtr[int32](dofJntid), jntActgravcomp: toPtr[int32](jntActgravcomp),
    jntActfrclimited: toPtr[bool](jntActfrclimited),
    ctrl: toPtr[float32](ctrl), ctrlRange: toPtr[float32](ctrlRange), gainprm: toPtr[float32](gainprm),
    forcerange: toPtr[float32](forcerange), jntActfrcrange: toPtr[float32](jntActfrcrange),
    actuatorMoment: toPtr[float32](actuatorMoment), actuatorVelocity: toPtr[float32](actuatorVelocity),
    actuatorForce: toPtr[float32](actuatorForce), qfrcActuator: toPtr[float32](qfrcActuator),
    qfrcGravcomp: toPtr[float32](qfrcGravcomp),
    momentRownnz: toPtr[int32](momentRownnz), momentRowadr: toPtr[int32](momentRowadr),
    momentColind: toPtr[int32](momentColind),
    qfrcActuatorStride: qfrcStride,
    rowNnzStride: rowNnzStride, rowAdrStride: rowAdrStride,
    colindStride: colindStride, momentStride: momentStride,
  )
  runJob(actuatorForceWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Passive spring/damper dof forces and the qfrc_passive reduction
# (mirror of passive._spring_damper_dof_passive / _qfrc_passive_kernel).

func polyForce(linear: float32, p0, p1, x: float32, flgOdd: bool): float32 {.inline.} =
  let xv = if flgOdd: abs(x) else: x
  linear + p0 * xv + p1 * xv * xv

func quatToVel(q: Quatf): Vec3f {.inline.} =
  let ax = q[1]
  let ay = q[2]
  let az = q[3]
  let sinA2 = sqrt(ax * ax + ay * ay + az * az)
  if sinA2 == 0.0'f32:
    return Vec3f([0.0'f32, 0.0'f32, 0.0'f32])
  var speed = 2.0'f32 * arctan2(sinA2, q[0])
  if speed > PI:
    speed -= 2.0'f32 * PI
  Vec3f([ax * speed / sinA2, ay * speed / sinA2, az * speed / sinA2])

func quatSub(qa, qb: Quatf): Vec3f {.inline.} =
  let qneg = Quatf([qb[0], -qb[1], -qb[2], -qb[3]])
  quatToVel(mulQuat(qneg, qa))

type
  SpringDamperArgs = object
    nworld, njnt: int
    dsblSpring, dsblDamper: bool
    stiffnessWorlds, stiffnessStride, stiffpolyWorlds, stiffpolyStride: int
    dampingWorlds, dampingStride, dampingpolyWorlds, dampingpolyStride: int
    qposspringWorlds, qposspringStride, qposStride, qvelStride: int
    springStride, damperStride: int
    jntType, jntQposadr, jntDofadr: ptr UncheckedArray[int32]
    jntStiffness, jntStiffnessPoly, dofDamping, dofDampingPoly, qposSpring: ptr UncheckedArray[float32]
    qpos, qvel, qfrcSpring, qfrcDamper: ptr UncheckedArray[float32]

proc springDamperWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr SpringDamperArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let qpOff = w * a.qposStride
      let qvOff = w * a.qvelStride
      let spOff = w * a.springStride
      let dmOff = w * a.damperStride
      let jw = w mod a.stiffnessWorlds
      let djw = w mod a.dampingWorlds
      let pw = w mod a.stiffpolyWorlds
      let pdw = w mod a.dampingpolyWorlds
      let qsw = w mod a.qposspringWorlds

      for jntid in 0 ..< a.njnt:
        let dofid = int(a.jntDofadr[jntid])
        let jnttype = a.jntType[jntid]
        let stiffness = a.jntStiffness[jw * a.stiffnessStride + jntid]
        let sp0 = a.jntStiffnessPoly[pw * a.stiffpolyStride + jntid * 2]
        let sp1 = a.jntStiffnessPoly[pw * a.stiffpolyStride + jntid * 2 + 1]
        let hasStiffness = (stiffness != 0.0'f32 or sp0 != 0.0'f32 or sp1 != 0.0'f32) and not a.dsblSpring

        var ndof = 1
        if jnttype == JointTypeFree:
          ndof = 6
        elif jnttype == JointTypeBall:
          ndof = 3

        if a.dsblDamper:
          for i in 0 ..< ndof:
            a.qfrcDamper[dmOff + dofid + i] = 0.0'f32
        else:
          for i in 0 ..< ndof:
            let dof = dofid + i
            let damping = a.dofDamping[djw * a.dampingStride + dof]
            let dp0 = a.dofDampingPoly[pdw * a.dampingpolyStride + dof * 2]
            let dp1 = a.dofDampingPoly[pdw * a.dampingpolyStride + dof * 2 + 1]
            if damping != 0.0'f32 or dp0 != 0.0'f32 or dp1 != 0.0'f32:
              let v = a.qvel[qvOff + dof]
              a.qfrcDamper[dmOff + dof] = -v * polyForce(damping, dp0, dp1, v, true)
            else:
              a.qfrcDamper[dmOff + dof] = 0.0'f32

        if not hasStiffness:
          for i in 0 ..< ndof:
            a.qfrcSpring[spOff + dofid + i] = 0.0'f32
          continue

        let qadr = int(a.jntQposadr[jntid])
        let qsOff = qsw * a.qposspringStride
        if jnttype == JointTypeFree:
          let d0 = a.qpos[qpOff + qadr] - a.qposSpring[qsOff + qadr]
          let d1 = a.qpos[qpOff + qadr + 1] - a.qposSpring[qsOff + qadr + 1]
          let d2 = a.qpos[qpOff + qadr + 2] - a.qposSpring[qsOff + qadr + 2]
          let r = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
          let k = polyForce(stiffness, sp0, sp1, r, false)
          a.qfrcSpring[spOff + dofid] = -k * d0
          a.qfrcSpring[spOff + dofid + 1] = -k * d1
          a.qfrcSpring[spOff + dofid + 2] = -k * d2

          let rot = normQuat(Quatf([
            a.qpos[qpOff + qadr + 3], a.qpos[qpOff + qadr + 4],
            a.qpos[qpOff + qadr + 5], a.qpos[qpOff + qadr + 6],
          ]))
          let qref = Quatf([
            a.qposSpring[qsOff + qadr + 3], a.qposSpring[qsOff + qadr + 4],
            a.qposSpring[qsOff + qadr + 5], a.qposSpring[qsOff + qadr + 6],
          ])
          let dif = quatSub(rot, qref)
          let rRot = sqrt(dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2])
          let kRot = polyForce(stiffness, sp0, sp1, rRot, false)
          a.qfrcSpring[spOff + dofid + 3] = -kRot * dif[0]
          a.qfrcSpring[spOff + dofid + 4] = -kRot * dif[1]
          a.qfrcSpring[spOff + dofid + 5] = -kRot * dif[2]
        elif jnttype == JointTypeBall:
          let rot = normQuat(Quatf([
            a.qpos[qpOff + qadr], a.qpos[qpOff + qadr + 1],
            a.qpos[qpOff + qadr + 2], a.qpos[qpOff + qadr + 3],
          ]))
          let qref = Quatf([
            a.qposSpring[qsOff + qadr], a.qposSpring[qsOff + qadr + 1],
            a.qposSpring[qsOff + qadr + 2], a.qposSpring[qsOff + qadr + 3],
          ])
          let dif = quatSub(rot, qref)
          let r = sqrt(dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2])
          let k = polyForce(stiffness, sp0, sp1, r, false)
          a.qfrcSpring[spOff + dofid] = -k * dif[0]
          a.qfrcSpring[spOff + dofid + 1] = -k * dif[1]
          a.qfrcSpring[spOff + dofid + 2] = -k * dif[2]
        else:
          let fdif = a.qpos[qpOff + qadr] - a.qposSpring[qsOff + qadr]
          a.qfrcSpring[spOff + dofid] = -fdif * polyForce(stiffness, sp0, sp1, fdif, false)

proc springDamperDense*(
  nworld, njnt, dsblSpring, dsblDamper: int,
  stiffnessWorlds, stiffnessStride, stiffpolyWorlds, stiffpolyStride: int,
  dampingWorlds, dampingStride, dampingpolyWorlds, dampingpolyStride: int,
  qposspringWorlds, qposspringStride, qposStride, qvelStride, springStride, damperStride: int,
  jntType, jntQposadr, jntDofadr: uint64,
  jntStiffness, jntStiffnessPoly, dofDamping, dofDampingPoly, qposSpring: uint64,
  qpos, qvel, qfrcSpring, qfrcDamper: uint64,
): void {.exportpy: "spring_damper_dense".} =
  var args = SpringDamperArgs(
    nworld: nworld, njnt: njnt, dsblSpring: dsblSpring != 0, dsblDamper: dsblDamper != 0,
    stiffnessWorlds: stiffnessWorlds, stiffnessStride: stiffnessStride,
    stiffpolyWorlds: stiffpolyWorlds, stiffpolyStride: stiffpolyStride,
    dampingWorlds: dampingWorlds, dampingStride: dampingStride,
    dampingpolyWorlds: dampingpolyWorlds, dampingpolyStride: dampingpolyStride,
    qposspringWorlds: qposspringWorlds, qposspringStride: qposspringStride,
    qposStride: qposStride, qvelStride: qvelStride, springStride: springStride, damperStride: damperStride,
    jntType: toPtr[int32](jntType), jntQposadr: toPtr[int32](jntQposadr), jntDofadr: toPtr[int32](jntDofadr),
    jntStiffness: toPtr[float32](jntStiffness), jntStiffnessPoly: toPtr[float32](jntStiffnessPoly),
    dofDamping: toPtr[float32](dofDamping), dofDampingPoly: toPtr[float32](dofDampingPoly),
    qposSpring: toPtr[float32](qposSpring),
    qpos: toPtr[float32](qpos), qvel: toPtr[float32](qvel),
    qfrcSpring: toPtr[float32](qfrcSpring), qfrcDamper: toPtr[float32](qfrcDamper),
  )
  runJob(springDamperWorker, addr args, nworld)

type
  QfrcPassiveArgs = object
    nworld, nv: int
    gravityEnabled, hasFluid, flgAdhesion: bool
    springStride, damperStride, gravcompStride, fluidStride, adhesionStride, passiveStride: int
    jntActgravcomp, dofJntid: ptr UncheckedArray[int32]
    qfrcSpring, qfrcDamper, qfrcGravcomp, qfrcFluid, qfrcAdhesion, qfrcPassive: ptr UncheckedArray[float32]

proc qfrcPassiveWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr QfrcPassiveArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      for dof in 0 ..< a.nv:
        var p = a.qfrcSpring[w * a.springStride + dof] + a.qfrcDamper[w * a.damperStride + dof]
        if a.gravityEnabled and a.jntActgravcomp[int(a.dofJntid[dof])] == 0:
          p += a.qfrcGravcomp[w * a.gravcompStride + dof]
        if a.hasFluid:
          p += a.qfrcFluid[w * a.fluidStride + dof]
        if a.flgAdhesion:
          p += a.qfrcAdhesion[w * a.adhesionStride + dof]
        a.qfrcPassive[w * a.passiveStride + dof] = p

proc qfrcPassiveDense*(
  nworld, nv, gravityEnabled, hasFluid, flgAdhesion: int,
  springStride, damperStride, gravcompStride, fluidStride, adhesionStride, passiveStride: int,
  jntActgravcomp, dofJntid: uint64,
  qfrcSpring, qfrcDamper, qfrcGravcomp, qfrcFluid, qfrcAdhesion, qfrcPassive: uint64,
): void {.exportpy: "qfrc_passive_dense".} =
  var args = QfrcPassiveArgs(
    nworld: nworld, nv: nv, gravityEnabled: gravityEnabled != 0, hasFluid: hasFluid != 0,
    flgAdhesion: flgAdhesion != 0,
    springStride: springStride, damperStride: damperStride, gravcompStride: gravcompStride,
    fluidStride: fluidStride, adhesionStride: adhesionStride, passiveStride: passiveStride,
    jntActgravcomp: toPtr[int32](jntActgravcomp), dofJntid: toPtr[int32](dofJntid),
    qfrcSpring: toPtr[float32](qfrcSpring), qfrcDamper: toPtr[float32](qfrcDamper),
    qfrcGravcomp: toPtr[float32](qfrcGravcomp), qfrcFluid: toPtr[float32](qfrcFluid),
    qfrcAdhesion: toPtr[float32](qfrcAdhesion), qfrcPassive: toPtr[float32](qfrcPassive),
  )
  runJob(qfrcPassiveWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Composite rigid body inertias and the joint-space inertia matrix
# (mirror of smooth.crb / _M / _crb_accumulate), plus the qfrc_smooth reduction.

type
  CrbArgs = object
    nworld, nbody, nlevels: int
    cinertStride, crbStride: int
    bodyParentid, bodyTree: ptr UncheckedArray[int32]
    treeOffsets: ptr UncheckedArray[int32]
    cinert, crb: ptr UncheckedArray[float32]

proc crbWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr CrbArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let ciOff = w * a.cinertStride
      let crOff = w * a.crbStride
      for b in 0 ..< a.nbody * 10:
        a.crb[crOff + b] = a.cinert[ciOff + b]
      for level in countdown(a.nlevels - 1, 0):
        for idx in int(a.treeOffsets[level]) ..< int(a.treeOffsets[level + 1]):
          let b = int(a.bodyTree[idx])
          let p = int(a.bodyParentid[b])
          if p == 0:
            continue  # the world body does not accumulate crb
          for c in 0 ..< 10:
            a.crb[crOff + p * 10 + c] += a.crb[crOff + b * 10 + c]

proc crbDense*(
  nworld, nbody, nlevels: int,
  cinertStride, crbStride: int,
  bodyParentid, bodyTree, treeOffsets: uint64,
  cinert, crb: uint64,
): void {.exportpy: "crb_dense".} =
  var args = CrbArgs(
    nworld: nworld, nbody: nbody, nlevels: nlevels,
    cinertStride: cinertStride, crbStride: crbStride,
    bodyParentid: toPtr[int32](bodyParentid), bodyTree: toPtr[int32](bodyTree),
    treeOffsets: toPtr[int32](treeOffsets),
    cinert: toPtr[float32](cinert), crb: toPtr[float32](crb),
  )
  runJob(crbWorker, addr args, nworld)

func inertVec(c: ptr UncheckedArray[float32], co: int, v: ptr UncheckedArray[float32], vo: int): array[6, float32] {.inline.} =
  # mju_mulInertVec: 6D vector times 6D inertia
  let i0 = c[co]
  let i1 = c[co + 1]
  let i2 = c[co + 2]
  let i3 = c[co + 3]
  let i4 = c[co + 4]
  let i5 = c[co + 5]
  let i6 = c[co + 6]
  let i7 = c[co + 7]
  let i8 = c[co + 8]
  let i9 = c[co + 9]
  array[6, float32]([
    i0 * v[vo] + i3 * v[vo + 1] + i4 * v[vo + 2] - i8 * v[vo + 4] + i7 * v[vo + 5],
    i3 * v[vo] + i1 * v[vo + 1] + i5 * v[vo + 2] + i8 * v[vo + 3] - i6 * v[vo + 5],
    i4 * v[vo] + i5 * v[vo + 1] + i2 * v[vo + 2] - i7 * v[vo + 3] + i6 * v[vo + 4],
    i8 * v[vo + 1] - i7 * v[vo + 2] + i9 * v[vo + 3],
    i6 * v[vo + 2] - i8 * v[vo] + i9 * v[vo + 4],
    i7 * v[vo] - i6 * v[vo + 1] + i9 * v[vo + 5],
  ])

type
  MassMatrixArgs = object
    nworld, nv: int
    armatureWorlds, armatureStride: int
    cdofStride, crbStride, MStride: int
    dofBodyid, dofParentid, mRownnz, mRowadr: ptr UncheckedArray[int32]
    dofArmature, cdof, crb, M: ptr UncheckedArray[float32]

proc massMatrixWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr MassMatrixArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let cdOff = w * a.cdofStride
      let crOff = w * a.crbStride
      let mOff = w * a.MStride
      let armOff = (w mod a.armatureWorlds) * a.armatureStride
      for dof0 in 0 ..< a.nv:
        let bodyid = int(a.dofBodyid[dof0])
        var madrIj = int(a.mRowadr[dof0]) + int(a.mRownnz[dof0]) - 1
        a.M[mOff + madrIj] = a.dofArmature[armOff + dof0]
        let buf = inertVec(a.crb, crOff + bodyid * 10, a.cdof, cdOff + dof0 * 6)
        var dofid = dof0
        while dofid >= 0:
          var dot = 0.0'f32
          for c in 0 ..< 6:
            dot += a.cdof[cdOff + dofid * 6 + c] * buf[c]
          a.M[mOff + madrIj] += dot
          madrIj -= 1
          dofid = int(a.dofParentid[dofid])

proc massMatrixDense*(
  nworld, nv, armatureWorlds, armatureStride, cdofStride, crbStride, MStride: int,
  dofBodyid, dofParentid, mRownnz, mRowadr: uint64,
  dofArmature, cdof, crb, M: uint64,
): void {.exportpy: "mass_matrix_dense".} =
  var args = MassMatrixArgs(
    nworld: nworld, nv: nv, armatureWorlds: armatureWorlds, armatureStride: armatureStride,
    cdofStride: cdofStride, crbStride: crbStride, MStride: MStride,
    dofBodyid: toPtr[int32](dofBodyid), dofParentid: toPtr[int32](dofParentid),
    mRownnz: toPtr[int32](mRownnz), mRowadr: toPtr[int32](mRowadr),
    dofArmature: toPtr[float32](dofArmature), cdof: toPtr[float32](cdof),
    crb: toPtr[float32](crb), M: toPtr[float32](M),
  )
  runJob(massMatrixWorker, addr args, nworld)

type
  QfrcSmoothArgs = object
    nworld, nv: int
    enableSleep: bool
    appliedStride, awakeStride, biasStride, passiveStride, actuatorStride, smoothStride: int
    bodyTreeid, dofBodyid: ptr UncheckedArray[int32]
    qfrcApplied, treeAwake, qfrcBias, qfrcPassive, qfrcActuator, qfrcSmooth: ptr UncheckedArray[float32]

proc qfrcSmoothWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr QfrcSmoothArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      for dof in 0 ..< a.nv:
        if a.enableSleep:
          let tree = int(a.bodyTreeid[int(a.dofBodyid[dof])])
          if tree >= 0 and a.treeAwake[w * a.awakeStride + tree] == 0:
            a.qfrcSmooth[w * a.smoothStride + dof] = 0.0'f32
            continue
        a.qfrcSmooth[w * a.smoothStride + dof] =
          a.qfrcPassive[w * a.passiveStride + dof] -
          a.qfrcBias[w * a.biasStride + dof] +
          a.qfrcActuator[w * a.actuatorStride + dof] +
          a.qfrcApplied[w * a.appliedStride + dof]

proc qfrcSmoothDense*(
  nworld, nv, enableSleep: int,
  appliedStride, awakeStride, biasStride, passiveStride, actuatorStride, smoothStride: int,
  bodyTreeid, dofBodyid: uint64,
  qfrcApplied, treeAwake, qfrcBias, qfrcPassive, qfrcActuator, qfrcSmooth: uint64,
): void {.exportpy: "qfrc_smooth_dense".} =
  var args = QfrcSmoothArgs(
    nworld: nworld, nv: nv, enableSleep: enableSleep != 0,
    appliedStride: appliedStride, awakeStride: awakeStride, biasStride: biasStride,
    passiveStride: passiveStride, actuatorStride: actuatorStride, smoothStride: smoothStride,
    bodyTreeid: toPtr[int32](bodyTreeid), dofBodyid: toPtr[int32](dofBodyid),
    qfrcApplied: toPtr[float32](qfrcApplied), treeAwake: toPtr[float32](treeAwake),
    qfrcBias: toPtr[float32](qfrcBias), qfrcPassive: toPtr[float32](qfrcPassive),
    qfrcActuator: toPtr[float32](qfrcActuator), qfrcSmooth: toPtr[float32](qfrcSmooth),
  )
  runJob(qfrcSmoothWorker, addr args, nworld)

# ------------------------------------------------------------------------------
# Primitive narrowphase (mirror of collision_primitive._primitive_narrowphase).
#
# Warp launches one lane per naconmax slot (nworld * nconmax, ~12x the number of
# broadphase pairs on the humanoid), and every active lane runs the whole
# contact_params + geometry + write_contact chain on a single CPU core.  Here the
# pairs are walked directly: contacts are computed per pair in parallel into a
# scratch buffer, then appended in pair order so the contact arrays (and the
# downstream efcid assignment) match the serial Warp layout exactly.

const
  NpKmax = 8  # plane-box emits up to 8 contacts
  NpParamStride = 17  # friction 5, solref 2, solreffriction 2, solimp 5, margin, gap, adhesion
  NpContactStride = 14  # dist, pos 3, frame 9, original contact index
  NpIntStride = 8  # count, condim, pairid0, pairid1, worldid, geom1, geom2, append start
  CtConstraint = 1'i32
  CtSensor = 2'i32

var
  npFbuf: seq[float32]
  npIbuf: seq[int32]

type
  NpGeom = object
    pos, size, normal: Vec3f
    rot: array[9, float32]  # column-major, rot[c * 3 + r]
    index: int32
    margin: float32

  NpArgs = object
    nworld, ncollision, naconmax, njmax, ngeom, npair: int
    marginLead, gapLead, adhesionLead, solmixLead, frictionLead, solrefLead, solimpLead, sizeLead: int
    pmarginLead, pgapLead, pfrictionLead, psolrefLead, psolreffrictionLead, psolimpLead, padhesionLead: int
    geomType, geomCondim, geomPriority, pairDim: ptr UncheckedArray[int32]
    geomSolmix, geomSolref, geomSolimp, geomFriction, geomMargin, geomGap, geomAdhesion, geomSize: ptr UncheckedArray[float32]
    pairSolref, pairSolreffriction, pairSolimp, pairMargin, pairGap, pairAdhesion, pairFriction: ptr UncheckedArray[float32]
    geomXpos, geomXmat: ptr UncheckedArray[float32]
    collisionPair, collisionPairid, collisionWorldid, ncollisionPtr: ptr UncheckedArray[int32]
    contactDist, contactPos, contactFrame, contactIncludemargin, contactFriction: ptr UncheckedArray[float32]
    contactSolref, contactSolreffriction, contactSolimp, contactAdhesion: ptr UncheckedArray[float32]
    contactDim, contactGeom, contactEfcAddress, contactWorldid, contactType, contactGeomCollisionId: ptr UncheckedArray[int32]
    nacon: ptr UncheckedArray[int32]
    fbuf: ptr UncheckedArray[float32]
    ibuf: ptr UncheckedArray[int32]

func `+`(a, b: Vec3f): Vec3f {.inline.} = [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
func `-`(a, b: Vec3f): Vec3f {.inline.} = [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
func `-`(a: Vec3f): Vec3f {.inline.} = [-a[0], -a[1], -a[2]]
func `*`(a: Vec3f, s: float32): Vec3f {.inline.} = [a[0] * s, a[1] * s, a[2] * s]
func `*`(s: float32, a: Vec3f): Vec3f {.inline.} = a * s
func `*`(a: Vec3f, b: Vec3f): Vec3f {.inline.} = [a[0] * b[0], a[1] * b[1], a[2] * b[2]]  # cw_mul
func `/`(a: Vec3f, s: float32): Vec3f {.inline.} = [a[0] / s, a[1] / s, a[2] / s]

func npDot(a, b: Vec3f): float32 {.inline.} = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

func npSign(x: float32): float32 {.inline.} =
  if x < 0.0'f32: -1.0'f32 else: 1.0'f32

func npCross(a, b: Vec3f): Vec3f {.inline.} =
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

func npLen(a: Vec3f): float32 {.inline.} =
  sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])

func npNormalize(a: Vec3f): Vec3f {.inline.} =
  let l = npLen(a)
  if l > 0.0'f32: a / l else: [0.0'f32, 0.0'f32, 0.0'f32]

func npNormalizeWithNorm(a: Vec3f): (Vec3f, float32) {.inline.} =
  let norm = npLen(a)
  if norm == 0.0'f32: (a, 0.0'f32) else: (a / norm, norm)

func npMatVec(m: array[9, float32], v: Vec3f): Vec3f {.inline.} =
  # warp mul(mat, vec): row-wise dot, r[j] = m[j * 3] * v0 + m[j * 3 + 1] * v1 + ...
  [m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
   m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
   m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]

func npMatTVec(m: array[9, float32], v: Vec3f): Vec3f {.inline.} =
  # transpose(m) @ v = column-wise dot
  let c0 = [m[0], m[1], m[2]] * v[0]
  let c1 = [m[3], m[4], m[5]] * v[1]
  let c2 = [m[6], m[7], m[8]] * v[2]
  c0 + c1 + c2

func npOrthogonals(a: Vec3f): (Vec3f, Vec3f) {.inline.} =
  var b = if -0.5'f32 < a[1] and a[1] < 0.5'f32: [0.0'f32, 1.0'f32, 0.0'f32]
          else: [0.0'f32, 0.0'f32, 1.0'f32]
  b = b - a * npDot(a, b)
  b = npNormalize(b)
  if npLen(a) == 0.0'f32:
    b = [0.0'f32, 0.0'f32, 0.0'f32]
  (b, npCross(a, b))

func npMakeFrame(a: Vec3f): array[9, float32] {.inline.} =
  let n = npNormalize(a)
  let (b, c) = npOrthogonals(n)
  [n[0], n[1], n[2], b[0], b[1], b[2], c[0], c[1], c[2]]

func npClosestSegmentPoint(a, b, pt: Vec3f): Vec3f {.inline.} =
  let ab = b - a
  let t = npDot(pt - a, ab) / (npDot(ab, ab) + 1e-6'f32)
  a + min(max(t, 0.0'f32), 1.0'f32) * ab  # careful: see below

func npPlaneSphere(n, planePos, spherePos: Vec3f, radius: float32): (float32, Vec3f) {.inline.} =
  let dist = npDot(spherePos - planePos, n) - radius
  (dist, spherePos - n * (radius + 0.5'f32 * dist))

func npSphereSphere(pos1: Vec3f, r1: float32, pos2: Vec3f, r2: float32): (float32, Vec3f, Vec3f) {.inline.} =
  let dir = pos2 - pos1
  var dist = npLen(dir)
  let n = if dist == 0.0'f32: [1.0'f32, 0.0'f32, 0.0'f32] else: dir / dist
  dist = dist - (r1 + r2)
  (dist, pos1 + n * (r1 + 0.5'f32 * dist), n)

func npSphereCapsule(spherePos: Vec3f, sphereRadius: float32,
                     capPos, capAxis: Vec3f, capRadius, capHalfLen: float32): (float32, Vec3f, Vec3f) {.inline.} =
  let segment = capAxis * capHalfLen
  let pt = npClosestSegmentPoint(capPos - segment, capPos + segment, spherePos)
  npSphereSphere(spherePos, sphereRadius, pt, capRadius)

func npPlaneCapsule(n, planePos, capPos, capAxis: Vec3f,
                    radius, halfLen: float32): (array[2, float32], array[2, Vec3f], array[9, float32]) {.inline.} =
  var b: Vec3f
  var bNorm: float32
  (b, bNorm) = npNormalizeWithNorm(capAxis - n * npDot(n, capAxis))
  if bNorm < 0.5'f32:
    if -0.5'f32 < n[1] and n[1] < 0.5'f32:
      b = [0.0'f32, 1.0'f32, 0.0'f32]
    else:
      b = [0.0'f32, 0.0'f32, 1.0'f32]
  let c = npCross(n, b)
  let frame = [n[0], n[1], n[2], b[0], b[1], b[2], c[0], c[1], c[2]]
  let segment = capAxis * halfLen
  let (dist1, pos1) = npPlaneSphere(n, planePos, capPos + segment, radius)
  let (dist2, pos2) = npPlaneSphere(n, planePos, capPos - segment, radius)
  ([dist1, dist2], [pos1, pos2], frame)

func npSphereCylinder(spherePos: Vec3f, sphereRadius: float32,
                      cylinderPos, cylinderAxis: Vec3f,
                      cylinderRadius, cylinderHalfHeight: float32): (float32, Vec3f, Vec3f) {.inline.} =
  let vec = spherePos - cylinderPos
  let x = npDot(vec, cylinderAxis)
  let aProj = cylinderAxis * x
  let pProj = vec - aProj
  let pProjSqr = npDot(pProj, pProj)
  var collideSide = abs(x) < cylinderHalfHeight
  let collideCap = pProjSqr < (cylinderRadius * cylinderRadius)
  var useSide = collideSide
  var useCap = collideCap
  if collideSide and collideCap:
    let distCap = cylinderHalfHeight - abs(x)
    let distRadius = cylinderRadius - sqrt(pProjSqr)
    if distCap < distRadius:
      useSide = false
    else:
      useCap = false
  if useSide:
    let posTarget = cylinderPos + aProj
    npSphereSphere(spherePos, sphereRadius, posTarget, cylinderRadius)
  elif useCap:
    var posCap: Vec3f
    var planeNormal: Vec3f
    if x > 0.0'f32:
      posCap = cylinderPos + cylinderAxis * cylinderHalfHeight
      planeNormal = cylinderAxis
    else:
      posCap = cylinderPos - cylinderAxis * cylinderHalfHeight
      planeNormal = -cylinderAxis
    let (dist, pos) = npPlaneSphere(planeNormal, posCap, spherePos, sphereRadius)
    (dist, pos, -planeNormal)
  else:
    let invLen = safeDiv(1.0'f32, sqrt(pProjSqr))
    let pProjScaled = pProj * (cylinderRadius * invLen)
    let capOffset = cylinderAxis * (npSign(x) * cylinderHalfHeight)
    let posCorner = cylinderPos + capOffset + pProjScaled
    npSphereSphere(spherePos, sphereRadius, posCorner, 0.0'f32)

func npPlaneEllipsoid(n, planePos, ellipsoidPos: Vec3f, ellipsoidRot: array[9, float32],
                      ellipsoidSize: Vec3f): (float32, Vec3f) {.inline.} =
  let sphereSupport = -npNormalize(npMatTVec(ellipsoidRot, n) * ellipsoidSize)
  var pos = ellipsoidPos + npMatVec(ellipsoidRot, sphereSupport * ellipsoidSize)
  let dist = npDot(n, pos - planePos)
  pos = pos - n * dist * 0.5'f32
  (dist, pos)

func npPlaneCylinder(n, planePos, cylinderCenter, cylinderAxis: Vec3f,
                     cylinderRadius, cylinderHalfHeight: float32): (array[4, float32], array[4, Vec3f]) {.inline.} =
  var contactDist = [MjMaxVal, MjMaxVal, MjMaxVal, MjMaxVal]
  var contactPos: array[4, Vec3f]
  var axis = cylinderAxis
  var prjaxis = npDot(n, axis)
  if prjaxis > 0.0'f32:
    axis = -axis
    prjaxis = -prjaxis
  let dist0 = npDot(cylinderCenter - planePos, n)
  var vec = axis * prjaxis - n
  let lenSqr = npDot(vec, vec)
  if lenSqr >= 1e-12'f32:
    vec = vec * safeDiv(cylinderRadius, sqrt(lenSqr))
  else:
    vec = [cylinderRadius, 0.0'f32, 0.0'f32]
  let prjvec = npDot(vec, n)
  let axisScaled = axis * cylinderHalfHeight
  let prjaxisScaled = prjaxis * cylinderHalfHeight
  let dist1 = dist0 + prjaxisScaled + prjvec
  let pos1 = cylinderCenter + vec + axisScaled - n * (dist1 * 0.5'f32)
  contactDist[0] = dist1
  contactPos[0] = pos1
  let dist2 = dist0 - prjaxisScaled + prjvec
  let pos2 = cylinderCenter + vec - axisScaled - n * (dist2 * 0.5'f32)
  contactDist[1] = dist2
  contactPos[1] = pos2
  let prjvec1 = -prjvec * 0.5'f32
  let dist3 = dist0 + prjaxisScaled + prjvec1
  var vec1 = npCross(vec, axisScaled)
  vec1 = npNormalize(vec1) * (cylinderRadius * sqrt(3.0'f32) * 0.5'f32)
  let pos3 = cylinderCenter + vec1 + axisScaled - vec * 0.5'f32 - n * (dist3 * 0.5'f32)
  contactDist[2] = dist3
  contactPos[2] = pos3
  let pos4 = cylinderCenter - vec1 + axisScaled - vec * 0.5'f32 - n * (dist3 * 0.5'f32)
  contactDist[3] = dist3
  contactPos[3] = pos4
  (contactDist, contactPos)

func npPlaneBox(n, planePos, boxPos: Vec3f, boxRot: array[9, float32],
                boxSize: Vec3f): (array[8, float32], array[8, Vec3f]) {.inline.} =
  let centerDist = npDot(boxPos - planePos, n)
  var dist: array[8, float32]
  var pos: array[8, Vec3f]
  for i in 0 ..< 8:
    var corner = [
      (if (i and 1) != 0: boxSize[0] else: -boxSize[0]),
      (if (i and 2) != 0: boxSize[1] else: -boxSize[1]),
      (if (i and 4) != 0: boxSize[2] else: -boxSize[2]),
    ]
    corner = npMatVec(boxRot, corner)
    let ldist = npDot(n, corner)
    let cdist = centerDist + ldist
    dist[i] = cdist
    pos[i] = corner + boxPos - 0.5'f32 * n * cdist
  (dist, pos)

func npCapsuleCapsule(cap1Pos, cap1Axis: Vec3f, cap1Radius, cap1HalfLen: float32,
                      cap2Pos, cap2Axis: Vec3f, cap2Radius, cap2HalfLen: float32,
                      margin: float32): (array[2, float32], array[2, Vec3f], array[2, Vec3f]) {.inline.} =
  var contactDist: array[2, float32] = [float32(Inf), float32(Inf)]
  var contactPos: array[2, Vec3f]
  var contactNormal: array[2, Vec3f]
  let axis1 = cap1Axis * cap1HalfLen
  let axis2 = cap2Axis * cap2HalfLen
  let dif = cap1Pos - cap2Pos
  let ma = npDot(axis1, axis1)
  let mb = -npDot(axis1, axis2)
  let mc = npDot(axis2, axis2)
  let u = -npDot(axis1, dif)
  let v = npDot(axis2, dif)
  let det = ma * mc - mb * mb
  if abs(det) >= MjMinVal:
    let invDet = 1.0'f32 / det
    var x1 = (mc * u - mb * v) * invDet
    var x2 = (ma * v - mb * u) * invDet
    if x1 > 1.0'f32:
      x1 = 1.0'f32
      x2 = (v - mb) / mc
    elif x1 < -1.0'f32:
      x1 = -1.0'f32
      x2 = (v + mb) / mc
    if x2 > 1.0'f32:
      x2 = 1.0'f32
      x1 = min(max((u - mb) / ma, -1.0'f32), 1.0'f32)
    elif x2 < -1.0'f32:
      x2 = -1.0'f32
      x1 = min(max((u + mb) / ma, -1.0'f32), 1.0'f32)
    let vec1 = cap1Pos + axis1 * x1
    let vec2 = cap2Pos + axis2 * x2
    let (dist, pos, normal) = npSphereSphere(vec1, cap1Radius, vec2, cap2Radius)
    if dist <= margin:
      contactDist[0] = dist
      contactPos[0] = pos
      contactNormal[0] = normal
  else:
    var contactCount = 0
    block:
      let vec1 = cap1Pos + axis1
      let x2 = min(max((v - mb) / mc, -1.0'f32), 1.0'f32)
      let vec2 = cap2Pos + axis2 * x2
      let (dist, pos, normal) = npSphereSphere(vec1, cap1Radius, vec2, cap2Radius)
      if dist <= margin:
        contactDist[contactCount] = dist
        contactPos[contactCount] = pos
        contactNormal[contactCount] = normal
        inc contactCount
    block:
      let vec1 = cap1Pos - axis1
      let x2 = min(max((v + mb) / mc, -1.0'f32), 1.0'f32)
      let vec2 = cap2Pos + axis2 * x2
      let (dist, pos, normal) = npSphereSphere(vec1, cap1Radius, vec2, cap2Radius)
      if dist <= margin:
        contactDist[contactCount] = dist
        contactPos[contactCount] = pos
        contactNormal[contactCount] = normal
        inc contactCount
    if contactCount < 2:
      let vec2 = cap2Pos + axis2
      let x1 = min(max((u - mb) / ma, -1.0'f32), 1.0'f32)
      let vec1 = cap1Pos + axis1 * x1
      let (dist, pos, normal) = npSphereSphere(vec1, cap1Radius, vec2, cap2Radius)
      if dist <= margin:
        contactDist[contactCount] = dist
        contactPos[contactCount] = pos
        contactNormal[contactCount] = normal
        inc contactCount
    if contactCount < 2:
      let vec2 = cap2Pos - axis2
      let x1 = min(max((u + mb) / ma, -1.0'f32), 1.0'f32)
      let vec1 = cap1Pos + axis1 * x1
      let (dist, pos, normal) = npSphereSphere(vec1, cap1Radius, vec2, cap2Radius)
      if dist <= margin:
        contactDist[contactCount] = dist
        contactPos[contactCount] = pos
        contactNormal[contactCount] = normal
  (contactDist, contactPos, contactNormal)

func npContactMarginGap(a: ptr NpArgs, geoms: array[2, int32], pairid: int32,
                        worldid: int): (float32, float32) {.inline.} =
  if pairid > -1:
    let pr = worldid mod a.pmarginLead
    (a.pairMargin[pr * a.npair + int(pairid)],
     a.pairGap[worldid mod a.pgapLead * a.npair + int(pairid)])
  else:
    let g1 = int(geoms[0])
    let g2 = int(geoms[1])
    let mw = worldid mod a.marginLead
    let gw = worldid mod a.gapLead
    (a.geomMargin[mw * a.ngeom + g1] + a.geomMargin[mw * a.ngeom + g2],
     a.geomGap[gw * a.ngeom + g1] + a.geomGap[gw * a.ngeom + g2])

func npContactMaterial(a: ptr NpArgs, geoms: array[2, int32], pairid: int32, worldid: int,
                       condim: var int32, friction: var array[5, float32],
                       solref: var array[2, float32], solreffriction: var array[2, float32],
                       solimp: var array[5, float32], adhesion: var float32) {.inline.} =
  if pairid > -1:
    let rr = worldid mod a.pfrictionLead
    condim = a.pairDim[int(pairid)]
    for k in 0 ..< 5:
      friction[k] = a.pairFriction[rr * a.npair * 5 + int(pairid) * 5 + k]
    let sr = worldid mod a.psolrefLead
    solref[0] = a.pairSolref[sr * a.npair * 2 + int(pairid) * 2]
    solref[1] = a.pairSolref[sr * a.npair * 2 + int(pairid) * 2 + 1]
    let sfr = worldid mod a.psolreffrictionLead
    solreffriction[0] = a.pairSolreffriction[sfr * a.npair * 2 + int(pairid) * 2]
    solreffriction[1] = a.pairSolreffriction[sfr * a.npair * 2 + int(pairid) * 2 + 1]
    let si = worldid mod a.psolimpLead
    for k in 0 ..< 5:
      solimp[k] = a.pairSolimp[si * a.npair * 5 + int(pairid) * 5 + k]
    adhesion = a.pairAdhesion[worldid mod a.padhesionLead * a.npair + int(pairid)]
  else:
    let g1 = int(geoms[0])
    let g2 = int(geoms[1])
    let smw = worldid mod a.solmixLead
    let frw = worldid mod a.frictionLead
    let srefw = worldid mod a.solrefLead
    let simpw = worldid mod a.solimpLead
    let adw = worldid mod a.adhesionLead
    let solmix1 = a.geomSolmix[smw * a.ngeom + g1]
    let solmix2 = a.geomSolmix[smw * a.ngeom + g2]
    let condim1 = a.geomCondim[g1]
    let condim2 = a.geomCondim[g2]
    let p1 = a.geomPriority[g1]
    let p2 = a.geomPriority[g2]
    let a1 = a.geomAdhesion[adw * a.ngeom + g1]
    let a2 = a.geomAdhesion[adw * a.ngeom + g2]
    var mix: float32
    var maxF: array[3, float32]
    if p1 > p2:
      mix = 1.0'f32
      condim = condim1
      for k in 0 ..< 3:
        maxF[k] = a.geomFriction[frw * a.ngeom + g1 * 3 + k]
      adhesion = a1
    elif p2 > p1:
      mix = 0.0'f32
      condim = condim2
      for k in 0 ..< 3:
        maxF[k] = a.geomFriction[frw * a.ngeom + g2 * 3 + k]
      adhesion = a2
    else:
      mix = safeDiv(solmix1, solmix1 + solmix2)
      if solmix1 < MjMinVal and solmix2 < MjMinVal:
        mix = 0.5'f32
      if solmix1 < MjMinVal and solmix2 >= MjMinVal:
        mix = 0.0'f32
      if solmix1 >= MjMinVal and solmix2 < MjMinVal:
        mix = 1.0'f32
      condim = max(condim1, condim2)
      for k in 0 ..< 3:
        maxF[k] = max(a.geomFriction[frw * a.ngeom + g1 * 3 + k],
                      a.geomFriction[frw * a.ngeom + g2 * 3 + k])
      adhesion = a1 + a2
    friction = [maxF[0], maxF[0], maxF[1], maxF[2], maxF[2]]
    if a.geomSolref[srefw * a.ngeom + g1 * 2] > 0.0'f32 and
       a.geomSolref[srefw * a.ngeom + g2 * 2] > 0.0'f32:
      solref[0] = mix * a.geomSolref[srefw * a.ngeom + g1 * 2] +
                  (1.0'f32 - mix) * a.geomSolref[srefw * a.ngeom + g2 * 2]
      solref[1] = mix * a.geomSolref[srefw * a.ngeom + g1 * 2 + 1] +
                  (1.0'f32 - mix) * a.geomSolref[srefw * a.ngeom + g2 * 2 + 1]
    else:
      solref[0] = min(a.geomSolref[srefw * a.ngeom + g1 * 2],
                      a.geomSolref[srefw * a.ngeom + g2 * 2])
      solref[1] = min(a.geomSolref[srefw * a.ngeom + g1 * 2 + 1],
                      a.geomSolref[srefw * a.ngeom + g2 * 2 + 1])
    solreffriction = [0.0'f32, 0.0'f32]
    for k in 0 ..< 5:
      solimp[k] = mix * a.geomSolimp[simpw * a.ngeom + g1 * 5 + k] +
                  (1.0'f32 - mix) * a.geomSolimp[simpw * a.ngeom + g2 * 5 + k]

  for k in 0 ..< 5:
    friction[k] = max(MjMinMu, friction[k])

func npReadGeom(a: ptr NpArgs, geoms: array[2, int32], worldid, which: int,
                sizeLead: int): NpGeom {.inline.} =
  let g = int(geoms[which])
  let base = worldid * a.ngeom + g
  result.pos = [a.geomXpos[base * 3], a.geomXpos[base * 3 + 1], a.geomXpos[base * 3 + 2]]
  for k in 0 ..< 9:
    result.rot[k] = a.geomXmat[base * 9 + k]
  let sw = worldid mod sizeLead
  result.size = [a.geomSize[sw * a.ngeom + g * 3],
                 a.geomSize[sw * a.ngeom + g * 3 + 1],
                 a.geomSize[sw * a.ngeom + g * 3 + 2]]
  result.normal = [result.rot[2], result.rot[5], result.rot[8]]  # rot[0,2],rot[1,2],rot[2,2]
  result.index = -1
  result.margin = 0.0'f32

# Geometry dispatch for one pair; returns the number of contacts (0 for pairs
# without a fast path -- the Python side only enables the op when every pair
# type present in the model is covered below).
proc npPairContacts(ty1, ty2: int32, g1, g2: NpGeom, margin: float32,
                    dist: var array[NpKmax, float32], pos: var array[NpKmax, Vec3f],
                    frame: var array[NpKmax, array[9, float32]]): int =
  if ty1 == 0 and ty2 == 2:  # plane, sphere
    let (d, p) = npPlaneSphere(g1.normal, g1.pos, g2.pos, g2.size[0])
    dist[0] = d
    pos[0] = p
    frame[0] = npMakeFrame(g1.normal)
    return 1
  if ty1 == 0 and ty2 == 3:  # plane, capsule
    let axis = [g2.rot[2], g2.rot[5], g2.rot[8]]
    let (d, p, f) = npPlaneCapsule(g1.normal, g1.pos, g2.pos, axis, g2.size[0], g2.size[1])
    for i in 0 ..< 2:
      dist[i] = d[i]
      pos[i] = p[i]
      frame[i] = f
    return 2
  if ty1 == 0 and ty2 == 4:  # plane, ellipsoid
    let (d, p) = npPlaneEllipsoid(g1.normal, g1.pos, g2.pos, g2.rot, g2.size)
    dist[0] = d
    pos[0] = p
    frame[0] = npMakeFrame(g1.normal)
    return 1
  if ty1 == 0 and ty2 == 5:  # plane, cylinder
    let axis = [g2.rot[2], g2.rot[5], g2.rot[8]]
    let (d, p) = npPlaneCylinder(g1.normal, g1.pos, g2.pos, axis, g2.size[0], g2.size[1])
    for i in 0 ..< 4:
      dist[i] = d[i]
      pos[i] = p[i]
      frame[i] = npMakeFrame(g1.normal)
    return 4
  if ty1 == 0 and ty2 == 6:  # plane, box
    let (d, p) = npPlaneBox(g1.normal, g1.pos, g2.pos, g2.rot, g2.size)
    for i in 0 ..< 8:
      dist[i] = d[i]
      pos[i] = p[i]
      frame[i] = npMakeFrame(g1.normal)
    return 8
  if ty1 == 2 and ty2 == 2:  # sphere, sphere
    let (d, p, n) = npSphereSphere(g1.pos, g1.size[0], g2.pos, g2.size[0])
    dist[0] = d
    pos[0] = p
    frame[0] = npMakeFrame(n)
    return 1
  if ty1 == 2 and ty2 == 3:  # sphere, capsule
    let axis = [g2.rot[2], g2.rot[5], g2.rot[8]]
    let (d, p, n) = npSphereCapsule(g1.pos, g1.size[0], g2.pos, axis, g2.size[0], g2.size[1])
    dist[0] = d
    pos[0] = p
    frame[0] = npMakeFrame(n)
    return 1
  if ty1 == 2 and ty2 == 5:  # sphere, cylinder
    let axis = [g2.rot[2], g2.rot[5], g2.rot[8]]
    let (d, p, n) = npSphereCylinder(g1.pos, g1.size[0], g2.pos, axis, g2.size[0], g2.size[1])
    dist[0] = d
    pos[0] = p
    frame[0] = npMakeFrame(n)
    return 1
  if ty1 == 3 and ty2 == 3:  # capsule, capsule
    let axis1 = [g1.rot[2], g1.rot[5], g1.rot[8]]
    let axis2 = [g2.rot[2], g2.rot[5], g2.rot[8]]
    let (d, p, n) = npCapsuleCapsule(g1.pos, axis1, g1.size[0], g1.size[1],
                                     g2.pos, axis2, g2.size[0], g2.size[1], margin)
    for i in 0 ..< 2:
      dist[i] = d[i]
      pos[i] = p[i]
      frame[i] = npMakeFrame(n[i])
    return 2
  0

const NpChunk = 16  # pairs per atomic claim

proc claimChunk(): int {.inline, gcsafe.} =
  pool.nextTask.fetchAdd(NpChunk, moRelaxed)

proc npPairWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr NpArgs](arg)
  let last = a.ncollision
  while true:
    let base = claimChunk()
    if base >= last:
      break
    let stop = min(last, base + NpChunk)
    for cid in base ..< stop:
      let geoms = [a.collisionPair[cid * 2], a.collisionPair[cid * 2 + 1]]
      let worldid = int(a.collisionWorldid[cid])
      let pairid = a.collisionPairid[cid * 2]

      var margin, gap: float32
      (margin, gap) = npContactMarginGap(a, geoms, pairid, worldid)
      var condim: int32
      var friction: array[5, float32]
      var solref: array[2, float32]
      var solreffriction: array[2, float32]
      var solimp: array[5, float32]
      var adhesion: float32
      npContactMaterial(a, geoms, pairid, worldid, condim, friction, solref, solreffriction, solimp, adhesion)

      let g1 = npReadGeom(a, geoms, worldid, 0, a.sizeLead)
      let g2 = npReadGeom(a, geoms, worldid, 1, a.sizeLead)
      let ty1 = a.geomType[int(geoms[0])]
      let ty2 = a.geomType[int(geoms[1])]

      var dist: array[NpKmax, float32]
      var pos: array[NpKmax, Vec3f]
      var frame: array[NpKmax, array[9, float32]]
      let count = npPairContacts(ty1, ty2, g1, g2, margin, dist, pos, frame)

      let pOff = cid * NpParamStride
      for k in 0 ..< 5:
        a.fbuf[pOff + k] = friction[k]
      a.fbuf[pOff + 5] = solref[0]
      a.fbuf[pOff + 6] = solref[1]
      a.fbuf[pOff + 7] = solreffriction[0]
      a.fbuf[pOff + 8] = solreffriction[1]
      for k in 0 ..< 5:
        a.fbuf[pOff + 9 + k] = solimp[k]
      a.fbuf[pOff + 14] = margin
      a.fbuf[pOff + 15] = gap
      a.fbuf[pOff + 16] = adhesion

      let cBase = a.ncollision * NpParamStride + cid * NpKmax * NpContactStride
      for i in 0 ..< count:
        let cOff = cBase + i * NpContactStride
        a.fbuf[cOff + 0] = dist[i]
        for k in 0 ..< 3:
          a.fbuf[cOff + 1 + k] = pos[i][k]
        for k in 0 ..< 9:
          a.fbuf[cOff + 4 + k] = frame[i][k]
        a.fbuf[cOff + 13] = float32(i)

      # apply write_contact's filters here so the append can run in parallel:
      # only contacts that would be appended are kept
      let pairid1 = a.collisionPairid[cid * 2 + 1]
      var written = 0
      for i in 0 ..< count:
        let dist0 = a.fbuf[cBase + i * NpContactStride]
        let detected = dist0 < margin + gap
        if (pairid == -2 or not detected) and pairid1 == -1:
          continue
        if written != i:
          let dst = cBase + written * NpContactStride
          let src = cBase + i * NpContactStride
          for k in 0 ..< NpContactStride:
            a.fbuf[dst + k] = a.fbuf[src + k]
        inc written

      let iOff = cid * NpIntStride
      a.ibuf[iOff + 0] = int32(written)
      a.ibuf[iOff + 1] = condim
      a.ibuf[iOff + 2] = pairid
      a.ibuf[iOff + 3] = pairid1
      a.ibuf[iOff + 4] = int32(worldid)
      a.ibuf[iOff + 5] = geoms[0]
      a.ibuf[iOff + 6] = geoms[1]

proc npScanContacts(a: ptr NpArgs) {.nimcall, gcsafe.} =
  # exclusive scan over the per-pair append counts: contact slots follow the
  # serial warp lane order, so the downstream efcid assignment is unchanged
  var run = int(a.nacon[0])
  for c in 0 ..< a.ncollision:
    let iOff = c * NpIntStride
    a.ibuf[iOff + 7] = int32(run)
    run += int(a.ibuf[iOff + 0])
  a.nacon[0] = int32(run)

proc npWriteWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr NpArgs](arg)
  let last = a.ncollision
  while true:
    let base = claimChunk()
    if base >= last:
      break
    let stop = min(last, base + NpChunk)
    for c in base ..< stop:
      let iOff = c * NpIntStride
      let count = int(a.ibuf[iOff + 0])
      if count == 0:
        continue
      let start = int(a.ibuf[iOff + 7])
      let condimIn = a.ibuf[iOff + 1]
      let pairid0 = a.ibuf[iOff + 2]
      let pairid1 = a.ibuf[iOff + 3]
      let worldid = int(a.ibuf[iOff + 4])
      let geom1 = a.ibuf[iOff + 5]
      let geom2 = a.ibuf[iOff + 6]
      let pOff = c * NpParamStride
      let margin = a.fbuf[pOff + 14]
      let gap = a.fbuf[pOff + 15]
      let adhesion = a.fbuf[pOff + 16]
      let cBase = a.ncollision * NpParamStride + c * NpKmax * NpContactStride
      for i in 0 ..< count:
        let slot = start + i
        if slot >= a.naconmax:
          break
        let cOff = cBase + i * NpContactStride
        let dist = a.fbuf[cOff + 0]
        let condim = if (adhesion != 0.0'f32) and (dist >= margin): 1'i32 else: condimIn
        var contactType = 0'i32
        if pairid0 >= -1 and dist < margin + gap:
          contactType = contactType or CtConstraint
        if pairid1 >= 0:
          contactType = contactType or CtSensor
        a.contactDist[slot] = dist
        for k in 0 ..< 3:
          a.contactPos[slot * 3 + k] = a.fbuf[cOff + 1 + k]
        for k in 0 ..< 9:
          a.contactFrame[slot * 9 + k] = a.fbuf[cOff + 4 + k]
        a.contactIncludemargin[slot] = margin
        for k in 0 ..< 5:
          a.contactFriction[slot * 5 + k] = a.fbuf[pOff + k]
        for k in 0 ..< 2:
          a.contactSolref[slot * 2 + k] = a.fbuf[pOff + 5 + k]
          a.contactSolreffriction[slot * 2 + k] = a.fbuf[pOff + 7 + k]
        for k in 0 ..< 5:
          a.contactSolimp[slot * 5 + k] = a.fbuf[pOff + 9 + k]
        a.contactDim[slot] = condim
        a.contactGeom[slot * 2] = geom1
        a.contactGeom[slot * 2 + 1] = geom2
        a.contactWorldid[slot] = int32(worldid)
        a.contactType[slot] = contactType
        a.contactGeomCollisionId[slot] = int32(a.fbuf[cOff + 13])
        a.contactAdhesion[slot] = adhesion
        for k in 0 ..< a.njmax:
          a.contactEfcAddress[slot * a.njmax + k] = -1

proc primitiveNarrowphaseDense*(
  nworld, ncollision, naconmax, njmax, ngeom, npair: int,
  marginLead, gapLead, adhesionLead, solmixLead, frictionLead, solrefLead, solimpLead, sizeLead: int,
  pmarginLead, pgapLead, pfrictionLead, psolrefLead, psolreffrictionLead, psolimpLead, padhesionLead: int,
  geomType, geomCondim, geomPriority, pairDim: uint64,
  geomSolmix, geomSolref, geomSolimp, geomFriction, geomMargin, geomGap, geomAdhesion, geomSize: uint64,
  pairSolref, pairSolreffriction, pairSolimp, pairMargin, pairGap, pairAdhesion, pairFriction: uint64,
  geomXpos, geomXmat: uint64,
  collisionPair, collisionPairid, collisionWorldid, ncollisionIn: uint64,
  contactDist, contactPos, contactFrame, contactIncludemargin, contactFriction: uint64,
  contactSolref, contactSolreffriction, contactSolimp, contactAdhesion: uint64,
  contactDim, contactGeom, contactEfcAddress, contactWorldid, contactType, contactGeomCollisionId: uint64,
  nacon: uint64,
): void {.exportpy: "primitive_narrowphase_dense".} =
  if ncollision <= 0:
    return
  # the broadphase stops recording pairs at naconmax (it keeps counting), and the
  # stock kernel only ever visits the first naconmax lanes: ignore the overflow tail
  let limit = min(ncollision, naconmax)
  if npFbuf.len < limit * NpParamStride + limit * NpKmax * NpContactStride:
    npFbuf.setLen(limit * (NpParamStride + NpKmax * NpContactStride))
  if npIbuf.len < limit * NpIntStride:
    npIbuf.setLen(limit * NpIntStride)
  var args = NpArgs(
    nworld: nworld, ncollision: limit, naconmax: naconmax, njmax: njmax,
    ngeom: ngeom, npair: npair,
    marginLead: marginLead, gapLead: gapLead, adhesionLead: adhesionLead, solmixLead: solmixLead,
    frictionLead: frictionLead, solrefLead: solrefLead, solimpLead: solimpLead, sizeLead: sizeLead,
    pmarginLead: pmarginLead, pgapLead: pgapLead, pfrictionLead: pfrictionLead,
    psolrefLead: psolrefLead, psolreffrictionLead: psolreffrictionLead, psolimpLead: psolimpLead,
    padhesionLead: padhesionLead,
    geomType: toPtr[int32](geomType), geomCondim: toPtr[int32](geomCondim),
    geomPriority: toPtr[int32](geomPriority), pairDim: toPtr[int32](pairDim),
    geomSolmix: toPtr[float32](geomSolmix), geomSolref: toPtr[float32](geomSolref),
    geomSolimp: toPtr[float32](geomSolimp), geomFriction: toPtr[float32](geomFriction),
    geomMargin: toPtr[float32](geomMargin), geomGap: toPtr[float32](geomGap),
    geomAdhesion: toPtr[float32](geomAdhesion), geomSize: toPtr[float32](geomSize),
    pairSolref: toPtr[float32](pairSolref), pairSolreffriction: toPtr[float32](pairSolreffriction),
    pairSolimp: toPtr[float32](pairSolimp), pairMargin: toPtr[float32](pairMargin),
    pairGap: toPtr[float32](pairGap), pairAdhesion: toPtr[float32](pairAdhesion),
    pairFriction: toPtr[float32](pairFriction),
    geomXpos: toPtr[float32](geomXpos), geomXmat: toPtr[float32](geomXmat),
    collisionPair: toPtr[int32](collisionPair), collisionPairid: toPtr[int32](collisionPairid),
    collisionWorldid: toPtr[int32](collisionWorldid), ncollisionPtr: toPtr[int32](ncollisionIn),
    contactDist: toPtr[float32](contactDist), contactPos: toPtr[float32](contactPos),
    contactFrame: toPtr[float32](contactFrame), contactIncludemargin: toPtr[float32](contactIncludemargin),
    contactFriction: toPtr[float32](contactFriction), contactSolref: toPtr[float32](contactSolref),
    contactSolreffriction: toPtr[float32](contactSolreffriction),
    contactSolimp: toPtr[float32](contactSolimp), contactAdhesion: toPtr[float32](contactAdhesion),
    contactDim: toPtr[int32](contactDim), contactGeom: toPtr[int32](contactGeom),
    contactEfcAddress: toPtr[int32](contactEfcAddress), contactWorldid: toPtr[int32](contactWorldid),
    contactType: toPtr[int32](contactType), contactGeomCollisionId: toPtr[int32](contactGeomCollisionId),
    nacon: toPtr[int32](nacon),
    fbuf: cast[ptr UncheckedArray[float32]](addr npFbuf[0]),
    ibuf: cast[ptr UncheckedArray[int32]](addr npIbuf[0]),
  )
  runJob(npPairWorker, addr args, limit)
  npScanContacts(addr args)
  runJob(npWriteWorker, addr args, limit)


# ------------------------------------------------------------------------------
# Recursive Newton-Euler (mirror of smooth.rne): bias forces and internal body
# forces.  Warp runs the five stages as separate single-lane kernels over
# (nworld, *) grids; here one worker walks a whole world, and the branch /
# body-tree order is the serial kernel order, so results stay bit-exact.

type
  RneArgs = object
    nworld, nbody, nbranch, nv, nlevel, gravityWorlds: int
    qvelStride, qaccStride, cdofStride, cdofDotStride, qfrcBiasStride, caccStride: int
    gravityEnabled: bool
    bodyParentid, bodyDofnum, bodyDofadr, bodyBranches, bodyBranchStart, dofBodyid: ptr UncheckedArray[int32]
    bodyTree, treeOffsets: ptr UncheckedArray[int32]
    gravity, qvel, qacc, cdof, cdofDot, cinert, cvel, cacc, cfrcInt, qfrcBias: ptr UncheckedArray[float32]

func inertVecArr(c: ptr UncheckedArray[float32], co: int, v: array[6, float32]): array[6, float32] {.inline.} =
  # mju_mulInertVec: 6D vector times 6D inertia
  let i0 = c[co]
  let i1 = c[co + 1]
  let i2 = c[co + 2]
  let i3 = c[co + 3]
  let i4 = c[co + 4]
  let i5 = c[co + 5]
  let i6 = c[co + 6]
  let i7 = c[co + 7]
  let i8 = c[co + 8]
  let i9 = c[co + 9]
  [i0 * v[0] + i3 * v[1] + i4 * v[2] - i8 * v[4] + i7 * v[5],
   i3 * v[0] + i1 * v[1] + i5 * v[2] + i8 * v[3] - i6 * v[5],
   i4 * v[0] + i5 * v[1] + i2 * v[2] - i7 * v[3] + i6 * v[4],
   i8 * v[1] - i7 * v[2] + i9 * v[3],
   i6 * v[2] - i8 * v[0] + i9 * v[4],
   i7 * v[0] - i6 * v[1] + i9 * v[5]]

func motionCrossForce(v: array[6, float32], f: array[6, float32]): array[6, float32] {.inline.} =
  # ang = cross(v0, f0) + cross(v1, f1); vel = cross(v0, f1)
  let ang0 = (v[1] * f[2] - v[2] * f[1]) + (v[4] * f[5] - v[5] * f[4])
  let ang1 = (v[2] * f[0] - v[0] * f[2]) + (v[5] * f[3] - v[3] * f[5])
  let ang2 = (v[0] * f[1] - v[1] * f[0]) + (v[3] * f[4] - v[4] * f[3])
  let vel0 = v[1] * f[5] - v[2] * f[4]
  let vel1 = v[2] * f[3] - v[0] * f[5]
  let vel2 = v[0] * f[4] - v[1] * f[3]
  [ang0, ang1, ang2, vel0, vel1, vel2]

proc rneWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr RneArgs](arg)
  let chunk = max(1, (a.nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = claimTask() * chunk
    if first >= a.nworld:
      break
    let last = min(a.nworld, first + chunk)
    for w in first ..< last:
      let caccOff = w * a.caccStride
      let cinOff = w * a.nbody * 10  # cinert is 10 wide per body
      let qvOff = w * a.qvelStride
      let qaOff = w * a.qaccStride
      let cdOff = w * a.cdofStride
      let cddOff = w * a.cdofDotStride

      # cacc[0] = spatial_vector(0, -gravity)
      for c in 0 ..< 6:
        a.cacc[caccOff + c] = 0.0'f32
      if a.gravityEnabled:
        let gw = w mod a.gravityWorlds
        for c in 0 ..< 3:
          a.cacc[caccOff + 3 + c] = -a.gravity[gw * 3 + c]

      # forward pass over branches
      for branch in 0 ..< a.nbranch:
        let start = int(a.bodyBranchStart[branch])
        let stop = int(a.bodyBranchStart[branch + 1])
        if start >= stop:
          continue
        let body0 = int(a.bodyBranches[start])
        let pid = int(a.bodyParentid[body0])
        var local: array[6, float32]
        for c in 0 ..< 6:
          local[c] = a.cacc[caccOff + pid * 6 + c]
        for i in start ..< stop:
          let bodyid = int(a.bodyBranches[i])
          let dofnum = int(a.bodyDofnum[bodyid])
          let dofadr = int(a.bodyDofadr[bodyid])
          for j in 0 ..< dofnum:
            let k = 6 * (dofadr + j)
            for c in 0 ..< 6:
              local[c] += a.cdofDot[cddOff + k + c] * a.qvel[qvOff + dofadr + j]
          for c in 0 ..< 6:
            a.cacc[caccOff + bodyid * 6 + c] = local[c]

      # cfrc: body 0 is zero, the rest from cinert, cvel and cacc
      for c in 0 ..< 6:
        a.cfrcInt[caccOff + c] = 0.0'f32
      for bodyid in 1 ..< a.nbody:
        let bo = caccOff + bodyid * 6
        let io = cinOff + bodyid * 10
        var cacc, cvel: array[6, float32]
        for c in 0 ..< 6:
          cacc[c] = a.cacc[bo + c]
          cvel[c] = a.cvel[bo + c]
        let frc = inertVecArr(a.cinert, io, cacc)
        let tmp = inertVecArr(a.cinert, io, cvel)
        let mcf = motionCrossForce(cvel, tmp)
        for c in 0 ..< 6:
          a.cfrcInt[bo + c] = frc[c] + mcf[c]

      # backward pass: level order matches reversed(m.body_tree), node order is
      # the kernel order, so parents accumulate children in the serial order
      for level in countdown(a.nlevel - 1, 0):
        for node in int(a.treeOffsets[level]) ..< int(a.treeOffsets[level + 1]):
          let bodyid = int(a.bodyTree[node])
          if bodyid == 0:
            continue
          let pid = int(a.bodyParentid[bodyid])
          for c in 0 ..< 6:
            a.cfrcInt[caccOff + pid * 6 + c] += a.cfrcInt[caccOff + bodyid * 6 + c]

      # qfrc_bias = cdof . cfrc_int
      for dof in 0 ..< a.nv:
        let bodyid = int(a.dofBodyid[dof])
        let cdofOff = cdOff + dof * 6
        let cfOff = caccOff + bodyid * 6
        var acc = 0.0'f32
        for c in 0 ..< 6:
          acc += a.cdof[cdofOff + c] * a.cfrcInt[cfOff + c]
        a.qfrcBias[w * a.qfrcBiasStride + dof] = acc

proc rneDense*(
  nworld, nbody, nbranch, nv, nlevel, gravityWorlds: int,
  qvelStride, qaccStride, cdofStride, cdofDotStride, qfrcBiasStride, caccStride: int,
  gravityEnabled: int,
  bodyParentid, bodyDofnum, bodyDofadr, bodyBranches, bodyBranchStart, dofBodyid: uint64,
  bodyTree, treeOffsets: uint64,
  gravity, qvel, qacc, cdof, cdofDot, cinert, cvel, cacc, cfrcInt, qfrcBias: uint64,
): void {.exportpy: "rne_dense".} =
  if nworld <= 0:
    return
  var args = RneArgs(
    nworld: nworld, nbody: nbody, nbranch: nbranch, nv: nv, nlevel: nlevel,
    gravityWorlds: gravityWorlds,
    qvelStride: qvelStride, qaccStride: qaccStride, cdofStride: cdofStride,
    cdofDotStride: cdofDotStride, qfrcBiasStride: qfrcBiasStride, caccStride: caccStride,
    gravityEnabled: gravityEnabled != 0,
    bodyParentid: toPtr[int32](bodyParentid), bodyDofnum: toPtr[int32](bodyDofnum),
    bodyDofadr: toPtr[int32](bodyDofadr), bodyBranches: toPtr[int32](bodyBranches),
    bodyBranchStart: toPtr[int32](bodyBranchStart), dofBodyid: toPtr[int32](dofBodyid),
    bodyTree: toPtr[int32](bodyTree), treeOffsets: toPtr[int32](treeOffsets),
    gravity: toPtr[float32](gravity), qvel: toPtr[float32](qvel), qacc: toPtr[float32](qacc),
    cdof: toPtr[float32](cdof), cdofDot: toPtr[float32](cdofDot),
    cinert: toPtr[float32](cinert), cvel: toPtr[float32](cvel), cacc: toPtr[float32](cacc),
    cfrcInt: toPtr[float32](cfrcInt), qfrcBias: toPtr[float32](qfrcBias),
  )
  runJob(rneWorker, addr args, nworld)


# ==============================================================================
# Bit-exact sparse-Jacobian Newton solver (mirror of solver._solve for is_sparse=True).
# ==============================================================================

type
  NewtonSparseExactArgs = object
    nworld, nv, nvPad, njmax, nC, jNnz, optIterations, lsIterations: int
    groupsPerWorld, slotsPerWorld: int
    nTol, nLsTol, nMeaninertia: int
    qfrcSmoothStride, qaccSmoothStride, qaccWarmstartStride, qaccStride, qfrcConstraintStride, maStride: int
    warmstart: bool
    optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32]
    mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr: ptr UncheckedArray[int32]
    ne, nf, nefc, solverNiter, overflow: ptr UncheckedArray[int32]
    jtdajAdr, jtdajNrow, jtdajNblock, jRowadr, jRownnz, jColind: ptr UncheckedArray[int32]
    M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint: ptr UncheckedArray[float32]
    efcJ, efcD, efcAref, efcFrictionloss, efcForce, efcMa: ptr UncheckedArray[float32]
    efcState: ptr UncheckedArray[int32]

proc newtonSolveSparseWorld(
  w, nv, nvPad, njmax, nC, jNnz, optIterations, lsIterations: int,
  groupsPerWorld, slotsPerWorld: int,
  nTol, nLsTol, nMeaninertia: int,
  qfrcSmoothStride, qaccSmoothStride, qaccWarmstartStride, qaccStride, qfrcConstraintStride, maStride: int,
  warmstart: bool,
  optTolerance, optLsTolerance, statMeaninertia: ptr UncheckedArray[float32],
  mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr: ptr UncheckedArray[int32],
  neArr, nfArr, nefcArr, solverNiterOut, overflow: ptr UncheckedArray[int32],
  jtdajAdr, jtdajNrow, jtdajNblock, jRowadr, jRownnz, jColind: ptr UncheckedArray[int32],
  M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint: ptr UncheckedArray[float32],
  efcJ, efcD, efcAref, efcFrictionloss, efcForce, efcMa: ptr UncheckedArray[float32],
  efcState: ptr UncheckedArray[int32],
  hLocal, factorPtr, jarefL, jvL, searchL, mvL, gradL: ptr UncheckedArray[float32],
  quadChangedL: ptr UncheckedArray[int32],
) {.inline.} =
  let ne = int(neArr[w])
  let nf = int(nfArr[w])
  let nefc = min(njmax, int(nefcArr[w]))
  let nenf = min(ne + nf, nefc)
  let qaOff = w * qaccStride
  let qasOff = w * qaccSmoothStride
  let qawOff = w * qaccWarmstartStride
  let qsOff = w * qfrcSmoothStride
  let qcOff = w * qfrcConstraintStride
  let maOff = w * maStride
  let mOff = w * nC
  let efcOff = w * njmax
  let jW = w * jNnz

  if warmstart and int(nefcArr[w]) > 0:
    copyMem(addr qacc[qaOff], addr qaccWarmstart[qawOff], nv * sizeof(float32))
  else:
    copyMem(addr qacc[qaOff], addr qaccSmooth[qasOff], nv * sizeof(float32))

  var solverNiter = 0'i32
  var searchUnchanged = false
  var lsExhausted = false

  # Jaref = J @ qacc - aref (exact sparse row order)
  for efcid in 0 ..< nefc:
    let radr = int(jRowadr[efcOff + efcid])
    let rnnz = int(jRownnz[efcOff + efcid])
    var jr = 0.0'f32
    for k in 0 ..< rnnz:
      let sid = jW + radr + k
      jr += efcJ[sid] * qacc[qaOff + int(jColind[sid])]
    jarefL[efcid] = jr - efcAref[efcOff + efcid]

  # Ma = M @ qacc
  for i in 0 ..< nv:
    var acc = 0.0'f32
    let rStart = int(mMulmRowadr[i])
    let rEnd = int(mMulmRowadr[i + 1])
    for k in rStart ..< rEnd:
      acc += M[mOff + int(mMulmMadr[k])] * qacc[qaOff + int(mMulmCol[k])]
    efcMa[maOff + i] = acc

  # Initial constraint evaluation & qfrc_constraint = J^T @ force
  zeroMem(addr qfrcConstraint[qcOff], nv * sizeof(float32))
  for efcid in 0 ..< nefc:
    let d = efcD[efcOff + efcid]
    let f = if efcid >= ne and efcid < nenf: efcFrictionloss[efcOff + efcid] else: 0.0'f32
    let (force, state) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], d, f)
    efcForce[efcOff + efcid] = force
    efcState[efcOff + efcid] = state
    if force != 0.0'f32:
      let radr = int(jRowadr[efcOff + efcid])
      let rnnz = int(jRownnz[efcOff + efcid])
      for k in 0 ..< rnnz:
        let sid = jW + radr + k
        qfrcConstraint[qcOff + int(jColind[sid])] += efcJ[sid] * force

  var gDot = 0.0'f32
  for i in 0 ..< nv:
    let g = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - qfrcConstraint[qcOff + i]
    gradL[i] = g
    gDot += g * g
  var gradScale = 1.0'f32

  # Initial H = M + J^T D_quad J matching _JTDACJ_sparse group order
  zeroMem(hLocal, nv * nvPad * sizeof(float32))
  for e in 0 ..< nC:
    let mVal = M[mOff + e]
    if mVal != 0.0'f32:
      hLocal[int(mColind[e]) * nvPad + int(mHinitI[e])] = mVal

  let count = int(jtdajNblock[w])
  let gpw = max(1, min(groupsPerWorld, count))
  for slot in 0 ..< gpw:
    var groupid = slot
    while groupid < count:
      let headRow = int(jtdajAdr[efcOff + groupid])
      let blockRows = int(jtdajNrow[efcOff + groupid])
      let headAdr = int(jRowadr[efcOff + headRow])
      let support = int(jRownnz[efcOff + headRow])
      var anyQuad = false
      for m in 0 ..< blockRows:
        if efcState[efcOff + headRow + m] == Quadratic:
          anyQuad = true
          break
      if anyQuad and support > 0:
        for bc in 0 ..< support:
          let dofCol = int(jColind[jW + headAdr + bc])
          for br in 0 .. bc:
            let dofRow = int(jColind[jW + headAdr + br])
            var hval = 0.0'f32
            for m in 0 ..< blockRows:
              let mRow = headRow + m
              if efcState[efcOff + mRow] == Quadratic:
                let mAdr = jW + int(jRowadr[efcOff + mRow])
                hval += efcJ[mAdr + br] * efcD[efcOff + mRow] * efcJ[mAdr + bc]
            if hval != 0.0'f32:
              let r = min(dofRow, dofCol)
              let c = max(dofRow, dofCol)
              hLocal[r * nvPad + c] += hval
      groupid += groupsPerWorld

  var rowEndEnv {.noinit.}: array[512, int32]
  let rowEndPtr = cast[ptr UncheckedArray[int32]](addr rowEndEnv[0])
  for i in 0 ..< nv:
    let rowOff = i * nvPad + i
    copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
  choleskyFactorizeEnv(factorPtr, nv, nvPad, rowEndPtr)

  for i in 0 ..< nv:
    searchL[i] = gradL[i]
  choleskySolveEnv(factorPtr, nv, nvPad, searchL, rowEndPtr)

  var searchDot = 0.0'f32
  var newtonDecrement = 0.0'f32
  for i in 0 ..< nv:
    let xi = searchL[i]
    searchDot += xi * xi
    newtonDecrement += gradL[i] * xi
    searchL[i] = -xi

  let tolerance = optTolerance[w mod nTol]
  let meaninertia = statMeaninertia[w mod nMeaninertia]
  let invScale = 1.0'f32 / (meaninertia * float32(nv))

  for iter in 0 ..< optIterations:
    if not searchUnchanged:
      for i in 0 ..< nv:
        var acc = 0.0'f32
        let rStart = int(mMulmRowadr[i])
        let rEnd = int(mMulmRowadr[i + 1])
        for k in rStart ..< rEnd:
          acc += M[mOff + int(mMulmMadr[k])] * searchL[int(mMulmCol[k])]
        mvL[i] = acc
      for efcid in 0 ..< nefc:
        let radr = int(jRowadr[efcOff + efcid])
        let rnnz = int(jRownnz[efcOff + efcid])
        var jvVal = 0.0'f32
        for k in 0 ..< rnnz:
          let sid = jW + radr + k
          jvVal += efcJ[sid] * searchL[int(jColind[sid])]
        jvL[efcid] = jvVal

    var improvement = 0.0'f32
    var alphaVal = 0.0'f32
    linesearchPyramidalLocal(
      w, ne, nf, nefc, nv, lsIterations,
      nTol, nLsTol, nMeaninertia, qfrcSmoothStride, qaccStride, maStride,
      true, true,
      optTolerance, optLsTolerance, statMeaninertia,
      qfrcSmooth, efcD, efcFrictionloss, efcOff,
      jarefL, searchL, mvL, jvL, searchDot,
      qacc, efcMa, overflow,
      improvement, alphaVal, lsExhausted,
    )

    var quadChanged = 0
    var stateChanged = if lsExhausted: 1'i32 else: 0'i32
    for efcid in 0 ..< nefc:
      let oldState = efcState[efcOff + efcid]
      let d = efcD[efcOff + efcid]
      let f = if efcid >= ne and efcid < nenf: efcFrictionloss[efcOff + efcid] else: 0.0'f32
      let (force, newState) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], d, f)
      efcForce[efcOff + efcid] = force
      efcState[efcOff + efcid] = newState
      if (oldState == Quadratic) != (newState == Quadratic):
        quadChangedL[quadChanged] = int32(efcid)
        inc quadChanged
      if oldState != newState:
        inc stateChanged

    if stateChanged == 0:
      searchUnchanged = true
      let sigma = gradScale
      let newSigma = sigma - alphaVal
      let ratio = if sigma != 0.0'f32: newSigma / sigma else: 0.0'f32
      let ratioSq = ratio * ratio
      gDot *= ratioSq
      newtonDecrement *= ratioSq
      gradScale = newSigma
    else:
      searchUnchanged = false
      gradScale = 1.0'f32
      zeroMem(addr qfrcConstraint[qcOff], nv * sizeof(float32))
      for efcid in 0 ..< nefc:
        let force = efcForce[efcOff + efcid]
        if force != 0.0'f32:
          let radr = int(jRowadr[efcOff + efcid])
          let rnnz = int(jRownnz[efcOff + efcid])
          for k in 0 ..< rnnz:
            let sid = jW + radr + k
            qfrcConstraint[qcOff + int(jColind[sid])] += efcJ[sid] * force

      var gDotIter = 0.0'f32
      for i in 0 ..< nv:
        let g = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - qfrcConstraint[qcOff + i]
        gradL[i] = g
        gDotIter += g * g
      gDot = gDotIter

      let earlyImpr = improvement * invScale
      let earlyGrad = sqrt(gDot) * invScale
      let earlyDone =
        (alphaVal == 0.0'f32) or
        (earlyImpr > 0.0'f32 and earlyImpr < tolerance) or
        (earlyGrad < tolerance)
      if earlyDone or int(solverNiter) + 1 == optIterations:
        solverNiter += 1
        if not earlyDone:
          overflow[w] = overflow[w] or OverflowIterations
        break

      if quadChanged > 0:
        let spw = max(1, min(slotsPerWorld, quadChanged))
        for slot in 0 ..< spw:
          var cIdx = slot
          while cIdx < quadChanged:
            let efcid = int(quadChangedL[cIdx])
            let d = efcD[efcOff + efcid]
            let sign = if efcState[efcOff + efcid] == Quadratic: d else: -d
            let radr = jW + int(jRowadr[efcOff + efcid])
            let rnnz = int(jRownnz[efcOff + efcid])
            for ii in 0 ..< rnnz:
              let ji = efcJ[radr + ii]
              let ci = int(jColind[radr + ii])
              for jj in 0 .. ii:
                let h = sign * ji * efcJ[radr + jj]
                if h != 0.0'f32:
                  let cj = int(jColind[radr + jj])
                  hLocal[min(ci, cj) * nvPad + max(ci, cj)] += h
            cIdx += slotsPerWorld
        for i in 0 ..< nv:
          let rowOff = i * nvPad + i
          copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
        choleskyFactorizeEnv(factorPtr, nv, nvPad, rowEndPtr)

      for i in 0 ..< nv:
        searchL[i] = gradL[i]
      choleskySolveEnv(factorPtr, nv, nvPad, searchL, rowEndPtr)

      var sdIter = 0.0'f32
      var ndIter = 0.0'f32
      for i in 0 ..< nv:
        let xi = searchL[i]
        sdIter += xi * xi
        ndIter += gradL[i] * xi
        searchL[i] = -xi
      searchDot = sdIter
      newtonDecrement = ndIter

    solverNiter += 1
    let impr = improvement * invScale
    let gradNorm = sqrt(gDot) * invScale
    let modelImpr = 0.5'f32 * newtonDecrement * invScale
    let isDone =
      (alphaVal == 0.0'f32) or
      (impr > 0.0'f32 and impr < tolerance) or
      (gradNorm < tolerance) or
      (modelImpr < tolerance)
    if isDone or int(solverNiter) == optIterations:
      if not isDone and int(solverNiter) == optIterations:
        overflow[w] = overflow[w] or OverflowIterations
      break

  solverNiterOut[w] = solverNiter
  for i in 0 ..< nv:
    qfrcConstraint[qcOff + i] = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - gradScale * gradL[i]

proc newtonSparseExactWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let a = cast[ptr NewtonSparseExactArgs](arg)
  let nv = a.nv
  let nvPad = a.nvPad
  let njmax = a.njmax
  let hScratch = scratchNoZero(hCopyBuf, 2 * nv * nvPad)
  let hLocal = hScratch
  let factorPtr = at(hScratch, nv * nvPad)
  let fltLocal = scratchNoZero(solverFltBuf, 2 * njmax + 3 * nv)
  let jarefL = fltLocal
  let jvL = at(fltLocal, njmax)
  let searchL = at(fltLocal, 2 * njmax)
  let mvL = at(fltLocal, 2 * njmax + nv)
  let gradL = at(fltLocal, 2 * njmax + 2 * nv)
  let quadChangedL = scratchIntNoZero(solverIntBuf, njmax)

  while true:
    let w = claimTask()
    if w >= a.nworld:
      break
    newtonSolveSparseWorld(
      w, nv, nvPad, njmax, a.nC, a.jNnz, a.optIterations, a.lsIterations,
      a.groupsPerWorld, a.slotsPerWorld,
      a.nTol, a.nLsTol, a.nMeaninertia,
      a.qfrcSmoothStride, a.qaccSmoothStride, a.qaccWarmstartStride,
      a.qaccStride, a.qfrcConstraintStride, a.maStride,
      a.warmstart,
      a.optTolerance, a.optLsTolerance, a.statMeaninertia,
      a.mColind, a.mHinitI, a.mMulmRowadr, a.mMulmCol, a.mMulmMadr,
      a.ne, a.nf, a.nefc, a.solverNiter, a.overflow,
      a.jtdajAdr, a.jtdajNrow, a.jtdajNblock, a.jRowadr, a.jRownnz, a.jColind,
      a.M, a.qfrcSmooth, a.qaccSmooth, a.qaccWarmstart, a.qacc, a.qfrcConstraint,
      a.efcJ, a.efcD, a.efcAref, a.efcFrictionloss, a.efcForce, a.efcMa,
      a.efcState,
      hLocal, factorPtr, jarefL, jvL, searchL, mvL, gradL, quadChangedL,
    )

proc newtonSolveSparseExact*(
  nworld, nv, nvPad, njmax, nC, jNnz, optIterations, lsIterations, warmstart: int,
  groupsPerWorld, slotsPerWorld: int,
  nTol, nLsTol, nMeaninertia: int,
  qfrcSmoothStride, qaccSmoothStride, qaccWarmstartStride, qaccStride, qfrcConstraintStride, maStride: int,
  optTolerance, optLsTolerance, statMeaninertia: uint64,
  mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr: uint64,
  ne, nf, nefc, solverNiter, overflow: uint64,
  jtdajAdr, jtdajNrow, jtdajNblock, jRowadr, jRownnz, jColind: uint64,
  M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint: uint64,
  efcJ, efcD, efcAref, efcFrictionloss, efcForce, efcMa, efcState: uint64,
): void {.exportpy: "newton_solve_sparse_exact".} =
  var args = NewtonSparseExactArgs(
    nworld: nworld, nv: nv, nvPad: nvPad, njmax: njmax, nC: nC, jNnz: jNnz,
    optIterations: optIterations, lsIterations: lsIterations,
    groupsPerWorld: groupsPerWorld, slotsPerWorld: slotsPerWorld,
    nTol: nTol, nLsTol: nLsTol, nMeaninertia: nMeaninertia,
    qfrcSmoothStride: qfrcSmoothStride, qaccSmoothStride: qaccSmoothStride,
    qaccWarmstartStride: qaccWarmstartStride, qaccStride: qaccStride,
    qfrcConstraintStride: qfrcConstraintStride, maStride: maStride,
    warmstart: warmstart != 0,
    optTolerance: toPtr[float32](optTolerance), optLsTolerance: toPtr[float32](optLsTolerance),
    statMeaninertia: toPtr[float32](statMeaninertia),
    mColind: toPtr[int32](mColind), mHinitI: toPtr[int32](mHinitI),
    mMulmRowadr: toPtr[int32](mMulmRowadr), mMulmCol: toPtr[int32](mMulmCol),
    mMulmMadr: toPtr[int32](mMulmMadr),
    ne: toPtr[int32](ne), nf: toPtr[int32](nf), nefc: toPtr[int32](nefc),
    solverNiter: toPtr[int32](solverNiter), overflow: toPtr[int32](overflow),
    jtdajAdr: toPtr[int32](jtdajAdr), jtdajNrow: toPtr[int32](jtdajNrow),
    jtdajNblock: toPtr[int32](jtdajNblock),
    jRowadr: toPtr[int32](jRowadr), jRownnz: toPtr[int32](jRownnz),
    jColind: toPtr[int32](jColind),
    M: toPtr[float32](M), qfrcSmooth: toPtr[float32](qfrcSmooth),
    qaccSmooth: toPtr[float32](qaccSmooth), qaccWarmstart: toPtr[float32](qaccWarmstart),
    qacc: toPtr[float32](qacc), qfrcConstraint: toPtr[float32](qfrcConstraint),
    efcJ: toPtr[float32](efcJ), efcD: toPtr[float32](efcD), efcAref: toPtr[float32](efcAref),
    efcFrictionloss: toPtr[float32](efcFrictionloss), efcForce: toPtr[float32](efcForce),
    efcMa: toPtr[float32](efcMa), efcState: toPtr[int32](efcState),
  )
  runJob(newtonSparseExactWorker, addr args, nworld)


# ==============================================================================
# Fused single-pass L1-resident Euler step (dense & sparse models).
# ==============================================================================

const
  ML_TIMESTEP = 0
  ML_GRAVITY = 1
  ML_TOLERANCE = 2
  ML_LS_TOLERANCE = 3
  ML_IMPRATIO = 4
  ML_MEANINERTIA = 5
  ML_QPOS0 = 6
  ML_BODY_POS = 7
  ML_BODY_QUAT = 8
  ML_BODY_IPOS = 9
  ML_BODY_IQUAT = 10
  ML_BODY_MASS = 11
  ML_BODY_INERTIA = 12
  ML_BODY_SUBTREEMASS = 13
  ML_BODY_INVWEIGHT0 = 14
  ML_BODY_GRAVCOMP = 15
  ML_JNT_POS = 16
  ML_JNT_AXIS = 17
  ML_JNT_STIFFNESS = 18
  ML_JNT_STIFFPOLY = 19
  ML_JNT_SOLREF = 20
  ML_JNT_SOLIMP = 21
  ML_JNT_RANGE = 22
  ML_JNT_MARGIN = 23
  ML_JNT_ACTFRCRANGE = 24
  ML_QPOS_SPRING = 25
  ML_DOF_ARMATURE = 26
  ML_DOF_DAMPING = 27
  ML_DOF_DAMPPOLY = 28
  ML_DOF_SOLREF = 29
  ML_DOF_SOLIMP = 30
  ML_DOF_FRICTIONLOSS = 31
  ML_DOF_INVWEIGHT0 = 32
  ML_GEOM_POS = 33
  ML_GEOM_QUAT = 34
  ML_GEOM_SIZE = 35
  ML_GEOM_AABB = 36
  ML_GEOM_RBOUND = 37
  ML_GEOM_MARGIN = 38
  ML_GEOM_GAP = 39
  ML_GEOM_SOLMIX = 40
  ML_GEOM_SOLREF = 41
  ML_GEOM_SOLIMP = 42
  ML_GEOM_FRICTION = 43
  ML_GEOM_ADHESION = 44
  ML_GEOM_DATAID = 45
  ML_SITE_POS = 46
  ML_SITE_QUAT = 47
  ML_CAM_POS = 48
  ML_CAM_QUAT = 49
  ML_CAM_POSCOM0 = 50
  ML_CAM_POS0 = 51
  ML_CAM_MAT0 = 52
  ML_LIGHT_POS = 53
  ML_LIGHT_DIR = 54
  ML_LIGHT_POSCOM0 = 55
  ML_LIGHT_POS0 = 56
  ML_LIGHT_DIR0 = 57
  ML_PAIR_SOLREF = 58
  ML_PAIR_SOLREFFRICTION = 59
  ML_PAIR_SOLIMP = 60
  ML_PAIR_MARGIN = 61
  ML_PAIR_GAP = 62
  ML_PAIR_ADHESION = 63
  ML_PAIR_FRICTION = 64
  ML_ACT_GEAR = 65
  ML_ACT_CTRLRANGE = 66
  ML_ACT_GAINPRM = 67
  ML_ACT_BIASPRM = 68
  ML_ACT_FORCERANGE = 69

  StepFlagSparse = 1'i64
  StepFlagCollision = 2'i64
  StepFlagCheckMesh = 4'i64
  StepFlagFrictionloss = 8'i64
  StepFlagGravcomp = 16'i64
  StepFlagFastBp = 32'i64
  StepFlagTreeSkip = 64'i64
  StepFlagModelWorldsOne = 128'i64

  DisableConstraint = 1'i64
  DisableFrictionloss = 4'i64
  DisableLimit = 8'i64
  DisableContact = 16'i64
  DisableSpring = 32'i64
  DisableDamper = 64'i64
  DisableGravity = 128'i64
  DisableClampctrl = 256'i64
  DisableWarmstart = 512'i64
  DisableActuation = 2048'i64
  DisableEulerdamp = 32768'i64
  EnableEnergy = 2'i64

  CamLightTrack = 1'i32
  CamLightTrackCom = 2'i32
  CamLightTargetBody = 3'i32
  CamLightTargetBodyCom = 4'i32

  ConstraintFrictionDof = 1'i32
  ConstraintLimitJoint = 3'i32
  QLdBlockCompact = -2'i32

  FusedConFltStride = 31  # dist 1, pos 3, frame 9, margin 1, gap 1, friction 5, solref 2, solreffriction 2, solimp 5, adhesion 1, origIdx 1
  FusedConIntStride = 5   # condim, geom1, geom2, contactType, efcBase

type
  StepEulerDesc = object
    nworld, nq, nv, nvPad, nu, nbody, njnt, ngeom, nsite, ncam, nlight: int64
    nbranch, nlevels, nmocap, nC, npair, nxnPairs: int64
    naconmax, njmax, njmaxNnz, nmaxdim, qldLen, nsensor: int64
    optIterations, lsIterations, disableflags, enableflags, bpFilter, flagsBits: int64
    nLimitSh, nMtiles, groupsPerWorld, slotsPerWorld, ntree: int64

    qposStride, qvelStride, qaccStride, qaccWarmstartStride, qaccSmoothStride: int64
    qfrcSmoothStride, qfrcConstraintStride, qfrcPassiveStride, qfrcSpringStride, qfrcDamperStride: int64
    qfrcGravcompStride, qfrcBiasStride, qfrcActuatorStride, qfrcAppliedStride, xfrcAppliedStride: int64
    ctrlWorlds, ctrlStride, maStride, isdofStride: int64

    mLayoutsPtr: uint64
    pairBoundSqPtr, pairPlaneMaxzPtr, pairSkipRunPtr, pairTree12Ptr, geomTreeidPtr: uint64
    bodyAncAdrPtr, bodyAncIdxPtr, tileMetaPtr, tileAdrsPtr, tileElemidsPtr, tileNzAdrPtr, tileNzPairPtr: uint64

    optTimestep, optGravity, optTolerance, optLsTolerance, optImpratioInvsqrt, statMeaninertia: uint64
    qpos0, bodyParentid, bodyMocapid, bodyJntnum, bodyJntadr, bodyDofnum, bodyDofadr: uint64
    bodyRootid, bodyWeldid, bodyPos, bodyQuat, bodyIpos, bodyIquat: uint64
    bodyMass, bodyInertia, bodySubtreemass, bodyInvweight0, bodyGravcomp, bodyIsdofancestor: uint64
    bodyBranches, bodyBranchStart, bodyTree, treeOffsets: uint64
    jntType, jntQposadr, jntDofadr, jntBodyid, jntPos, jntAxis: uint64
    jntStiffness, jntStiffnessPoly, jntSolref, jntSolimp, jntRange, jntMargin, jntLimitedShAdr: uint64
    jntActgravcomp, jntActfrclimited, jntActfrcrange, qposSpring: uint64
    dofBodyid, dofParentid, dofJntid, dofArmature, dofDamping, dofDampingPoly: uint64
    dofSolref, dofSolimp, dofFrictionloss, dofInvweight0: uint64
    geomType, geomBodyid, geomDataid, geomCondim, geomPriority: uint64
    geomPos, geomQuat, geomSize, geomAabb, geomRbound, geomMargin, geomGap: uint64
    geomSolmix, geomSolref, geomSolimp, geomFriction, geomAdhesion: uint64
    siteBodyid, sitePos, siteQuat: uint64
    camMode, camBodyid, camTargetbodyid, camPos, camQuat, camPoscom0, camPos0, camMat0: uint64
    lightMode, lightBodyid, lightTargetbodyid, lightPos, lightDir, lightPoscom0, lightPos0, lightDir0: uint64
    nxnPair, nxnPairid, pairDim, pairSolref, pairSolreffriction, pairSolimp: uint64
    pairMargin, pairGap, pairAdhesion, pairFriction: uint64
    actuatorTrnid, actuatorCtrladr, actuatorCtrllimited, actuatorForcelimited: uint64
    actuatorGaintype, actuatorBiastype, actuatorGear, actuatorCtrlrange: uint64
    actuatorGainprm, actuatorBiasprm, actuatorForcerange: uint64
    mRownnz, mRowadr, mColind, mHinitI, mMulmRowadr, mMulmCol, mMulmMadr, qldBlockAdr: uint64

    qpos, qvel, qacc, qaccWarmstart, qaccSmooth: uint64
    qfrcSmooth, qfrcConstraint, qfrcPassive, qfrcSpring, qfrcDamper: uint64
    qfrcGravcomp, qfrcBias, qfrcActuator, qfrcApplied, xfrcApplied, ctrl: uint64
    mocapPos, mocapQuat, xpos, xquat, xanchor, xaxis, xmat, xipos, ximat: uint64
    geomXpos, geomXmat, siteXpos, siteXmat, camXpos, camXmat, lightXpos, lightXdir: uint64
    subtreeCom, cinert, cdof, crb, M, qLD, qLDiagInv, cvel, cdofDot, cacc, cfrcInt: uint64
    actuatorLength, actuatorMoment, momentRownnz, momentRowadr, momentColind, actuatorVelocity, actuatorForce: uint64
    sensordata, energy, time, overflow, solverNiter: uint64
    ncollision, nacon: uint64
    contactDist, contactPos, contactFrame, contactIncludemargin, contactFriction: uint64
    contactSolref, contactSolreffriction, contactSolimp, contactAdhesion: uint64
    contactDim, contactGeom, contactEfcAddress, contactWorldid, contactType, contactGeomCollisionId: uint64
    ne, nf, nl, nefc: uint64
    efcType, efcId, efcPos, efcMargin, efcD, efcVel, efcAref, efcFrictionloss: uint64
    efcForce, efcMa, efcState, efcJ, efcJqvel, efcJRownnz, efcJRowadr, efcJColind: uint64
    efcJtdajAdr, efcJtdajNrow, efcJtdajNblock: uint64

  StepRunCtx = object
    d: ptr StepEulerDesc
    conCap: int
    arenaCap: int
    needBackup: bool
    fromConstraintOnly: bool
    firstOverflowWorld: int
    conFbuf: ptr UncheckedArray[float32]
    conIbuf: ptr UncheckedArray[int32]
    wNcoll, wNcon, wMaxCon, wConBase, wArenaOff: ptr UncheckedArray[int32]
    backupFlt: ptr UncheckedArray[float32]
    backupOvf: ptr UncheckedArray[int32]
    arenaUsed: Atomic[int]
    capExceeded: Atomic[int]

var
  stepConFbuf: seq[float32]
  stepConIbuf: seq[int32]
  stepWorldMeta: seq[int32]
  stepBackupFlt: seq[float32]
  stepBackupOvf: seq[int32]
  stepThreadFlt {.threadvar.}: seq[float32]
  stepThreadInt {.threadvar.}: seq[int32]

proc stepEulerDescSize*(): int {.exportpy: "step_euler_desc_size".} =
  sizeof(StepEulerDesc)

func mRow(d: ptr StepEulerDesc, slot, w: int): int {.inline.} =
  if (d.flagsBits and StepFlagModelWorldsOne) != 0:
    return 0
  let lay = toPtr[int32](d.mLayoutsPtr)
  let lead = int(lay[slot * 2])
  let stride = int(lay[slot * 2 + 1])
  (w mod lead) * stride

func mLead(d: ptr StepEulerDesc, slot: int): int {.inline.} =
  if (d.flagsBits and StepFlagModelWorldsOne) != 0:
    return 1
  int(toPtr[int32](d.mLayoutsPtr)[slot * 2])

func polyForceDeriv(linear, p0, p1, x: float32, flgOdd: bool): float32 {.inline.} =
  let xv = if flgOdd: abs(x) else: x
  var res = linear
  res += 2.0'f32 * p0 * xv
  res += 3.0'f32 * p1 * xv * xv
  res

proc stepFactorSolveTiles(
  d: ptr StepEulerDesc, w: int,
  mIn, yIn: ptr UncheckedArray[float32], yStride: int,
  lOut, dOut, xOut: ptr UncheckedArray[float32], lStride, dStride, xStride: int,
  bxScratch: ptr UncheckedArray[float32],
  rowEndOut: ptr UncheckedArray[int32],
  writeQld: bool = false,
): bool {.inline.} =
  ## Factors M_tiles and solves M x = y; returns true if bxScratch + rowEndOut hold a single full nv x nv factor.
  let nMtiles = int(d.nMtiles)
  if nMtiles == 0:
    return false
  let nC = int(d.nC)
  let mOff = w * nC
  let yOff = w * yStride
  let xOff = w * xStride
  let lOff = w * lStride
  let dOff = w * dStride
  let tileMeta = toPtr[int32](d.tileMetaPtr)
  let tileAdrs = toPtr[int32](d.tileAdrsPtr)
  let tileNzAdr = toPtr[int32](d.tileNzAdrPtr)
  let tileNzPair = toPtr[int32](d.tileNzPairPtr)
  let qldBlockAdr = toPtr[int32](d.qldBlockAdr)
  let mRowadr = toPtr[int32](d.mRowadr)
  var globalBlk = 0
  var singleFull = false

  for t in 0 ..< nMtiles:
    let size = int(tileMeta[t * 4 + 0])
    let nblks = int(tileMeta[t * 4 + 1])
    let adrBase = int(tileMeta[t * 4 + 2])
    let elemBase = int(tileMeta[t * 4 + 3])
    let area = size * size
    if elemBase >= 0:
      for blk in 0 ..< nblks:
        let start = int(tileAdrs[adrBase + blk])
        zeroMem(bxScratch, area * sizeof(float32))
        let nzStart = int(tileNzAdr[globalBlk])
        let nzEnd = int(tileNzAdr[globalBlk + 1])
        inc globalBlk
        for p in nzStart ..< nzEnd:
          let pos = int(tileNzPair[p * 2])
          let idx = int(tileNzPair[p * 2 + 1])
          bxScratch[pos] = mIn[mOff + idx]
        choleskyFactorizeEnv(bxScratch, size, size, rowEndOut)
        if writeQld:
          let fAdr = lOff + int(qldBlockAdr[start])
          copyMem(addr lOut[fAdr], addr bxScratch[0], area * sizeof(float32))
        let xw = at(xOut, xOff + start)
        for i in 0 ..< size:
          xw[i] = yIn[yOff + start + i]
        choleskySolveEnv(bxScratch, size, size, xw, rowEndOut)
        if nMtiles == 1 and nblks == 1 and size == int(d.nv) and start == 0:
          singleFull = true
    else:
      globalBlk += nblks
      for blk in 0 ..< nblks:
        let start = int(tileAdrs[adrBase + blk])
        let matAdr = mOff + int(mRowadr[start])
        let fAdr = int(qldBlockAdr[start])
        if fAdr == QLdBlockCompact:
          for i in 0 ..< size:
            let inv = 1.0'f32 / mIn[matAdr + i]
            dOut[dOff + start + i] = inv
            xOut[xOff + start + i] = inv * yIn[yOff + start + i]
        else:
          let lBase = lOff + fAdr
          for i in 0 ..< size:
            var diagVal = mIn[matAdr + (i * (i + 1)) div 2 + i]
            var rhsVal = yIn[yOff + start + i]
            for k in 0 ..< i:
              let fac = lOut[lBase + k * size + i]
              diagVal -= fac * fac
              rhsVal -= fac * xOut[xOff + start + k]
            let diagFac = sqrt(diagVal)
            lOut[lBase + i * size + i] = diagFac
            let diagInv = 1.0'f32 / diagFac
            xOut[xOff + start + i] = rhsVal * diagInv
            for j in (i + 1) ..< size:
              var val = mIn[matAdr + (j * (j + 1)) div 2 + i]
              for k in 0 ..< i:
                val -= lOut[lBase + k * size + i] * lOut[lBase + k * size + j]
              lOut[lBase + i * size + j] = val * diagInv
          for i in countdown(size - 1, 0):
            var val = xOut[xOff + start + i]
            for k in (i + 1) ..< size:
              val -= lOut[lBase + i * size + k] * xOut[xOff + start + k]
            xOut[xOff + start + i] = val / lOut[lBase + i * size + i]
  singleFull

proc stepCamlightWorld(d: ptr StepEulerDesc, w: int) {.inline.} =
  let ncam = int(d.ncam)
  let nlight = int(d.nlight)
  if ncam == 0 and nlight == 0:
    return
  let nbody = int(d.nbody)
  let xpos = toPtr[float32](d.xpos)
  let xquat = toPtr[float32](d.xquat)
  let subtreeCom = toPtr[float32](d.subtreeCom)

  if ncam > 0:
    let camMode = toPtr[int32](d.camMode)
    let camBodyid = toPtr[int32](d.camBodyid)
    let camTargetbodyid = toPtr[int32](d.camTargetbodyid)
    let camPos = toPtr[float32](d.camPos)
    let camQuat = toPtr[float32](d.camQuat)
    let camPoscom0 = toPtr[float32](d.camPoscom0)
    let camPos0 = toPtr[float32](d.camPos0)
    let camMat0 = toPtr[float32](d.camMat0)
    let camXpos = toPtr[float32](d.camXpos)
    let camXmat = toPtr[float32](d.camXmat)
    let cpRow = mRow(d, ML_CAM_POS, w)
    let cqRow = mRow(d, ML_CAM_QUAT, w)
    let cpcRow = mRow(d, ML_CAM_POSCOM0, w)
    let cp0Row = mRow(d, ML_CAM_POS0, w)
    let cm0Row = mRow(d, ML_CAM_MAT0, w)

    for c in 0 ..< ncam:
      let mode = camMode[c]
      let bid = int(camBodyid[c])
      let tid = int(camTargetbodyid[c])
      let isTarget = mode == CamLightTargetBody or mode == CamLightTargetBodyCom
      let invalidTarget = isTarget and tid < 0
      let cxo = (w * ncam + c) * 3
      let cmo = (w * ncam + c) * 9
      if invalidTarget or (mode != CamLightTrack and mode != CamLightTrackCom and not isTarget):
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let bq = kgQuat(xquat, (w * nbody + bid) * 4)
        let cp = vadd(bp, rotVecQuat(kgVec3(camPos, cpRow + c * 3), bq))
        let cm = quatToMat(mulQuat(bq, kgQuat(camQuat, cqRow + c * 4)))
        camXpos[cxo] = cp[0]; camXpos[cxo + 1] = cp[1]; camXpos[cxo + 2] = cp[2]
        for k in 0 ..< 9: camXmat[cmo + k] = cm[k]
      elif mode == CamLightTrack:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let cp0 = kgVec3(camPos0, cp0Row + c * 3)
        camXpos[cxo] = bp[0] + cp0[0]; camXpos[cxo + 1] = bp[1] + cp0[1]; camXpos[cxo + 2] = bp[2] + cp0[2]
        for k in 0 ..< 9: camXmat[cmo + k] = camMat0[cm0Row + c * 9 + k]
      elif mode == CamLightTrackCom:
        let sc = kgVec3(subtreeCom, (w * nbody + bid) * 3)
        let cpc = kgVec3(camPoscom0, cpcRow + c * 3)
        camXpos[cxo] = sc[0] + cpc[0]; camXpos[cxo + 1] = sc[1] + cpc[1]; camXpos[cxo + 2] = sc[2] + cpc[2]
        for k in 0 ..< 9: camXmat[cmo + k] = camMat0[cm0Row + c * 9 + k]
      else:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let bq = kgQuat(xquat, (w * nbody + bid) * 4)
        let cp = vadd(bp, rotVecQuat(kgVec3(camPos, cpRow + c * 3), bq))
        camXpos[cxo] = cp[0]; camXpos[cxo + 1] = cp[1]; camXpos[cxo + 2] = cp[2]
        let tpos =
          if mode == CamLightTargetBodyCom: kgVec3(subtreeCom, (w * nbody + tid) * 3)
          else: kgVec3(xpos, (w * nbody + tid) * 3)
        let mat3 = npNormalize(cp - tpos)
        let mat1 = npNormalize(npCross(Vec3f([0.0'f32, 0.0'f32, 1.0'f32]), mat3))
        let mat2 = npNormalize(npCross(mat3, mat1))
        camXmat[cmo + 0] = mat1[0]; camXmat[cmo + 1] = mat2[0]; camXmat[cmo + 2] = mat3[0]
        camXmat[cmo + 3] = mat1[1]; camXmat[cmo + 4] = mat2[1]; camXmat[cmo + 5] = mat3[1]
        camXmat[cmo + 6] = mat1[2]; camXmat[cmo + 7] = mat2[2]; camXmat[cmo + 8] = mat3[2]

  if nlight > 0:
    let lightMode = toPtr[int32](d.lightMode)
    let lightBodyid = toPtr[int32](d.lightBodyid)
    let lightTargetbodyid = toPtr[int32](d.lightTargetbodyid)
    let lightPos = toPtr[float32](d.lightPos)
    let lightDir = toPtr[float32](d.lightDir)
    let lightPoscom0 = toPtr[float32](d.lightPoscom0)
    let lightPos0 = toPtr[float32](d.lightPos0)
    let lightDir0 = toPtr[float32](d.lightDir0)
    let lightXpos = toPtr[float32](d.lightXpos)
    let lightXdir = toPtr[float32](d.lightXdir)
    let lpRow = mRow(d, ML_LIGHT_POS, w)
    let ldRow = mRow(d, ML_LIGHT_DIR, w)
    let lpcRow = mRow(d, ML_LIGHT_POSCOM0, w)
    let lp0Row = mRow(d, ML_LIGHT_POS0, w)
    let ld0Row = mRow(d, ML_LIGHT_DIR0, w)

    for l in 0 ..< nlight:
      let mode = lightMode[l]
      let bid = int(lightBodyid[l])
      let tid = int(lightTargetbodyid[l])
      let isTarget = mode == CamLightTargetBody or mode == CamLightTargetBodyCom
      let invalidTarget = isTarget and tid < 0
      let lxo = (w * nlight + l) * 3
      if invalidTarget:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let bq = kgQuat(xquat, (w * nbody + bid) * 4)
        let lp = vadd(bp, rotVecQuat(kgVec3(lightPos, lpRow + l * 3), bq))
        let ld = rotVecQuat(kgVec3(lightDir, ldRow + l * 3), bq)
        lightXpos[lxo] = lp[0]; lightXpos[lxo + 1] = lp[1]; lightXpos[lxo + 2] = lp[2]
        lightXdir[lxo] = ld[0]; lightXdir[lxo + 1] = ld[1]; lightXdir[lxo + 2] = ld[2]
        continue
      var ld: Vec3f
      if mode == CamLightTrack:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let lp0 = kgVec3(lightPos0, lp0Row + l * 3)
        lightXpos[lxo] = bp[0] + lp0[0]; lightXpos[lxo + 1] = bp[1] + lp0[1]; lightXpos[lxo + 2] = bp[2] + lp0[2]
        ld = kgVec3(lightDir0, ld0Row + l * 3)
      elif mode == CamLightTrackCom:
        let sc = kgVec3(subtreeCom, (w * nbody + bid) * 3)
        let lpc = kgVec3(lightPoscom0, lpcRow + l * 3)
        lightXpos[lxo] = sc[0] + lpc[0]; lightXpos[lxo + 1] = sc[1] + lpc[1]; lightXpos[lxo + 2] = sc[2] + lpc[2]
        ld = kgVec3(lightDir0, ld0Row + l * 3)
      elif isTarget:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let bq = kgQuat(xquat, (w * nbody + bid) * 4)
        let lp = vadd(bp, rotVecQuat(kgVec3(lightPos, lpRow + l * 3), bq))
        lightXpos[lxo] = lp[0]; lightXpos[lxo + 1] = lp[1]; lightXpos[lxo + 2] = lp[2]
        let tpos =
          if mode == CamLightTargetBodyCom: kgVec3(subtreeCom, (w * nbody + tid) * 3)
          else: kgVec3(xpos, (w * nbody + tid) * 3)
        ld = tpos - lp
      else:
        let bp = kgVec3(xpos, (w * nbody + bid) * 3)
        let bq = kgQuat(xquat, (w * nbody + bid) * 4)
        let lp = vadd(bp, rotVecQuat(kgVec3(lightPos, lpRow + l * 3), bq))
        lightXpos[lxo] = lp[0]; lightXpos[lxo + 1] = lp[1]; lightXpos[lxo + 2] = lp[2]
        ld = rotVecQuat(kgVec3(lightDir, ldRow + l * 3), bq)
      ld = npNormalize(ld)
      lightXdir[lxo] = ld[0]; lightXdir[lxo + 1] = ld[1]; lightXdir[lxo + 2] = ld[2]

proc stepWorldRun(
  rc: ptr StepRunCtx, w: int, maxCollAllowed: int,
  hLocal, factorPtr, jLocal, jarefL, jvL, searchL, mvL, gradL: ptr UncheckedArray[float32],
  bxL, mDampL, qldScratchL, diagScratchL, qaccEulL, projL, conFL: ptr UncheckedArray[float32],
  quadChangedL, rowNnzL, rowColsL, conIL: ptr UncheckedArray[int32],
  treeCenterL, treeRadL: ptr UncheckedArray[float32],
  treeOverlapL: ptr UncheckedArray[uint8],
  countOnly: bool = false,
) {.nimcall, gcsafe.} =
  let d = rc.d
  let nq = int(d.nq)
  let nv = int(d.nv)
  let nvPad = int(d.nvPad)
  let nu = int(d.nu)
  let nbody = int(d.nbody)
  let njnt = int(d.njnt)
  let ngeom = int(d.ngeom)
  let nsite = int(d.nsite)
  let nbranch = int(d.nbranch)
  let nlevels = int(d.nlevels)
  let nmocap = int(d.nmocap)
  let nC = int(d.nC)
  let npair = int(d.npair)
  let nxnPairs = int(d.nxnPairs)
  let njmax = int(d.njmax)
  let njmaxNnz = int(d.njmaxNnz)
  let qldLen = int(d.qldLen)
  let isSparse = (d.flagsBits and StepFlagSparse) != 0
  let disableflags = d.disableflags

  let qpos = toPtr[float32](d.qpos)
  let qvel = toPtr[float32](d.qvel)
  let qacc = toPtr[float32](d.qacc)
  let qaccWarmstart = toPtr[float32](d.qaccWarmstart)
  let qaccSmooth = toPtr[float32](d.qaccSmooth)
  let qfrcSmooth = toPtr[float32](d.qfrcSmooth)
  let qfrcConstraint = toPtr[float32](d.qfrcConstraint)
  let efcMa = toPtr[float32](d.efcMa)
  let M = toPtr[float32](d.M)
  let cdof = toPtr[float32](d.cdof)
  let subtreeCom = toPtr[float32](d.subtreeCom)
  let xipos = toPtr[float32](d.xipos)
  let geomXpos = toPtr[float32](d.geomXpos)
  let geomXmat = toPtr[float32](d.geomXmat)
  let timeArr = toPtr[float32](d.time)
  let overflow = toPtr[int32](d.overflow)

  let qpOff = w * int(d.qposStride)
  let qvOff = w * int(d.qvelStride)
  let qaOff = w * int(d.qaccStride)

  if not rc.fromConstraintOnly:
    if rc.needBackup:
      let bOff = w * (nq + 2 * nv + 1)
      copyMem(addr rc.backupFlt[bOff], addr qpos[qpOff], nq * sizeof(float32))
      copyMem(addr rc.backupFlt[bOff + nq], addr qvel[qvOff], nv * sizeof(float32))
      copyMem(addr rc.backupFlt[bOff + nq + nv], addr qaccWarmstart[w * int(d.qaccWarmstartStride)], nv * sizeof(float32))
      rc.backupFlt[bOff + nq + 2 * nv] = timeArr[w]
      rc.backupOvf[w] = overflow[w]

    # 1. Kinematics: branches, bodies, geoms, sites
    var ka = KinematicsArgs(
      nworld: int(d.nworld), nbody: nbody, ngeom: ngeom, nsite: nsite,
      nbranch: nbranch, njnt: njnt, nmocap: nmocap,
      qpos0Worlds: mLead(d, ML_QPOS0), qpos0Stride: int(d.qposStride),
      bodyPosWorlds: mLead(d, ML_BODY_POS), bodyPosStride: nbody * 3,
      bodyQuatWorlds: mLead(d, ML_BODY_QUAT), bodyQuatStride: nbody * 4,
      jntPosWorlds: mLead(d, ML_JNT_POS), jntPosStride: njnt * 3,
      jntAxisWorlds: mLead(d, ML_JNT_AXIS), jntAxisStride: njnt * 3,
      bodyIposWorlds: mLead(d, ML_BODY_IPOS), bodyIposStride: nbody * 3,
      bodyIquatWorlds: mLead(d, ML_BODY_IQUAT), bodyIquatStride: nbody * 4,
      geomPosWorlds: mLead(d, ML_GEOM_POS), geomPosStride: ngeom * 3,
      geomQuatWorlds: mLead(d, ML_GEOM_QUAT), geomQuatStride: ngeom * 4,
      sitePosWorlds: mLead(d, ML_SITE_POS), sitePosStride: nsite * 3,
      siteQuatWorlds: mLead(d, ML_SITE_QUAT), siteQuatStride: nsite * 4,
      qpos0: toPtr[float32](d.qpos0),
      bodyParentid: toPtr[int32](d.bodyParentid), bodyMocapid: toPtr[int32](d.bodyMocapid),
      bodyJntnum: toPtr[int32](d.bodyJntnum), bodyJntadr: toPtr[int32](d.bodyJntadr),
      jntType: toPtr[int32](d.jntType), jntQposadr: toPtr[int32](d.jntQposadr),
      bodyBranches: toPtr[int32](d.bodyBranches), bodyBranchStart: toPtr[int32](d.bodyBranchStart),
      bodyRootid: toPtr[int32](d.bodyRootid), bodyWeldid: toPtr[int32](d.bodyWeldid),
      geomBodyid: toPtr[int32](d.geomBodyid), siteBodyid: toPtr[int32](d.siteBodyid),
      bodyPos: toPtr[float32](d.bodyPos), bodyQuat: toPtr[float32](d.bodyQuat),
      jntPos: toPtr[float32](d.jntPos), jntAxis: toPtr[float32](d.jntAxis),
      bodyIpos: toPtr[float32](d.bodyIpos), bodyIquat: toPtr[float32](d.bodyIquat),
      geomPos: toPtr[float32](d.geomPos), geomQuat: toPtr[float32](d.geomQuat),
      sitePos: toPtr[float32](d.sitePos), siteQuat: toPtr[float32](d.siteQuat),
      qpos: qpos, mocapPos: toPtr[float32](d.mocapPos), mocapQuat: toPtr[float32](d.mocapQuat),
      xpos: toPtr[float32](d.xpos), xquat: toPtr[float32](d.xquat),
      xanchor: toPtr[float32](d.xanchor), xaxis: toPtr[float32](d.xaxis),
      xmat: toPtr[float32](d.xmat), xipos: xipos, ximat: toPtr[float32](d.ximat),
      geomXpos: geomXpos, geomXmat: geomXmat,
      siteXpos: toPtr[float32](d.siteXpos), siteXmat: toPtr[float32](d.siteXmat),
    )
    if (d.flagsBits and StepFlagModelWorldsOne) == 0:
      let lay = toPtr[int32](d.mLayoutsPtr)
      ka.qpos0Stride = int(lay[ML_QPOS0 * 2 + 1])
      ka.bodyPosStride = int(lay[ML_BODY_POS * 2 + 1])
      ka.bodyQuatStride = int(lay[ML_BODY_QUAT * 2 + 1])
      ka.jntPosStride = int(lay[ML_JNT_POS * 2 + 1])
      ka.jntAxisStride = int(lay[ML_JNT_AXIS * 2 + 1])
      ka.bodyIposStride = int(lay[ML_BODY_IPOS * 2 + 1])
      ka.bodyIquatStride = int(lay[ML_BODY_IQUAT * 2 + 1])
      ka.geomPosStride = int(lay[ML_GEOM_POS * 2 + 1])
      ka.geomQuatStride = int(lay[ML_GEOM_QUAT * 2 + 1])
      ka.sitePosStride = int(lay[ML_SITE_POS * 2 + 1])
      ka.siteQuatStride = int(lay[ML_SITE_QUAT * 2 + 1])

    # Note: kinematicsWorldBranches indexes qpos by w * qpos0Stride; keep qpos0Stride == d.qposStride when qpos0Worlds == 1
    let origQpos0Stride = ka.qpos0Stride
    ka.qpos0Stride = int(d.qposStride)
    if ka.qpos0Worlds == 1:
      kinematicsWorldBranches(addr ka, w)
    else:
      # rare domain-randomized qpos0 with padded qpos stride
      let qposOff = w * int(d.qposStride)
      let qp0Off = (w mod ka.qpos0Worlds) * origQpos0Stride
      let bodyBranches = ka.bodyBranches
      let bodyBranchStart = ka.bodyBranchStart
      for branch in 0 ..< nbranch:
        for i in int(bodyBranchStart[branch]) ..< int(bodyBranchStart[branch + 1]):
          let bodyid = int(bodyBranches[i])
          let jntadr0 = int(ka.bodyJntadr[bodyid])
          let jntnum = int(ka.bodyJntnum[bodyid])
          if jntnum == 1 and ka.jntType[jntadr0] == JointTypeFree:
            let qadr = int(ka.jntQposadr[jntadr0])
            let xp = kgVec3(qpos, qposOff + qadr)
            let xq = normQuat(kgQuat(qpos, qposOff + qadr + 3))
            let xo = (w * nbody + bodyid) * 3
            ka.xpos[xo] = xp[0]; ka.xpos[xo + 1] = xp[1]; ka.xpos[xo + 2] = xp[2]
            let qo = (w * nbody + bodyid) * 4
            ka.xquat[qo] = xq[0]; ka.xquat[qo + 1] = xq[1]; ka.xquat[qo + 2] = xq[2]; ka.xquat[qo + 3] = xq[3]
            let jo = (w * njnt + jntadr0) * 3
            ka.xanchor[jo] = xp[0]; ka.xanchor[jo + 1] = xp[1]; ka.xanchor[jo + 2] = xp[2]
            let jnOff = (w mod ka.jntAxisWorlds) * ka.jntAxisStride + jntadr0 * 3
            ka.xaxis[jo] = ka.jntAxis[jnOff]; ka.xaxis[jo + 1] = ka.jntAxis[jnOff + 1]; ka.xaxis[jo + 2] = ka.jntAxis[jnOff + 2]
            continue
          let pid = int(ka.bodyParentid[bodyid])
          let mocapid = int(ka.bodyMocapid[bodyid])
          var xp: Vec3f
          var xq: Quatf
          if mocapid >= 0:
            xp = kgVec3(ka.mocapPos, (w * nmocap + mocapid) * 3)
            xq = kgQuat(ka.mocapQuat, (w * nmocap + mocapid) * 4)
          else:
            xp = kgVec3(ka.bodyPos, (w mod ka.bodyPosWorlds) * ka.bodyPosStride + bodyid * 3)
            xq = kgQuat(ka.bodyQuat, (w mod ka.bodyQuatWorlds) * ka.bodyQuatStride + bodyid * 4)
          if pid >= 0:
            let pOff = w * nbody + pid
            let parentQ = kgQuat(ka.xquat, pOff * 4)
            let parentP = kgVec3(ka.xpos, pOff * 3)
            let rot = rotVecQuat(xp, parentQ)
            xp = Vec3f([rot[0] + parentP[0], rot[1] + parentP[1], rot[2] + parentP[2]])
            xq = mulQuat(parentQ, xq)
          var jntadr = jntadr0
          for _ in 0 ..< jntnum:
            let qadr = int(ka.jntQposadr[jntadr])
            let jntType = ka.jntType[jntadr]
            let jnOff = (w mod ka.jntAxisWorlds) * ka.jntAxisStride + jntadr * 3
            let jpOff = (w mod ka.jntPosWorlds) * ka.jntPosStride + jntadr * 3
            let jntAxis = kgVec3(ka.jntAxis, jnOff)
            let jntPos = kgVec3(ka.jntPos, jpOff)
            let xanchor = vadd(rotVecQuat(jntPos, xq), xp)
            let xaxis = rotVecQuat(jntAxis, xq)
            if jntType == JointTypeBall:
              let qloc = normQuat(kgQuat(qpos, qposOff + qadr))
              xq = mulQuat(xq, qloc)
              xp = vsub(xanchor, rotVecQuat(jntPos, xq))
            elif jntType == JointTypeSlide:
              let disp = qpos[qposOff + qadr] - ka.qpos0[qp0Off + qadr]
              xp = Vec3f([xp[0] + xaxis[0] * disp, xp[1] + xaxis[1] * disp, xp[2] + xaxis[2] * disp])
            elif jntType == JointTypeHinge:
              let qloc = axisAngleToQuat(jntAxis, qpos[qposOff + qadr] - ka.qpos0[qp0Off + qadr])
              xq = mulQuat(xq, qloc)
              xp = vsub(xanchor, rotVecQuat(jntPos, xq))
            let jxOff = (w * njnt + jntadr) * 3
            ka.xanchor[jxOff] = xanchor[0]; ka.xanchor[jxOff + 1] = xanchor[1]; ka.xanchor[jxOff + 2] = xanchor[2]
            ka.xaxis[jxOff] = xaxis[0]; ka.xaxis[jxOff + 1] = xaxis[1]; ka.xaxis[jxOff + 2] = xaxis[2]
            inc jntadr
          xq = normQuat(xq)
          let xo = (w * nbody + bodyid) * 3
          ka.xpos[xo] = xp[0]; ka.xpos[xo + 1] = xp[1]; ka.xpos[xo + 2] = xp[2]
          let qo = (w * nbody + bodyid) * 4
          ka.xquat[qo] = xq[0]; ka.xquat[qo + 1] = xq[1]; ka.xquat[qo + 2] = xq[2]; ka.xquat[qo + 3] = xq[3]

    kinematicsWorldBodies(addr ka, w)
    kinematicsWorldGeoms(addr ka, w)
    if nsite > 0:
      kinematicsWorldSites(addr ka, w)

    # 2. Subtree CoM, cinert, cdof
    let comOff = w * nbody * 3
    let xiOff = w * nbody * 3
    let ximat = toPtr[float32](d.ximat)
    let xmat = toPtr[float32](d.xmat)
    let xanchor = toPtr[float32](d.xanchor)
    let xaxis = toPtr[float32](d.xaxis)
    let cinert = toPtr[float32](d.cinert)
    let bodyMass = toPtr[float32](d.bodyMass)
    let bodySubtreemass = toPtr[float32](d.bodySubtreemass)
    let bodyInertia = toPtr[float32](d.bodyInertia)
    let bodyParentid = toPtr[int32](d.bodyParentid)
    let bodyRootid = toPtr[int32](d.bodyRootid)
    let bodyTree = toPtr[int32](d.bodyTree)
    let treeOffsets = toPtr[int32](d.treeOffsets)
    let jntBodyid = toPtr[int32](d.jntBodyid)
    let jntDofadr = toPtr[int32](d.jntDofadr)
    let jntType = toPtr[int32](d.jntType)
    let massRow = mRow(d, ML_BODY_MASS, w)
    let smRow = mRow(d, ML_BODY_SUBTREEMASS, w)
    let inertRow = mRow(d, ML_BODY_INERTIA, w)

    for b in 0 ..< nbody:
      let mass = bodyMass[massRow + b]
      for c in 0 ..< 3:
        subtreeCom[comOff + b * 3 + c] = xipos[xiOff + b * 3 + c] * mass

    for level in countdown(nlevels - 1, 0):
      for idx in int(treeOffsets[level]) ..< int(treeOffsets[level + 1]):
        let b = int(bodyTree[idx])
        if b == 0:
          continue
        let p = int(bodyParentid[b])
        for c in 0 ..< 3:
          subtreeCom[comOff + p * 3 + c] += subtreeCom[comOff + b * 3 + c]

    for b in 0 ..< nbody:
      let mass = bodySubtreemass[smRow + b]
      if mass != 0.0'f32:
        for c in 0 ..< 3:
          subtreeCom[comOff + b * 3 + c] /= mass

    for b in 0 ..< nbody:
      let iOff = inertRow + b * 3
      let memOff = (w * nbody + b) * 9
      let m0 = ximat[memOff]; let m1 = ximat[memOff + 1]; let m2 = ximat[memOff + 2]
      let m3 = ximat[memOff + 3]; let m4 = ximat[memOff + 4]; let m5 = ximat[memOff + 5]
      let m6 = ximat[memOff + 6]; let m7 = ximat[memOff + 7]; let m8 = ximat[memOff + 8]
      let d0 = bodyInertia[iOff]; let d1 = bodyInertia[iOff + 1]; let d2 = bodyInertia[iOff + 2]
      let mass = bodyMass[massRow + b]
      let root = int(bodyRootid[b])
      let dif0 = xipos[xiOff + b * 3] - subtreeCom[comOff + root * 3]
      let dif1 = xipos[xiOff + b * 3 + 1] - subtreeCom[comOff + root * 3 + 1]
      let dif2 = xipos[xiOff + b * 3 + 2] - subtreeCom[comOff + root * 3 + 2]
      let a00 = fma32(m0, d0, 0.0'f32); let a01 = fma32(m1, d1, 0.0'f32); let a02 = fma32(m2, d2, 0.0'f32)
      let a10 = fma32(m3, d0, 0.0'f32); let a11 = fma32(m4, d1, 0.0'f32); let a12 = fma32(m5, d2, 0.0'f32)
      let a20 = fma32(m6, d0, 0.0'f32); let a21 = fma32(m7, d1, 0.0'f32); let a22 = fma32(m8, d2, 0.0'f32)
      var res: array[10, float32]
      res[0] = fma32(a02, m2, fma32(a01, m1, fma32(a00, m0, 0.0'f32)))
      res[1] = fma32(a12, m5, fma32(a11, m4, fma32(a10, m3, 0.0'f32)))
      res[2] = fma32(a22, m8, fma32(a21, m7, fma32(a20, m6, 0.0'f32)))
      res[3] = fma32(a02, m5, fma32(a01, m4, fma32(a00, m3, 0.0'f32)))
      res[4] = fma32(a02, m8, fma32(a01, m7, fma32(a00, m6, 0.0'f32)))
      res[5] = fma32(a12, m8, fma32(a11, m7, fma32(a10, m6, 0.0'f32)))
      res[0] += mass * (dif1 * dif1 + dif2 * dif2)
      res[1] += mass * (dif0 * dif0 + dif2 * dif2)
      res[2] += mass * (dif0 * dif0 + dif1 * dif1)
      res[3] -= mass * dif0 * dif1
      res[4] -= mass * dif0 * dif2
      res[5] -= mass * dif1 * dif2
      res[6] = mass * dif0; res[7] = mass * dif1; res[8] = mass * dif2; res[9] = mass
      let ciOff = (w * nbody + b) * 10
      for c in 0 ..< 10:
        cinert[ciOff + c] = res[c]

    for j in 0 ..< njnt:
      let bodyid = int(jntBodyid[j])
      let dofid = int(jntDofadr[j])
      let axisOff = (w * njnt + j) * 3
      let xax0 = xaxis[axisOff]; let xax1 = xaxis[axisOff + 1]; let xax2 = xaxis[axisOff + 2]
      let memOff = (w * nbody + bodyid) * 9
      let row0 = [xmat[memOff], xmat[memOff + 3], xmat[memOff + 6]]
      let row1 = [xmat[memOff + 1], xmat[memOff + 4], xmat[memOff + 7]]
      let row2 = [xmat[memOff + 2], xmat[memOff + 5], xmat[memOff + 8]]
      let root = int(bodyRootid[bodyid])
      let off0 = subtreeCom[comOff + root * 3] - xanchor[axisOff]
      let off1 = subtreeCom[comOff + root * 3 + 1] - xanchor[axisOff + 1]
      let off2 = subtreeCom[comOff + root * 3 + 2] - xanchor[axisOff + 2]
      let cdo = (w * nv + dofid) * 6
      let jt = jntType[j]
      if jt == JointTypeFree:
        for i in 0 ..< 3:
          let base = cdo + i * 6
          for c in 0 ..< 6: cdof[base + c] = 0.0'f32
          cdof[base + 3 + i] = 1.0'f32
        for i in 0 ..< 3:
          let row = if i == 0: row0 elif i == 1: row1 else: row2
          let base = cdo + (3 + i) * 6
          cdof[base] = row[0]; cdof[base + 1] = row[1]; cdof[base + 2] = row[2]
          cdof[base + 3] = row[1] * off2 - row[2] * off1
          cdof[base + 4] = row[2] * off0 - row[0] * off2
          cdof[base + 5] = row[0] * off1 - row[1] * off0
      elif jt == JointTypeBall:
        for i in 0 ..< 3:
          let row = if i == 0: row0 elif i == 1: row1 else: row2
          let base = cdo + i * 6
          cdof[base] = row[0]; cdof[base + 1] = row[1]; cdof[base + 2] = row[2]
          cdof[base + 3] = row[1] * off2 - row[2] * off1
          cdof[base + 4] = row[2] * off0 - row[0] * off2
          cdof[base + 5] = row[0] * off1 - row[1] * off0
      elif jt == JointTypeSlide:
        cdof[cdo] = 0.0'f32; cdof[cdo + 1] = 0.0'f32; cdof[cdo + 2] = 0.0'f32
        cdof[cdo + 3] = xax0; cdof[cdo + 4] = xax1; cdof[cdo + 5] = xax2
      else:
        cdof[cdo] = xax0; cdof[cdo + 1] = xax1; cdof[cdo + 2] = xax2
        cdof[cdo + 3] = xax1 * off2 - xax2 * off1
        cdof[cdo + 4] = xax2 * off0 - xax0 * off2
        cdof[cdo + 5] = xax0 * off1 - xax1 * off0

    stepCamlightWorld(d, w)

    let nsensor = int(d.nsensor)
    if nsensor > 0:
      let sd = toPtr[float32](d.sensordata)
      zeroMem(addr sd[w * nsensor], nsensor * sizeof(float32))
    if (d.enableflags and EnableEnergy) == 0 and d.energy != 0:
      let en = toPtr[float32](d.energy)
      en[w * 2] = 0.0'f32
      en[w * 2 + 1] = 0.0'f32

    # 3. CRB & Mass Matrix M
    let crb = toPtr[float32](d.crb)
    let crOff = w * nbody * 10
    copyMem(addr crb[crOff], addr cinert[crOff], nbody * 10 * sizeof(float32))
    for level in countdown(nlevels - 1, 0):
      for idx in int(treeOffsets[level]) ..< int(treeOffsets[level + 1]):
        let b = int(bodyTree[idx])
        let p = int(bodyParentid[b])
        if p == 0:
          continue
        for c in 0 ..< 10:
          crb[crOff + p * 10 + c] += crb[crOff + b * 10 + c]

    let cdOff = w * nv * 6
    let mOff = w * nC
    let armRow = mRow(d, ML_DOF_ARMATURE, w)
    let dofArmature = toPtr[float32](d.dofArmature)
    let dofBodyid = toPtr[int32](d.dofBodyid)
    let dofParentid = toPtr[int32](d.dofParentid)
    let mRownnz = toPtr[int32](d.mRownnz)
    let mRowadr = toPtr[int32](d.mRowadr)
    zeroMem(addr M[mOff], nC * sizeof(float32))
    for dof0 in 0 ..< nv:
      let bodyid = int(dofBodyid[dof0])
      var madrIj = int(mRowadr[dof0]) + int(mRownnz[dof0]) - 1
      M[mOff + madrIj] = dofArmature[armRow + dof0]
      let buf = inertVec(crb, crOff + bodyid * 10, cdof, cdOff + dof0 * 6)
      var dofid = dof0
      while dofid >= 0:
        var dot = 0.0'f32
        for c in 0 ..< 6:
          dot += cdof[cdOff + dofid * 6 + c] * buf[c]
        M[mOff + madrIj] += dot
        madrIj -= 1
        dofid = int(dofParentid[dofid])

    # 4. Broadphase & Narrowphase directly into per-world L1/L2 buffer
    var localNcoll = 0'i32
    var localNcon = 0'i32
    if (d.flagsBits and StepFlagCollision) != 0 and nxnPairs > 0:
      var bpArgs = BroadphaseArgs(
        nworld: int(d.nworld), npairs: nxnPairs, naconmax: int(d.naconmax),
        filter: int(d.bpFilter), ngeom: ngeom,
        rboundWorlds: mLead(d, ML_GEOM_RBOUND), marginWorlds: mLead(d, ML_GEOM_MARGIN),
        gapWorlds: mLead(d, ML_GEOM_GAP), dataidWorlds: mLead(d, ML_GEOM_DATAID),
        aabbWorlds: mLead(d, ML_GEOM_AABB), awakeStride: nbody,
        checkMesh: (d.flagsBits and StepFlagCheckMesh) != 0,
        enableSleep: false, incremental: false,
        geomType: toPtr[int32](d.geomType), geomBodyid: toPtr[int32](d.geomBodyid),
        geomDataid: toPtr[int32](d.geomDataid), geomAabb: toPtr[float32](d.geomAabb),
        geomRbound: toPtr[float32](d.geomRbound), geomMargin: toPtr[float32](d.geomMargin),
        geomGap: toPtr[float32](d.geomGap),
        nxnPair: toPtr[int32](d.nxnPair), nxnPairid: toPtr[int32](d.nxnPairid),
        geomXpos: geomXpos, geomXmat: geomXmat,
      )
      var npArgs = NpArgs(
        nworld: int(d.nworld), ncollision: 0, naconmax: int(d.naconmax), njmax: int(d.nmaxdim),
        ngeom: ngeom, npair: npair,
        marginLead: mLead(d, ML_GEOM_MARGIN), gapLead: mLead(d, ML_GEOM_GAP),
        adhesionLead: mLead(d, ML_GEOM_ADHESION), solmixLead: mLead(d, ML_GEOM_SOLMIX),
        frictionLead: mLead(d, ML_GEOM_FRICTION), solrefLead: mLead(d, ML_GEOM_SOLREF),
        solimpLead: mLead(d, ML_GEOM_SOLIMP), sizeLead: mLead(d, ML_GEOM_SIZE),
        pmarginLead: mLead(d, ML_PAIR_MARGIN), pgapLead: mLead(d, ML_PAIR_GAP),
        pfrictionLead: mLead(d, ML_PAIR_FRICTION), psolrefLead: mLead(d, ML_PAIR_SOLREF),
        psolreffrictionLead: mLead(d, ML_PAIR_SOLREFFRICTION), psolimpLead: mLead(d, ML_PAIR_SOLIMP),
        padhesionLead: mLead(d, ML_PAIR_ADHESION),
        geomType: bpArgs.geomType, geomCondim: toPtr[int32](d.geomCondim),
        geomPriority: toPtr[int32](d.geomPriority), pairDim: toPtr[int32](d.pairDim),
        geomSolmix: toPtr[float32](d.geomSolmix), geomSolref: toPtr[float32](d.geomSolref),
        geomSolimp: toPtr[float32](d.geomSolimp), geomFriction: toPtr[float32](d.geomFriction),
        geomMargin: bpArgs.geomMargin, geomGap: bpArgs.geomGap,
        geomAdhesion: toPtr[float32](d.geomAdhesion), geomSize: toPtr[float32](d.geomSize),
        pairSolref: toPtr[float32](d.pairSolref), pairSolreffriction: toPtr[float32](d.pairSolreffriction),
        pairSolimp: toPtr[float32](d.pairSolimp), pairMargin: toPtr[float32](d.pairMargin),
        pairGap: toPtr[float32](d.pairGap), pairAdhesion: toPtr[float32](d.pairAdhesion),
        pairFriction: toPtr[float32](d.pairFriction),
        geomXpos: geomXpos, geomXmat: geomXmat,
      )

      let hasFastBp = (d.flagsBits and StepFlagFastBp) != 0
      let hasTreeSkip = (d.flagsBits and StepFlagTreeSkip) != 0
      let ntree = int(d.ntree)
      let gxBase = w * ngeom * 3

      if hasTreeSkip:
        let geomTreeid = toPtr[int32](d.geomTreeidPtr)
        for t in 0 ..< ntree:
          treeRadL[t] = -1.0'f32
        for g in 0 ..< ngeom:
          let t = int(geomTreeid[g])
          if t < 0:
            continue
          if treeRadL[t] < 0.0'f32:
            treeCenterL[t * 3] = geomXpos[gxBase + g * 3]
            treeCenterL[t * 3 + 1] = geomXpos[gxBase + g * 3 + 1]
            treeCenterL[t * 3 + 2] = geomXpos[gxBase + g * 3 + 2]
            treeRadL[t] = 0.0'f32
          let dx = geomXpos[gxBase + g * 3] - treeCenterL[t * 3]
          let dy = geomXpos[gxBase + g * 3 + 1] - treeCenterL[t * 3 + 1]
          let dz = geomXpos[gxBase + g * 3 + 2] - treeCenterL[t * 3 + 2]
          let r = sqrt(dx * dx + dy * dy + dz * dz) + bpArgs.geomRbound[g] + bpArgs.geomMargin[g] + bpArgs.geomGap[g]
          if r > treeRadL[t]:
            treeRadL[t] = r
        for t1 in 0 ..< ntree:
          treeOverlapL[t1 * ntree + t1] = 1'u8
          for t2 in (t1 + 1) ..< ntree:
            let dx = treeCenterL[t2 * 3] - treeCenterL[t1 * 3]
            let dy = treeCenterL[t2 * 3 + 1] - treeCenterL[t1 * 3 + 1]
            let dz = treeCenterL[t2 * 3 + 2] - treeCenterL[t1 * 3 + 2]
            let b = treeRadL[t1] + treeRadL[t2] + 1.0e-3'f32
            let ov = if dx * dx + dy * dy + dz * dz <= b * b: 1'u8 else: 0'u8
            treeOverlapL[t1 * ntree + t2] = ov
            treeOverlapL[t2 * ntree + t1] = ov

      let nxnPair = bpArgs.nxnPair
      let nxnPairid = bpArgs.nxnPairid
      let pairBoundSq = toPtr[float32](d.pairBoundSqPtr)
      let pairPlaneMaxz = toPtr[float32](d.pairPlaneMaxzPtr)
      let pairSkipRun = toPtr[int32](d.pairSkipRunPtr)
      let pairTree12 = toPtr[int32](d.pairTree12Ptr)
      let conCap = rc.conCap
      let fastPlaneOk = hasFastBp and (not bpArgs.checkMesh) and ((bpArgs.filter and 1) != 0)
      let fastSphereDirect = hasFastBp and (not bpArgs.checkMesh)
      let hasAabb = (bpArgs.filter and 4) != 0
      let hasObb = (bpArgs.filter and 8) != 0

      template emitHitPair(eIdx: int) =
        let rawG1 = int(nxnPair[eIdx * 2])
        let rawG2 = int(nxnPair[eIdx * 2 + 1])
        if int(localNcoll) < maxCollAllowed:
          let tyA = bpArgs.geomType[rawG1]
          let tyB = bpArgs.geomType[rawG2]
          let geoms =
            if tyA > tyB: [int32(rawG2), int32(rawG1)]
            else: [int32(rawG1), int32(rawG2)]
          let pairid0 = nxnPairid[eIdx * 2]
          let pairid1 = nxnPairid[eIdx * 2 + 1]
          var margin, gap: float32
          (margin, gap) = npContactMarginGap(addr npArgs, geoms, pairid0, w)
          var condim: int32
          var friction: array[5, float32]
          var solref: array[2, float32]
          var solreffriction: array[2, float32]
          var solimp: array[5, float32]
          var adhesion: float32
          npContactMaterial(addr npArgs, geoms, pairid0, w, condim, friction, solref, solreffriction, solimp, adhesion)
          let g1 = npReadGeom(addr npArgs, geoms, w, 0, npArgs.sizeLead)
          let g2 = npReadGeom(addr npArgs, geoms, w, 1, npArgs.sizeLead)
          let ty1 = npArgs.geomType[int(geoms[0])]
          let ty2 = npArgs.geomType[int(geoms[1])]
          var distArr: array[NpKmax, float32]
          var posArr: array[NpKmax, Vec3f]
          var frameArr: array[NpKmax, array[9, float32]]
          let count = npPairContacts(ty1, ty2, g1, g2, margin, distArr, posArr, frameArr)
          for ci in 0 ..< count:
            let dist0 = distArr[ci]
            let detected = dist0 < margin + gap
            if (pairid0 == -2 or not detected) and pairid1 == -1:
              continue
            let slotL = int(localNcon)
            inc localNcon
            if slotL >= conCap:
              rc.capExceeded.store(1, moRelaxed)
              continue
            let cf = slotL * FusedConFltStride
            let ciOff = slotL * FusedConIntStride
            let condimOut = if (adhesion != 0.0'f32) and (dist0 >= margin): 1'i32 else: condim
            var cType = 0'i32
            if pairid0 >= -1 and detected:
              cType = cType or CtConstraint
            if pairid1 >= 0:
              cType = cType or CtSensor
            conFL[cf + 0] = dist0
            conFL[cf + 1] = posArr[ci][0]
            conFL[cf + 2] = posArr[ci][1]
            conFL[cf + 3] = posArr[ci][2]
            for k in 0 ..< 9:
              conFL[cf + 4 + k] = frameArr[ci][k]
            conFL[cf + 13] = margin
            conFL[cf + 14] = gap
            for k in 0 ..< 5:
              conFL[cf + 15 + k] = friction[k]
            conFL[cf + 20] = solref[0]
            conFL[cf + 21] = solref[1]
            conFL[cf + 22] = solreffriction[0]
            conFL[cf + 23] = solreffriction[1]
            for k in 0 ..< 5:
              conFL[cf + 24 + k] = solimp[k]
            conFL[cf + 29] = adhesion
            conFL[cf + 30] = float32(ci)
            conIL[ciOff + 0] = condimOut
            conIL[ciOff + 1] = geoms[0]
            conIL[ciOff + 2] = geoms[1]
            conIL[ciOff + 3] = cType
            conIL[ciOff + 4] = -1'i32
        inc localNcoll

      var e = 0
      while e < nxnPairs:
        if hasTreeSkip:
          let skip = int(pairSkipRun[e])
          if skip > 0 and treeOverlapL[int(pairTree12[e])] == 0'u8:
            e += skip
            continue
        if fastPlaneOk:
          let pzMax = pairPlaneMaxz[e]
          if pzMax > -1.0e30'f32:
            let g2z = int(nxnPair[e * 2 + 1]) * 3 + 2
            if geomXpos[gxBase + g2z] <= pzMax:
              emitHitPair(e)
            inc e
            continue
        if hasFastBp:
          when defined(arm64) or defined(aarch64):
            if e + 4 <= nxnPairs:
              let g10 = int(nxnPair[(e + 0) * 2]) * 3; let g20 = int(nxnPair[(e + 0) * 2 + 1]) * 3
              let g11 = int(nxnPair[(e + 1) * 2]) * 3; let g21 = int(nxnPair[(e + 1) * 2 + 1]) * 3
              let g12 = int(nxnPair[(e + 2) * 2]) * 3; let g22 = int(nxnPair[(e + 2) * 2 + 1]) * 3
              let g13 = int(nxnPair[(e + 3) * 2]) * 3; let g23 = int(nxnPair[(e + 3) * 2 + 1]) * 3
              var dxArr {.align(16).}: array[4, float32]
              var dyArr {.align(16).}: array[4, float32]
              var dzArr {.align(16).}: array[4, float32]
              dxArr[0] = geomXpos[gxBase + g20] - geomXpos[gxBase + g10]
              dxArr[1] = geomXpos[gxBase + g21] - geomXpos[gxBase + g11]
              dxArr[2] = geomXpos[gxBase + g22] - geomXpos[gxBase + g12]
              dxArr[3] = geomXpos[gxBase + g23] - geomXpos[gxBase + g13]
              dyArr[0] = geomXpos[gxBase + g20 + 1] - geomXpos[gxBase + g10 + 1]
              dyArr[1] = geomXpos[gxBase + g21 + 1] - geomXpos[gxBase + g11 + 1]
              dyArr[2] = geomXpos[gxBase + g22 + 1] - geomXpos[gxBase + g12 + 1]
              dyArr[3] = geomXpos[gxBase + g23 + 1] - geomXpos[gxBase + g13 + 1]
              dzArr[0] = geomXpos[gxBase + g20 + 2] - geomXpos[gxBase + g10 + 2]
              dzArr[1] = geomXpos[gxBase + g21 + 2] - geomXpos[gxBase + g11 + 2]
              dzArr[2] = geomXpos[gxBase + g22 + 2] - geomXpos[gxBase + g12 + 2]
              dzArr[3] = geomXpos[gxBase + g23 + 2] - geomXpos[gxBase + g13 + 2]
              let dxv = vld1q_f32(addr dxArr[0])
              let dyv = vld1q_f32(addr dyArr[0])
              let dzv = vld1q_f32(addr dzArr[0])
              let dsq = vaddq_f32(vaddq_f32(vmulq_f32(dxv, dxv), vmulq_f32(dyv, dyv)), vmulq_f32(dzv, dzv))
              let bsq = vld1q_f32(addr pairBoundSq[e])
              if vmaxvq_u32(vcleq_f32(dsq, bsq)) == 0'u32:
                e += 4
                continue
          let g1s = int(nxnPair[e * 2]) * 3
          let g2s = int(nxnPair[e * 2 + 1]) * 3
          let dxs = geomXpos[gxBase + g2s] - geomXpos[gxBase + g1s]
          let dys = geomXpos[gxBase + g2s + 1] - geomXpos[gxBase + g1s + 1]
          let dzs = geomXpos[gxBase + g2s + 2] - geomXpos[gxBase + g1s + 2]
          let pbSq = pairBoundSq[e]
          if dxs * dxs + dys * dys + dzs * dzs > pbSq:
            inc e
            continue
          if fastSphereDirect and pbSq < 1.0e30'f32:
            var boxPass = true
            if hasAabb or hasObb:
              let geom1 = int(nxnPair[e * 2])
              let geom2 = int(nxnPair[e * 2 + 1])
              let emargin1 = bpArgs.geomMargin[geom1] + bpArgs.geomGap[geom1]
              let emargin2 = bpArgs.geomMargin[geom2] + bpArgs.geomGap[geom2]
              let xpos1 = bpXpos(addr bpArgs, w, geom1)
              let xpos2 = bpXpos(addr bpArgs, w, geom2)
              let xmat1 = bpXmat(addr bpArgs, w, geom1)
              let xmat2 = bpXmat(addr bpArgs, w, geom2)
              let aabbId = if bpArgs.aabbWorlds == 1: 0 else: w mod bpArgs.aabbWorlds
              let base1 = (aabbId * ngeom + geom1) * 6
              let base2 = (aabbId * ngeom + geom2) * 6
              let center1 = Vec3f([bpArgs.geomAabb[base1], bpArgs.geomAabb[base1 + 1], bpArgs.geomAabb[base1 + 2]])
              let size1 = Vec3f([bpArgs.geomAabb[base1 + 3], bpArgs.geomAabb[base1 + 4], bpArgs.geomAabb[base1 + 5]])
              let center2 = Vec3f([bpArgs.geomAabb[base2], bpArgs.geomAabb[base2 + 1], bpArgs.geomAabb[base2 + 2]])
              let size2 = Vec3f([bpArgs.geomAabb[base2 + 3], bpArgs.geomAabb[base2 + 4], bpArgs.geomAabb[base2 + 5]])
              if hasAabb and not bpAabbFilter(center1, center2, size1, size2, emargin1, emargin2, xpos1, xpos2, xmat1, xmat2):
                boxPass = false
              elif hasObb and not bpObbFilter(center1, center2, size1, size2, emargin1, emargin2, xpos1, xpos2, xmat1, xmat2):
                boxPass = false
            if boxPass:
              emitHitPair(e)
            inc e
            continue

        let geom1 = int(nxnPair[e * 2])
        let geom2 = int(nxnPair[e * 2 + 1])
        if bpPairPasses(addr bpArgs, w, geom1, geom2, e):
          emitHitPair(e)
        inc e

    rc.wNcoll[w] = localNcoll
    rc.wNcon[w] = localNcon
    rc.wMaxCon[w] = localNcon
    if countOnly or rc.capExceeded.load(moRelaxed) != 0:
      return

  # 5. Make Constraint (frictionloss, slide/hinge limits, contacts)
  let neArr = toPtr[int32](d.ne)
  let nfArr = toPtr[int32](d.nf)
  let nlArr = toPtr[int32](d.nl)
  let nefcArr = toPtr[int32](d.nefc)
  let efcType = toPtr[int32](d.efcType)
  let efcIdArr = toPtr[int32](d.efcId)
  let efcPos = toPtr[float32](d.efcPos)
  let efcMargin = toPtr[float32](d.efcMargin)
  let efcD = toPtr[float32](d.efcD)
  let efcVel = toPtr[float32](d.efcVel)
  let efcAref = toPtr[float32](d.efcAref)
  let efcFrictionloss = toPtr[float32](d.efcFrictionloss)
  let efcJ = toPtr[float32](d.efcJ)
  let efcJRownnz = toPtr[int32](d.efcJRownnz)
  let efcJRowadr = toPtr[int32](d.efcJRowadr)
  let efcJColind = toPtr[int32](d.efcJColind)
  let efcJtdajAdr = toPtr[int32](d.efcJtdajAdr)
  let efcJtdajNrow = toPtr[int32](d.efcJtdajNrow)
  let efcJtdajNblock = toPtr[int32](d.efcJtdajNblock)

  var nfCnt = 0'i32
  var nlCnt = 0'i32
  var nefcCnt = 0'i32
  var jblockCnt = 0'i32
  var efcNnzCnt = 0'i32
  let efcOff = w * njmax
  let jDenseWorldOff = w * njmax * nvPad
  let jSparseWorldOff = w * njmaxNnz
  let dt = toPtr[float32](d.optTimestep)[mRow(d, ML_TIMESTEP, w)]
  let dis32 = int32(disableflags)

  if rc.fromConstraintOnly and (d.flagsBits and StepFlagCollision) != 0:
    let loadCon = int(rc.wMaxCon[w])
    if loadCon > 0:
      let aOff = int(rc.wArenaOff[w])
      copyMem(addr conFL[0], addr rc.conFbuf[aOff * FusedConFltStride], loadCon * FusedConFltStride * sizeof(float32))
      copyMem(addr conIL[0], addr rc.conIbuf[aOff * FusedConIntStride], loadCon * FusedConIntStride * sizeof(int32))

  if (disableflags and DisableConstraint) == 0 and njmax > 0:
    if (d.flagsBits and StepFlagFrictionloss) != 0:
      let dofFl = toPtr[float32](d.dofFrictionloss)
      let dofIw = toPtr[float32](d.dofInvweight0)
      let dofSr = toPtr[float32](d.dofSolref)
      let dofSi = toPtr[float32](d.dofSolimp)
      let flRow = mRow(d, ML_DOF_FRICTIONLOSS, w)
      let iwRow = mRow(d, ML_DOF_INVWEIGHT0, w)
      let srRow = mRow(d, ML_DOF_SOLREF, w)
      let siRow = mRow(d, ML_DOF_SOLIMP, w)
      for dofid in 0 ..< nv:
        let fl = dofFl[flRow + dofid]
        if fl <= 0.0'f32:
          continue
        inc nfCnt
        let efcid = int(nefcCnt)
        inc nefcCnt
        if efcid >= njmax:
          continue
        let jqv = qvel[qvOff + dofid]
        if isSparse:
          let jgid = int(jblockCnt)
          inc jblockCnt
          efcJtdajAdr[efcOff + jgid] = int32(efcid)
          efcJtdajNrow[efcOff + jgid] = 1'i32
          efcJRownnz[efcOff + efcid] = 1'i32
          let radr = int(efcNnzCnt)
          inc efcNnzCnt
          if radr + 1 > njmaxNnz:
            continue
          efcJRowadr[efcOff + efcid] = int32(radr)
          efcJColind[jSparseWorldOff + radr] = int32(dofid)
          efcJ[jSparseWorldOff + radr] = 1.0'f32
        else:
          let jrOff = efcid * nvPad
          zeroMem(addr jLocal[jrOff], nvPad * sizeof(float32))
          jLocal[jrOff + dofid] = 1.0'f32
          rowNnzL[efcid] = 1'i32
          rowColsL[efcid * nv] = int32(dofid)
        let (_, b, imp) = kbimp(dis32, dt, dofSr, srRow + dofid * 2, dofSi, siRow + dofid * 5, 0.0'f32)
        let iw = dofIw[iwRow + dofid]
        efcD[efcOff + efcid] = 1.0'f32 / max(iw * (1.0'f32 - imp) / imp, MjMinVal)
        efcAref[efcOff + efcid] = -b * jqv - 0.0'f32
        efcVel[efcOff + efcid] = jqv
        efcPos[efcOff + efcid] = 0.0'f32
        efcMargin[efcOff + efcid] = 0.0'f32
        efcFrictionloss[efcOff + efcid] = fl
        efcType[efcOff + efcid] = ConstraintFrictionDof
        efcIdArr[efcOff + efcid] = int32(dofid)

    let nLimitSh = int(d.nLimitSh)
    if nLimitSh > 0:
      let limAdr = toPtr[int32](d.jntLimitedShAdr)
      let jntQposadr = toPtr[int32](d.jntQposadr)
      let jntDofadr = toPtr[int32](d.jntDofadr)
      let jntRange = toPtr[float32](d.jntRange)
      let jntMargin = toPtr[float32](d.jntMargin)
      let jntSr = toPtr[float32](d.jntSolref)
      let jntSi = toPtr[float32](d.jntSolimp)
      let dofIw = toPtr[float32](d.dofInvweight0)
      let jrRow = mRow(d, ML_JNT_RANGE, w)
      let jmRow = mRow(d, ML_JNT_MARGIN, w)
      let srRow = mRow(d, ML_JNT_SOLREF, w)
      let siRow = mRow(d, ML_JNT_SOLIMP, w)
      let iwRow = mRow(d, ML_DOF_INVWEIGHT0, w)
      for lid in 0 ..< nLimitSh:
        let jntid = int(limAdr[lid])
        let qp = qpos[qpOff + int(jntQposadr[jntid])]
        let rmin = jntRange[jrRow + jntid * 2]
        let rmax = jntRange[jrRow + jntid * 2 + 1]
        let jmar = jntMargin[jmRow + jntid]
        let dmin = qp - rmin
        let dmax = rmax - qp
        let pos = min(dmin, dmax) - jmar
        if pos < 0.0'f32:
          inc nlCnt
          let efcid = int(nefcCnt)
          inc nefcCnt
          if efcid >= njmax:
            continue
          let dofadr = int(jntDofadr[jntid])
          let jVal = if dmin < dmax: 1.0'f32 else: -1.0'f32
          let jqv = jVal * qvel[qvOff + dofadr]
          if isSparse:
            let jgid = int(jblockCnt)
            inc jblockCnt
            efcJtdajAdr[efcOff + jgid] = int32(efcid)
            efcJtdajNrow[efcOff + jgid] = 1'i32
            efcJRownnz[efcOff + efcid] = 1'i32
            let radr = int(efcNnzCnt)
            inc efcNnzCnt
            if radr + 1 > njmaxNnz:
              continue
            efcJRowadr[efcOff + efcid] = int32(radr)
            efcJColind[jSparseWorldOff + radr] = int32(dofadr)
            efcJ[jSparseWorldOff + radr] = jVal
          else:
            let jrOff = efcid * nvPad
            zeroMem(addr jLocal[jrOff], nvPad * sizeof(float32))
            jLocal[jrOff + dofadr] = jVal
            rowNnzL[efcid] = 1'i32
            rowColsL[efcid * nv] = int32(dofadr)
          let (k, b, imp) = kbimp(dis32, dt, jntSr, srRow + jntid * 2, jntSi, siRow + jntid * 5, pos)
          let iw = dofIw[iwRow + dofadr]
          efcD[efcOff + efcid] = 1.0'f32 / max(iw * (1.0'f32 - imp) / imp, MjMinVal)
          efcAref[efcOff + efcid] = -k * imp * pos - b * jqv - 0.0'f32
          efcVel[efcOff + efcid] = jqv
          efcPos[efcOff + efcid] = pos + jmar
          efcMargin[efcOff + efcid] = jmar
          efcFrictionloss[efcOff + efcid] = 0.0'f32
          efcType[efcOff + efcid] = ConstraintLimitJoint
          efcIdArr[efcOff + efcid] = int32(jntid)

    let maxCon = int(rc.wMaxCon[w])
    if maxCon > 0 and (disableflags and DisableContact) == 0:
      let geomBodyid = toPtr[int32](d.geomBodyid)
      let bodyRootid = toPtr[int32](d.bodyRootid)
      let bodyWeldid = toPtr[int32](d.bodyWeldid)
      let bodyDofadr = toPtr[int32](d.bodyDofadr)
      let bodyDofnum = toPtr[int32](d.bodyDofnum)
      let dofParentid = toPtr[int32](d.dofParentid)
      let bodyIsdof = toPtr[int32](d.bodyIsdofancestor)
      let isdofStride = int(d.isdofStride)
      let bodyAncAdr = toPtr[int32](d.bodyAncAdrPtr)
      let bodyAncIdx = toPtr[int32](d.bodyAncIdxPtr)
      let bodyInvweight0 = toPtr[float32](d.bodyInvweight0)
      let biwRow = mRow(d, ML_BODY_INVWEIGHT0, w)
      let impInv = toPtr[float32](d.optImpratioInvsqrt)[mRow(d, ML_IMPRATIO, w)]
      let comOff = w * nbody * 3
      let cdOff = w * nv * 6
      let nmaxdim = int(d.nmaxdim)

      let jp0 = at(projL, 0 * nv)
      let jp1 = at(projL, 1 * nv)
      let jp2 = at(projL, 2 * nv)
      let jr0 = at(projL, 3 * nv)
      let jr1 = at(projL, 4 * nv)
      let jr2 = at(projL, 5 * nv)

      for lc in 0 ..< maxCon:
        let cf = lc * FusedConFltStride
        let ciOff = lc * FusedConIntStride
        let cType = conIL[ciOff + 3]
        if (cType and CtConstraint) == 0:
          conIL[ciOff + 4] = -1'i32
          continue
        let condim = int(conIL[ciOff + 0])
        let dist = conFL[cf + 0]
        let includemargin = conFL[cf + 13]
        let pos = dist - includemargin
        if not (pos < 0.0'f32):
          conIL[ciOff + 4] = -1'i32
          continue
        let ndim = if condim == 1: 1 else: 2 * (condim - 1)
        let baseEfc = int(nefcCnt)
        nefcCnt += int32(ndim)
        conIL[ciOff + 4] = int32(baseEfc)
        if baseEfc >= njmax:
          continue

        let g1 = int(conIL[ciOff + 1])
        let g2 = int(conIL[ciOff + 2])
        let b1Raw = int(geomBodyid[g1])
        let b2Raw = int(geomBodyid[g2])
        let cpx = conFL[cf + 1]
        let cpy = conFL[cf + 2]
        let cpz = conFL[cf + 3]
        let f0x = conFL[cf + 4]; let f0y = conFL[cf + 5]; let f0z = conFL[cf + 6]
        let f1x = conFL[cf + 7]; let f1y = conFL[cf + 8]; let f1z = conFL[cf + 9]
        let f2x = conFL[cf + 10]; let f2y = conFL[cf + 11]; let f2z = conFL[cf + 12]

        var invweight = bodyInvweight0[biwRow + b1Raw * 2] + bodyInvweight0[biwRow + b2Raw * 2]
        if condim > 1:
          let fri0 = conFL[cf + 15]
          invweight = invweight + fri0 * fri0 * invweight
          invweight = invweight * 2.0'f32 * fri0 * fri0 * impInv * impInv
        let rowType = if condim == 1: ConstraintContactFrictionless else: ConstraintContactPyramidal
        let (k, b, imp) = kbimp(dis32, dt, conFL, cf + 20, conFL, cf + 24, pos)
        let rowD = 1.0'f32 / max(invweight * (1.0'f32 - imp) / imp, MjMinVal)
        let visDims = min(min(ndim, nmaxdim), njmax - baseEfc)

        if isSparse:
          let jgid = int(jblockCnt)
          inc jblockCnt
          efcJtdajAdr[efcOff + jgid] = int32(baseEfc)
          efcJtdajNrow[efcOff + jgid] = int32(min(ndim, njmax - baseEfc))
          let bw1 = int(bodyWeldid[b1Raw])
          let bw2 = int(bodyWeldid[b2Raw])
          var da1 = int(bodyDofadr[bw1] + bodyDofnum[bw1] - 1)
          var da2 = int(bodyDofadr[bw2] + bodyDofnum[bw2] - 1)
          var rownnz = 0
          while da1 >= 0 or da2 >= 0:
            let da = max(da1, da2)
            if da1 == da and da2 == da:
              break
            if da1 == da: da1 = int(dofParentid[da1])
            if da2 == da: da2 = int(dofParentid[da2])
            inc rownnz
          let rowadrBase = int(efcNnzCnt)
          efcNnzCnt += int32(rownnz * ndim)
          if rowadrBase + rownnz * ndim <= njmaxNnz:
            let r1 = int(bodyRootid[bw1]) * 3
            let r2 = int(bodyRootid[bw2]) * 3
            let off1x = cpx - subtreeCom[comOff + r1]; let off1y = cpy - subtreeCom[comOff + r1 + 1]; let off1z = cpz - subtreeCom[comOff + r1 + 2]
            let off2x = cpx - subtreeCom[comOff + r2]; let off2y = cpy - subtreeCom[comOff + r2 + 1]; let off2z = cpz - subtreeCom[comOff + r2 + 2]
            for dimid in 0 ..< visDims:
              let efcid = baseEfc + dimid
              let radr = rowadrBase + dimid * rownnz
              efcJRowadr[efcOff + efcid] = int32(radr)
              efcJRownnz[efcOff + efcid] = int32(rownnz)
              let dimid2 = dimid div 2 + 1
              let frii = if condim > 1: conFL[cf + 15 + dimid2 - 1] else: 0.0'f32
              var wda1 = int(bodyDofadr[bw1] + bodyDofnum[bw1] - 1)
              var wda2 = int(bodyDofadr[bw2] + bodyDofnum[bw2] - 1)
              var da = max(wda1, wda2)
              var jqv = 0.0'f32
              for nnzIdx in 0 ..< rownnz:
                let dofid = da
                let cdo = cdOff + dofid * 6
                let ax = cdof[cdo]; let ay = cdof[cdo + 1]; let az = cdof[cdo + 2]
                let lx = cdof[cdo + 3]; let ly = cdof[cdo + 4]; let lz = cdof[cdo + 5]
                var j1p, j1r, j2p, j2r: Vec3f
                if bodyIsdof[bw1 * isdofStride + dofid] != 0:
                  j1p = [lx + (ay * off1z - az * off1y), ly + (az * off1x - ax * off1z), lz + (ax * off1y - ay * off1x)]
                  j1r = [ax, ay, az]
                if bodyIsdof[bw2 * isdofStride + dofid] != 0:
                  j2p = [lx + (ay * off2z - az * off2y), ly + (az * off2x - ax * off2z), lz + (ax * off2y - ay * off2x)]
                  j2r = [ax, ay, az]
                let jpd = j2p - j1p
                let jrd = j2r - j1r
                var jVal = f0x * jpd[0] + f0y * jpd[1] + f0z * jpd[2]
                if condim > 1:
                  var ji = 0.0'f32
                  if dimid2 == 1: ji = f1x * jpd[0] + f1y * jpd[1] + f1z * jpd[2]
                  elif dimid2 == 2: ji = f2x * jpd[0] + f2y * jpd[1] + f2z * jpd[2]
                  elif dimid2 == 3: ji = f0x * jrd[0] + f0y * jrd[1] + f0z * jrd[2]
                  elif dimid2 == 4: ji = f1x * jrd[0] + f1y * jrd[1] + f1z * jrd[2]
                  else: ji = f2x * jrd[0] + f2y * jrd[1] + f2z * jrd[2]
                  if (dimid and 1) == 0: jVal += ji * frii
                  else: jVal -= ji * frii
                let sid = jSparseWorldOff + radr + nnzIdx
                efcJColind[sid] = int32(dofid)
                efcJ[sid] = jVal
                jqv += jVal * qvel[qvOff + dofid]
                if wda1 == da: wda1 = int(dofParentid[wda1])
                if wda2 == da: wda2 = int(dofParentid[wda2])
                da = max(wda1, wda2)
              efcD[efcOff + efcid] = rowD
              efcAref[efcOff + efcid] = -k * imp * pos - b * jqv - 0.0'f32
              efcVel[efcOff + efcid] = jqv
              efcPos[efcOff + efcid] = pos + includemargin
              efcMargin[efcOff + efcid] = includemargin
              efcFrictionloss[efcOff + efcid] = 0.0'f32
              efcType[efcOff + efcid] = rowType
              efcIdArr[efcOff + efcid] = int32(lc)
          else:
            for dimid in 0 ..< visDims:
              let efcid = baseEfc + dimid
              efcJRowadr[efcOff + efcid] = 0'i32
              efcJRownnz[efcOff + efcid] = 0'i32
              let jqv = 0.0'f32
              efcD[efcOff + efcid] = rowD
              efcAref[efcOff + efcid] = -k * imp * pos - b * jqv - 0.0'f32
              efcVel[efcOff + efcid] = jqv
              efcPos[efcOff + efcid] = pos + includemargin
              efcMargin[efcOff + efcid] = includemargin
              efcFrictionloss[efcOff + efcid] = 0.0'f32
              efcType[efcOff + efcid] = rowType
              efcIdArr[efcOff + efcid] = int32(lc)
        else:
          let r2 = int(bodyRootid[b2Raw]) * 3
          let off2x = cpx - subtreeCom[comOff + r2]; let off2y = cpy - subtreeCom[comOff + r2 + 1]; let off2z = cpz - subtreeCom[comOff + r2 + 2]
          let needRot = condim > 3
          let supTmp = at(projL, 6 * nv)
          let supCols = cast[ptr UncheckedArray[int32]](supTmp)
          var nSup = 0

          if b1Raw == 0:
            let start2 = int(bodyAncAdr[b2Raw])
            let end2 = int(bodyAncAdr[b2Raw + 1])
            for p2 in start2 ..< end2:
              let dofid = int(bodyAncIdx[p2])
              let cOff = cdOff + dofid * 6
              let ax = cdof[cOff]; let ay = cdof[cOff + 1]; let az = cdof[cOff + 2]
              let lx = cdof[cOff + 3]; let ly = cdof[cOff + 4]; let lz = cdof[cOff + 5]
              let jpx = 0.0'f32 + (lx + (ay * off2z - az * off2y))
              let jpy = 0.0'f32 + (ly + (az * off2x - ax * off2z))
              let jpz = 0.0'f32 + (lz + (ax * off2y - ay * off2x))
              jp0[nSup] = jpx * f0x + jpy * f0y + jpz * f0z
              jp1[nSup] = jpx * f1x + jpy * f1y + jpz * f1z
              jp2[nSup] = jpx * f2x + jpy * f2y + jpz * f2z
              if needRot:
                jr0[nSup] = ax * f0x + ay * f0y + az * f0z
                jr1[nSup] = ax * f1x + ay * f1y + az * f1z
                jr2[nSup] = ax * f2x + ay * f2y + az * f2z
              supCols[nSup] = int32(dofid)
              inc nSup
          else:
            let r1 = int(bodyRootid[b1Raw]) * 3
            let off1x = cpx - subtreeCom[comOff + r1]; let off1y = cpy - subtreeCom[comOff + r1 + 1]; let off1z = cpz - subtreeCom[comOff + r1 + 2]
            var p1 = int(bodyAncAdr[b1Raw]); let end1 = int(bodyAncAdr[b1Raw + 1])
            var p2 = int(bodyAncAdr[b2Raw]); let end2 = int(bodyAncAdr[b2Raw + 1])
            while p1 < end1 or p2 < end2:
              let d1 = if p1 < end1: int(bodyAncIdx[p1]) else: high(int)
              let d2 = if p2 < end2: int(bodyAncIdx[p2]) else: high(int)
              let dofid = min(d1, d2)
              let aff1 = d1 == dofid
              let aff2 = d2 == dofid
              if aff1: inc p1
              if aff2: inc p2
              let cOff = cdOff + dofid * 6
              let ax = cdof[cOff]; let ay = cdof[cOff + 1]; let az = cdof[cOff + 2]
              let lx = cdof[cOff + 3]; let ly = cdof[cOff + 4]; let lz = cdof[cOff + 5]
              var jpx, jpy, jpz, jrx, jry, jrz = 0.0'f32
              if aff2:
                jpx += lx + (ay * off2z - az * off2y)
                jpy += ly + (az * off2x - ax * off2z)
                jpz += lz + (ax * off2y - ay * off2x)
                jrx += ax; jry += ay; jrz += az
              if aff1:
                jpx -= lx + (ay * off1z - az * off1y)
                jpy -= ly + (az * off1x - ax * off1z)
                jpz -= lz + (ax * off1y - ay * off1x)
                jrx -= ax; jry -= ay; jrz -= az
              jp0[nSup] = jpx * f0x + jpy * f0y + jpz * f0z
              jp1[nSup] = jpx * f1x + jpy * f1y + jpz * f1z
              jp2[nSup] = jpx * f2x + jpy * f2y + jpz * f2z
              if needRot:
                jr0[nSup] = jrx * f0x + jry * f0y + jrz * f0z
                jr1[nSup] = jrx * f1x + jry * f1y + jrz * f1z
                jr2[nSup] = jrx * f2x + jry * f2y + jrz * f2z
              supCols[nSup] = int32(dofid)
              inc nSup

          for dimid in 0 ..< visDims:
            let efcid = baseEfc + dimid
            let jOff = efcid * nvPad
            zeroMem(addr jLocal[jOff], nvPad * sizeof(float32))
            let cBase = efcid * nv
            var rn = 0'i32
            var jq = 0.0'f32
            if condim <= 1:
              for k in 0 ..< nSup:
                let i = int(supCols[k])
                let jij = jp0[k]
                jLocal[jOff + i] = jij
                jq += jij * qvel[qvOff + i]
                if jij != 0.0'f32:
                  rowColsL[cBase + int(rn)] = int32(i)
                  inc rn
            else:
              let dimid2 = dimid div 2 + 1
              let frii = conFL[cf + 15 + dimid2 - 1]
              let sign = frii * (1.0'f32 - 2.0'f32 * float32(dimid and 1))
              let tang =
                case dimid2
                of 1: jp1
                of 2: jp2
                of 3: jr0
                of 4: jr1
                else: jr2
              for k in 0 ..< nSup:
                let i = int(supCols[k])
                let jij = jp0[k] + sign * tang[k]
                jLocal[jOff + i] = jij
                jq += jij * qvel[qvOff + i]
                if jij != 0.0'f32:
                  rowColsL[cBase + int(rn)] = int32(i)
                  inc rn
            rowNnzL[efcid] = rn
            efcD[efcOff + efcid] = rowD
            efcAref[efcOff + efcid] = -k * imp * pos - b * jq - 0.0'f32
            efcVel[efcOff + efcid] = jq
            efcPos[efcOff + efcid] = pos + includemargin
            efcMargin[efcOff + efcid] = includemargin
            efcFrictionloss[efcOff + efcid] = 0.0'f32
            efcType[efcOff + efcid] = rowType
            efcIdArr[efcOff + efcid] = int32(lc)

  if not isSparse:
    let activeRows = min(njmax, int(nefcCnt))
    if activeRows > 0:
      copyMem(addr efcJ[jDenseWorldOff], addr jLocal[0], activeRows * nvPad * sizeof(float32))

  if (d.flagsBits and StepFlagCollision) != 0:
    if not rc.fromConstraintOnly:
      let nConSave = int(rc.wNcon[w])
      if nConSave > 0:
        let aOff = rc.arenaUsed.fetchAdd(nConSave, moRelaxed)
        if aOff + nConSave <= rc.arenaCap:
          rc.wArenaOff[w] = int32(aOff)
          copyMem(addr rc.conFbuf[aOff * FusedConFltStride], addr conFL[0], nConSave * FusedConFltStride * sizeof(float32))
          copyMem(addr rc.conIbuf[aOff * FusedConIntStride], addr conIL[0], nConSave * FusedConIntStride * sizeof(int32))
        else:
          rc.capExceeded.store(1, moRelaxed)
          return
    else:
      let nConSave = int(rc.wMaxCon[w])
      if nConSave > 0:
        let aOff = int(rc.wArenaOff[w])
        copyMem(addr rc.conIbuf[aOff * FusedConIntStride], addr conIL[0], nConSave * FusedConIntStride * sizeof(int32))

  neArr[w] = 0'i32
  nfArr[w] = nfCnt
  nlArr[w] = nlCnt
  nefcArr[w] = nefcCnt
  if isSparse:
    efcJtdajNblock[w] = jblockCnt

  # 6. Transmission & Actuator Velocity
  if nu > 0:
    let trnid = toPtr[int32](d.actuatorTrnid)
    let jntDofadr = toPtr[int32](d.jntDofadr)
    let jntQposadr = toPtr[int32](d.jntQposadr)
    let gear = toPtr[float32](d.actuatorGear)
    let actLen = toPtr[float32](d.actuatorLength)
    let actMom = toPtr[float32](d.actuatorMoment)
    let momRnnz = toPtr[int32](d.momentRownnz)
    let momRadr = toPtr[int32](d.momentRowadr)
    let momCol = toPtr[int32](d.momentColind)
    let actVel = toPtr[float32](d.actuatorVelocity)
    let gearRow = mRow(d, ML_ACT_GEAR, w)
    let uOff = w * nu
    for actid in 0 ..< nu:
      let jntid = int(trnid[actid * 2])
      let vadr = int(jntDofadr[jntid])
      let qadr = int(jntQposadr[jntid])
      let g0 = gear[gearRow + actid * 6]
      actLen[uOff + actid] = qpos[qpOff + qadr] * g0
      momRnnz[uOff + actid] = 1'i32
      momRadr[uOff + actid] = int32(actid)
      momCol[uOff + actid] = int32(vadr)
      actMom[uOff + actid] = g0
      actVel[uOff + actid] = g0 * qvel[qvOff + vadr]

  # 7. CoM Velocity (cvel, cdof_dot)
  let cvel = toPtr[float32](d.cvel)
  let cdofDot = toPtr[float32](d.cdofDot)
  let cvOff = w * nbody * 6
  let cdOff = w * nv * 6
  for c in 0 ..< 6:
    cvel[cvOff + c] = 0.0'f32
  let bodyBranches = toPtr[int32](d.bodyBranches)
  let bodyBranchStart = toPtr[int32](d.bodyBranchStart)
  let bodyParentid = toPtr[int32](d.bodyParentid)
  let bodyJntnum = toPtr[int32](d.bodyJntnum)
  let bodyJntadr = toPtr[int32](d.bodyJntadr)
  let bodyDofadr = toPtr[int32](d.bodyDofadr)
  let jntType = toPtr[int32](d.jntType)
  for branch in 0 ..< nbranch:
    for i in int(bodyBranchStart[branch]) ..< int(bodyBranchStart[branch + 1]):
      let bodyid = int(bodyBranches[i])
      let pid = int(bodyParentid[bodyid])
      var cv: array[6, float32]
      for c in 0 ..< 6: cv[c] = cvel[cvOff + pid * 6 + c]
      var dofid = int(bodyDofadr[bodyid])
      let jntid = int(bodyJntadr[bodyid])
      let jntnum = int(bodyJntnum[bodyid])
      if jntnum == 0:
        for c in 0 ..< 6: cvel[cvOff + bodyid * 6 + c] = cv[c]
        continue
      for j in jntid ..< jntid + jntnum:
        let jt = jntType[j]
        if jt == JointTypeFree:
          for k in 0 ..< 3:
            let q = qvel[qvOff + dofid + k]
            for c in 0 ..< 6: cv[c] += cdof[cdOff + (dofid + k) * 6 + c] * q
          for c in 0 ..< 6:
            cdofDot[cdOff + dofid * 6 + c] = 0.0'f32
            cdofDot[cdOff + (dofid + 1) * 6 + c] = 0.0'f32
            cdofDot[cdOff + (dofid + 2) * 6 + c] = 0.0'f32
          for k in 3 ..< 6:
            var cdo: array[6, float32]
            for c in 0 ..< 6: cdo[c] = cdof[cdOff + (dofid + k) * 6 + c]
            let res = mcross(cv, cdo)
            for c in 0 ..< 6: cdofDot[cdOff + (dofid + k) * 6 + c] = res[c]
          for k in 3 ..< 6:
            let q = qvel[qvOff + dofid + k]
            for c in 0 ..< 6: cv[c] += cdof[cdOff + (dofid + k) * 6 + c] * q
          dofid += 6
        elif jt == JointTypeBall:
          for k in 0 ..< 3:
            var cdo: array[6, float32]
            for c in 0 ..< 6: cdo[c] = cdof[cdOff + (dofid + k) * 6 + c]
            let res = mcross(cv, cdo)
            for c in 0 ..< 6: cdofDot[cdOff + (dofid + k) * 6 + c] = res[c]
          for k in 0 ..< 3:
            let q = qvel[qvOff + dofid + k]
            for c in 0 ..< 6: cv[c] += cdof[cdOff + (dofid + k) * 6 + c] * q
          dofid += 3
        else:
          var cdo: array[6, float32]
          for c in 0 ..< 6: cdo[c] = cdof[cdOff + dofid * 6 + c]
          let res = mcross(cv, cdo)
          for c in 0 ..< 6: cdofDot[cdOff + dofid * 6 + c] = res[c]
          let q = qvel[qvOff + dofid]
          for c in 0 ..< 6: cv[c] += cdo[c] * q
          dofid += 1
      for c in 0 ..< 6: cvel[cvOff + bodyid * 6 + c] = cv[c]

  # 8. Passive forces (spring, damper, gravcomp, qfrc_passive)
  let qfrcSpring = toPtr[float32](d.qfrcSpring)
  let qfrcDamper = toPtr[float32](d.qfrcDamper)
  let qfrcGravcomp = toPtr[float32](d.qfrcGravcomp)
  let qfrcPassive = toPtr[float32](d.qfrcPassive)
  let spOff = w * int(d.qfrcSpringStride)
  let dmOff = w * int(d.qfrcDamperStride)
  let gcOff = w * int(d.qfrcGravcompStride)
  let paOff = w * int(d.qfrcPassiveStride)
  let gravityEnabled = (disableflags and DisableGravity) == 0

  if (disableflags and (DisableSpring or DisableDamper)) == (DisableSpring or DisableDamper):
    zeroMem(addr qfrcSpring[spOff], nv * sizeof(float32))
    zeroMem(addr qfrcDamper[dmOff], nv * sizeof(float32))
  else:
    let dsblSpring = (disableflags and DisableSpring) != 0
    let dsblDamper = (disableflags and DisableDamper) != 0
    let jntStiffness = toPtr[float32](d.jntStiffness)
    let jntStiffPoly = toPtr[float32](d.jntStiffnessPoly)
    let dofDamping = toPtr[float32](d.dofDamping)
    let dofDampPoly = toPtr[float32](d.dofDampingPoly)
    let qposSpring = toPtr[float32](d.qposSpring)
    let jntDofadr = toPtr[int32](d.jntDofadr)
    let jntQposadr = toPtr[int32](d.jntQposadr)
    let stRow = mRow(d, ML_JNT_STIFFNESS, w)
    let spRow = mRow(d, ML_JNT_STIFFPOLY, w)
    let dmRow = mRow(d, ML_DOF_DAMPING, w)
    let dpRow = mRow(d, ML_DOF_DAMPPOLY, w)
    let qsRow = mRow(d, ML_QPOS_SPRING, w)
    for jntid in 0 ..< njnt:
      let dofid = int(jntDofadr[jntid])
      let jt = jntType[jntid]
      let stiffness = jntStiffness[stRow + jntid]
      let sp0 = jntStiffPoly[spRow + jntid * 2]
      let sp1 = jntStiffPoly[spRow + jntid * 2 + 1]
      let hasStiff = (stiffness != 0.0'f32 or sp0 != 0.0'f32 or sp1 != 0.0'f32) and not dsblSpring
      let ndof = if jt == JointTypeFree: 6 elif jt == JointTypeBall: 3 else: 1
      if dsblDamper:
        for i in 0 ..< ndof: qfrcDamper[dmOff + dofid + i] = 0.0'f32
      else:
        for i in 0 ..< ndof:
          let df = dofid + i
          let damp = dofDamping[dmRow + df]
          let dp0 = dofDampPoly[dpRow + df * 2]
          let dp1 = dofDampPoly[dpRow + df * 2 + 1]
          if damp != 0.0'f32 or dp0 != 0.0'f32 or dp1 != 0.0'f32:
            let v = qvel[qvOff + df]
            qfrcDamper[dmOff + df] = -v * polyForce(damp, dp0, dp1, v, true)
          else:
            qfrcDamper[dmOff + df] = 0.0'f32
      if not hasStiff:
        for i in 0 ..< ndof: qfrcSpring[spOff + dofid + i] = 0.0'f32
        continue
      let qadr = int(jntQposadr[jntid])
      if jt == JointTypeFree:
        let d0 = qpos[qpOff + qadr] - qposSpring[qsRow + qadr]
        let d1 = qpos[qpOff + qadr + 1] - qposSpring[qsRow + qadr + 1]
        let d2 = qpos[qpOff + qadr + 2] - qposSpring[qsRow + qadr + 2]
        let r = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        let k = polyForce(stiffness, sp0, sp1, r, false)
        qfrcSpring[spOff + dofid] = -k * d0
        qfrcSpring[spOff + dofid + 1] = -k * d1
        qfrcSpring[spOff + dofid + 2] = -k * d2
        let rot = normQuat(kgQuat(qpos, qpOff + qadr + 3))
        let qref = kgQuat(qposSpring, qsRow + qadr + 3)
        let dif = quatSub(rot, qref)
        let rRot = sqrt(dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2])
        let kRot = polyForce(stiffness, sp0, sp1, rRot, false)
        qfrcSpring[spOff + dofid + 3] = -kRot * dif[0]
        qfrcSpring[spOff + dofid + 4] = -kRot * dif[1]
        qfrcSpring[spOff + dofid + 5] = -kRot * dif[2]
      elif jt == JointTypeBall:
        let rot = normQuat(kgQuat(qpos, qpOff + qadr))
        let qref = kgQuat(qposSpring, qsRow + qadr)
        let dif = quatSub(rot, qref)
        let r = sqrt(dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2])
        let k = polyForce(stiffness, sp0, sp1, r, false)
        qfrcSpring[spOff + dofid] = -k * dif[0]
        qfrcSpring[spOff + dofid + 1] = -k * dif[1]
        qfrcSpring[spOff + dofid + 2] = -k * dif[2]
      else:
        let fdif = qpos[qpOff + qadr] - qposSpring[qsRow + qadr]
        qfrcSpring[spOff + dofid] = -fdif * polyForce(stiffness, sp0, sp1, fdif, false)

  zeroMem(addr qfrcGravcomp[gcOff], nv * sizeof(float32))
  if gravityEnabled and (d.flagsBits and StepFlagGravcomp) != 0:
    let gravity = toPtr[float32](d.optGravity)
    let gRow = mRow(d, ML_GRAVITY, w)
    let gx = gravity[gRow]; let gy = gravity[gRow + 1]; let gz = gravity[gRow + 2]
    let bodyGravcomp = toPtr[float32](d.bodyGravcomp)
    let bodyMass = toPtr[float32](d.bodyMass)
    let bodyRootid = toPtr[int32](d.bodyRootid)
    let bodyIsdof = toPtr[int32](d.bodyIsdofancestor)
    let isdofStride = int(d.isdofStride)
    let gcRow = mRow(d, ML_BODY_GRAVCOMP, w)
    let massRow = mRow(d, ML_BODY_MASS, w)
    let xiOff = w * nbody * 3
    let comOff = w * nbody * 3
    for b in 1 ..< nbody:
      let gc = bodyGravcomp[gcRow + b]
      if gc == 0.0'f32:
        continue
      let mass = bodyMass[massRow + b] * gc
      let fx = -gx * mass; let fy = -gy * mass; let fz = -gz * mass
      let root = int(bodyRootid[b])
      let ox = xipos[xiOff + b * 3] - subtreeCom[comOff + root * 3]
      let oy = xipos[xiOff + b * 3 + 1] - subtreeCom[comOff + root * 3 + 1]
      let oz = xipos[xiOff + b * 3 + 2] - subtreeCom[comOff + root * 3 + 2]
      for df in 0 ..< nv:
        if bodyIsdof[b * isdofStride + df] == 0:
          continue
        let c = cdOff + df * 6
        let ax = cdof[c]; let ay = cdof[c + 1]; let az = cdof[c + 2]
        let jx = cdof[c + 3] + (ay * oz - az * oy)
        let jy = cdof[c + 4] + (az * ox - ax * oz)
        let jz = cdof[c + 5] + (ax * oy - ay * ox)
        qfrcGravcomp[gcOff + df] += jx * fx + jy * fy + jz * fz

  let jntActgravcomp = toPtr[int32](d.jntActgravcomp)
  let dofJntid = toPtr[int32](d.dofJntid)
  if gravityEnabled and (d.flagsBits and StepFlagGravcomp) != 0:
    for df in 0 ..< nv:
      var p = qfrcSpring[spOff + df] + qfrcDamper[dmOff + df]
      if jntActgravcomp[int(dofJntid[df])] == 0:
        p += qfrcGravcomp[gcOff + df]
      qfrcPassive[paOff + df] = p
  else:
    for df in 0 ..< nv:
      qfrcPassive[paOff + df] = qfrcSpring[spOff + df] + qfrcDamper[dmOff + df]

  # 9. RNE (cacc, cfrc_int, qfrc_bias)
  let cacc = toPtr[float32](d.cacc)
  let cfrcInt = toPtr[float32](d.cfrcInt)
  let cinert = toPtr[float32](d.cinert)
  let qfrcBias = toPtr[float32](d.qfrcBias)
  let bodyDofnum = toPtr[int32](d.bodyDofnum)
  let dofBodyid = toPtr[int32](d.dofBodyid)
  let bodyTree = toPtr[int32](d.bodyTree)
  let treeOffsets = toPtr[int32](d.treeOffsets)
  let qbOff = w * int(d.qfrcBiasStride)
  for c in 0 ..< 6: cacc[cvOff + c] = 0.0'f32
  if gravityEnabled:
    let gravity = toPtr[float32](d.optGravity)
    let gRow = mRow(d, ML_GRAVITY, w)
    for c in 0 ..< 3: cacc[cvOff + 3 + c] = -gravity[gRow + c]
  for branch in 0 ..< nbranch:
    let start = int(bodyBranchStart[branch])
    let stop = int(bodyBranchStart[branch + 1])
    if start >= stop:
      continue
    let pid = int(bodyParentid[int(bodyBranches[start])])
    var local: array[6, float32]
    for c in 0 ..< 6: local[c] = cacc[cvOff + pid * 6 + c]
    for i in start ..< stop:
      let bodyid = int(bodyBranches[i])
      let dnum = int(bodyDofnum[bodyid])
      let dadr = int(bodyDofadr[bodyid])
      for j in 0 ..< dnum:
        let k = 6 * (dadr + j)
        let qv = qvel[qvOff + dadr + j]
        for c in 0 ..< 6: local[c] += cdofDot[cdOff + k + c] * qv
      for c in 0 ..< 6: cacc[cvOff + bodyid * 6 + c] = local[c]
  for c in 0 ..< 6: cfrcInt[cvOff + c] = 0.0'f32
  let cinOff = w * nbody * 10
  for bodyid in 1 ..< nbody:
    let bo = cvOff + bodyid * 6
    let io = cinOff + bodyid * 10
    var ca, cv: array[6, float32]
    for c in 0 ..< 6:
      ca[c] = cacc[bo + c]
      cv[c] = cvel[bo + c]
    let frc = inertVecArr(cinert, io, ca)
    let tmp = inertVecArr(cinert, io, cv)
    let mcf = motionCrossForce(cv, tmp)
    for c in 0 ..< 6: cfrcInt[bo + c] = frc[c] + mcf[c]
  for level in countdown(nlevels - 1, 0):
    for node in int(treeOffsets[level]) ..< int(treeOffsets[level + 1]):
      let bodyid = int(bodyTree[node])
      if bodyid == 0:
        continue
      let pid = int(bodyParentid[bodyid])
      for c in 0 ..< 6: cfrcInt[cvOff + pid * 6 + c] += cfrcInt[cvOff + bodyid * 6 + c]
  for df in 0 ..< nv:
    let bodyid = int(dofBodyid[df])
    let cfOff = cvOff + bodyid * 6
    var acc = 0.0'f32
    for c in 0 ..< 6: acc += cdof[cdOff + df * 6 + c] * cfrcInt[cfOff + c]
    qfrcBias[qbOff + df] = acc

  # 10. Actuation (actuator_force, qfrc_actuator)
  let qfrcActuator = toPtr[float32](d.qfrcActuator)
  let actForce = toPtr[float32](d.actuatorForce)
  let qactOff = w * int(d.qfrcActuatorStride)
  zeroMem(addr qfrcActuator[qactOff], nv * sizeof(float32))
  if nu == 0 or (disableflags and DisableActuation) != 0:
    if nu > 0:
      zeroMem(addr actForce[w * nu], nu * sizeof(float32))
  else:
    let ctrl = toPtr[float32](d.ctrl)
    let ctrladr = toPtr[int32](d.actuatorCtrladr)
    let ctrllimited = toPtr[bool](d.actuatorCtrllimited)
    let forcelimited = toPtr[bool](d.actuatorForcelimited)
    let gaintype = toPtr[int32](d.actuatorGaintype)
    let biastype = toPtr[int32](d.actuatorBiastype)
    let ctrlRange = toPtr[float32](d.actuatorCtrlrange)
    let gainprm = toPtr[float32](d.actuatorGainprm)
    let biasprm = toPtr[float32](d.actuatorBiasprm)
    let forcerange = toPtr[float32](d.actuatorForcerange)
    let jntActfrclimited = toPtr[bool](d.jntActfrclimited)
    let jntActfrcrange = toPtr[float32](d.jntActfrcrange)
    let actLen = toPtr[float32](d.actuatorLength)
    let actVel = toPtr[float32](d.actuatorVelocity)
    let actMom = toPtr[float32](d.actuatorMoment)
    let momCol = toPtr[int32](d.momentColind)
    let clampDis = (disableflags and DisableClampctrl) != 0
    let ctrlOff = (w mod int(d.ctrlWorlds)) * int(d.ctrlStride)
    let crRow = mRow(d, ML_ACT_CTRLRANGE, w)
    let gpRow = mRow(d, ML_ACT_GAINPRM, w)
    let bpRow = mRow(d, ML_ACT_BIASPRM, w)
    let frRow = mRow(d, ML_ACT_FORCERANGE, w)
    let arRow = mRow(d, ML_JNT_ACTFRCRANGE, w)
    let uOff = w * nu

    for actid in 0 ..< nu:
      let uadr = int(ctrladr[actid])
      var u = ctrl[ctrlOff + uadr]
      if ctrllimited[uadr] and not clampDis:
        let lo = ctrlRange[crRow + uadr * 2]
        let hi = ctrlRange[crRow + uadr * 2 + 1]
        if u < lo: u = lo
        elif u > hi: u = hi
      let length = actLen[uOff + actid]
      let vel = actVel[uOff + actid]
      var gain = gainprm[gpRow + actid * 10]
      if gaintype[actid] == 1'i32:  # GainType.AFFINE
        gain = gain + gainprm[gpRow + actid * 10 + 1] * length + gainprm[gpRow + actid * 10 + 2] * vel
      var bias = 0.0'f32
      if biastype[actid] == 1'i32:  # BiasType.AFFINE
        bias = biasprm[bpRow + actid * 10] + biasprm[bpRow + actid * 10 + 1] * length + biasprm[bpRow + actid * 10 + 2] * vel
      var force = if biastype[actid] == 0'i32: gain * u else: gain * u + bias
      if forcelimited[actid]:
        let lo = forcerange[frRow + actid * 2]
        let hi = forcerange[frRow + actid * 2 + 1]
        if force < lo: force = lo
        elif force > hi: force = hi
      actForce[uOff + actid] = force
      let col = int(momCol[uOff + actid])
      qfrcActuator[qactOff + col] += actMom[uOff + actid] * force

    for df in 0 ..< nv:
      let jntid = int(dofJntid[df])
      var qf = qfrcActuator[qactOff + df]
      if gravityEnabled and jntActgravcomp[jntid] != 0:
        qf += qfrcGravcomp[gcOff + df]
      if jntActfrclimited[jntid]:
        let lo = jntActfrcrange[arRow + jntid * 2]
        let hi = jntActfrcrange[arRow + jntid * 2 + 1]
        if qf < lo: qf = lo
        elif qf > hi: qf = hi
      qfrcActuator[qactOff + df] = qf

  # 11. Acceleration (qfrc_smooth, xfrc_accumulate, factor_solve_i)
  let qfrcApplied = toPtr[float32](d.qfrcApplied)
  let xfrcApplied = toPtr[float32](d.xfrcApplied)
  let qsOff = w * int(d.qfrcSmoothStride)
  let qappOff = w * int(d.qfrcAppliedStride)
  for df in 0 ..< nv:
    qfrcSmooth[qsOff + df] =
      qfrcPassive[paOff + df] - qfrcBias[qbOff + df] + qfrcActuator[qactOff + df] + qfrcApplied[qappOff + df]

  let xfOff = w * int(d.xfrcAppliedStride)
  let xfLen = nbody * 6
  var xfrcAny = false
  var xk = 0
  when defined(arm64) or defined(aarch64):
    var accOr = vreinterpretq_u32_f32(vdupq_n_f32(0.0'f32))
    while xk + 4 <= xfLen:
      let fv = vld1q_f32(addr xfrcApplied[xfOff + xk])
      # Clear sign bit (-0.0f is still zero) by doubling in uint32 or checking raw float afterwards
      accOr = vorrq_u32(accOr, vreinterpretq_u32_f32(fv))
      xk += 4
    if vmaxvq_u32(accOr) != 0'u32:
      for c in 0 ..< xk:
        if xfrcApplied[xfOff + c] != 0.0'f32:
          xfrcAny = true
          break
  while not xfrcAny and xk < xfLen:
    if xfrcApplied[xfOff + xk] != 0.0'f32:
      xfrcAny = true
      break
    inc xk
  if xfrcAny:
    let bodyRootid = toPtr[int32](d.bodyRootid)
    let xiOff = w * nbody * 3
    let comOff = w * nbody * 3
    for df in 0 ..< nv:
      var accumul = 0.0'f32
      let c0 = cdof[cdOff + df * 6]; let c1 = cdof[cdOff + df * 6 + 1]; let c2 = cdof[cdOff + df * 6 + 2]
      let c3 = cdof[cdOff + df * 6 + 3]; let c4 = cdof[cdOff + df * 6 + 4]; let c5 = cdof[cdOff + df * 6 + 5]
      let dofbodyid = int(dofBodyid[df])
      for b in 0 ..< nbody:
        var zero = true
        for c in 0 ..< 6:
          if xfrcApplied[xfOff + b * 6 + c] != 0.0'f32:
            zero = false
            break
        if zero:
          continue
        var p = b
        while p != 0 and p != dofbodyid:
          p = int(bodyParentid[p])
        if p == 0:
          continue
        let root = int(bodyRootid[b])
        let ox = xipos[xiOff + b * 3] - subtreeCom[comOff + root * 3]
        let oy = xipos[xiOff + b * 3 + 1] - subtreeCom[comOff + root * 3 + 1]
        let oz = xipos[xiOff + b * 3 + 2] - subtreeCom[comOff + root * 3 + 2]
        let cx = c1 * oz - c2 * oy
        let cy = c2 * ox - c0 * oz
        let cz = c0 * oy - c1 * ox
        accumul +=
          c3 * xfrcApplied[xfOff + b * 6] + c4 * xfrcApplied[xfOff + b * 6 + 1] + c5 * xfrcApplied[xfOff + b * 6 + 2] +
          c0 * xfrcApplied[xfOff + b * 6 + 3] + c1 * xfrcApplied[xfOff + b * 6 + 4] + c2 * xfrcApplied[xfOff + b * 6 + 5] +
          cx * xfrcApplied[xfOff + b * 6] + cy * xfrcApplied[xfOff + b * 6 + 1] + cz * xfrcApplied[xfOff + b * 6 + 2]
      qfrcSmooth[qsOff + df] += accumul

  var mRowEndEnv {.noinit.}: array[512, int32]
  let mRowEndPtr = cast[ptr UncheckedArray[int32]](addr mRowEndEnv[0])
  let singleFullM = stepFactorSolveTiles(
    d, w, M, qfrcSmooth, int(d.qfrcSmoothStride),
    toPtr[float32](d.qLD), toPtr[float32](d.qLDiagInv), qaccSmooth,
    qldLen, nv, int(d.qaccSmoothStride), bxL, mRowEndPtr, writeQld = false,
  )

  # 12. Constraint Solver (Newton, pyramidal)
  let warmstart = (disableflags and DisableWarmstart) == 0
  let solverNiterArr = toPtr[int32](d.solverNiter)
  if njmax == 0:
    copyMem(addr qacc[qaOff], addr qaccSmooth[w * int(d.qaccSmoothStride)], nv * sizeof(float32))
    solverNiterArr[w] = 0'i32
  elif isSparse:
    newtonSolveSparseWorld(
      w, nv, nvPad, njmax, nC, njmaxNnz, int(d.optIterations), int(d.lsIterations),
      int(d.groupsPerWorld), int(d.slotsPerWorld),
      mLead(d, ML_TOLERANCE), mLead(d, ML_LS_TOLERANCE), mLead(d, ML_MEANINERTIA),
      int(d.qfrcSmoothStride), int(d.qaccSmoothStride), int(d.qaccWarmstartStride),
      int(d.qaccStride), int(d.qfrcConstraintStride), int(d.maStride),
      warmstart,
      toPtr[float32](d.optTolerance), toPtr[float32](d.optLsTolerance), toPtr[float32](d.statMeaninertia),
      toPtr[int32](d.mColind), toPtr[int32](d.mHinitI),
      toPtr[int32](d.mMulmRowadr), toPtr[int32](d.mMulmCol), toPtr[int32](d.mMulmMadr),
      neArr, nfArr, nefcArr, solverNiterArr, overflow,
      efcJtdajAdr, efcJtdajNrow, efcJtdajNblock, efcJRowadr, efcJRownnz, efcJColind,
      M, qfrcSmooth, qaccSmooth, qaccWarmstart, qacc, qfrcConstraint,
      efcJ, efcD, efcAref, efcFrictionloss, toPtr[float32](d.efcForce), efcMa,
      toPtr[int32](d.efcState),
      hLocal, factorPtr, jarefL, jvL, searchL, mvL, gradL, quadChangedL,
    )
  else:
    # Dense L1-resident Newton solve (jLocal + rowNnzL/rowColsL already in L1D!)
    let ne = 0
    let nf = int(nfCnt)
    let nefc = min(njmax, int(nefcCnt))
    let nenf = min(nf, nefc)
    let qasOff = w * int(d.qaccSmoothStride)
    let qawOff = w * int(d.qaccWarmstartStride)
    let qcOff = w * int(d.qfrcConstraintStride)
    let maOff = w * int(d.maStride)
    let mOff = w * nC
    let mColind = toPtr[int32](d.mColind)
    let mHinitI = toPtr[int32](d.mHinitI)
    let mMulmRowadr = toPtr[int32](d.mMulmRowadr)
    let mMulmCol = toPtr[int32](d.mMulmCol)
    let mMulmMadr = toPtr[int32](d.mMulmMadr)
    let efcForce = toPtr[float32](d.efcForce)
    let efcState = toPtr[int32](d.efcState)
    let optTol = toPtr[float32](d.optTolerance)
    let optLsTol = toPtr[float32](d.optLsTolerance)
    let statMi = toPtr[float32](d.statMeaninertia)
    let nTol = mLead(d, ML_TOLERANCE)
    let nLsTol = mLead(d, ML_LS_TOLERANCE)
    let nMean = mLead(d, ML_MEANINERTIA)
    let optIterations = int(d.optIterations)
    let lsIterations = int(d.lsIterations)
    var jrow {.noinit.}: array[JRowMax, float32]
    var hRowEndEnv {.noinit.}: array[512, int32]
    let hRowEndPtr = cast[ptr UncheckedArray[int32]](addr hRowEndEnv[0])

    if warmstart and int(nefcCnt) > 0:
      copyMem(addr qacc[qaOff], addr qaccWarmstart[qawOff], nv * sizeof(float32))
    else:
      copyMem(addr qacc[qaOff], addr qaccSmooth[qasOff], nv * sizeof(float32))

    var solverNiter = 0'i32
    var searchUnchanged = false
    var lsExhausted = false

    for efcid in 0 ..< nefc:
      let jRow = efcid * nvPad
      let rn = int(rowNnzL[efcid])
      let cBase = efcid * nv
      var jr = 0.0'f32
      for k in 0 ..< rn:
        let col = int(rowColsL[cBase + k])
        jr += jLocal[jRow + col] * qacc[qaOff + col]
      jarefL[efcid] = jr - efcAref[efcOff + efcid]

    for i in 0 ..< nv:
      var acc = 0.0'f32
      for k in int(mMulmRowadr[i]) ..< int(mMulmRowadr[i + 1]):
        acc += M[mOff + int(mMulmMadr[k])] * qacc[qaOff + int(mMulmCol[k])]
      efcMa[maOff + i] = acc

    var nQuad = 0
    zeroMem(addr qfrcConstraint[qcOff], nv * sizeof(float32))
    for efcid in 0 ..< nefc:
      let dVal = efcD[efcOff + efcid]
      let fVal = if efcid >= ne and efcid < nenf: efcFrictionloss[efcOff + efcid] else: 0.0'f32
      let (force, state) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], dVal, fVal)
      efcForce[efcOff + efcid] = force
      efcState[efcOff + efcid] = state
      if state == Quadratic:
        inc nQuad
      if force != 0.0'f32:
        let jRow = efcid * nvPad
        let rn = int(rowNnzL[efcid])
        let cBase = efcid * nv
        for k in 0 ..< rn:
          let col = int(rowColsL[cBase + k])
          qfrcConstraint[qcOff + col] += force * jLocal[jRow + col]

    var gDot = 0.0'f32
    for i in 0 ..< nv:
      let g = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - qfrcConstraint[qcOff + i]
      gradL[i] = g
      gDot += g * g
    var gradScale = 1.0'f32

    var hBuilt = false
    var usingBx = false
    for i in 0 ..< nv: searchL[i] = gradL[i]

    if nQuad == 0 and singleFullM:
      usingBx = true
      choleskySolveEnv(bxL, nv, nv, searchL, mRowEndPtr)
    else:
      hBuilt = true
      zeroMem(hLocal, nv * nvPad * sizeof(float32))
      for e in 0 ..< nC:
        let mVal = M[mOff + e]
        if mVal != 0.0'f32:
          hLocal[int(mColind[e]) * nvPad + int(mHinitI[e])] += mVal

      for efcid in 0 ..< nefc:
        if efcState[efcOff + efcid] != Quadratic:
          continue
        let dk = efcD[efcOff + efcid]
        if dk == 0.0'f32:
          continue
        let rn = int(rowNnzL[efcid])
        if rn == 0:
          continue
        let jk = efcid * nvPad
        let cBase = efcid * nv
        let cMax = int(rowColsL[cBase + rn - 1]) + 1
        when defined(arm64) or defined(aarch64):
          for ki in 0 ..< rn:
            let i = int(rowColsL[cBase + ki])
            let ji = dk * jLocal[jk + i]
            if ji == 0.0'f32: continue
            let hRow = i * nvPad
            if (rn - ki) * 2 >= cMax - i:
              var j = i
              let jiVec = vdupq_n_f32(ji)
              while j + 4 <= cMax:
                let hv = vld1q_f32(addr hLocal[hRow + j])
                let jv = vld1q_f32(addr jLocal[jk + j])
                vst1q_f32(addr hLocal[hRow + j], vaddq_f32(hv, vmulq_f32(jiVec, jv)))
                j += 4
              while j < cMax:
                hLocal[hRow + j] += ji * jLocal[jk + j]
                inc j
            else:
              for kj in ki ..< rn:
                let jj = int(rowColsL[cBase + kj])
                hLocal[hRow + jj] += ji * jLocal[jk + jj]
        else:
          if rn <= JRowMax:
            for k in 0 ..< rn: jrow[k] = jLocal[jk + int(rowColsL[cBase + k])]
            for ki in 0 ..< rn:
              let ji = dk * jrow[ki]
              if ji == 0.0'f32: continue
              let hRow = int(rowColsL[cBase + ki]) * nvPad
              for kj in ki ..< rn:
                hLocal[hRow + int(rowColsL[cBase + kj])] += ji * jrow[kj]
          else:
            for ki in 0 ..< rn:
              let i = int(rowColsL[cBase + ki])
              let ji = dk * jLocal[jk + i]
              if ji == 0.0'f32: continue
              let hRow = i * nvPad
              for kj in ki ..< rn:
                let jj = int(rowColsL[cBase + kj])
                hLocal[hRow + jj] += ji * jLocal[jk + jj]

      for i in 0 ..< nv:
        let rowOff = i * nvPad + i
        copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
      choleskyFactorizeEnv(factorPtr, nv, nvPad, hRowEndPtr)
      choleskySolveEnv(factorPtr, nv, nvPad, searchL, hRowEndPtr)

    var searchDot = 0.0'f32
    var newtonDecrement = 0.0'f32
    for i in 0 ..< nv:
      let xi = searchL[i]
      searchDot += xi * xi
      newtonDecrement += gradL[i] * xi
      searchL[i] = -xi

    let tolerance = optTol[w mod nTol]
    let meaninertia = statMi[w mod nMean]
    let invScale = 1.0'f32 / (meaninertia * float32(nv))

    for iter in 0 ..< optIterations:
      if not searchUnchanged:
        for i in 0 ..< nv:
          var acc = 0.0'f32
          for k in int(mMulmRowadr[i]) ..< int(mMulmRowadr[i + 1]):
            acc += M[mOff + int(mMulmMadr[k])] * searchL[int(mMulmCol[k])]
          mvL[i] = acc
        for efcid in 0 ..< nefc:
          let jRow = efcid * nvPad
          let rn = int(rowNnzL[efcid])
          let cBase = efcid * nv
          var jvVal = 0.0'f32
          for k in 0 ..< rn:
            let col = int(rowColsL[cBase + k])
            jvVal += jLocal[jRow + col] * searchL[col]
          jvL[efcid] = jvVal

      var improvement = 0.0'f32
      var alphaVal = 0.0'f32
      linesearchPyramidalLocal(
        w, ne, nf, nefc, nv, lsIterations,
        nTol, nLsTol, nMean, int(d.qfrcSmoothStride), int(d.qaccStride), int(d.maStride),
        true, false,
        optTol, optLsTol, statMi,
        qfrcSmooth, efcD, efcFrictionloss, efcOff,
        jarefL, searchL, mvL, jvL, searchDot,
        qacc, efcMa, overflow,
        improvement, alphaVal, lsExhausted,
      )

      var quadChanged = 0
      var stateChanged = if lsExhausted: 1'i32 else: 0'i32
      for efcid in 0 ..< nefc:
        let oldState = efcState[efcOff + efcid]
        let dVal = efcD[efcOff + efcid]
        let fVal = if efcid >= ne and efcid < nenf: efcFrictionloss[efcOff + efcid] else: 0.0'f32
        let (force, newState) = evalPyramidalRow(efcid, ne, nenf, jarefL[efcid], dVal, fVal)
        efcForce[efcOff + efcid] = force
        efcState[efcOff + efcid] = newState
        if (oldState == Quadratic) != (newState == Quadratic):
          quadChangedL[quadChanged] = int32(efcid)
          inc quadChanged
        if oldState != newState:
          inc stateChanged

      if stateChanged == 0:
        searchUnchanged = true
        let sigma = gradScale
        let newSigma = sigma - alphaVal
        let ratio = if sigma != 0.0'f32: newSigma / sigma else: 0.0'f32
        let ratioSq = ratio * ratio
        gDot *= ratioSq
        newtonDecrement *= ratioSq
        gradScale = newSigma
      else:
        searchUnchanged = false
        gradScale = 1.0'f32
        zeroMem(addr qfrcConstraint[qcOff], nv * sizeof(float32))
        for efcid in 0 ..< nefc:
          let force = efcForce[efcOff + efcid]
          if force != 0.0'f32:
            let jRow = efcid * nvPad
            let rn = int(rowNnzL[efcid])
            let cBase = efcid * nv
            for k in 0 ..< rn:
              let col = int(rowColsL[cBase + k])
              qfrcConstraint[qcOff + col] += force * jLocal[jRow + col]

        var gDotIter = 0.0'f32
        for i in 0 ..< nv:
          let g = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - qfrcConstraint[qcOff + i]
          gradL[i] = g
          gDotIter += g * g
        gDot = gDotIter

        let earlyImpr = improvement * invScale
        let earlyGrad = sqrt(gDot) * invScale
        let earlyDone =
          (alphaVal == 0.0'f32) or
          (earlyImpr > 0.0'f32 and earlyImpr < tolerance) or
          (earlyGrad < tolerance)
        if earlyDone or int(solverNiter) + 1 == optIterations:
          solverNiter += 1
          if not earlyDone:
            overflow[w] = overflow[w] or OverflowIterations
          break

        if quadChanged > 0:
          if not hBuilt:
            hBuilt = true
            zeroMem(hLocal, nv * nvPad * sizeof(float32))
            for e in 0 ..< nC:
              let mVal = M[mOff + e]
              if mVal != 0.0'f32:
                hLocal[int(mColind[e]) * nvPad + int(mHinitI[e])] += mVal
          usingBx = false
          for cIdx in 0 ..< quadChanged:
            let efcid = int(quadChangedL[cIdx])
            let dVal = efcD[efcOff + efcid]
            let dk = if efcState[efcOff + efcid] == Quadratic: dVal else: -dVal
            if dk == 0.0'f32: continue
            let rn = int(rowNnzL[efcid])
            if rn == 0: continue
            let jk = efcid * nvPad
            let cBase = efcid * nv
            let cMax = int(rowColsL[cBase + rn - 1]) + 1
            when defined(arm64) or defined(aarch64):
              for ki in 0 ..< rn:
                let i = int(rowColsL[cBase + ki])
                let ji = dk * jLocal[jk + i]
                if ji == 0.0'f32: continue
                let hRow = i * nvPad
                if (rn - ki) * 2 >= cMax - i:
                  var j = i
                  let jiVec = vdupq_n_f32(ji)
                  while j + 4 <= cMax:
                    let hv = vld1q_f32(addr hLocal[hRow + j])
                    let jv = vld1q_f32(addr jLocal[jk + j])
                    vst1q_f32(addr hLocal[hRow + j], vaddq_f32(hv, vmulq_f32(jiVec, jv)))
                    j += 4
                  while j < cMax:
                    hLocal[hRow + j] += ji * jLocal[jk + j]
                    inc j
                else:
                  for kj in ki ..< rn:
                    let jj = int(rowColsL[cBase + kj])
                    hLocal[hRow + jj] += ji * jLocal[jk + jj]
            else:
              for ki in 0 ..< rn:
                let i = int(rowColsL[cBase + ki])
                let ji = dk * jLocal[jk + i]
                if ji == 0.0'f32: continue
                let hRow = i * nvPad
                for kj in ki ..< rn:
                  let jj = int(rowColsL[cBase + kj])
                  hLocal[hRow + jj] += ji * jLocal[jk + jj]
          for i in 0 ..< nv:
            let rowOff = i * nvPad + i
            copyMem(addr factorPtr[rowOff], addr hLocal[rowOff], (nv - i) * sizeof(float32))
          choleskyFactorizeEnv(factorPtr, nv, nvPad, hRowEndPtr)

        for i in 0 ..< nv: searchL[i] = gradL[i]
        if usingBx:
          choleskySolveEnv(bxL, nv, nv, searchL, mRowEndPtr)
        else:
          choleskySolveEnv(factorPtr, nv, nvPad, searchL, hRowEndPtr)

        var sdIter = 0.0'f32
        var ndIter = 0.0'f32
        for i in 0 ..< nv:
          let xi = searchL[i]
          sdIter += xi * xi
          ndIter += gradL[i] * xi
          searchL[i] = -xi
        searchDot = sdIter
        newtonDecrement = ndIter

      solverNiter += 1
      let impr = improvement * invScale
      let gradNorm = sqrt(gDot) * invScale
      let modelImpr = 0.5'f32 * newtonDecrement * invScale
      let isDone =
        (alphaVal == 0.0'f32) or
        (impr > 0.0'f32 and impr < tolerance) or
        (gradNorm < tolerance) or
        (modelImpr < tolerance)
      if isDone or int(solverNiter) == optIterations:
        if not isDone and int(solverNiter) == optIterations:
          overflow[w] = overflow[w] or OverflowIterations
        break

    solverNiterArr[w] = solverNiter
    for i in 0 ..< nv:
      qfrcConstraint[qcOff + i] = efcMa[maOff + i] - qfrcSmooth[qsOff + i] - gradScale * gradL[i]

  # 13. Euler Integration (implicit damping when enabled) + Advance + Time + Warmstart
  var qaccAdv = qacc
  var qaccAdvOff = qaOff
  if (disableflags and (DisableEulerdamp or DisableDamper)) == 0:
    let dofDamping = toPtr[float32](d.dofDamping)
    let dofDampPoly = toPtr[float32](d.dofDampingPoly)
    let mRownnz = toPtr[int32](d.mRownnz)
    let mRowadr = toPtr[int32](d.mRowadr)
    let dmRow = mRow(d, ML_DOF_DAMPING, w)
    let dpRow = mRow(d, ML_DOF_DAMPPOLY, w)
    copyMem(addr mDampL[0], addr M[w * nC], nC * sizeof(float32))
    for i in 0 ..< nv:
      let damp = dofDamping[dmRow + i]
      let dp0 = dofDampPoly[dpRow + i * 2]
      let dp1 = dofDampPoly[dpRow + i * 2 + 1]
      let deriv = polyForceDeriv(damp, dp0, dp1, qvel[qvOff + i], true)
      let adr = int(mRowadr[i]) + int(mRownnz[i]) - 1
      mDampL[adr] += dt * deriv
    discard stepFactorSolveTiles(
      d, 0, mDampL, at(efcMa, w * int(d.maStride)), 0,
      qldScratchL, diagScratchL, qaccEulL,
      0, 0, 0, bxL, mRowEndPtr, writeQld = false,
    )
    qaccAdv = qaccEulL
    qaccAdvOff = 0

  for df in 0 ..< nv:
    qvel[qvOff + df] += qaccAdv[qaccAdvOff + df] * dt

  let jntQposadr = toPtr[int32](d.jntQposadr)
  let jntDofadr = toPtr[int32](d.jntDofadr)
  for jnt in 0 ..< njnt:
    let jt = jntType[jnt]
    let qadr = int(jntQposadr[jnt])
    let dadr = int(jntDofadr[jnt])
    if jt == JointTypeFree:
      qpos[qpOff + qadr] += qvel[qvOff + dadr] * dt
      qpos[qpOff + qadr + 1] += qvel[qvOff + dadr + 1] * dt
      qpos[qpOff + qadr + 2] += qvel[qvOff + dadr + 2] * dt
      let q = kgQuat(qpos, qpOff + qadr + 3)
      let vang = kgVec3(qvel, qvOff + dadr + 3)
      let qn = quatIntegrate(q, vang, dt)
      qpos[qpOff + qadr + 3] = qn[0]; qpos[qpOff + qadr + 4] = qn[1]
      qpos[qpOff + qadr + 5] = qn[2]; qpos[qpOff + qadr + 6] = qn[3]
    elif jt == JointTypeBall:
      let q = kgQuat(qpos, qpOff + qadr)
      let vang = kgVec3(qvel, qvOff + dadr)
      let qn = quatIntegrate(q, vang, dt)
      qpos[qpOff + qadr] = qn[0]; qpos[qpOff + qadr + 1] = qn[1]
      qpos[qpOff + qadr + 2] = qn[2]; qpos[qpOff + qadr + 3] = qn[3]
    else:
      qpos[qpOff + qadr] += dt * qvel[qvOff + dadr]

  timeArr[w] = timeArr[w] + dt
  if int(nefcCnt) > njmax:
    overflow[w] = overflow[w] or OverflowNeFc
  elif int(nefcCnt) > 0 and isSparse and int(efcNnzCnt) > njmaxNnz:
    overflow[w] = overflow[w] or OverflowNjmaxNnz

  copyMem(addr qaccWarmstart[w * int(d.qaccWarmstartStride)], addr qacc[qaOff], nv * sizeof(float32))

proc stepFusedWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let rc = cast[ptr StepRunCtx](arg)
  let d = rc.d
  let nworld = int(d.nworld)
  let nv = int(d.nv)
  let nvPad = int(d.nvPad)
  let njmax = max(1, int(d.njmax))
  let nC = max(1, int(d.nC))
  let qldLen = max(1, int(d.qldLen))
  let ntree = max(1, int(d.ntree))
  let maxArea = max(1, nv * nv)
  let isSparse = (d.flagsBits and StepFlagSparse) != 0
  let jLen = if isSparse: 1 else: njmax * max(1, nvPad)
  let conCap = max(1, rc.conCap)

  let fltNeed =
    2 * nv * nvPad + jLen + 2 * njmax + 3 * nv + maxArea + nC + qldLen + 2 * nv + 7 * nv + 4 * ntree +
    conCap * FusedConFltStride
  let fScr = scratchNoZero(stepThreadFlt, fltNeed)
  var fo = 0
  let hLocal = at(fScr, fo); fo += nv * nvPad
  let factorPtr = at(fScr, fo); fo += nv * nvPad
  let jLocal = at(fScr, fo); fo += jLen
  let jarefL = at(fScr, fo); fo += njmax
  let jvL = at(fScr, fo); fo += njmax
  let searchL = at(fScr, fo); fo += nv
  let mvL = at(fScr, fo); fo += nv
  let gradL = at(fScr, fo); fo += nv
  let bxL = at(fScr, fo); fo += maxArea
  let mDampL = at(fScr, fo); fo += nC
  let qldScratchL = at(fScr, fo); fo += qldLen
  let diagScratchL = at(fScr, fo); fo += nv
  let qaccEulL = at(fScr, fo); fo += nv
  let projL = at(fScr, fo); fo += 7 * nv
  let treeCenterL = at(fScr, fo); fo += 3 * ntree
  let treeRadL = at(fScr, fo); fo += ntree
  let conFL = at(fScr, fo); fo += conCap * FusedConFltStride

  let treeOvInts = (ntree * ntree + 3) div 4
  let intNeed = 2 * njmax + njmax * max(1, nv) + conCap * FusedConIntStride + treeOvInts
  let iScr = scratchIntNoZero(stepThreadInt, intNeed)
  var io = 0
  let quadChangedL = cast[ptr UncheckedArray[int32]](addr iScr[io]); io += njmax
  let rowNnzL = cast[ptr UncheckedArray[int32]](addr iScr[io]); io += njmax
  let rowColsL = cast[ptr UncheckedArray[int32]](addr iScr[io]); io += njmax * max(1, nv)
  let conIL = cast[ptr UncheckedArray[int32]](addr iScr[io]); io += conCap * FusedConIntStride
  let treeOverlapL = cast[ptr UncheckedArray[uint8]](addr iScr[io])

  let startW = if rc.fromConstraintOnly: rc.firstOverflowWorld else: 0
  let remWorlds = nworld - startW
  let chunk = if remWorlds <= 64: 1 elif remWorlds <= 512: 2 else: 4

  while true:
    let first = startW + pool.nextTask.fetchAdd(chunk, moRelaxed)
    if first >= nworld:
      break
    if not rc.fromConstraintOnly and rc.capExceeded.load(moRelaxed) != 0:
      break
    let last = min(nworld, first + chunk)
    for w in first ..< last:
      if not rc.fromConstraintOnly:
        rc.wMaxCon[w] = int32(rc.conCap)
      stepWorldRun(
        rc, w, high(int),
        hLocal, factorPtr, jLocal, jarefL, jvL, searchL, mvL, gradL,
        bxL, mDampL, qldScratchL, diagScratchL, qaccEulL, projL, conFL,
        quadChangedL, rowNnzL, rowColsL, conIL, treeCenterL, treeRadL, treeOverlapL,
      )

proc stepScatterContactsWorker(arg: pointer, tid, nthreads: int) {.nimcall, gcsafe.} =
  let rc = cast[ptr StepRunCtx](arg)
  let d = rc.d
  let nworld = int(d.nworld)
  let naconmax = int(d.naconmax)
  let njmax = int(d.njmax)
  let nmaxdim = int(d.nmaxdim)
  let cDist = toPtr[float32](d.contactDist)
  let cPos = toPtr[float32](d.contactPos)
  let cFrame = toPtr[float32](d.contactFrame)
  let cMargin = toPtr[float32](d.contactIncludemargin)
  let cFric = toPtr[float32](d.contactFriction)
  let cSolref = toPtr[float32](d.contactSolref)
  let cSolrefFric = toPtr[float32](d.contactSolreffriction)
  let cSolimp = toPtr[float32](d.contactSolimp)
  let cAdh = toPtr[float32](d.contactAdhesion)
  let cDim = toPtr[int32](d.contactDim)
  let cGeom = toPtr[int32](d.contactGeom)
  let cEfcAddr = toPtr[int32](d.contactEfcAddress)
  let cWorld = toPtr[int32](d.contactWorldid)
  let cType = toPtr[int32](d.contactType)
  let cGci = toPtr[int32](d.contactGeomCollisionId)
  let efcIdArr = toPtr[int32](d.efcId)

  let chunk = max(1, (nworld + nthreads * 4 - 1) div (nthreads * 4))
  while true:
    let first = pool.nextTask.fetchAdd(chunk, moRelaxed)
    if first >= nworld:
      break
    let last = min(nworld, first + chunk)
    for w in first ..< last:
      let cnt = int(rc.wMaxCon[w])
      if cnt <= 0:
        continue
      let baseSlot = int(rc.wConBase[w])
      let aOff = int(rc.wArenaOff[w])
      let wConFBase = aOff * FusedConFltStride
      let wConIBase = aOff * FusedConIntStride
      let efcOff = w * njmax
      for lc in 0 ..< cnt:
        let slot = baseSlot + lc
        if slot >= naconmax:
          break
        let cf = wConFBase + lc * FusedConFltStride
        let ciOff = wConIBase + lc * FusedConIntStride
        cDist[slot] = rc.conFbuf[cf + 0]
        cPos[slot * 3] = rc.conFbuf[cf + 1]
        cPos[slot * 3 + 1] = rc.conFbuf[cf + 2]
        cPos[slot * 3 + 2] = rc.conFbuf[cf + 3]
        for k in 0 ..< 9: cFrame[slot * 9 + k] = rc.conFbuf[cf + 4 + k]
        cMargin[slot] = rc.conFbuf[cf + 13]
        for k in 0 ..< 5: cFric[slot * 5 + k] = rc.conFbuf[cf + 15 + k]
        cSolref[slot * 2] = rc.conFbuf[cf + 20]
        cSolref[slot * 2 + 1] = rc.conFbuf[cf + 21]
        cSolrefFric[slot * 2] = rc.conFbuf[cf + 22]
        cSolrefFric[slot * 2 + 1] = rc.conFbuf[cf + 23]
        for k in 0 ..< 5: cSolimp[slot * 5 + k] = rc.conFbuf[cf + 24 + k]
        cAdh[slot] = rc.conFbuf[cf + 29]
        cGci[slot] = int32(rc.conFbuf[cf + 30])
        let condim = int(rc.conIbuf[ciOff + 0])
        cDim[slot] = int32(condim)
        cGeom[slot * 2] = rc.conIbuf[ciOff + 1]
        cGeom[slot * 2 + 1] = rc.conIbuf[ciOff + 2]
        cWorld[slot] = int32(w)
        cType[slot] = rc.conIbuf[ciOff + 3]
        let baseEfc = int(rc.conIbuf[ciOff + 4])
        for k in 0 ..< nmaxdim:
          cEfcAddr[slot * nmaxdim + k] = -1'i32
        if baseEfc >= 0:
          let ndim = if condim == 1: 1 else: 2 * (condim - 1)
          for dim in 0 ..< min(ndim, nmaxdim):
            let efcid = baseEfc + dim
            if efcid < njmax:
              cEfcAddr[slot * nmaxdim + dim] = int32(efcid)
              efcIdArr[efcOff + efcid] = int32(slot)

proc stepEulerFused*(descAddr: uint64): void {.exportpy: "step_euler_fused".} =
  let d = cast[ptr StepEulerDesc](descAddr)
  let nworld = int(d.nworld)
  if nworld <= 0:
    return
  let nq = int(d.nq)
  let nv = int(d.nv)
  let naconmax = int(d.naconmax)
  let runCollision = (d.flagsBits and StepFlagCollision) != 0
  let perWorldSafe = naconmax div max(1, nworld)
  let needBackup = runCollision and (perWorldSafe < 32 or int(d.nxnPairs) > 2000)
  var conCap = if runCollision: max(128, min(512, perWorldSafe * 2 + 32)) else: 1
  var arenaCap = if runCollision: max(1024, naconmax + nworld * 16 + 256) else: 1

  if stepWorldMeta.len < nworld * 5:
    stepWorldMeta.setLen(nworld * 5)
  if needBackup:
    if stepBackupFlt.len < nworld * (nq + 2 * nv + 1):
      stepBackupFlt.setLen(nworld * (nq + 2 * nv + 1))
    if stepBackupOvf.len < nworld:
      stepBackupOvf.setLen(nworld)

  var rc: StepRunCtx
  while true:
    if runCollision:
      if stepConFbuf.len < arenaCap * FusedConFltStride:
        stepConFbuf.setLen(arenaCap * FusedConFltStride)
      if stepConIbuf.len < arenaCap * FusedConIntStride:
        stepConIbuf.setLen(arenaCap * FusedConIntStride)

    rc = StepRunCtx(
      d: d, conCap: conCap, arenaCap: arenaCap, needBackup: needBackup,
      fromConstraintOnly: false, firstOverflowWorld: nworld,
      conFbuf: (if runCollision: cast[ptr UncheckedArray[float32]](addr stepConFbuf[0]) else: nil),
      conIbuf: (if runCollision: cast[ptr UncheckedArray[int32]](addr stepConIbuf[0]) else: nil),
      wNcoll: cast[ptr UncheckedArray[int32]](addr stepWorldMeta[0]),
      wNcon: cast[ptr UncheckedArray[int32]](addr stepWorldMeta[nworld]),
      wMaxCon: cast[ptr UncheckedArray[int32]](addr stepWorldMeta[2 * nworld]),
      wConBase: cast[ptr UncheckedArray[int32]](addr stepWorldMeta[3 * nworld]),
      wArenaOff: cast[ptr UncheckedArray[int32]](addr stepWorldMeta[4 * nworld]),
      backupFlt: (if needBackup: cast[ptr UncheckedArray[float32]](addr stepBackupFlt[0]) else: nil),
      backupOvf: (if needBackup: cast[ptr UncheckedArray[int32]](addr stepBackupOvf[0]) else: nil),
    )
    rc.arenaUsed.store(0, moRelaxed)
    rc.capExceeded.store(0, moRelaxed)

    if pool == nil:
      initPool()
    runJob(stepFusedWorker, addr rc, nworld)

    if rc.capExceeded.load(moRelaxed) == 0:
      break
    if needBackup:
      let qpos = toPtr[float32](d.qpos)
      let qvel = toPtr[float32](d.qvel)
      let qws = toPtr[float32](d.qaccWarmstart)
      let timeArr = toPtr[float32](d.time)
      let overflow = toPtr[int32](d.overflow)
      for w in 0 ..< nworld:
        let bOff = w * (nq + 2 * nv + 1)
        copyMem(addr qpos[w * int(d.qposStride)], addr rc.backupFlt[bOff], nq * sizeof(float32))
        copyMem(addr qvel[w * int(d.qvelStride)], addr rc.backupFlt[bOff + nq], nv * sizeof(float32))
        copyMem(addr qws[w * int(d.qaccWarmstartStride)], addr rc.backupFlt[bOff + nq + nv], nv * sizeof(float32))
        timeArr[w] = rc.backupFlt[bOff + nq + 2 * nv]
        overflow[w] = rc.backupOvf[w]
    conCap *= 2
    arenaCap *= 2

  let ncollPtr = toPtr[int32](d.ncollision)
  let naconPtr = toPtr[int32](d.nacon)
  if not runCollision:
    if naconPtr != nil:
      naconPtr[0] = 0'i32
    return

  var totalColl = 0
  var totalCon = 0
  var firstOvf = nworld
  for w in 0 ..< nworld:
    let c0 = totalColl
    let k0 = totalCon
    rc.wConBase[w] = int32(k0)
    totalColl += int(rc.wNcoll[w])
    let rawCon = int(rc.wNcon[w])
    if c0 + int(rc.wNcoll[w]) > naconmax or k0 + rawCon > naconmax:
      if w < firstOvf:
        firstOvf = w
    let allowedCon = max(0, min(rawCon, naconmax - k0))
    rc.wMaxCon[w] = int32(allowedCon)
    totalCon += rawCon

  ncollPtr[0] = int32(totalColl)
  if firstOvf < nworld and needBackup:
    let qpos = toPtr[float32](d.qpos)
    let qvel = toPtr[float32](d.qvel)
    let qws = toPtr[float32](d.qaccWarmstart)
    let timeArr = toPtr[float32](d.time)
    let overflow = toPtr[int32](d.overflow)
    var runColl = 0
    var runCon = 0
    for w in 0 ..< nworld:
      if w >= firstOvf:
        let bOff = w * (nq + 2 * nv + 1)
        copyMem(addr qpos[w * int(d.qposStride)], addr rc.backupFlt[bOff], nq * sizeof(float32))
        copyMem(addr qvel[w * int(d.qvelStride)], addr rc.backupFlt[bOff + nq], nv * sizeof(float32))
        copyMem(addr qws[w * int(d.qaccWarmstartStride)], addr rc.backupFlt[bOff + nq + nv], nv * sizeof(float32))
        timeArr[w] = rc.backupFlt[bOff + nq + 2 * nv]
        overflow[w] = rc.backupOvf[w]
        let maxCollW = max(0, naconmax - runColl)
        if maxCollW < int(rc.wNcoll[w]):
          let nvPad = int(d.nvPad)
          let njmax = max(1, int(d.njmax))
          let nC = max(1, int(d.nC))
          let qldLen = max(1, int(d.qldLen))
          let ntree = max(1, int(d.ntree))
          let maxArea = max(1, nv * nv)
          let fltNeed = 2 * nv * nvPad + 1 + 2 * njmax + 3 * nv + maxArea + nC + qldLen + 2 * nv + 7 * nv + 4 * ntree + conCap * FusedConFltStride
          let fs = scratchNoZero(stepThreadFlt, fltNeed)
          let is2 = scratchIntNoZero(stepThreadInt, 2 * njmax + njmax * max(1, nv) + conCap * FusedConIntStride + ((ntree * ntree + 3) div 4))
          var fo = 0
          let hL = at(fs, fo); fo += nv * nvPad
          let fP = at(fs, fo); fo += nv * nvPad
          let jL = at(fs, fo); fo += 1
          let jrL = at(fs, fo); fo += njmax
          let jvL = at(fs, fo); fo += njmax
          let sL = at(fs, fo); fo += nv
          let mL = at(fs, fo); fo += nv
          let gL = at(fs, fo); fo += nv
          let bx = at(fs, fo); fo += maxArea
          let md = at(fs, fo); fo += nC
          let ql = at(fs, fo); fo += qldLen
          let dg = at(fs, fo); fo += nv
          let qe = at(fs, fo); fo += nv
          let pj = at(fs, fo); fo += 7 * nv
          let tc = at(fs, fo); fo += 3 * ntree
          let tr = at(fs, fo); fo += ntree
          let cFL = at(fs, fo)
          var io2 = 0
          let qcL = cast[ptr UncheckedArray[int32]](addr is2[io2]); io2 += njmax
          let rnL = cast[ptr UncheckedArray[int32]](addr is2[io2]); io2 += njmax
          let rcL = cast[ptr UncheckedArray[int32]](addr is2[io2]); io2 += njmax * max(1, nv)
          let cIL = cast[ptr UncheckedArray[int32]](addr is2[io2]); io2 += conCap * FusedConIntStride
          let toL = cast[ptr UncheckedArray[uint8]](addr is2[io2])
          rc.fromConstraintOnly = false
          stepWorldRun(
            addr rc, w, maxCollW,
            hL, fP, jL, jrL, jvL, sL, mL, gL, bx, md, ql, dg, qe, pj, cFL,
            qcL, rnL, rcL, cIL, tc, tr, toL,
            countOnly = true,
          )
      rc.wConBase[w] = int32(runCon)
      let allowed = max(0, min(int(rc.wNcon[w]), naconmax - runCon))
      rc.wMaxCon[w] = int32(allowed)
      runColl += int(rc.wNcoll[w])
      runCon += int(rc.wNcon[w])
    totalCon = runCon
    rc.fromConstraintOnly = true
    rc.firstOverflowWorld = firstOvf
    runJob(stepFusedWorker, addr rc, nworld - firstOvf)

  naconPtr[0] = int32(totalCon)
  if totalColl > naconmax or totalCon > naconmax:
    let overflow = toPtr[int32](d.overflow)
    var bits = 0'i32
    if totalColl > naconmax: bits = bits or OverflowBroadphase
    if totalCon > naconmax: bits = bits or OverflowNarrowphase
    for w in 0 ..< nworld:
      overflow[w] = overflow[w] or bits

  let storedCon = min(totalCon, naconmax)
  if storedCon > 0:
    runJob(stepScatterContactsWorker, addr rc, if storedCon >= 128: nworld else: 1)
