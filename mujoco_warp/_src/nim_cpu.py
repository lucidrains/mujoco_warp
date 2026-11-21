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

"""Optional Nim CPU fast paths for the dense solver kernels.

Warp's CPU backend executes ``wp.tile_*`` kernels with a single lane, so the
dense linear algebra kernels dominate the CPU step.  When ``nimporter_plus``
(and a Nim compiler) are available, the same computations run from compiled Nim
loops partitioned across cores.  Import is deferred and best-effort: any missing
dependency or compile failure falls back to the stock Warp kernels.
"""

import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import warp as wp

_OPS = None
_TRIED = False
_SKIP = set(filter(None, os.environ.get("MUJOCO_WARP_NIM_SKIP", "").split(",")))
_TREE_TABLES: dict[tuple, tuple[int, ...]] = {}
_TREE_ARRAYS: dict[tuple, tuple] = {}


def enabled(name: str) -> bool:
  """Whether the given op is not disabled via MUJOCO_WARP_NIM_SKIP."""
  return name not in _SKIP


def dense_worthy(nv_pad: int) -> bool:
  """Whether the dense solver is large enough to beat Warp's CPU tile emulation.

  Warp emulates ``wp.tile_*`` kernels with a single lane per block on CPU.  For
  sub-tile problems the per-call thread wakeup outweighs the kernel win, so the
  Nim path only engages once the dense blocks span a full 16-wide tile.
  """
  return nv_pad >= 16


def ptr(a) -> int:
  """Raw address of a warp array; empty arrays carry a null pointer."""
  return int(a.ptr or 0)


def is_contiguous(a) -> bool:
  """Whether a warp array is densely packed in row-major order."""
  if a is None:
    return False
  expected = wp.types.type_size_in_bytes(a.dtype)
  for dim, stride in zip(reversed(a.shape), reversed(a.strides)):
    if dim != 1 and stride != expected:
      return False
    expected *= dim
  return True


def layout(a) -> tuple[int, int]:
  """(leading-dim count, row stride in 4-byte scalars) for a contiguous warp table.

  Vector and matrix types are counted per component, so a row of vec3 entries is three
  scalars wide.  Scalars and 1D tables report (1, len).
  """
  if a.ndim < 2:
    return (1, int(a.shape[0]))
  return (int(a.shape[0]), int(a.strides[0]) // 4)


def _import_nim_ops():
  from mujoco_warp._src import nim_cpu_ops

  return nim_cpu_ops


def _compile_nim_ops():
  """Compile nim_cpu_ops explicitly when nimporter's import hook cannot find it.

  nimporter-plus reconstructs the source path from ``sys.path``, which fails for
  editable installs imported from outside the repository root.  Its exporter can
  be pointed at the package root (the directory containing ``mujoco_warp/``).
  """
  from nimporter_plus import nimport

  fullname = "mujoco_warp._src.nim_cpu_ops"
  root = str(Path(__file__).resolve().parents[2])
  spec = nimport(fullname, [root], library=False)
  if spec is None:
    raise ImportError(f"nimporter-plus could not locate {fullname}.nim under {root}")
  module = importlib.util.module_from_spec(spec)
  sys.modules[fullname] = module
  try:
    spec.loader.exec_module(module)
  except Exception:
    sys.modules.pop(fullname, None)
    raise
  return module


def get_ops():
  """Return the compiled Nim ops module, or None when unavailable."""
  global _OPS, _TRIED
  if not wp.get_device().is_cpu:
    return None
  if os.environ.get("MUJOCO_WARP_DISABLE_NIM", ""):
    return None
  if getattr(getattr(wp._src.context, "runtime", None), "tape", None) is not None:
    return None
  if _TRIED:
    return _OPS
  _TRIED = True
  try:
    import nimporter_plus  # noqa: F401
  except ImportError:
    return None
  try:
    _OPS = _import_nim_ops()
  except Exception as import_err:
    try:
      _OPS = _compile_nim_ops()
    except Exception as err:
      warnings.warn(
        f"mujoco_warp: Nim CPU fast path disabled: {err} (import: {import_err})", stacklevel=2
      )
  return _OPS


def _enabled(m, attr: str, env: str) -> bool:
  value = getattr(m, attr, None) if m is not None else None
  if value is not None:
    return bool(value)
  return os.environ.get(env, "") not in ("", "0")


def tree_enabled(m=None) -> bool:
  """Whether the opt-in tree-sparse Newton factorization is requested."""
  return _enabled(m, "_nim_tree", "MUJOCO_WARP_NIM_TREE")


def sparse_enabled(m=None) -> bool:
  """Whether the opt-in Nim sparse-Jacobian Newton solver is requested."""
  return _enabled(m, "_nim_sparse", "MUJOCO_WARP_NIM_SPARSE")


def tree_tables(m) -> tuple[int, ...]:
  """Device addresses of (parent, descendant CSR, ancestor mask, depth)."""
  if not tree_enabled(m):
    return (0, 0, 0, 0, 0)
  parent = m.dof_parentid.numpy()
  key = (int(m.nv), int(m.dof_parentid.ptr))
  cached = _TREE_TABLES.get(key)
  if cached is not None:
    return cached
  nv = int(m.nv)
  desc = [[] for _ in range(nv)]
  depth = np.zeros(nv, np.int32)
  anc = np.zeros((nv, nv), np.int8)
  for q in range(nv):
    p = int(parent[q])
    while p >= 0:
      desc[p].append(q)
      depth[q] += 1
      anc[q, p] = 1
      p = int(parent[p])
    anc[q, q] = 1
  ptr = np.zeros(nv + 1, np.int32)
  idx: list[int] = []
  for i, row in enumerate(desc):
    idx.extend(row)
    ptr[i + 1] = len(idx)
  ptr_arr = wp.array(ptr, dtype=int, device="cpu")
  idx_arr = wp.array(np.asarray(idx, np.int32), dtype=int, device="cpu")
  anc_arr = wp.array(anc.reshape(-1), dtype=wp.int8, device="cpu")
  dep_arr = wp.array(depth, dtype=int, device="cpu")
  _TREE_ARRAYS[key] = (ptr_arr, idx_arr, anc_arr, dep_arr)
  _TREE_TABLES[key] = (
    int(m.dof_parentid.ptr),
    int(ptr_arr.ptr),
    int(idx_arr.ptr),
    int(anc_arr.ptr),
    int(dep_arr.ptr),
  )
  return _TREE_TABLES[key]


# ------------------------------------------------------------------------------
# Cached single-pass fused Euler step plan (zero per-step Python layout checks).
# ------------------------------------------------------------------------------

_FUSED_PRIMITIVE_PAIRS = frozenset(
  {
    (0, 2),  # PLANE, SPHERE
    (0, 3),  # PLANE, CAPSULE
    (0, 4),  # PLANE, ELLIPSOID
    (0, 5),  # PLANE, CYLINDER
    (0, 6),  # PLANE, BOX
    (2, 2),  # SPHERE, SPHERE
    (2, 3),  # SPHERE, CAPSULE
    (2, 5),  # SPHERE, CYLINDER
    (3, 3),  # CAPSULE, CAPSULE
  }
)


def _np_ptr(arr: np.ndarray) -> int:
  return int(arr.ctypes.data) if arr.size > 0 else 0


def _build_fused_model_tables(m):
  """Validate static model eligibility and build cached helper tables once per Model."""
  from mujoco_warp._src import smooth
  from mujoco_warp._src import types

  if (
    m.nv < 1
    or (m.is_sparse and not dense_worthy(m.nv_pad))
    or m.na != 0
    or m.ntendon != 0
    or m.nflex != 0
    or m.neq != 0
    or m.nhistory != 0
    or m.jnt_limited_ball_adr.size != 0
    or m.flg_adhesion
    or m.flg_surfacevel
    or m.has_sdf_geom
  ):
    return False

  if not ((m.opt.density.numpy() == 0.0).all() and (m.opt.viscosity.numpy() == 0.0).all()):
    return False

  if (m.qLD_block_adr.numpy() == types.Q_LD_BLOCK_SPARSE).any():
    return False

  if m.nactuator > 0:
    if not smooth._scalar_joint_transmission(m):
      return False
    gt = m.actuator_gaintype.numpy()
    bt = m.actuator_biastype.numpy()
    dt = m.actuator_dyntype.numpy()
    if not (
      np.isin(gt, (0, 1)).all()
      and np.isin(bt, (0, 1)).all()
      and (dt == 0).all()
      and (m.actuator_actadr.numpy() < 0).all()
      and (m.actuator_ctrlnum.numpy() > 0).all()
    ):
      return False

  n_gt = len(types.GeomType)
  for t1 in range(n_gt):
    for t2 in range(t1, n_gt):
      idx = (t1 * (2 * n_gt - t1 - 1)) // 2 + t2
      if m.geom_pair_type_count[idx] and (t1, t2) not in _FUSED_PRIMITIVE_PAIRS:
        return False

  body_tree, tree_offsets = smooth._body_tree_flat(m)

  m_batched = (
    m.opt.timestep,
    m.opt.gravity,
    m.opt.tolerance,
    m.opt.ls_tolerance,
    m.opt.impratio_invsqrt,
    m.stat.meaninertia,
    m.qpos0,
    m.body_pos,
    m.body_quat,
    m.body_ipos,
    m.body_iquat,
    m.body_mass,
    m.body_inertia,
    m.body_subtreemass,
    m.body_invweight0,
    m.body_gravcomp,
    m.jnt_pos,
    m.jnt_axis,
    m.jnt_stiffness,
    m.jnt_stiffnesspoly,
    m.jnt_solref,
    m.jnt_solimp,
    m.jnt_range,
    m.jnt_margin,
    m.jnt_actfrcrange,
    m.qpos_spring,
    m.dof_armature,
    m.dof_damping,
    m.dof_dampingpoly,
    m.dof_solref,
    m.dof_solimp,
    m.dof_frictionloss,
    m.dof_invweight0,
    m.geom_pos,
    m.geom_quat,
    m.geom_size,
    m.geom_aabb,
    m.geom_rbound,
    m.geom_margin,
    m.geom_gap,
    m.geom_solmix,
    m.geom_solref,
    m.geom_solimp,
    m.geom_friction,
    m.geom_adhesion,
    m.geom_dataid,
    m.site_pos,
    m.site_quat,
    m.cam_pos,
    m.cam_quat,
    m.cam_poscom0,
    m.cam_pos0,
    m.cam_mat0,
    m.light_pos,
    m.light_dir,
    m.light_poscom0,
    m.light_pos0,
    m.light_dir0,
    m.pair_solref,
    m.pair_solreffriction,
    m.pair_solimp,
    m.pair_margin,
    m.pair_gap,
    m.pair_adhesion,
    m.pair_friction,
    m.actuator_gear,
    m.actuator_ctrlrange,
    m.actuator_gainprm,
    m.actuator_biasprm,
    m.actuator_forcerange,
  )
  m_1d = (
    m.body_parentid,
    m.body_mocapid,
    m.body_jntnum,
    m.body_jntadr,
    m.body_dofnum,
    m.body_dofadr,
    m.body_rootid,
    m.body_weldid,
    m.body_isdofancestor,
    m.body_branches,
    m.body_branch_start,
    body_tree,
    tree_offsets,
    m.jnt_type,
    m.jnt_qposadr,
    m.jnt_dofadr,
    m.jnt_bodyid,
    m.jnt_limited_slide_hinge_adr,
    m.jnt_actgravcomp,
    m.jnt_actfrclimited,
    m.dof_bodyid,
    m.dof_parentid,
    m.dof_jntid,
    m.geom_type,
    m.geom_bodyid,
    m.geom_condim,
    m.geom_priority,
    m.site_bodyid,
    m.cam_mode,
    m.cam_bodyid,
    m.cam_targetbodyid,
    m.light_mode,
    m.light_bodyid,
    m.light_targetbodyid,
    m.nxn_geom_pair_filtered,
    m.nxn_pairid_filtered,
    m.pair_dim,
    m.actuator_trnid,
    m.actuator_ctrladr,
    m.actuator_ctrllimited,
    m.actuator_forcelimited,
    m.actuator_gaintype,
    m.actuator_biastype,
    m.M_rownnz,
    m.M_rowadr,
    m.M_colind,
    m.M_hinit_i,
    m.M_mulm_rowadr,
    m.M_mulm_col,
    m.M_mulm_madr,
    m.qLD_block_adr,
  )
  if not (all(is_contiguous(a) for a in m_batched) and all(is_contiguous(a) for a in m_1d)):
    return False

  m_layouts = np.zeros(len(m_batched) * 2, dtype=np.int32)
  all_worlds_one = True
  for idx, a in enumerate(m_batched):
    lead, stride = layout(a)
    m_layouts[idx * 2] = max(1, lead)
    m_layouts[idx * 2 + 1] = stride
    if lead > 1:
      all_worlds_one = False

  # Precompute ascending ancestor DOF CSR per body
  isdof = m.body_isdofancestor.numpy()
  anc_adr = np.zeros(m.nbody + 1, dtype=np.int32)
  anc_idx_list: list[int] = []
  for b in range(m.nbody):
    cols = np.flatnonzero(isdof[b, : m.nv] != 0)
    anc_idx_list.extend(int(c) for c in cols)
    anc_adr[b + 1] = len(anc_idx_list)
  anc_idx = np.asarray(anc_idx_list, dtype=np.int32)

  # Precompute M_tiles metadata and sparse non-zero (pos_in_tile, idx_in_M) pairs
  tile_meta = np.zeros(len(m.M_tiles) * 4, dtype=np.int32)
  tile_adrs_list: list[np.ndarray] = []
  tile_elems_list: list[np.ndarray] = []
  tile_nz_adr_list: list[int] = [0]
  tile_nz_pairs_list: list[np.ndarray] = []
  adr_cur = 0
  elem_cur = 0
  nC_val = int(m.nC)
  for t_idx, tile in enumerate(m.M_tiles):
    t_size = int(tile.size)
    t_area = t_size * t_size
    t_adr = np.asarray(tile.adr.numpy(), dtype=np.int32).reshape(-1)
    tile_meta[t_idx * 4 + 0] = t_size
    tile_meta[t_idx * 4 + 1] = int(t_adr.size)
    tile_meta[t_idx * 4 + 2] = adr_cur
    tile_adrs_list.append(t_adr)
    adr_cur += int(t_adr.size)
    if tile.elemid.size > 0:
      t_el = np.asarray(tile.elemid.numpy(), dtype=np.int32).reshape(-1)
      tile_meta[t_idx * 4 + 3] = elem_cur
      tile_elems_list.append(t_el)
      elem_cur += int(t_el.size)
      for blk in range(int(t_adr.size)):
        blk_el = t_el[blk * t_area : (blk + 1) * t_area]
        nz_pos = np.flatnonzero((blk_el >= 0) & (blk_el < nC_val)).astype(np.int32)
        pairs = np.empty(nz_pos.size * 2, dtype=np.int32)
        pairs[0::2] = nz_pos
        pairs[1::2] = blk_el[nz_pos]
        tile_nz_pairs_list.append(pairs)
        tile_nz_adr_list.append(tile_nz_adr_list[-1] + int(nz_pos.size))
    else:
      tile_meta[t_idx * 4 + 3] = -1
      for _ in range(int(t_adr.size)):
        tile_nz_adr_list.append(tile_nz_adr_list[-1])
  tile_adrs = np.concatenate(tile_adrs_list) if tile_adrs_list else np.zeros(0, dtype=np.int32)
  tile_elems = np.concatenate(tile_elems_list) if tile_elems_list else np.zeros(0, dtype=np.int32)
  tile_nz_adr = np.asarray(tile_nz_adr_list, dtype=np.int32)
  tile_nz_pair = np.concatenate(tile_nz_pairs_list) if tile_nz_pairs_list else np.zeros(0, dtype=np.int32)

  # Precompute broadphase squared sphere bounds, Z-plane bounds, and multi-tree skip runs
  npairs = int(m.nxn_geom_pair_filtered.shape[0])
  can_fast_bp = (
    npairs > 0
    and m.geom_rbound.shape[0] == 1
    and m.geom_margin.shape[0] == 1
    and m.geom_gap.shape[0] == 1
    and m.geom_dataid.shape[0] <= 1
  )
  pair_bound_sq = np.full(npairs + 4, np.inf, dtype=np.float32)
  pair_plane_maxz = np.full(max(1, npairs), -np.inf, dtype=np.float32)
  pair_skip_run = np.zeros(max(1, npairs), dtype=np.int32)
  pair_tree12 = np.full(max(1, npairs), -1, dtype=np.int32)
  geom_treeid = np.full(max(1, m.ngeom), -1, dtype=np.int32)

  if can_fast_bp:
    pairs_np = m.nxn_geom_pair_filtered.numpy()
    pairid_np = m.nxn_pairid_filtered.numpy()
    rb = m.geom_rbound.numpy()[0].astype(np.float32, copy=False)
    mg = m.geom_margin.numpy()[0].astype(np.float32, copy=False)
    gp = m.geom_gap.numpy()[0].astype(np.float32, copy=False)
    g1 = pairs_np[:, 0]
    g2 = pairs_np[:, 1]
    valid_sphere = (rb[g1] > 0.0) & (rb[g2] > 0.0) & (pairid_np[:, 1] < 0)
    em1 = mg[g1] + gp[g1]
    em2 = mg[g2] + gp[g2]
    bound = (rb[g1] + rb[g2]) + em1 + em2
    pair_bound_sq[:npairs] = np.where(valid_sphere, bound * bound, np.float32(np.inf))

    if m.geom_pos.shape[0] == 1 and m.geom_quat.shape[0] == 1 and m.body_pos.shape[0] == 1 and m.body_quat.shape[0] == 1:
      gb = m.geom_bodyid.numpy()
      bweld = m.body_weldid.numpy()
      bmocap = m.body_mocapid.numpy()
      broot = m.body_rootid.numpy()
      gpos0 = m.geom_pos.numpy()[0]
      gquat0 = m.geom_quat.numpy()[0]
      bpos0 = m.body_pos.numpy()[0]
      bquat0 = m.body_quat.numpy()[0]
      b1 = gb[g1]
      is_z_plane = (
        (rb[g1] == 0.0)
        & (rb[g2] > 0.0)
        & (pairid_np[:, 1] < 0)
        & (bweld[b1] == 0)
        & (bmocap[broot[b1]] == -1)
        & (np.all(gpos0[g1] == 0.0, axis=1))
        & (gquat0[g1, 0] == 1.0)
        & (np.all(gquat0[g1, 1:] == 0.0, axis=1))
        & (np.all(bpos0[b1] == 0.0, axis=1))
        & (bquat0[b1, 0] == 1.0)
        & (np.all(bquat0[b1, 1:] == 0.0, axis=1))
      )
      pair_plane_maxz[:npairs] = np.where(is_z_plane, rb[g2] + (em1 + em2), np.float32(-np.inf))

    if m.ntree > 1:
      gb = m.geom_bodyid.numpy()
      bt_id = m.body_treeid.numpy()
      bmocap = m.body_mocapid.numpy()
      broot = m.body_rootid.numpy()
      gt_id = bt_id[gb].astype(np.int32)
      mocap_mask = bmocap[broot[gb]] >= 0
      gt_id[mocap_mask] = -1
      geom_treeid[: m.ngeom] = gt_id
      t1_arr = gt_id[g1]
      t2_arr = gt_id[g2]
      cross = valid_sphere & (t1_arr >= 0) & (t2_arr >= 0) & (t1_arr != t2_arr)
      pair_tree12[:npairs] = np.where(cross, t1_arr * int(m.ntree) + t2_arr, -1)
      for e in range(npairs - 1, -1, -1):
        pt = int(pair_tree12[e])
        if pt >= 0:
          nxt = int(pair_skip_run[e + 1]) if (e + 1 < npairs and int(pair_tree12[e + 1]) == pt) else 0
          pair_skip_run[e] = 1 + nxt

  has_fl = bool((m.dof_frictionloss.numpy() > 0.0).any())
  has_gc = bool((m.body_gravcomp.numpy() != 0.0).any())

  return {
    "body_tree": body_tree,
    "tree_offsets": tree_offsets,
    "m_layouts": m_layouts,
    "all_worlds_one": all_worlds_one,
    "anc_adr": anc_adr,
    "anc_idx": anc_idx,
    "tile_meta": tile_meta,
    "tile_adrs": tile_adrs,
    "tile_elems": tile_elems,
    "tile_nz_adr": tile_nz_adr,
    "tile_nz_pair": tile_nz_pair,
    "can_fast_bp": can_fast_bp,
    "pair_bound_sq": pair_bound_sq,
    "pair_plane_maxz": pair_plane_maxz,
    "pair_skip_run": pair_skip_run,
    "pair_tree12": pair_tree12,
    "geom_treeid": geom_treeid,
    "has_fl": has_fl,
    "has_gc": has_gc,
  }


class _FusedStepPlan:
  __slots__ = ("m_ptr", "sig", "desc", "desc_ptr", "mtables")

  def __init__(self, m_ptr: int, sig: tuple, desc: np.ndarray, mtables: dict):
    self.m_ptr = m_ptr
    self.sig = sig
    self.desc = desc
    self.desc_ptr = _np_ptr(desc)
    self.mtables = mtables


def _build_fused_step_plan(m, d, ops, mtables: dict, sig: tuple):
  from mujoco_warp._src import solver
  from mujoco_warp._src import types

  d_arrays = (
    d.qpos,
    d.qvel,
    d.qacc,
    d.qacc_warmstart,
    d.qacc_smooth,
    d.qfrc_smooth,
    d.qfrc_constraint,
    d.qfrc_passive,
    d.qfrc_spring,
    d.qfrc_damper,
    d.qfrc_gravcomp,
    d.qfrc_bias,
    d.qfrc_actuator,
    d.qfrc_applied,
    d.xfrc_applied,
    d.ctrl,
    d.mocap_pos,
    d.mocap_quat,
    d.xpos,
    d.xquat,
    d.xanchor,
    d.xaxis,
    d.xmat,
    d.xipos,
    d.ximat,
    d.geom_xpos,
    d.geom_xmat,
    d.site_xpos,
    d.site_xmat,
    d.cam_xpos,
    d.cam_xmat,
    d.light_xpos,
    d.light_xdir,
    d.subtree_com,
    d.cinert,
    d.cdof,
    d.crb,
    d.M,
    d.qLD,
    d.qLDiagInv,
    d.cvel,
    d.cdof_dot,
    d.cacc,
    d.cfrc_int,
    d.actuator_length,
    d.actuator_moment,
    d.moment_rownnz,
    d.moment_rowadr,
    d.moment_colind,
    d.actuator_velocity,
    d.actuator_force,
    d.sensordata,
    d.energy,
    d.time,
    d.overflow,
    d.solver_niter,
    d.ncollision,
    d.nacon,
    d.contact.dist,
    d.contact.pos,
    d.contact.frame,
    d.contact.includemargin,
    d.contact.friction,
    d.contact.solref,
    d.contact.solreffriction,
    d.contact.solimp,
    d.contact.adhesion,
    d.contact.dim,
    d.contact.geom,
    d.contact.efc_address,
    d.contact.worldid,
    d.contact.type,
    d.contact.geomcollisionid,
    d.ne,
    d.nf,
    d.nl,
    d.nefc,
    d.efc.type,
    d.efc.id,
    d.efc.pos,
    d.efc.margin,
    d.efc.D,
    d.efc.vel,
    d.efc.aref,
    d.efc.frictionloss,
    d.efc.force,
    d.efc.Ma,
    d.efc.state,
    d.efc.J,
    d.efc.Jqvel,
    d.efc.J_rownnz,
    d.efc.J_rowadr,
    d.efc.J_colind,
    d.efc.jtdaj_adr,
    d.efc.jtdaj_nrow,
    d.efc.jtdaj_nblock,
  )
  if not all(is_contiguous(a) for a in d_arrays):
    return None

  if d.qLD.shape[1] != m.qLD_block_total or d.M.shape[1] != m.nC:
    return None
  if m.nactuator > 0 and (d.actuator_moment.shape[1] != m.nactuator or d.moment_colind.shape[1] != m.nactuator):
    return None
  if m.is_sparse:
    if d.efc.J.shape[1] != 1:
      return None
  else:
    if d.njmax > 0 and (d.efc.J.shape[1] != d.njmax or d.efc.J.shape[2] != m.nv_pad):
      return None

  dis = int(m.opt.disableflags)
  en = int(m.opt.enableflags)
  bp_filter = int(m.opt.broadphase_filter)
  run_col = bool(
    m.opt.run_collision_detection
    and d.naconmax > 0
    and not (dis & int(types.DisableBit.CONSTRAINT | types.DisableBit.CONTACT))
  )
  if run_col and m.opt.broadphase != types.BroadphaseType.NXN:
    return None

  has_fast_bp = bool(mtables["can_fast_bp"] and (bp_filter & 2) != 0)
  has_tree_skip = bool(has_fast_bp and m.ntree > 1)

  flags_bits = 0
  if m.is_sparse:
    flags_bits |= 1
  if run_col:
    flags_bits |= 2
  if m.geom_dataid.shape[0] > 1:
    flags_bits |= 4
  if mtables["has_fl"] and not (dis & int(types.DisableBit.FRICTIONLOSS)):
    flags_bits |= 8
  if mtables["has_gc"] and not (dis & int(types.DisableBit.GRAVITY)):
    flags_bits |= 16
  if has_fast_bp:
    flags_bits |= 32
  if has_tree_skip:
    flags_bits |= 64
  if mtables["all_worlds_one"]:
    flags_bits |= 128

  n_limit_sh = int(m.jnt_limited_slide_hinge_adr.size) if not (dis & int(types.DisableBit.LIMIT)) else 0
  gpw = solver._jtdaj_groups_per_world(d.nworld, d.njmax) if (m.is_sparse and d.njmax > 0) else 1
  spw = gpw
  nsensor = int(d.sensordata.shape[1]) if d.sensordata.ndim >= 2 else 0
  njmax_nnz = int(d.efc.J.shape[2]) if m.is_sparse else int(d.njmax_nnz)
  ctrl_w, ctrl_s = layout(d.ctrl) if m.nu > 0 else (1, 0)

  body_tree = mtables["body_tree"]
  tree_offsets = mtables["tree_offsets"]

  vals_i64 = [
    int(d.nworld),
    int(m.nq),
    int(m.nv),
    int(m.nv_pad),
    int(m.nactuator),
    int(m.nbody),
    int(m.njnt),
    int(m.ngeom),
    int(m.nsite),
    int(m.ncam),
    int(m.nlight),
    int(m.nbranch),
    int(len(m.body_tree)),
    int(m.nmocap),
    int(m.nC),
    int(m.npair),
    int(m.nxn_geom_pair_filtered.shape[0]),
    int(d.naconmax),
    int(d.njmax),
    njmax_nnz,
    int(d.contact.efc_address.shape[1]),
    int(d.qLD.shape[1]),
    nsensor,
    int(m.opt.iterations),
    int(m.opt.ls_iterations),
    dis,
    en,
    bp_filter,
    flags_bits,
    n_limit_sh,
    int(len(m.M_tiles)),
    int(gpw),
    int(spw),
    int(m.ntree),
    layout(d.qpos)[1],
    layout(d.qvel)[1],
    layout(d.qacc)[1],
    layout(d.qacc_warmstart)[1],
    layout(d.qacc_smooth)[1],
    layout(d.qfrc_smooth)[1],
    layout(d.qfrc_constraint)[1],
    layout(d.qfrc_passive)[1],
    layout(d.qfrc_spring)[1],
    layout(d.qfrc_damper)[1],
    layout(d.qfrc_gravcomp)[1],
    layout(d.qfrc_bias)[1],
    layout(d.qfrc_actuator)[1],
    layout(d.qfrc_applied)[1],
    layout(d.xfrc_applied)[1],
    max(1, ctrl_w),
    ctrl_s,
    layout(d.efc.Ma)[1],
    int(m.body_isdofancestor.shape[1]),
  ]

  vals_u64 = [
    _np_ptr(mtables["m_layouts"]),
    _np_ptr(mtables["pair_bound_sq"]),
    _np_ptr(mtables["pair_plane_maxz"]),
    _np_ptr(mtables["pair_skip_run"]),
    _np_ptr(mtables["pair_tree12"]),
    _np_ptr(mtables["geom_treeid"]),
    _np_ptr(mtables["anc_adr"]),
    _np_ptr(mtables["anc_idx"]),
    _np_ptr(mtables["tile_meta"]),
    _np_ptr(mtables["tile_adrs"]),
    _np_ptr(mtables["tile_elems"]),
    _np_ptr(mtables["tile_nz_adr"]),
    _np_ptr(mtables["tile_nz_pair"]),
    ptr(m.opt.timestep),
    ptr(m.opt.gravity),
    ptr(m.opt.tolerance),
    ptr(m.opt.ls_tolerance),
    ptr(m.opt.impratio_invsqrt),
    ptr(m.stat.meaninertia),
    ptr(m.qpos0),
    ptr(m.body_parentid),
    ptr(m.body_mocapid),
    ptr(m.body_jntnum),
    ptr(m.body_jntadr),
    ptr(m.body_dofnum),
    ptr(m.body_dofadr),
    ptr(m.body_rootid),
    ptr(m.body_weldid),
    ptr(m.body_pos),
    ptr(m.body_quat),
    ptr(m.body_ipos),
    ptr(m.body_iquat),
    ptr(m.body_mass),
    ptr(m.body_inertia),
    ptr(m.body_subtreemass),
    ptr(m.body_invweight0),
    ptr(m.body_gravcomp),
    ptr(m.body_isdofancestor),
    ptr(m.body_branches),
    ptr(m.body_branch_start),
    ptr(body_tree),
    ptr(tree_offsets),
    ptr(m.jnt_type),
    ptr(m.jnt_qposadr),
    ptr(m.jnt_dofadr),
    ptr(m.jnt_bodyid),
    ptr(m.jnt_pos),
    ptr(m.jnt_axis),
    ptr(m.jnt_stiffness),
    ptr(m.jnt_stiffnesspoly),
    ptr(m.jnt_solref),
    ptr(m.jnt_solimp),
    ptr(m.jnt_range),
    ptr(m.jnt_margin),
    ptr(m.jnt_limited_slide_hinge_adr),
    ptr(m.jnt_actgravcomp),
    ptr(m.jnt_actfrclimited),
    ptr(m.jnt_actfrcrange),
    ptr(m.qpos_spring),
    ptr(m.dof_bodyid),
    ptr(m.dof_parentid),
    ptr(m.dof_jntid),
    ptr(m.dof_armature),
    ptr(m.dof_damping),
    ptr(m.dof_dampingpoly),
    ptr(m.dof_solref),
    ptr(m.dof_solimp),
    ptr(m.dof_frictionloss),
    ptr(m.dof_invweight0),
    ptr(m.geom_type),
    ptr(m.geom_bodyid),
    ptr(m.geom_dataid),
    ptr(m.geom_condim),
    ptr(m.geom_priority),
    ptr(m.geom_pos),
    ptr(m.geom_quat),
    ptr(m.geom_size),
    ptr(m.geom_aabb),
    ptr(m.geom_rbound),
    ptr(m.geom_margin),
    ptr(m.geom_gap),
    ptr(m.geom_solmix),
    ptr(m.geom_solref),
    ptr(m.geom_solimp),
    ptr(m.geom_friction),
    ptr(m.geom_adhesion),
    ptr(m.site_bodyid),
    ptr(m.site_pos),
    ptr(m.site_quat),
    ptr(m.cam_mode),
    ptr(m.cam_bodyid),
    ptr(m.cam_targetbodyid),
    ptr(m.cam_pos),
    ptr(m.cam_quat),
    ptr(m.cam_poscom0),
    ptr(m.cam_pos0),
    ptr(m.cam_mat0),
    ptr(m.light_mode),
    ptr(m.light_bodyid),
    ptr(m.light_targetbodyid),
    ptr(m.light_pos),
    ptr(m.light_dir),
    ptr(m.light_poscom0),
    ptr(m.light_pos0),
    ptr(m.light_dir0),
    ptr(m.nxn_geom_pair_filtered),
    ptr(m.nxn_pairid_filtered),
    ptr(m.pair_dim),
    ptr(m.pair_solref),
    ptr(m.pair_solreffriction),
    ptr(m.pair_solimp),
    ptr(m.pair_margin),
    ptr(m.pair_gap),
    ptr(m.pair_adhesion),
    ptr(m.pair_friction),
    ptr(m.actuator_trnid),
    ptr(m.actuator_ctrladr),
    ptr(m.actuator_ctrllimited),
    ptr(m.actuator_forcelimited),
    ptr(m.actuator_gaintype),
    ptr(m.actuator_biastype),
    ptr(m.actuator_gear),
    ptr(m.actuator_ctrlrange),
    ptr(m.actuator_gainprm),
    ptr(m.actuator_biasprm),
    ptr(m.actuator_forcerange),
    ptr(m.M_rownnz),
    ptr(m.M_rowadr),
    ptr(m.M_colind),
    ptr(m.M_hinit_i),
    ptr(m.M_mulm_rowadr),
    ptr(m.M_mulm_col),
    ptr(m.M_mulm_madr),
    ptr(m.qLD_block_adr),
  ] + [ptr(a) for a in d_arrays]

  desc = np.empty(len(vals_i64) + len(vals_u64), dtype=np.uint64)
  desc[: len(vals_i64)] = np.asarray(vals_i64, dtype=np.int64).view(np.uint64)
  desc[len(vals_i64) :] = np.asarray(vals_u64, dtype=np.uint64)
  if ops.step_euler_desc_size() != desc.nbytes:
    return None
  return _FusedStepPlan(ptr(m.qpos0), sig, desc, mtables)


def try_step_euler_fused(m, d) -> bool:
  """Run the entire Euler substep in one L1-resident Nim pass when eligible."""
  if not d.qpos.device.is_cpu:
    return False
  ops = get_ops()
  if ops is None or not enabled("step_euler_fused"):
    return False
  if _SKIP or sparse_enabled(m) or tree_enabled(m):
    return False

  opt = m.opt
  # IntegratorType.EULER == 0, SolverType.NEWTON == 2, ConeType.PYRAMIDAL == 0
  # EnableBit.ENERGY == 2, EnableBit.SLEEP == 16, DisableBit.SENSOR == 8192
  dis = int(opt.disableflags)
  en = int(opt.enableflags)
  if (
    int(opt.integrator) != 0
    or int(opt.solver) != 2
    or int(opt.cone) != 0
    or (en & 18) != 0
    or opt.run_rne_postconstraint
    or (m.nsensor > 0 and (dis & 8192) == 0)
  ):
    return False
  cb = m.callback
  if cb.control is not None or cb.contactfilter is not None or cb.act_dyn or cb.act_gain or cb.act_bias:
    return False

  sig = (
    int(d.qpos.ptr or 0),
    int(d.qvel.ptr or 0),
    int(d.ctrl.ptr or 0),
    int(d.qacc.ptr or 0),
    dis,
    en,
    int(opt.iterations),
    int(opt.ls_iterations),
    int(opt.broadphase_filter),
    bool(opt.run_collision_detection),
  )
  plan = getattr(d, "_nim_step_plan", None)
  if plan is not None and plan.m_ptr == int(m.qpos0.ptr or 0) and plan.sig == sig:
    ops.step_euler_fused(plan.desc_ptr)
    return True

  mtables = getattr(m, "_nim_fused_model_tables", None)
  if mtables is None:
    mtables = _build_fused_model_tables(m)
    m._nim_fused_model_tables = mtables
  if not mtables:
    return False

  plan = _build_fused_step_plan(m, d, ops, mtables, sig)
  if plan is None:
    return False
  d._nim_step_plan = plan
  ops.step_euler_fused(plan.desc_ptr)
  return True
