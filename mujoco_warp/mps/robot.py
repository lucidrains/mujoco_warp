"""World-batched MLX engine over the fused Metal kernels (`mujoco_warp/mps`).

```python
from mujoco_warp.mps.robot import BatchedEngine

eng = BatchedEngine(mjm, nworld=4096)  # one engine, N worlds
eng.set_state(qpos, qvel, ctrl)  # numpy (N, nq/nv/nu)
qpos, qvel = eng.step_np(ctrl)  # numpy out; MLX eval handled internally
```

Supported scope: free/slide/hinge joints, primitive geoms (plane, sphere,
capsule), pyramidal contacts, Euler integrator, joint motor/position actuators.
Everything else raises at construction (`Rig`).
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np

from .fused import coop_v2_body
from .fused import dyn_source
from .fused import solve_source
from .fused import solve_source_coop
from .fused import step_source_v3
from .fused import step_source_v4_pair
from .fused import v3_tg_bytes
from .rig import Rig

F = mx.float32

_DYN_TEMPLATE_KEYS = (
  "NBODY",
  "NJNT",
  "NQ",
  "NV",
  "NGEOM",
  "NCHAIN",
  "NU",
  "NP",
  "RC",
  "NFR",
  "NLIM",
  "BF",
  "MBS",
  "MS",
  "SDFPTS",
  "SDFIT",
)
_SOLVE_TEMPLATE_KEYS = ("NJNT", "NQ", "NV", "RC", "MS", "ITER", "LSITER", "WARMSTART", "EULERDAMP", "TG")

_DYN_INPUTS = ["qpos_in", "qvel_in", "ctrl_in", "nworld_buf", "mbf", "mif", "mbs"]
_SOLVE_CORE = ["qpos_in", "qvel_in", "warm_in", "M_in", "smooth_in", "J_in", "D_in", "aref_in", "fl_in", "nefc_in"]
_SOLVE_TAIL = ["nworld_buf", "dof_damping", "mif", "opt_buf"]
_SOLVE_INPUTS = _SOLVE_CORE + _SOLVE_TAIL + ["jmeta_in"]  # packed rows only
_SOLVE_INPUTS_DENSE = _SOLVE_CORE + _SOLVE_TAIL

_DYN_OUTS_TAIL = ["D_out", "aref_out", "fl_out", "nefc_out", "ncon_out", "overflow_out"]
_DYN_BASE_OUTS = ["M_out", "smooth_out", "bias_out", "J_out", "jmeta_out"] + _DYN_OUTS_TAIL  # packed rows only
_DYN_BASE_OUTS_DENSE = ["M_out", "smooth_out", "bias_out", "J_out"] + _DYN_OUTS_TAIL
_DYN_KIN_OUTS = [
  "cdof_out",
  "subtree_com_out",
  "geom_xpos_out",
  "geom_xmat_out",
  "xmat_out",
  "xpos_out",
  "cvel_out",
  "xipos_out",
  "cinert_out",
  "pair_conct_out",
]
_SOLVE_OUTS = ["qpos_out", "qvel_out", "warm_out", "qacc_out", "niter_out"]

# packed-buffer layout: floats then ints, in this order
_FLOAT_TABLES = [
  "body_pos",
  "body_quat",
  "body_ipos",
  "body_iquat",
  "body_mass",
  "body_subtreemass",
  "body_inertia",
  "jnt_axis",
  "jnt_pos",
  "qpos0",
  "geom_pos",
  "geom_quat",
  "act_gear",
  "act_gainprm",
  "act_biasprm",
  "act_ctrlrange",
  "act_forcerange",
  "jnt_stiffness",
  "qpos_spring",
  "gravity",
  "jnt_range",
  "jnt_margin",
  "jnt_solref",
  "jnt_solimp",
  "dof_invweight0",
  "fr_D",
  "fr_b",
  "fr_fl",
  "geom_rbound",
  "geom_mg",
  "geom_size",
  "geom_aabb",
  "pair_margin",
  "pair_invw",
  "pair_solref",
  "pair_solimp",
  "pair_friction",
  "dof_armature",
  "dof_damping",
  "opt_buf",
]
# large static float tables, shared across worlds (packed into `mbs`)
_FLOAT_TABLES_STATIC = [
  "mesh_vert",
  "mesh_polynormal",
  "geom_sdf_attr",
]
_INT_TABLES = [
  "body_parentid",
  "body_jntadr",
  "body_jntnum",
  "body_dofadr",
  "body_dofnum",
  "jnt_type",
  "jnt_qposadr",
  "jnt_dofadr",
  "jnt_bodyid",
  "body_rootid",
  "dof_bodyid",
  "dof_pad",
  "geom_bodyid_i",
  "geom_type_i",
  "geom_sdf_kind",
  "act_trnid",
  "act_ctrllimited",
  "act_forcelimited",
  "fr_dofs",
  "lim_jnts",
  "pair_g1",
  "pair_g2",
  "pair_op",
  "pair_body1",
  "pair_body2",
  "pair_ndim",
  "dof_anc",
  "dof_desc_ptr",
  "dof_desc_idx",
  "dof_depth",
  "rev_dof",
  "tri_pairs",
  "tri_full",
  "flag_buf",
  "mesh_graph",
  "mesh_polymapadr",
  "mesh_polymapnum",
  "mesh_polymap",
  "mesh_polyadr",
  "mesh_polyvertadr",
  "mesh_polyvertnum",
  "mesh_polyvert",
  "pair_vadr",
  "pair_gadr",
  "pair_vertnum",
  "pair_usegraph",
  "pair_polyadr",
  "sup_dofs",
  "sup_num",
  "body_lvl_ptr",
  "body_lvl_idx",
  "body_ch_ptr",
  "body_ch_idx",
  "body_anc_ptr",
  "body_anc_idx",
  "tree_dof_adr",
  "tree_dof_num",
  "pair_cross",
  "dof_lvl_ptr",
  "dof_lvl_idx",
  "body_sub_ptr",
  "body_sub_idx",
  "root_ids",
  "pair_off_tree",
  "dof_cnum",
  "dof_h_rowadr",
  "dof_local_mask",
  "pair_is_world",
  "tree_root",
  "tree_geom_ptr",
  "tree_geom_idx",
  "pair_tree12",
  "pair_order",
]


def _pack_tables(sources: dict, names: list[str], dtype) -> tuple[np.ndarray, dict[str, int]]:
  """Flattens the named source arrays into one buffer; returns (packed, offsets)."""
  offs, flat, cur = {}, [], 0
  for name in names:
    arr = np.ascontiguousarray(np.asarray(sources[name]), dtype=dtype).reshape(-1)
    offs[name] = cur
    cur += arr.size
    flat.append(arr)
  return np.concatenate(flat), offs


def mx_int_arr(x):
  """Device int32 buffer from a numpy or MLX array (dtype clamped)."""
  if isinstance(x, mx.array):
    return x if x.dtype == mx.int32 else x.astype(mx.int32)
  return mx.array(np.ascontiguousarray(np.asarray(x), dtype=np.int32), dtype=mx.int32)


def mx_f32_arr(x):
  """Device float32 buffer from a numpy or MLX array (dtype clamped)."""
  if isinstance(x, mx.array):
    return x if x.dtype == F else x.astype(F)
  return mx.array(np.ascontiguousarray(np.asarray(x), dtype=np.float32))


def _kbimp_np(solref, solimp, pos_imp: float, timestep: float) -> np.ndarray:
  """Python mirror of fused.g_kbimp (float32)."""
  s = np.float32
  timeconst = np.float32(max(float(s(solref[0])), 2.0 * timestep))
  dampratio = s(solref[1])
  dmin = s(min(max(float(solimp[0]), 0.0001), 0.9999))
  dmax = s(min(max(float(solimp[1]), 0.0001), 0.9999))
  width_raw = s(solimp[2])
  width = s(max(1e-15, float(width_raw)))
  mid = s(min(max(float(solimp[3]), 0.0001), 0.9999))
  power = s(max(1.0, float(solimp[4])))
  dmax_sq = s(dmax * dmax)
  if s(solref[0]) <= 0.0:
    k = s(-solref[0] / max(1e-15, float(dmax_sq)))
  else:
    k = s(1.0 / max(1e-15, float(dmax_sq * timeconst * timeconst * dampratio * dampratio)))
  if s(solref[1]) <= 0.0:
    b = s(-solref[1] / max(1e-15, float(dmax)))
  else:
    b = s(2.0 / max(1e-15, float(dmax * timeconst)))
  imp_x = s(abs(pos_imp) / width)
  if dmin == dmax or width_raw <= s(1e-15):
    imp = s(0.5 * (dmin + dmax))
  elif imp_x <= 0.0:
    imp = dmin
  elif imp_x >= 1.0:
    imp = dmax
  elif power == 1.0:
    imp = s(dmin + imp_x * (dmax - dmin))
  elif imp_x <= mid:
    imp_v = s((1.0 / float(mid) ** (power - 1.0)) * float(imp_x) ** float(power))
    imp = s(min(max(dmin + imp_v * (dmax - dmin), dmin), dmax))
  else:
    imp_v = s(1.0 - (1.0 / float(1.0 - mid) ** (power - 1.0)) * float(1.0 - imp_x) ** float(power))
    imp = s(min(max(dmin + imp_v * (dmax - dmin), dmin), dmax))
  return np.array([k, b, imp], np.float32)


class BatchedEngine:
  """Batched MLX engine over the fused ``dyn`` and ``solve`` Metal kernels."""

  def __init__(
    self,
    mjm,
    nworld: int = 4096,
    contact_row_cap: int = 96,
    iterations: int | None = None,
    warmstart: bool = True,
    coop: bool = True,
    threadgroup: int = 32,
    coop_max_worlds: int = 16384,
    coop_max_j_bytes: int = 1 << 30,
    m_layout: str | None = None,
    coop_solver: str | None = None,
    tree: bool = False,
  ):
    """Builds kernels and static buffers for `nworld` worlds of `mjm`.

    `coop` runs the solve kernel with one threadgroup (`threadgroup` lanes)
    cooperating on each world; it wins on latency for small batches and is
    disabled above `coop_max_worlds`, when threadgroup memory would exceed the
    device budget, or when the dense cooperative Jacobian would exceed
    `coop_max_j_bytes` (the one-thread path stores the same rows packed by
    support, so it scales to larger batches). The one-thread path stores
    constraint rows packed by their true support (`self.packed`, with
    `self.jmeta` holding each row's row kind) and the cooperative path stores
    dense `nv`-wide rows.

    `m_layout` selects the mass-matrix storage consumed by the solve kernel:
    `"dense"` (the original `nv x nv` block) or `"packed"` (one ancestor chain
    per dof, applied by walking `dof_pad` plus its transpose `rev_dof`). The
    packed layout rides the one-thread-per-world solve, so requesting it with
    `coop` active (nworld <= coop_max_worlds) keeps the dense block.
    Defaults to `$MUJOCO_WARP_MPS_M` (`dense` when unset).

    `coop_solver` selects the cooperative solve variant (ignored when `coop` is
    off): `"v1"` is the row-owned Cholesky with a full-width row scan in the
    rebuild; `"v2"` walks the trailing triangle and the rebuild's support pairs
    as flat lists so every lane shares the same iteration count (bit-exact with
    v1, faster at every measured batch size: 1.04-1.25x over v1 and 1.1-1.2x
    over the packed one-thread solve at 1024-16384 worlds). Requires
    `threadgroup=32`. Defaults to `$MUJOCO_WARP_MPS_COOP` (`v2` when unset and
    `threadgroup=32`, else `v1`).

    `tree=True` factorizes the solver Hessian with a tree LDL^T instead of dense
    Cholesky. It is valid when every active constraint row is supported on one
    root-to-leaf dof chain (ground contacts, the common locomotion case), which
    keeps H tree-sparse. A row coupling two branches is not represented, so this
    is opt-in and intended for scenes whose active contacts are ground contacts;
    `coop` is disabled in tree mode (the tree path runs on the one-thread solve).
    The elimination order differs from dense Cholesky, so results are close but
    not bit-identical. On an 81-dof model the full step is ~2.1-2.3x faster at
    64-1024 worlds (K1 collision dominates at larger batches); on the 27-dof
    humanoid the cooperative solve is still faster.
    """
    if threadgroup < 1 or (threadgroup & (threadgroup - 1)) != 0:
      raise ValueError(f"threadgroup must be a power of two, got {threadgroup}")
    rig = Rig(mjm, contact_row_cap)
    self.rig = rig
    self.nworld = nworld
    self.nv = rig.nv
    self.nq = rig.nq
    self.nbody = rig.nbody
    self.ngeom = rig.ngeom
    self.rowcap = rig.rowcap

    self.iterations = int(iterations if iterations is not None else rig.iterations)
    self.warmstart = bool(warmstart and rig.warmstart)
    self.tree = bool(tree)

    # ---- mass-matrix layout: "dense" (nv x nv block) or "packed" (per-dof
    # ancestor chain, `NCH` floats per dof, applied via dof_pad/rev_dof)
    if m_layout is None:
      m_layout = os.environ.get("MUJOCO_WARP_MPS_M", "dense")
    m_layout = str(m_layout).lower()
    if m_layout not in ("dense", "packed"):
      raise ValueError(f"m_layout must be 'dense' or 'packed', got {m_layout!r}")
    self.m_layout = m_layout
    self.packed_m = m_layout == "packed"

    # ---- dof ancestor chains for the mass matrix (rig builds dof_pad/rev_dof)
    maxlen = rig.dof_nch
    self.dof_pad = rig.dof_pad

    # ---- static friction rows (D and b are world-independent)
    fr_dofs = np.asarray(rig.friction_dofs, np.int32)
    self.fr_dofs = np.ascontiguousarray(fr_dofs)
    fr_D, fr_b, fr_fl = [], [], []
    for dof in fr_dofs:
      kb = _kbimp_np(rig.dof_solref[dof], rig.dof_solimp[dof], 0.0, rig.timestep)
      imp = np.float32(kb[2])
      iw = np.float32(rig.dof_invweight0[dof])
      fr_D.append(np.float32(1.0 / max(iw * np.float32(1.0 - imp) / imp, 1e-15)))
      fr_b.append(kb[1])
      fr_fl.append(np.float32(rig.dof_frictionloss[dof]))
    self.fr_D = np.ascontiguousarray(fr_D, np.float32)
    self.fr_b = np.ascontiguousarray(fr_b, np.float32)
    self.fr_fl = np.ascontiguousarray(fr_fl, np.float32)

    self._t_dyn = dict(
      NBODY=rig.nbody,
      NJNT=rig.njnt,
      NQ=rig.nq,
      NV=rig.nv,
      NGEOM=rig.ngeom,
      NCHAIN=maxlen,
      NU=rig.nu,
      NP=rig.npairc,
      RC=rig.rowcap,
      NFR=len(fr_dofs),
      NLIM=rig.nlim,
      BF=rig.broadphase_filter,
      MS=rig.maxsup,
      SDFPTS=rig.sdf_initpoints,
      SDFIT=rig.sdf_iterations,
      NCH=rig.dof_nch,
      RCH=rig.dof_nrev,
    )
    self._t_solve = dict(
      NJNT=rig.njnt,
      NQ=rig.nq,
      NV=rig.nv,
      RC=rig.rowcap,
      MS=rig.maxsup,
      ITER=max(1, self.iterations),
      LSITER=max(1, rig.ls_iterations),
      WARMSTART=1 if self.warmstart else 0,
      EULERDAMP=1 if rig.eulerdamp else 0,
      TG=threadgroup,
      NCH=rig.dof_nch,
      RCH=rig.dof_nrev,
    )

    # ---- packed static tables
    self._f_sources = {
      "body_pos": rig.body_pos,
      "body_quat": rig.body_quat,
      "body_ipos": rig.body_ipos,
      "body_iquat": rig.body_iquat,
      "body_mass": rig.body_mass,
      "body_subtreemass": rig.body_subtreemass,
      "body_inertia": rig.body_inertia,
      "jnt_axis": rig.jnt_axis,
      "jnt_pos": rig.jnt_pos,
      "qpos0": rig.qpos0,
      "geom_pos": rig.geom_pos,
      "geom_quat": rig.geom_quat,
      "act_gear": rig.actuator_gear[:, 0],
      "act_gainprm": np.ascontiguousarray(rig.actuator_gainprm[:, :6]),
      "act_biasprm": np.ascontiguousarray(rig.actuator_biasprm[:, :6]),
      "act_ctrlrange": rig.actuator_ctrlrange,
      "act_forcerange": rig.actuator_forcerange,
      "jnt_stiffness": rig.jnt_stiffness,
      "qpos_spring": rig.qpos_spring,
      "gravity": rig.gravity,
      "jnt_range": rig.jnt_range,
      "jnt_margin": rig.jnt_margin,
      "jnt_solref": rig.jnt_solref,
      "jnt_solimp": rig.jnt_solimp,
      "dof_invweight0": rig.dof_invweight0,
      "fr_D": self.fr_D,
      "fr_b": self.fr_b,
      "fr_fl": self.fr_fl,
      "geom_rbound": rig.geom_rbound,
      "geom_mg": rig.geom_mg,
      "geom_size": rig.geom_size,
      "geom_aabb": rig.geom_aabb,
      "pair_margin": rig.pair_margin,
      "pair_invw": rig.pair_invw,
      "pair_solref": rig.pair_solref,
      "pair_solimp": rig.pair_solimp,
      "pair_friction": rig.pair_friction,
      "dof_armature": rig.dof_armature,
      "dof_damping": rig.dof_damping,
      "opt_buf": np.array([rig.timestep], np.float32),
    }
    self._f_sources_static = {
      "mesh_vert": rig.mesh_vert,
      "mesh_polynormal": rig.mesh_polynormal,
      "geom_sdf_attr": rig.geom_sdf_attr,
    }
    self._i_sources = {
      "body_parentid": rig.body_parentid,
      "body_jntadr": rig.body_jntadr,
      "body_jntnum": rig.body_jntnum,
      "body_dofadr": rig.body_dofadr,
      "body_dofnum": rig.body_dofnum,
      "jnt_type": rig.jnt_type,
      "jnt_qposadr": rig.jnt_qposadr,
      "jnt_dofadr": rig.jnt_dofadr,
      "jnt_bodyid": rig.jnt_bodyid,
      "body_rootid": rig.body_rootid,
      "dof_bodyid": rig.dof_bodyid,
      "dof_pad": self.dof_pad,
      "geom_bodyid_i": rig.geom_bodyid,
      "geom_type_i": rig.geom_type,
      "geom_sdf_kind": rig.geom_sdf_kind,
      "sup_dofs": rig.sup_dofs,
      "sup_num": rig.sup_num,
      "act_trnid": rig.actuator_trnid[:, 0],
      "act_ctrllimited": rig.actuator_ctrllimited,
      "act_forcelimited": rig.actuator_forcelimited,
      "fr_dofs": self.fr_dofs,
      "lim_jnts": rig.limited_joints,
      "pair_g1": rig.pair_g1,
      "pair_g2": rig.pair_g2,
      "pair_op": rig.pair_op,
      "pair_body1": rig.pair_body1,
      "pair_body2": rig.pair_body2,
      "pair_ndim": rig.pair_ndim,
      "dof_anc": rig.body_isdofancestor,
      "dof_desc_ptr": rig.dof_desc_ptr,
      "dof_desc_idx": rig.dof_desc_idx,
      "dof_depth": rig.dof_depth,
      "rev_dof": rig.rev_dof,
      "tri_pairs": rig.tri_pairs,
      "tri_full": rig.tri_full,
      "flag_buf": np.array([rig.broadphase_filter], np.int32),
      "mesh_graph": rig.mesh_graph,
      "mesh_polymapadr": rig.mesh_polymapadr,
      "mesh_polymapnum": rig.mesh_polymapnum,
      "mesh_polymap": rig.mesh_polymap,
      "mesh_polyadr": rig.mesh_polyadr,
      "mesh_polyvertadr": rig.mesh_polyvertadr,
      "mesh_polyvertnum": rig.mesh_polyvertnum,
      "mesh_polyvert": rig.mesh_polyvert,
      "pair_vadr": rig.pair_vadr,
      "pair_polyadr": rig.pair_polyadr,
      "pair_gadr": rig.pair_gadr,
      "pair_vertnum": rig.pair_vertnum,
      "pair_usegraph": rig.pair_usegraph,
      "body_lvl_ptr": rig.body_lvl_ptr,
      "body_lvl_idx": rig.body_lvl_idx,
      "body_ch_ptr": rig.body_ch_ptr,
      "body_ch_idx": rig.body_ch_idx,
      "body_anc_ptr": rig.body_anc_ptr,
      "body_anc_idx": rig.body_anc_idx,
      "tree_dof_adr": rig.tree_dof_adr,
      "tree_dof_num": rig.tree_dof_num,
      "pair_cross": rig.pair_cross,
      "dof_lvl_ptr": rig.dof_lvl_ptr,
      "dof_lvl_idx": rig.dof_lvl_idx,
      "body_sub_ptr": rig.body_sub_ptr,
      "body_sub_idx": rig.body_sub_idx,
      "root_ids": rig.root_ids,
      "pair_off_tree": rig.pair_off_tree,
      "dof_cnum": rig.dof_cnum,
      "dof_h_rowadr": rig.dof_h_rowadr,
      "dof_local_mask": rig.dof_local_mask,
      "pair_is_world": rig.pair_is_world,
      "tree_root": rig.tree_root,
      "tree_geom_ptr": rig.tree_geom_ptr,
      "tree_geom_idx": rig.tree_geom_idx,
      "pair_tree12": rig.pair_tree12,
      "pair_order": rig.pair_order,
    }
    mbf_np, self.adr_f = _pack_tables(self._f_sources, _FLOAT_TABLES, np.float32)
    mif_np, self.adr_i = _pack_tables(self._i_sources, _INT_TABLES, np.int32)
    mbs_np, self.adr_s = _pack_tables(self._f_sources_static, _FLOAT_TABLES_STATIC, np.float32)
    self.mbf_base = mbf_np

    # Float tables stay shared 1D (`mbf_stride = 0`) across worlds until
    # `set_world_tables` is called, avoiding multi-hundred-MB DRAM gathers.
    self._t_dyn["MBS"] = int(mbf_np.size)
    self._mbf_np: np.ndarray | None = None
    self._mbf_dirty = False
    self._mbf_stride = 0
    self.mbf = mx_f32_arr(mbf_np)
    self.mif = mx_int_arr(mif_np)

    # large static tables stay shared across worlds (`mbs`, not replicated per
    # world in `mbf`)
    self.mbs = mx_f32_arr(mbs_np)
    self.dof_damping_mx = mx_f32_arr(rig.dof_damping)
    self._solve_opt = mx_f32_arr(np.array([rig.timestep, rig.tolerance, rig.meaninertia, rig.ls_tolerance]))

    # cooperative solve variant: "v1" (row-owned factor), "v2" (balanced
    # flat-triangle factor), or "v3" (fused single-kernel SIMDgroup step).
    explicit_solver = coop_solver is not None or "MUJOCO_WARP_MPS_COOP" in os.environ
    if coop_solver is None:
      coop_solver = os.environ.get("MUJOCO_WARP_MPS_COOP", "v3" if threadgroup == 32 else "v1")
    coop_solver = str(coop_solver).lower()
    if coop_solver not in ("v1", "v2", "v3"):
      raise ValueError(f"coop_solver must be 'v1', 'v2', or 'v3', got {coop_solver!r}")
    if coop_solver in ("v2", "v3") and threadgroup != 32:
      if explicit_solver:
        raise ValueError(f"coop_solver={coop_solver!r} requires threadgroup=32, got {threadgroup}")
      coop_solver = "v1"

    self._t_v3 = {
      **self._t_dyn,
      **self._t_solve,
      "NL": rig.nbody_lvl,
      "NDL": rig.ndof_lvl,
      "NTREE": rig.ntree_blocks,
      "MAX_TNV": rig.max_tree_nv,
      "UTNV": rig.uniform_tree_nv,
      "MAX_ROOT": rig.max_root_id,
      "NROOTS": rig.nroots,
      "ANY_OFF_TREE": rig.any_off_tree,
      "MAX_PTS": rig.max_pts_per_pair,
      "MAX_NDIM": rig.max_ndim,
      "CON_CAP": rig.max_con_cap,
      "ACT_UNIQ": rig.act_unique_dofs,
      "NZ_H": rig.nz_tree_h,
      "NP_INTRA": rig.npair_intra,
    }
    tg_v3 = v3_tg_bytes(self._t_v3)

    # threadgroup memory estimate for the legacy two-kernel cooperative solve
    tg_bytes = (2 * rig.nv * rig.nv + 9 * rig.nv + rig.nq + 6 * rig.rowcap + 3 * threadgroup) * 4
    coop_j_bytes = nworld * rig.rowcap * rig.nv * 4
    legacy_coop_ok = bool(tg_bytes <= 24 * 1024 and coop_j_bytes <= coop_max_j_bytes)

    if coop_solver == "v3":
      self.coop = bool(coop and not self.tree and nworld <= coop_max_worlds and tg_v3 <= 30 * 1024)
    else:
      self.coop = bool(coop and not self.tree and nworld <= coop_max_worlds and legacy_coop_ok)

    self.threadgroup = int(threadgroup)
    self.coop_solver = coop_solver if self.coop else "v1"
    self._diag_coop = bool(self.coop and legacy_coop_ok)
    # sparse (packed) rows feed the single-thread solve (or v3 diagnostics on huge batches/models)
    packed = not self._diag_coop
    self.packed = packed
    self.packed_m = bool((self.packed_m and not self.coop) or self.tree)
    self.m_layout = "packed" if self.packed_m else "dense"
    self.want_jmeta = packed or self.coop_solver in ("v2", "v3")
    base_outs = _DYN_BASE_OUTS if self.want_jmeta else _DYN_BASE_OUTS_DENSE
    src, hdr = dyn_source(
      self._t_dyn,
      self.adr_f,
      self.adr_i,
      kin=False,
      adr_s=self.adr_s,
      packed=packed,
      packed_m=self.packed_m,
      jmeta=self.want_jmeta,
    )
    self.dyn_fn = mx.fast.metal_kernel(
      name="mps_dyn",
      input_names=_DYN_INPUTS,
      output_names=base_outs,
      source=src,
      header=hdr,
    )
    src_ik, hdr_ik = dyn_source(
      self._t_dyn,
      self.adr_f,
      self.adr_i,
      kin=True,
      adr_s=self.adr_s,
      packed=packed,
      packed_m=self.packed_m,
      jmeta=self.want_jmeta,
    )
    self.dyn_kin_fn = mx.fast.metal_kernel(
      name="mps_dyn_kin",
      input_names=_DYN_INPUTS,
      output_names=base_outs + _DYN_KIN_OUTS,
      source=src_ik,
      header=hdr_ik,
    )
    _solve_adr = {
      k: self.adr_i[k]
      for k in (
        "body_parentid",
        "body_jntadr",
        "body_jntnum",
        "jnt_type",
        "jnt_qposadr",
        "jnt_dofadr",
        "sup_dofs",
        "sup_num",
        "dof_pad",
        "dof_desc_ptr",
        "dof_desc_idx",
        "dof_depth",
        "rev_dof",
      )
    }
    src_s, hdr_s = solve_source(self._t_solve, _solve_adr, packed_m=self.packed_m, tree=self.tree)
    if self._diag_coop:
      src_s, hdr_s = solve_source_coop(
        self._t_solve,
        {k: self.adr_i[k] for k in ("jnt_type", "jnt_qposadr", "jnt_dofadr")},
        tg=self.threadgroup,
      )
      if self.coop_solver in ("v2", "v3"):
        src_s = coop_v2_body(
          src_s,
          self.nv,
          self.threadgroup,
          self.rowcap,
          self.rig.maxsup,
          {k: self.adr_i[k] for k in ("tri_pairs", "tri_full", "sup_dofs", "sup_num")},
        )
    self.solve_fn = mx.fast.metal_kernel(
      name="mps_solve",
      input_names=_SOLVE_INPUTS if self.want_jmeta else _SOLVE_INPUTS_DENSE,
      output_names=_SOLVE_OUTS,
      source=src_s,
      header=hdr_s,
    )

    self.step_v3_fn = None
    self.step_v3_const_fn = None
    self.step_v4_k1_fn = None
    self.step_v4_k2_fn = None
    self._v4_info = None
    self._v3_template = []
    if self.coop and self.coop_solver == "v3":
      src_v3, hdr_v3 = step_source_v3(
        self._t_v3,
        self.adr_f,
        self.adr_i,
        self.adr_s,
        rig.ops_present,
        i_sources=self._i_sources,
        mbf_np=None,
      )
      self.step_v3_fn = mx.fast.metal_kernel(
        name="mps_step_v3",
        input_names=["qpos_in", "qvel_in", "ctrl_in", "warm_in", "nworld_buf", "mbf", "mif", "mbs", "solve_opt"],
        output_names=["qpos_out", "qvel_out", "warm_out"],
        source=src_v3,
        header=hdr_v3,
      )
      src_v3c, hdr_v3c = step_source_v3(
        self._t_v3,
        self.adr_f,
        self.adr_i,
        self.adr_s,
        rig.ops_present,
        i_sources=self._i_sources,
        mbf_np=mbf_np,
      )
      self.step_v3_const_fn = mx.fast.metal_kernel(
        name="mps_step_v3_const",
        input_names=["qpos_in", "qvel_in", "ctrl_in", "warm_in", "nworld_buf", "mbf", "mif", "mbs", "solve_opt"],
        output_names=["qpos_out", "qvel_out", "warm_out"],
        source=src_v3c,
        header=hdr_v3c,
      )
      v4 = step_source_v4_pair(
        self._t_v3,
        self.adr_f,
        self.adr_i,
        self.adr_s,
        rig.ops_present,
        self._i_sources,
        mbf_np,
      )
      if v4 is not None:
        self._v4_info = v4
        self.step_v4_k1_fn = mx.fast.metal_kernel(
          name="mps_step_v4_k1",
          input_names=["qpos_in", "qvel_in", "ctrl_in", "nworld_buf", "mbf", "mif", "mbs", "solve_opt"],
          output_names=["ws_out"],
          source=v4["k1_src"],
          header=v4["k1_hdr"],
        )
        self.step_v4_k2_fn = mx.fast.metal_kernel(
          name="mps_step_v4_k2",
          input_names=["qpos_in", "qvel_in", "warm_in", "ws_in", "nworld_buf", "mbf", "mif", "solve_opt"],
          output_names=["qpos_out", "qvel_out", "warm_out"],
          source=v4["k2_src"],
          header=v4["k2_hdr"],
        )
      self._v3_template = [("NV", rig.nv), ("RC", rig.rowcap)]

    self._dyn_template = [(k, self._t_dyn[k]) for k in _DYN_TEMPLATE_KEYS]
    self._solve_template = [(k, self._t_solve[k]) for k in _SOLVE_TEMPLATE_KEYS]

    # ---- state (lazy mx arrays; consumed by the next kernel dispatch)
    self.qpos = mx.zeros((nworld, rig.nq), dtype=F)
    self.qvel = mx.zeros((nworld, rig.nv), dtype=F)
    self.ctrl = mx.zeros((nworld, rig.nu), dtype=F)
    self.warm = mx.zeros((nworld, rig.nv), dtype=F)
    self._qpos0_mx = mx_f32_arr(np.broadcast_to(rig.qpos0[None], (nworld, rig.nq)))
    self._nw_buf_cache: dict[int, mx.array] = {}
    self._nw_buf = self._get_nw_buf(1)
    self._diag_state = None
    self._diag_dirty = False
    self._kin_dirty = True
    self._M = None
    self._smooth = None
    self._qfrc_bias = None
    self._J = None
    self._jmeta = None
    self._D = None
    self._aref = None
    self._fl = None
    self._nefc = None
    self._ncon = None
    self._overflow = None
    self._qacc = None
    self._niter = None

  def _get_nw_buf(self, substeps: int = 1) -> mx.array:
    buf = self._nw_buf_cache.get(substeps)
    if buf is None:
      buf = mx_int_arr(np.array([self.nworld, self._mbf_stride, substeps], np.int32))
      self._nw_buf_cache[substeps] = buf
    return buf

  # --------------------------------------------------------------- lazy diagnostics
  def _ensure_diag(self):
    if not self._diag_dirty or self._diag_state is None:
      return
    self._diag_dirty = False
    qp, qv, ct, wm = self._diag_state
    self._dyn_dispatch_on(qp, qv, ct, kin=False)
    nw = self.nworld
    out = self.solve_fn(
      inputs=[
        qp,
        qv,
        wm,
        self._M,
        self._smooth,
        self._J,
        self._D,
        self._aref,
        self._fl,
        self._nefc,
        self._nw_buf,
        self.dof_damping_mx,
        self.mif,
        self._solve_opt,
      ]
      + ([self._jmeta] if self.want_jmeta else []),
      template=self._solve_template,
      grid=(nw * self.threadgroup if self._diag_coop else nw, 1, 1),
      threadgroup=(self.threadgroup if self._diag_coop else 32, 1, 1),
      output_shapes=[(nw, self.nq), (nw, self.nv), (nw, self.nv), (nw, self.nv), (nw,)],
      output_dtypes=[F, F, F, F, mx.int32],
    )
    self._qacc, self._niter = out[3], out[4]

  @property
  def M(self):
    self._ensure_diag()
    return self._M

  @M.setter
  def M(self, val):
    self._M = val

  @property
  def smooth(self):
    self._ensure_diag()
    return self._smooth

  @smooth.setter
  def smooth(self, val):
    self._smooth = val

  @property
  def qfrc_bias(self):
    self._ensure_diag()
    return self._qfrc_bias

  @qfrc_bias.setter
  def qfrc_bias(self, val):
    self._qfrc_bias = val

  @property
  def J(self):
    self._ensure_diag()
    return self._J

  @J.setter
  def J(self, val):
    self._J = val

  @property
  def jmeta(self):
    self._ensure_diag()
    return self._jmeta

  @jmeta.setter
  def jmeta(self, val):
    self._jmeta = val

  @property
  def D(self):
    self._ensure_diag()
    return self._D

  @D.setter
  def D(self, val):
    self._D = val

  @property
  def aref(self):
    self._ensure_diag()
    return self._aref

  @aref.setter
  def aref(self, val):
    self._aref = val

  @property
  def fl(self):
    self._ensure_diag()
    return self._fl

  @fl.setter
  def fl(self, val):
    self._fl = val

  @property
  def nefc(self):
    self._ensure_diag()
    return self._nefc

  @nefc.setter
  def nefc(self, val):
    self._nefc = val

  @property
  def ncon(self):
    self._ensure_diag()
    return self._ncon

  @ncon.setter
  def ncon(self, val):
    self._ncon = val

  @property
  def overflow(self):
    self._ensure_diag()
    return self._overflow

  @overflow.setter
  def overflow(self, val):
    self._overflow = val

  @property
  def qacc(self):
    self._ensure_diag()
    return self._qacc

  @qacc.setter
  def qacc(self, val):
    self._qacc = val

  @property
  def niter(self):
    self._ensure_diag()
    return self._niter

  @niter.setter
  def niter(self, val):
    self._niter = val

  # --------------------------------------------------------------- state io
  def set_state(self, qpos, qvel, ctrl=None):
    """NumPy or MLX in: (nworld, nq), (nworld, nv), optional (nworld, nu)."""
    self.qpos = mx_f32_arr(qpos)
    self.qvel = mx_f32_arr(qvel)
    if ctrl is not None:
      self.ctrl = mx_f32_arr(ctrl)
    self.warm = mx.zeros((self.nworld, self.nv), dtype=F)
    self._diag_dirty = False
    self._kin_dirty = True

  def set_ctrl(self, ctrl):
    """NumPy or MLX in: (nworld, nu)."""
    self.ctrl = mx_f32_arr(ctrl)

  def set_world_tables(self, rows, **fields):
    """Set per-world slices of the packed float model tables.

    `rows` is an int or index array of worlds; each field maps a packed table
    name (e.g. `gravity`, `geom_quat`, `geom_pos`, `body_mass`) to values of
    that table's trailing shape, laid out one row per world. The next `step`
    uploads the tables once (see `flush_world_tables`).
    """
    if self._mbf_np is None:
      self._mbf_np = np.broadcast_to(self.mbf_base[None], (self.nworld, self.mbf_base.size)).copy()
    idx = np.asarray(rows).reshape(-1)
    for name, values in fields.items():
      off = self.adr_f[name]
      flat = np.asarray(values, np.float32).reshape(len(idx), -1)
      self._mbf_np[idx, off : off + flat.shape[1]] = flat
    self._mbf_dirty = True
    self._kin_dirty = True

  def flush_world_tables(self):
    """Upload the per-world tables after `set_world_tables` (no-op when clean)."""
    if self._mbf_dirty:
      self.mbf = mx_f32_arr(self._mbf_np)
      self._mbf_dirty = False
      if self._mbf_stride == 0:
        self._mbf_stride = int(self.mbf_base.size)
        self._nw_buf_cache.clear()
        self._nw_buf = self._get_nw_buf(1)

  def reset_worlds(self, mask, qpos=None, qvel=None, ctrl=None):
    """Selectively resets masked worlds on GPU without host synchronization.

    `mask` is a boolean or 0/1 array of shape `(nworld,)`. Worlds where `mask`
    is true receive `qpos` (default `qpos0`), `qvel` (default 0), `ctrl` (if
    provided), and zeroed solver warmstart.
    """
    m = mask if isinstance(mask, mx.array) else mx.array(np.asarray(mask, dtype=bool))
    if m.dtype != mx.bool_:
      m = m != 0
    m2 = m[:, None]
    qpos_new = self._qpos0_mx if qpos is None else mx_f32_arr(qpos)
    qvel_new = mx.zeros_like(self.qvel) if qvel is None else mx_f32_arr(qvel)
    self.qpos = mx.where(m2, qpos_new, self.qpos)
    self.qvel = mx.where(m2, qvel_new, self.qvel)
    self.warm = mx.where(m2, mx.zeros_like(self.warm), self.warm)
    if ctrl is not None:
      self.ctrl = mx.where(m2, mx_f32_arr(ctrl), self.ctrl)
    self._kin_dirty = True

  def get_state(self):
    """NumPy out (force-evaluates the pending graph): (qpos, qvel)."""
    mx.eval(self.qpos, self.qvel)
    return np.array(self.qpos), np.array(self.qvel)

  def dense_M(self) -> np.ndarray:
    """NumPy (nworld, nv, nv) mass matrix; reconstructed when `m_layout='packed'`."""
    mx.eval(self.M)
    if not self.packed_m:
      return np.array(self.M)  # (nw, nv, nv)
    M = np.array(self.M).reshape(self.nworld, self.nv, self.rig.dof_nch)
    out = np.zeros((self.nworld, self.nv, self.nv), np.float32)
    for i in range(self.nv):
      for c in range(self.rig.dof_nch):
        j = int(self.rig.dof_pad[i, c])
        if j < 0:
          break
        out[:, i, j] = M[:, i, c]
        out[:, j, i] = M[:, i, c]
    return out

  def dense_J(self) -> np.ndarray:
    """NumPy (nworld, rowcap, nv) Jacobian (force-evaluates the pending graph)."""
    mx.eval(self.J)
    if not self.packed:
      return np.array(self.J)  # (nw, RC, nv)
    mx.eval(self.jmeta)
    J = np.array(self.J)  # (nw, RC, maxsup)
    meta = np.array(self.jmeta)  # (nw, RC)
    ms, nv = self.rig.maxsup, self.nv
    meta = np.clip(meta, 0, self.rig.sup_num.shape[0] - 1)
    cnt = self.rig.sup_num[meta]  # (nw, RC)
    kmask = np.arange(ms)[None, None, :] < cnt[:, :, None]
    # padding entries scatter into a trash column instead of dof 0
    idx = np.where(kmask, self.rig.sup_dofs[meta], nv).astype(np.intp)
    dense = np.zeros((self.nworld, self.rowcap, nv + 1), np.float32)
    np.put_along_axis(dense, idx, J, axis=2)
    return dense[:, :, :nv]

  def step_np(self, ctrl=None, substeps: int = 1):
    """Optional NumPy ctrl in; NumPy (qpos, qvel) out."""
    if ctrl is not None:
      self.set_ctrl(ctrl)
    self.step(substeps=substeps)
    return self.get_state()

  def _dyn_dispatch_on(self, qpos, qvel, ctrl, kin: bool):
    self.flush_world_tables()
    nw = self.nworld
    fn = self.dyn_kin_fn if kin else self.dyn_fn
    jmeta_shapes = [(nw, self.rowcap)] if self.want_jmeta else []
    jmeta_dtypes = [mx.int32] if self.want_jmeta else []
    dyn_out = fn(
      inputs=[qpos, qvel, ctrl, self._nw_buf, self.mbf, self.mif, self.mbs],
      template=self._dyn_template,
      grid=(nw, 1, 1),
      threadgroup=(32, 1, 1),
      output_shapes=[
        (nw, self.nv * self.rig.dof_nch) if self.packed_m else (nw, self.nv, self.nv),
        (nw, self.nv),
        (nw, self.nv),
        (nw, self.rowcap, self.rig.maxsup if self.packed else self.nv),
        *jmeta_shapes,
        (nw, self.rowcap),
        (nw, self.rowcap),
        (nw, self.rowcap),
        (nw,),
        (nw,),
        (nw,),
      ]
      + (
        [
          (nw, self.nv, 6),
          (nw, self.nbody, 3),
          (nw, self.ngeom, 3),
          (nw, self.ngeom, 9),
          (nw, self.nbody, 9),
          (nw, self.nbody, 3),
          (nw, self.nbody, 6),
          (nw, self.nbody, 3),
          (nw, self.nbody, 10),
          (nw, self.rig.npairc),
        ]
        if kin
        else []
      ),
      output_dtypes=[F, F, F, F, *jmeta_dtypes, F, F, F, mx.int32, mx.int32, mx.int32] + ([F] * 9 + [mx.int32] if kin else []),
    )
    self._M, self._smooth, self._qfrc_bias, self._J = dyn_out[:4]
    tail = 5 if self.want_jmeta else 4
    if self.want_jmeta:
      self._jmeta = dyn_out[4]
    (self._D, self._aref, self._fl, self._nefc, self._ncon, self._overflow) = dyn_out[tail : tail + 6]
    tail += 6
    if kin:
      (
        self.cdof,
        self.subtree_com,
        self.geom_xpos,
        self.geom_xmat,
        self.xmat,
        self.xpos,
        self.cvel,
        self.xipos,
        self.cinert,
        self.pair_conct,
      ) = dyn_out[tail : tail + 10]

  def _dyn_dispatch(self, kin: bool):
    self._diag_dirty = False
    self._dyn_dispatch_on(self.qpos, self.qvel, self.ctrl, kin)

  def forward(self):
    """Updates body and geom kinematics on GPU without advancing state."""
    self._dyn_dispatch(kin=True)
    self._kin_dirty = False

  def make_renderer(self, mjm, **kwargs):
    """Creates a `BatchedRenderer` bound to this engine's GPU state buffers."""
    from .render import BatchedRenderer

    return BatchedRenderer(mjm, self, **kwargs)

  # --------------------------------------------------------------- step
  def step(self, kin: bool = False, ctrl=None, substeps: int = 1):
    """Advances simulation (`substeps` steps); `kin=True` records validation intermediates."""
    if ctrl is not None:
      self.set_ctrl(ctrl)
    if self._mbf_dirty:
      self.flush_world_tables()
    self._kin_dirty = True
    nw = self.nworld
    if self.step_v3_fn is not None and not kin:
      use_v4 = (
        self._v4_info is not None
        and (nw >= 192 or self.nv > 32)
        and (self._mbf_stride == 0 or not self._v4_info["has_cmbf"])
      )
      if use_v4:
        wptg1 = self._v4_info["wptg1"]
        ws_s = self._v4_info["ws_stride"]
        g1 = (((nw + wptg1 - 1) // wptg1) * 32, 1, 1)
        g2 = (nw * 32, 1, 1)
        osh = [(nw, self.nq), (nw, self.nv), (nw, self.nv)]
        for s_i in range(substeps):
          if s_i == substeps - 1:
            self._diag_state = (self.qpos, self.qvel, self.ctrl, self.warm)
            self._diag_dirty = True
          (ws_buf,) = self.step_v4_k1_fn(
            inputs=[self.qpos, self.qvel, self.ctrl, self._nw_buf, self.mbf, self.mif, self.mbs, self._solve_opt],
            grid=g1,
            threadgroup=(32, 1, 1),
            output_shapes=[(nw, ws_s)],
            output_dtypes=[F],
          )
          self.qpos, self.qvel, self.warm = self.step_v4_k2_fn(
            inputs=[self.qpos, self.qvel, self.warm, ws_buf, self._nw_buf, self.mbf, self.mif, self._solve_opt],
            grid=g2,
            threadgroup=(32, 1, 1),
            output_shapes=osh,
            output_dtypes=[F, F, F],
          )
        return

      v3_fn = self.step_v3_const_fn if (self._mbf_stride == 0 and self.step_v3_const_fn is not None) else self.step_v3_fn
      if substeps == 1:
        self._diag_state = (self.qpos, self.qvel, self.ctrl, self.warm)
        self._diag_dirty = True
        nw_buf = self._nw_buf
      else:
        if substeps > 1:
          nw_pre = self._get_nw_buf(substeps - 1)
          self.qpos, self.qvel, self.warm = v3_fn(
            inputs=[self.qpos, self.qvel, self.ctrl, self.warm, nw_pre, self.mbf, self.mif, self.mbs, self._solve_opt],
            template=self._v3_template,
            grid=(nw * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(nw, self.nq), (nw, self.nv), (nw, self.nv)],
            output_dtypes=[F, F, F],
          )
        self._diag_state = (self.qpos, self.qvel, self.ctrl, self.warm)
        self._diag_dirty = True
        nw_buf = self._nw_buf
      self.qpos, self.qvel, self.warm = v3_fn(
        inputs=[self.qpos, self.qvel, self.ctrl, self.warm, nw_buf, self.mbf, self.mif, self.mbs, self._solve_opt],
        template=self._v3_template,
        grid=(nw * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(nw, self.nq), (nw, self.nv), (nw, self.nv)],
        output_dtypes=[F, F, F],
      )
      return

    for _ in range(substeps):
      self._dyn_dispatch(kin)
      out = self.solve_fn(
        inputs=[
          self.qpos,
          self.qvel,
          self.warm,
          self._M,
          self._smooth,
          self._J,
          self._D,
          self._aref,
          self._fl,
          self._nefc,
          self._nw_buf,
          self.dof_damping_mx,
          self.mif,
          self._solve_opt,
        ]
        + ([self._jmeta] if self.want_jmeta else []),
        template=self._solve_template,
        grid=(nw * self.threadgroup if self._diag_coop else nw, 1, 1),
        threadgroup=(self.threadgroup if self._diag_coop else 32, 1, 1),
        output_shapes=[
          (nw, self.nq),
          (nw, self.nv),
          (nw, self.nv),
          (nw, self.nv),
          (nw,),
        ],
        output_dtypes=[F, F, F, F, mx.int32],
      )
      self.qpos, self.qvel, self.warm, self._qacc, self._niter = out
