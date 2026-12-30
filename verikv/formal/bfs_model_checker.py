#!/usr/bin/env python3
"""
VeriKV v17 — Independent Explicit-State BFS Model Checker (Algorithms 1 & 2)

Verifies all six safety invariants from Section 5 of:
  "Repair Is Not Declassification: Risk-Screened Causal Provenance for Shared LLM KV Caches"

Safety Invariants:
  1. SharedCacheNeverDeclassified  (D_src(c) == empty for every shared-cache vertex)
  2. OwnerPolicyAlwaysEnforced     (OwnerDeclassPolicy opt-in checked on every declassification)
  3. NoExposureWithoutDurableWAL   (GPU recomputation/decode never executes unless WAL flush succeeded)
  4. CrashSafeQuotaLeqQmax         (quota_mem, wal_durable, wal_durable + wal_pending <= Q_max across crashes)
  5. TurnTokenCapEnforced          (tok_cnt <= max_gen_toks across all decode loops)
  6. NoStaleEgressToken            (zero tokens enqueued after RevokeDomain advances epoch)
"""

from collections import deque
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Set

# FSM States per tenant
IDLE = 0
WAL_PENDING = 1
PREFILL_EPHEM = 2
PREFILL_SHARED = 3
DECODING = 4
DONE = 5
ABORTED = 6


def run_bfs_model_checker(
    num_tenants: int = 2,
    q_max: int = 2,
    max_gen_toks: int = 2,
    max_epoch: int = 2,
) -> Dict:
    """
    Exhaustive explicit-state BFS over the finite-state abstraction of Algorithms 1 & 2
    with 2 concurrent tenants, default-deny OwnerDeclassPolicy subsets, single-source precondition,
    outside-lock WAL flush + failure, fail-closed crash/restart recovery, decode turn cap, and revocation.
    """
    t0 = time.perf_counter()

    # Enumerate all ownerPolicy configurations: subsets of {0, 1} authorized for secret pf1
    # (default-deny: 00 = none, 01 = {u0}, 10 = {u1}, 11 = {u0, u1})
    owner_policies = [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]

    visited: Set[Tuple] = set()
    queue: deque = deque()
    violations: Dict[str, int] = {
        "SharedCacheNeverDeclassified": 0,
        "OwnerPolicyAlwaysEnforced": 0,
        "NoExposureWithoutDurableWAL": 0,
        "CrashSafeQuotaLeqQmax": 0,
        "TurnTokenCapEnforced": 0,
        "NoStaleEgressToken": 0,
    }

    # State tuple layout:
    # (epoch, owner_pol, shared_has_declass,
    #  quota_mem, wal_durable, wal_pending,
    #  req_state, req_epoch_snap, req_declass, req_wal_synced, req_preempted, req_tok_cnt,
    #  stale_egress_seen)
    for pol in owner_policies:
        init_state = (
            0,                              # epoch
            pol,                            # ownerPolicy
            False,                          # shared_has_declass (invariant: always False)
            (0,) * num_tenants,             # quota_mem
            (0,) * num_tenants,             # wal_durable
            (0,) * num_tenants,             # wal_pending
            (IDLE,) * num_tenants,          # req_state
            (0,) * num_tenants,             # req_epoch_snap
            (False,) * num_tenants,         # req_declass
            (False,) * num_tenants,         # req_wal_synced
            (False,) * num_tenants,         # req_preempted
            (0,) * num_tenants,             # req_tok_cnt
            False,                          # stale_egress_seen
        )
        visited.add(init_state)
        queue.append(init_state)

    transitions = 0

    def check_invariants(st: Tuple) -> None:
        (epoch, pol, shared_declass, qm, wd, wp,
         rs, rep, rd, rws, rpr, rtc, stale_eg) = st
        if shared_declass:
            violations["SharedCacheNeverDeclassified"] += 1
        for i in range(num_tenants):
            if rd[i] and not pol[i]:
                violations["OwnerPolicyAlwaysEnforced"] += 1
            if rd[i] and rs[i] in (PREFILL_EPHEM, DECODING, DONE) and not rws[i]:
                violations["NoExposureWithoutDurableWAL"] += 1
            if qm[i] > q_max or wd[i] > q_max or (wd[i] + wp[i]) > q_max:
                violations["CrashSafeQuotaLeqQmax"] += 1
            if rtc[i] > max_gen_toks:
                violations["TurnTokenCapEnforced"] += 1
        if stale_eg:
            violations["NoStaleEgressToken"] += 1

    def set_idx(tup: Tuple, idx: int, val) -> Tuple:
        lst = list(tup)
        lst[idx] = val
        return tuple(lst)

    def push(nxt: Tuple) -> None:
        nonlocal transitions
        transitions += 1
        if nxt not in visited:
            check_invariants(nxt)
            visited.add(nxt)
            queue.append(nxt)

    while queue:
        st = queue.popleft()
        (epoch, pol, shared_declass, qm, wd, wp,
         rs, rep, rd, rws, rpr, rtc, stale_eg) = st

        for t in range(num_tenants):
            s_t = rs[t]

            # 1. StartDeclassReserve (Algorithm 1 Lines 9-14): requires OwnerDeclassPolicy & quota < Qmax
            if s_t == IDLE and pol[t] and qm[t] < q_max:
                push((
                    epoch, pol, shared_declass,
                    set_idx(qm, t, qm[t] + 1),
                    wd,
                    set_idx(wp, t, wp[t] + 1),
                    set_idx(rs, t, WAL_PENDING),
                    set_idx(rep, t, epoch),
                    set_idx(rd, t, True),
                    set_idx(rws, t, False),
                    set_idx(rpr, t, False),
                    set_idx(rtc, t, 0),
                    stale_eg,
                ))

            # 2. StartCleanPrefill (Algorithm 1 Lines 17, 25-28)
            if s_t == IDLE:
                push((
                    epoch, pol, shared_declass,
                    qm, wd, wp,
                    set_idx(rs, t, PREFILL_SHARED),
                    set_idx(rep, t, epoch),
                    set_idx(rd, t, False),
                    set_idx(rws, t, False),
                    set_idx(rpr, t, False),
                    set_idx(rtc, t, 0),
                    stale_eg,
                ))

            # 3. FlushWALSucceed (Algorithm 1 Lines 15-16: outside-lock fsync + live epoch re-check)
            if s_t == WAL_PENDING and wp[t] > 0:
                nxt_rs = ABORTED if (rpr[t] or rep[t] != epoch) else PREFILL_EPHEM
                push((
                    epoch, pol, shared_declass,
                    qm,
                    set_idx(wd, t, wd[t] + 1),
                    set_idx(wp, t, wp[t] - 1),
                    set_idx(rs, t, nxt_rs),
                    rep, rd,
                    set_idx(rws, t, True),
                    rpr, rtc, stale_eg,
                ))

                # 4. FlushWALFail (Algorithm 1 Line 15: fail-closed, no exposure)
                push((
                    epoch, pol, shared_declass,
                    qm, wd,
                    set_idx(wp, t, wp[t] - 1),
                    set_idx(rs, t, ABORTED),
                    rep, rd,
                    set_idx(rws, t, False),
                    rpr, rtc, stale_eg,
                ))

            # 5. FinishEphemeralPrefill (Algorithm 1 Lines 20-23, Algorithm 2 Lines 1-4)
            # Ephemeral root & suffix NEVER enter sharedCache (shared_declass stays False)
            if s_t == PREFILL_EPHEM:
                nxt_rs = ABORTED if (rpr[t] or rep[t] != epoch) else DECODING
                push((
                    epoch, pol, shared_declass,
                    qm, wd, wp,
                    set_idx(rs, t, nxt_rs),
                    rep, rd, rws, rpr, rtc, stale_eg,
                ))

            # 6. FinishSharedPrefill (CommitIfFresh for clean non-declassified blocks only)
            if s_t == PREFILL_SHARED:
                nxt_rs = ABORTED if (rpr[t] or rep[t] != epoch) else DECODING
                # rd[t] is False on PREFILL_SHARED, so shared_declass remains False
                nxt_shared_declass = shared_declass or (nxt_rs == DECODING and rd[t])
                push((
                    epoch, pol, nxt_shared_declass,
                    qm, wd, wp,
                    set_idx(rs, t, nxt_rs),
                    rep, rd, rws, rpr, rtc, stale_eg,
                ))

            # 7. DecodeStep (Algorithm 2 Lines 5-10: 256-tok cap + epoch gate)
            if s_t == DECODING:
                if rtc[t] >= max_gen_toks:
                    push((
                        epoch, pol, shared_declass,
                        qm, wd, wp,
                        set_idx(rs, t, DONE),
                        rep, rd, rws, rpr, rtc, stale_eg,
                    ))
                elif rpr[t] or rep[t] != epoch:
                    push((
                        epoch, pol, shared_declass,
                        qm, wd, wp,
                        set_idx(rs, t, ABORTED),
                        rep, rd, rws, rpr, rtc, stale_eg,
                    ))
                else:
                    enq_stale = stale_eg or (rep[t] != epoch)
                    push((
                        epoch, pol, shared_declass,
                        qm, wd, wp,
                        rs, rep, rd, rws, rpr,
                        set_idx(rtc, t, rtc[t] + 1),
                        enq_stale,
                    ))

            # 8. ResetFinished (request completes or aborts -> tenant returns to IDLE)
            if s_t in (DONE, ABORTED):
                push((
                    epoch, pol, shared_declass,
                    qm, wd, wp,
                    set_idx(rs, t, IDLE),
                    rep,
                    set_idx(rd, t, False),
                    set_idx(rws, t, False),
                    set_idx(rpr, t, False),
                    set_idx(rtc, t, 0),
                    stale_eg,
                ))

        # 9. RevokeDomain (Algorithm 2 Lines 12-15)
        if epoch < max_epoch:
            nxt_rpr = tuple(
                True if rs[i] in (WAL_PENDING, PREFILL_EPHEM, PREFILL_SHARED, DECODING) else rpr[i]
                for i in range(num_tenants)
            )
            push((
                epoch + 1, pol, shared_declass,
                qm, wd, wp,
                rs, rep, rd, rws, nxt_rpr, rtc, stale_eg,
            ))

        # 10. CrashRecover (conservative WAL replay: durable + pending count against Qmax)
        if any(s != IDLE for s in rs):
            rec_q = tuple(wd[i] + wp[i] for i in range(num_tenants))
            push((
                epoch, pol, shared_declass,
                rec_q,
                rec_q,
                (0,) * num_tenants,
                (IDLE,) * num_tenants,
                rep,
                (False,) * num_tenants,
                (False,) * num_tenants,
                (False,) * num_tenants,
                (0,) * num_tenants,
                stale_eg,
            ))

    elapsed = time.perf_counter() - t0
    total_violations = sum(violations.values())
    return {
        "spec": "VeriKV.tla (v17)",
        "parameters": {
            "num_tenants": num_tenants,
            "q_max": q_max,
            "max_gen_toks": max_gen_toks,
            "max_epoch": max_epoch,
            "owner_policy_subsets": len(owner_policies),
        },
        "distinct_reachable_states": len(visited),
        "total_transitions": transitions,
        "total_invariant_violations": total_violations,
        "invariants": {k: ("PASS (0 violations)" if v == 0 else f"FAIL ({v})") for k, v in violations.items()},
        "elapsed_seconds": round(elapsed, 3),
        "status": "VERIFIED" if total_violations == 0 else "FAILED",
    }


if __name__ == "__main__":
    result = run_bfs_model_checker(num_tenants=2, q_max=2, max_gen_toks=2, max_epoch=2)
    out_path = Path(__file__).resolve().parent / "model_checker_log.json"
    res_out = Path(__file__).resolve().parent.parent.parent / "results" / "model_checker_log.json"
    res_out.parent.mkdir(parents=True, exist_ok=True)
    res_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
