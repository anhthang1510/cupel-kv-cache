------------------------------ MODULE VeriKV ------------------------------
(*
 * VeriKV (v17) Formal Specification — Algorithms 1 & 2
 * Separated Confidentiality-Integrity Provenance, Ephemeral Declassification,
 * Outside-Lock Fail-Closed WAL Quota, Crash Recovery, and 5-Stage Revocation.
 *
 * Safety Invariants Verified:
 *   1. SharedCacheNeverDeclassified
 *   2. OwnerPolicyAlwaysEnforced
 *   3. NoExposureWithoutDurableWAL
 *   4. CrashSafeQuotaLeqQmax
 *   5. TurnTokenCapEnforced
 *   6. NoStaleEgressToken
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Tenants,            \* e.g., {"u1", "u2"}
    Secrets,            \* e.g., {"pf1"}
    Qmax,               \* Monotonic quota cap (scaled small-model: 2; prod: 10)
    MaxGenToks,         \* Decode turn cap (scaled small-model: 2; prod: 256)
    MaxEpoch            \* Max domain revocation epoch (scaled small-model: 2)

VARIABLES
    epoch,              \* Current live policy epoch in 0..MaxEpoch
    ownerPolicy,        \* Function: Secrets -> SUBSET Tenants (default-deny)
    sharedCache,        \* Set of records [id, dsrc_empty, ep]
    quotaMem,           \* Function: [Tenants x Secrets] -> 0..Qmax (in-memory)
    walDurable,         \* Function: [Tenants x Secrets] -> 0..Qmax (synced on NVMe)
    walPending,         \* Function: [Tenants x Secrets] -> 0..Qmax (unflushed)
    reqState,           \* Per-tenant request FSM state
    reqEpochSnap,       \* Epoch snapshot estart captured at admission
    reqDeclass,         \* TRUE iff request performed path-3 declassification
    reqWalSynced,       \* TRUE iff outside-lock WAL flush succeeded for req
    reqPreempted,       \* PreemptFlag[req] set by RevokeDomain
    reqTokCnt,          \* Emitted tokens in current turn (0..MaxGenToks)
    egressLog           \* Sequence of [tenant, tokEpoch, liveEpoch]

vars == <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable, walPending,
          reqState, reqEpochSnap, reqDeclass, reqWalSynced, reqPreempted,
          reqTokCnt, egressLog>>

Init ==
    /\ epoch = 0
    /\ ownerPolicy \in [Secrets -> SUBSET Tenants]
    /\ sharedCache = { [id |-> "base_clean", dsrc_empty |-> TRUE, ep |-> 0] }
    /\ quotaMem = [t \in Tenants |-> [s \in Secrets |-> 0]]
    /\ walDurable = [t \in Tenants |-> [s \in Secrets |-> 0]]
    /\ walPending = [t \in Tenants |-> [s \in Secrets |-> 0]]
    /\ reqState = [t \in Tenants |-> "IDLE"]
    /\ reqEpochSnap = [t \in Tenants |-> 0]
    /\ reqDeclass = [t \in Tenants |-> FALSE]
    /\ reqWalSynced = [t \in Tenants |-> FALSE]
    /\ reqPreempted = [t \in Tenants |-> FALSE]
    /\ reqTokCnt = [t \in Tenants |-> 0]
    /\ egressLog = <<>>

StartDeclassReserve(t, s) ==
    /\ reqState[t] = "IDLE"
    /\ t \in ownerPolicy[s]
    /\ quotaMem[t][s] < Qmax
    /\ quotaMem' = [quotaMem EXCEPT ![t][s] = @ + 1]
    /\ walPending' = [walPending EXCEPT ![t][s] = @ + 1]
    /\ reqState' = [reqState EXCEPT ![t] = "WAL_PENDING"]
    /\ reqEpochSnap' = [reqEpochSnap EXCEPT ![t] = epoch]
    /\ reqDeclass' = [reqDeclass EXCEPT ![t] = TRUE]
    /\ reqWalSynced' = [reqWalSynced EXCEPT ![t] = FALSE]
    /\ reqPreempted' = [reqPreempted EXCEPT ![t] = FALSE]
    /\ reqTokCnt' = [reqTokCnt EXCEPT ![t] = 0]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, walDurable, egressLog>>

FlushWALSucceed(t, s) ==
    /\ reqState[t] = "WAL_PENDING"
    /\ walPending[t][s] > 0
    /\ walPending' = [walPending EXCEPT ![t][s] = @ - 1]
    /\ walDurable' = [walDurable EXCEPT ![t][s] = @ + 1]
    /\ reqWalSynced' = [reqWalSynced EXCEPT ![t] = TRUE]
    /\ IF reqPreempted[t] \/ reqEpochSnap[t] # epoch
       THEN reqState' = [reqState EXCEPT ![t] = "ABORTED"]
       ELSE reqState' = [reqState EXCEPT ![t] = "PREFILL_EPHEM"]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, reqEpochSnap,
                   reqDeclass, reqPreempted, reqTokCnt, egressLog>>

FlushWALFail(t, s) ==
    /\ reqState[t] = "WAL_PENDING"
    /\ walPending[t][s] > 0
    /\ walPending' = [walPending EXCEPT ![t][s] = @ - 1]
    /\ reqState' = [reqState EXCEPT ![t] = "ABORTED"]
    /\ reqWalSynced' = [reqWalSynced EXCEPT ![t] = FALSE]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable,
                   reqEpochSnap, reqDeclass, reqPreempted, reqTokCnt, egressLog>>

StartCleanPrefill(t) ==
    /\ reqState[t] = "IDLE"
    /\ reqState' = [reqState EXCEPT ![t] = "PREFILL_SHARED"]
    /\ reqEpochSnap' = [reqEpochSnap EXCEPT ![t] = epoch]
    /\ reqDeclass' = [reqDeclass EXCEPT ![t] = FALSE]
    /\ reqWalSynced' = [reqWalSynced EXCEPT ![t] = FALSE]
    /\ reqPreempted' = [reqPreempted EXCEPT ![t] = FALSE]
    /\ reqTokCnt' = [reqTokCnt EXCEPT ![t] = 0]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable,
                   walPending, egressLog>>

FinishEphemeralPrefill(t) ==
    /\ reqState[t] = "PREFILL_EPHEM"
    /\ IF reqPreempted[t] \/ reqEpochSnap[t] # epoch
       THEN reqState' = [reqState EXCEPT ![t] = "ABORTED"]
       ELSE reqState' = [reqState EXCEPT ![t] = "DECODING"]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable,
                   walPending, reqEpochSnap, reqDeclass, reqWalSynced,
                   reqPreempted, reqTokCnt, egressLog>>

FinishSharedPrefill(t) ==
    /\ reqState[t] = "PREFILL_SHARED"
    /\ IF reqPreempted[t] \/ reqEpochSnap[t] # epoch
       THEN /\ reqState' = [reqState EXCEPT ![t] = "ABORTED"]
            /\ UNCHANGED sharedCache
       ELSE /\ reqState' = [reqState EXCEPT ![t] = "DECODING"]
            /\ sharedCache' = sharedCache \cup
                 { [id |-> t, dsrc_empty |-> TRUE, ep |-> reqEpochSnap[t]] }
    /\ UNCHANGED <<epoch, ownerPolicy, quotaMem, walDurable, walPending,
                   reqEpochSnap, reqDeclass, reqWalSynced, reqPreempted,
                   reqTokCnt, egressLog>>

DecodeStep(t) ==
    /\ reqState[t] = "DECODING"
    /\ IF reqTokCnt[t] >= MaxGenToks
       THEN /\ reqState' = [reqState EXCEPT ![t] = "DONE"]
            /\ UNCHANGED <<reqTokCnt, egressLog>>
       ELSE IF reqPreempted[t] \/ reqEpochSnap[t] # epoch
            THEN /\ reqState' = [reqState EXCEPT ![t] = "ABORTED"]
                 /\ UNCHANGED <<reqTokCnt, egressLog>>
            ELSE /\ reqTokCnt' = [reqTokCnt EXCEPT ![t] = @ + 1]
                 /\ egressLog' = Append(egressLog,
                        [tenant |-> t, tokEpoch |-> reqEpochSnap[t], liveEpoch |-> epoch])
                 /\ UNCHANGED reqState
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable,
                   walPending, reqEpochSnap, reqDeclass, reqWalSynced, reqPreempted>>

RevokeDomain ==
    /\ epoch < MaxEpoch
    /\ epoch' = epoch + 1
    /\ reqPreempted' = [t \in Tenants |->
         IF reqState[t] \in {"WAL_PENDING", "PREFILL_EPHEM", "PREFILL_SHARED", "DECODING"}
         THEN TRUE ELSE reqPreempted[t]]
    /\ UNCHANGED <<ownerPolicy, sharedCache, quotaMem, walDurable, walPending,
                   reqState, reqEpochSnap, reqDeclass, reqWalSynced,
                   reqTokCnt, egressLog>>

CrashRecover ==
    /\ \E t \in Tenants : reqState[t] # "IDLE"
    /\ quotaMem' = [t \in Tenants |-> [s \in Secrets |-> walDurable[t][s] + walPending[t][s]]]
    /\ walDurable' = [t \in Tenants |-> [s \in Secrets |-> walDurable[t][s] + walPending[t][s]]]
    /\ walPending' = [t \in Tenants |-> [s \in Secrets |-> 0]]
    /\ reqState' = [t \in Tenants |-> "IDLE"]
    /\ reqDeclass' = [t \in Tenants |-> FALSE]
    /\ reqWalSynced' = [t \in Tenants |-> FALSE]
    /\ reqPreempted' = [t \in Tenants |-> FALSE]
    /\ reqTokCnt' = [t \in Tenants |-> 0]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, reqEpochSnap, egressLog>>

ResetFinished(t) ==
    /\ reqState[t] \in {"DONE", "ABORTED"}
    /\ reqState' = [reqState EXCEPT ![t] = "IDLE"]
    /\ reqDeclass' = [reqDeclass EXCEPT ![t] = FALSE]
    /\ reqWalSynced' = [reqWalSynced EXCEPT ![t] = FALSE]
    /\ reqPreempted' = [reqPreempted EXCEPT ![t] = FALSE]
    /\ reqTokCnt' = [reqTokCnt EXCEPT ![t] = 0]
    /\ UNCHANGED <<epoch, ownerPolicy, sharedCache, quotaMem, walDurable,
                   walPending, reqEpochSnap, egressLog>>

Next ==
    \/ \E t \in Tenants, s \in Secrets : StartDeclassReserve(t, s)
    \/ \E t \in Tenants, s \in Secrets : FlushWALSucceed(t, s)
    \/ \E t \in Tenants, s \in Secrets : FlushWALFail(t, s)
    \/ \E t \in Tenants : StartCleanPrefill(t)
    \/ \E t \in Tenants : FinishEphemeralPrefill(t)
    \/ \E t \in Tenants : FinishSharedPrefill(t)
    \/ \E t \in Tenants : DecodeStep(t)
    \/ \E t \in Tenants : ResetFinished(t)
    \/ RevokeDomain
    \/ CrashRecover

Spec == Init /\ [][Next]_vars

SharedCacheNeverDeclassified ==
    \A c \in sharedCache : c.dsrc_empty = TRUE

OwnerPolicyAlwaysEnforced ==
    \A t \in Tenants : reqDeclass[t] => \E s \in Secrets : t \in ownerPolicy[s]

NoExposureWithoutDurableWAL ==
    \A t \in Tenants :
        (reqDeclass[t] /\ reqState[t] \in {"PREFILL_EPHEM", "DECODING", "DONE"})
        => reqWalSynced[t] = TRUE

CrashSafeQuotaLeqQmax ==
    \A t \in Tenants, s \in Secrets :
        /\ quotaMem[t][s] <= Qmax
        /\ walDurable[t][s] <= Qmax
        /\ walDurable[t][s] + walPending[t][s] <= Qmax

TurnTokenCapEnforced ==
    \A t \in Tenants : reqTokCnt[t] <= MaxGenToks

NoStaleEgressToken ==
    \A i \in 1..Len(egressLog) : egressLog[i].tokEpoch = egressLog[i].liveEpoch
=============================================================================
