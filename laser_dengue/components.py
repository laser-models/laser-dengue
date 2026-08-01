"""
Dengue 4-serotype ABM with ADE (antibody-dependent enhancement).

Four cocirculating serotypes DENV1-4 sharing one host population. Each host
carries a bitmask of prior serotype exposures (`history`, uint8). Secondary
heterotypic infections are enhanced (ADE): infected agents with prior
exposure to a *different* serotype produce a viremia that is φ ≈ 2-3× more
transmissible than a primary infection (or, in some models, φ increases the
recipient's *susceptibility*). We use the transmission-side interpretation
(Ferguson 1999, Adams 2006).

Per-agent state:
- `state` (int8): laser-generic State (S=0, E=1, I=2, R=3)
- `current_st` (int8): serotype currently in E/I (0..3), or -1 if not infected
- `history` (uint8): bitmask of past infections (bit k → had DENV(k+1))
- `etimer` (uint16): countdown for E
- `itimer` (uint16): countdown for I
- `rtimer` (uint16): countdown for short-term cross-protective R
- `is_secondary` (uint8): 1 if the CURRENT infection is a secondary (host
  had ≥1 prior heterotypic exposure), 0 otherwise. Used for ADE bookkeeping.

Cross-immunity (R state) is per-agent (~180 d). During R, the agent is
protected against *all* four serotypes. When rtimer expires, they return to
S — but their history mask records which serotypes they're now permanently
immune to.

References:
- Ferguson NM, Anderson RM, Gupta S. 1999. Phil Trans R Soc B 354:757.
- Adams B, Holmes EC, Zhang C, Mammen MP, Nimmannitya S, Kalayanarooj S,
  Boots M. 2006. PNAS 103:14234-14239. — canonical ADE + serotype model.
- Wearing HJ, Rohani P. 2006. PNAS 103:11802-11807. — seasonality + ADE.
- Nagao Y, Koelle K. 2008. PNAS 105:2238-2243. — serotype rotation dynamics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numba as nb
import numpy as np
from laser.generic.shared import State

# Optional C+OpenMP kernels (env: USE_C_KERNELS=1). Silent no-op if not built.
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from c_opt.kernels import (  # noqa: E402
        USE_C_KERNELS as _USE_C,
    )
    from c_opt.kernels import (
        omp_dengue_waning as _c_dengue_waning,
    )
    from c_opt.kernels import (
        omp_transmit_dengue as _c_transmit_dengue,
    )
except Exception:
    _USE_C = False
    _c_transmit_dengue = None
    _c_dengue_waning = None

NUM_SEROTYPES = 4


class DengueTracker:
    """Initialize per-agent state and node-level per-serotype compartments.

    Registers a compartment set per serotype: `S_all`, `E_k`, `I_k`, `R_st`,
    `IPrim_k`, `ISec_k`, where k = 0..3. We use `S_all` as the "at least one
    serotype susceptible" pool for plotting, but transmission uses per-agent
    history for gating.
    """

    def __init__(self, model, validating: bool = False):
        self.model = model

        # Per-agent properties
        self.model.people.add_scalar_property("nodeid", dtype=np.uint16)
        self.model.people.add_scalar_property(
            "state", dtype=np.int8, default=State.SUSCEPTIBLE.value
        )
        self.model.people.add_scalar_property("current_st", dtype=np.int8, default=np.int8(-1))
        self.model.people.add_scalar_property("history", dtype=np.uint8, default=np.uint8(0))
        self.model.people.add_scalar_property("etimer", dtype=np.uint16)
        self.model.people.add_scalar_property("itimer", dtype=np.uint16)
        self.model.people.add_scalar_property("rtimer", dtype=np.uint16)
        self.model.people.add_scalar_property("is_secondary", dtype=np.uint8, default=np.uint8(0))

        # Node-level: aggregate compartments (per the standard laser-generic
        # convention) plus per-serotype counts.
        nticks_plus1 = model.params.nticks + 1
        self.model.nodes.add_vector_property("S", nticks_plus1, dtype=np.int32)
        self.model.nodes.add_vector_property("E", nticks_plus1, dtype=np.int32)
        self.model.nodes.add_vector_property("I", nticks_plus1, dtype=np.int32)
        self.model.nodes.add_vector_property("R", nticks_plus1, dtype=np.int32)
        for k in range(NUM_SEROTYPES):
            self.model.nodes.add_vector_property(f"E{k}", nticks_plus1, dtype=np.int32)
            self.model.nodes.add_vector_property(f"I{k}", nticks_plus1, dtype=np.int32)
            self.model.nodes.add_vector_property(f"IPrim{k}", nticks_plus1, dtype=np.int32)
            self.model.nodes.add_vector_property(f"ISec{k}", nticks_plus1, dtype=np.int32)
            self.model.nodes.add_vector_property(f"newI{k}", nticks_plus1, dtype=np.int32)
        # Cumulative counters for plotting
        self.model.nodes.add_vector_property("cum_secondary", nticks_plus1, dtype=np.int32)

        # Assign nodeids
        self.model.people.nodeid[:] = np.repeat(
            np.arange(self.model.nodes.count, dtype=np.uint16),
            self.model.scenario.population,
        )

        # Initial counts. S initially everyone; E, I, R zero.
        self.model.nodes.S[0] = self.model.scenario.population

    def step(self, tick: int) -> None:
        # Passive tracker. Actual transitions happen in the other components.
        # Recompute aggregate E and I from per-serotype at each tick so they
        # match the per-serotype view.
        for _k in range(NUM_SEROTYPES):
            pass  # aggregate columns are maintained explicitly by other components


@nb.njit(nogil=True, parallel=True, cache=True)
def _nb_transmit_dengue_all(
    states,
    nodeids,
    history,
    current_st,
    is_secondary,
    etimers,
    order,
    p_infect_all,
    exp_scale,
    counts_by_st_node_thread,
    susceptible_val,
    exposed_val,
):
    """Single-pass S → E transmission for ALL 4 dengue serotypes.

    Iterates over agents once. For each susceptible agent, tries each
    serotype in `order` and infects with the first one that (a) matches
    a Bernoulli(p_infect_k,n) draw and (b) the agent doesn't already have
    in their history. An agent gets at most one new infection per tick,
    matching the old numpy code's semantics.

    Threading: outer loop is nb.prange; per-agent inner loop is sequential.
    counts_by_st_node_thread shape: (nthreads, NUM_SEROTYPES, n_nodes).
    """
    n_st = order.shape[0]
    for i in nb.prange(len(states)):
        if states[i] != susceptible_val:
            continue
        nid = nodeids[i]
        for oi in range(n_st):
            k = order[oi]
            bit = np.uint8(1 << k)
            if (history[i] & bit) != 0:
                continue
            if np.random.rand() < p_infect_all[k, nid]:
                states[i] = exposed_val
                current_st[i] = np.int8(k)
                x = np.random.exponential(exp_scale)
                if x < 1.0:
                    x = 1.0
                etimers[i] = x
                is_secondary[i] = 1 if history[i] != 0 else 0
                counts_by_st_node_thread[nb.get_thread_id(), k, nid] += 1
                break  # one new infection per agent per tick


class DengueTransmission:
    """Compute per-serotype force of infection (with ADE) and expose new hosts.

    For each serotype k:
        λ_k(t) = β · seas(t) · (IPrim_k + φ · ISec_k) / N

    Then for each host that (a) is currently S (no active infection) AND (b)
    doesn't have serotype-k bit set in their `history`, apply an independent
    exposure trial with probability 1 - exp(-λ_k). If a host would be exposed
    to multiple serotypes on the same tick (rare), the earliest-drawn one
    wins.

    Note: this design lets an agent in the R state (cross-immune) skip
    exposure entirely (state != S), which is the standard temporary
    cross-immunity behavior.
    """

    def __init__(
        self,
        model,
        beta: float,
        exp_scale_days: float,
        inf_scale_days: float,
        phi_ade: float = 2.5,
        cross_immunity_scale_days: float = 200.0,
        seasonality: np.ndarray | None = None,
        validating: bool = False,
    ):
        self.model = model
        self.beta = float(beta)
        self.exp_scale = float(exp_scale_days)
        self.inf_scale = float(inf_scale_days)
        self.phi_ade = float(phi_ade)
        self.cross_scale = float(cross_immunity_scale_days)
        self.seasonality = seasonality

    def _sum_pop(self, tick):
        N = np.zeros(self.model.nodes.count, dtype=np.int64)
        for s in ("S", "E", "I", "R"):
            prop = getattr(self.model.nodes, s, None)
            if prop is not None:
                N += prop[tick]
        return np.maximum(N, 1).astype(np.float64)

    def step(self, tick: int) -> None:
        seas = 1.0
        if self.seasonality is not None:
            seas = float(self.seasonality[tick % len(self.seasonality)])

        N = self._sum_pop(tick)
        beta = self.beta
        phi = self.phi_ade

        # Per-serotype FOI
        p_infect = np.zeros((NUM_SEROTYPES, self.model.nodes.count), dtype=np.float64)
        for k in range(NUM_SEROTYPES):
            iprim = getattr(self.model.nodes, f"IPrim{k}")[tick].astype(np.float64)
            isec = getattr(self.model.nodes, f"ISec{k}")[tick].astype(np.float64)
            lam = beta * seas * (iprim + phi * isec) / N
            p_infect[k] = 1.0 - np.exp(-lam)

        # For small workloads (~200k agents, mostly locked-immune), numpy
        # wins. For large workloads (Laos-scale 7M+ agents), C+OpenMP wins
        # ~3-5×. Env toggle: USE_C_KERNELS=1 to enable the C path.
        state = self.model.people.state
        history = self.model.people.history
        current_st = self.model.people.current_st
        nodeid = self.model.people.nodeid
        etimer = self.model.people.etimer
        is_secondary = self.model.people.is_secondary

        num_nodes = self.model.nodes.count
        new_by_kn = np.zeros((NUM_SEROTYPES, num_nodes), dtype=np.int32)
        order = np.random.permutation(NUM_SEROTYPES)

        if _USE_C and _c_transmit_dengue is not None:
            # C+OpenMP path — one kernel call per serotype (matches numpy
            # semantics of processing serotypes sequentially).
            nthreads = nb.get_num_threads()
            base_seed = np.random.randint(1, 2**31, dtype=np.int64)
            for k in order:
                counts = np.zeros((nthreads, num_nodes), dtype=np.int32)
                _c_transmit_dengue(
                    state,
                    nodeid,
                    history,
                    current_st,
                    is_secondary,
                    etimer,
                    p_infect[k],
                    self.exp_scale,
                    int(k),
                    counts,
                    State.SUSCEPTIBLE.value,
                    State.EXPOSED.value,
                    int(base_seed) + int(k) * 7919 + int(tick),
                )
                new_by_kn[k] = counts.sum(axis=0)
        else:
            # numpy path — better for small N where np.where's SIMD filter
            # beats iterate-all-agents-with-branch.
            for k in order:
                bit = np.uint8(1 << k)
                for n in range(num_nodes):
                    if p_infect[k, n] <= 0:
                        continue
                    cand = np.where(
                        (state == State.SUSCEPTIBLE.value) & (nodeid == n) & ((history & bit) == 0)
                    )[0]
                    if len(cand) == 0:
                        continue
                    hit = np.random.random(len(cand)) < p_infect[k, n]
                    picked = cand[hit]
                    if len(picked) == 0:
                        continue
                    state[picked] = State.EXPOSED.value
                    current_st[picked] = np.int8(k)
                    etimer[picked] = np.maximum(
                        1, np.round(np.random.exponential(self.exp_scale, size=len(picked)))
                    ).astype(np.uint16)
                    is_secondary[picked] = (history[picked] != 0).astype(np.uint8)
                    new_by_kn[k, n] = len(picked)

        # Bookkeeping: for each serotype, adjust S ↓, E ↑ AND E_k ↑
        total_new = new_by_kn.sum(axis=0)
        self.model.nodes.S[tick + 1] -= total_new
        self.model.nodes.E[tick + 1] += total_new
        for k in range(NUM_SEROTYPES):
            getattr(self.model.nodes, f"E{k}")[tick + 1] += new_by_kn[k]


class DengueExposed:
    """E → I: countdown etimer, assign itimer on transition.

    Also updates per-serotype I compartment split by primary/secondary.
    """

    def __init__(self, model, validating: bool = False):
        self.model = model

    def step(self, tick: int) -> None:
        state = self.model.people.state
        etimer = self.model.people.etimer
        # Decrement etimer for E agents
        e_mask = state == State.EXPOSED.value
        etimer[e_mask] -= 1
        just_infectious = e_mask & (etimer == 0)
        idx = np.where(just_infectious)[0]
        if len(idx) == 0:
            return

        # Assign itimer (exponential ~5d) inside model.params.inf_mean context
        inf_mean = float(getattr(self.model.params, "inf_mean", 5.0))
        state[idx] = State.INFECTIOUS.value
        self.model.people.itimer[idx] = np.maximum(
            1, np.round(np.random.exponential(inf_mean, size=len(idx)))
        ).astype(np.uint16)

        # Bookkeeping per serotype
        current_st = self.model.people.current_st
        is_sec = self.model.people.is_secondary
        nodeid = self.model.people.nodeid
        for k in range(NUM_SEROTYPES):
            k_mask = current_st[idx] == k
            k_idx = idx[k_mask]
            if len(k_idx) == 0:
                continue
            by_node = np.zeros(self.model.nodes.count, dtype=np.int32)
            nodes = nodeid[k_idx]
            np.add.at(by_node, nodes, 1)
            getattr(self.model.nodes, f"E{k}")[tick + 1] -= by_node
            getattr(self.model.nodes, f"I{k}")[tick + 1] += by_node
            getattr(self.model.nodes, f"newI{k}")[tick] = by_node
            # primary/secondary split
            prim_mask = is_sec[k_idx] == 0
            sec_mask = is_sec[k_idx] == 1
            if prim_mask.any():
                by_prim = np.zeros(self.model.nodes.count, dtype=np.int32)
                np.add.at(by_prim, nodeid[k_idx][prim_mask], 1)
                getattr(self.model.nodes, f"IPrim{k}")[tick + 1] += by_prim
            if sec_mask.any():
                by_sec = np.zeros(self.model.nodes.count, dtype=np.int32)
                np.add.at(by_sec, nodeid[k_idx][sec_mask], 1)
                getattr(self.model.nodes, f"ISec{k}")[tick + 1] += by_sec
                # Cumulative secondary counter
                self.model.nodes.cum_secondary[tick + 1] += by_sec

        # Aggregate E/I
        by_node_total = np.zeros(self.model.nodes.count, dtype=np.int32)
        np.add.at(by_node_total, nodeid[idx], 1)
        self.model.nodes.E[tick + 1] -= by_node_total
        self.model.nodes.I[tick + 1] += by_node_total


class DengueInfectious:
    """I → R: on itimer expiry, set history bit, assign rtimer (cross-immunity).

    Then the agent is in state R with a per-agent rtimer. When rtimer expires
    (`DengueWaning`), they go back to S.
    """

    def __init__(self, model, cross_immunity_scale_days: float, validating: bool = False):
        self.model = model
        self.cross_scale = float(cross_immunity_scale_days)

    def step(self, tick: int) -> None:
        state = self.model.people.state
        itimer = self.model.people.itimer
        i_mask = state == State.INFECTIOUS.value
        itimer[i_mask] -= 1
        just_recovered = i_mask & (itimer == 0)
        idx = np.where(just_recovered)[0]
        if len(idx) == 0:
            return

        current_st = self.model.people.current_st
        history = self.model.people.history
        is_secondary = self.model.people.is_secondary
        nodeid = self.model.people.nodeid

        # Set bit in history
        for k in range(NUM_SEROTYPES):
            k_mask = current_st[idx] == k
            k_idx = idx[k_mask]
            if len(k_idx) == 0:
                continue
            history[k_idx] |= np.uint8(1 << k)
            by_node = np.zeros(self.model.nodes.count, dtype=np.int32)
            np.add.at(by_node, nodeid[k_idx], 1)
            getattr(self.model.nodes, f"I{k}")[tick + 1] -= by_node
            # remove from primary/secondary bins
            prim_mask = is_secondary[k_idx] == 0
            sec_mask = is_secondary[k_idx] == 1
            if prim_mask.any():
                by_prim = np.zeros(self.model.nodes.count, dtype=np.int32)
                np.add.at(by_prim, nodeid[k_idx][prim_mask], 1)
                getattr(self.model.nodes, f"IPrim{k}")[tick + 1] -= by_prim
            if sec_mask.any():
                by_sec = np.zeros(self.model.nodes.count, dtype=np.int32)
                np.add.at(by_sec, nodeid[k_idx][sec_mask], 1)
                getattr(self.model.nodes, f"ISec{k}")[tick + 1] -= by_sec

        # State→R, sample rtimer
        state[idx] = State.RECOVERED.value
        current_st[idx] = np.int8(-1)
        is_secondary[idx] = np.uint8(0)
        self.model.people.rtimer[idx] = np.maximum(
            1, np.round(np.random.exponential(self.cross_scale, size=len(idx)))
        ).astype(np.uint16)

        # Aggregate I/R
        by_node_total = np.zeros(self.model.nodes.count, dtype=np.int32)
        np.add.at(by_node_total, nodeid[idx], 1)
        self.model.nodes.I[tick + 1] -= by_node_total
        self.model.nodes.R[tick + 1] += by_node_total


@nb.njit(nogil=True, parallel=True, cache=True)
def _nb_dengue_wane_step(
    states,
    rtimers,
    history,
    nodeids,
    counts_by_node_thread,
    recovered_val,
    susceptible_val,
    all_four_mask,
):
    """Single-pass R → S waning with per-agent history-preservation.
    Agents whose history == 0b1111 (all serotypes) stay in R (superimmune).
    """
    for i in nb.prange(len(states)):
        if states[i] == recovered_val and rtimers[i] > 0:
            rtimers[i] -= 1
            if rtimers[i] == 0 and history[i] != all_four_mask:
                states[i] = susceptible_val
                counts_by_node_thread[nb.get_thread_id(), nodeids[i]] += 1


class DengueWaning:
    """R → S: cross-immunity expires. history stays intact so the agent is
    only susceptible to serotypes they haven't had.
    """

    def __init__(self, model, validating: bool = False):
        self.model = model

    def step(self, tick: int) -> None:
        num_nodes = self.model.nodes.count
        nthreads = nb.get_num_threads()
        counts = np.zeros((nthreads, num_nodes), dtype=np.int32)
        if _USE_C and _c_dengue_waning is not None:
            _c_dengue_waning(
                self.model.people.state,
                self.model.people.rtimer,
                self.model.people.history,
                self.model.people.nodeid,
                counts,
                State.RECOVERED.value,
                State.SUSCEPTIBLE.value,
            )
        else:
            _nb_dengue_wane_step(
                self.model.people.state,
                self.model.people.rtimer,
                self.model.people.history,
                self.model.people.nodeid,
                counts,
                State.RECOVERED.value,
                State.SUSCEPTIBLE.value,
                np.uint8(0b1111),
            )
        by_node = counts.sum(axis=0).astype(np.int32)
        self.model.nodes.R[tick + 1] -= by_node
        self.model.nodes.S[tick + 1] += by_node


class DengueSerotypeAwareMortality:
    """Custom mortality that also decrements per-serotype compartments.

    laser-generic's MortalityByCDR decrements S/E/I/R by state, but our
    dengue model splits E and I into per-serotype (E0..E3, I0..I3, IPrim0..3,
    ISec0..3). When an infected agent dies, we also need to decrement the
    right per-serotype compartment based on `current_st` and `is_secondary`.

    We call the standard laser-generic MortalityByCDR internally for the
    aggregate S/E/I/R bookkeeping, then patch up the per-serotype
    compartments in a second pass over agents that were alive before this
    tick's mortality but are DECEASED after.
    """

    def __init__(self, model, mortalityrates, validating: bool = False):
        from laser.generic.vitaldynamics import MortalityByCDR

        self.model = model
        self.core = MortalityByCDR(
            model,
            mortalityrates=mortalityrates,
            mappings=[
                (0, "S"),
                (1, "E"),
                (2, "I"),
                (3, "R"),
            ],
        )

    def _snapshot(self):
        """Snapshot pre-mortality: which agents are E or I, their current_st + is_secondary."""
        state = self.model.people.state
        alive_infected = (state == State.EXPOSED.value) | (state == State.INFECTIOUS.value)
        return {
            "alive_infected": alive_infected.copy(),
            "state": state.copy(),
            "current_st": self.model.people.current_st.copy(),
            "is_sec": self.model.people.is_secondary.copy(),
            "nodeid": self.model.people.nodeid.copy(),
        }

    def step(self, tick: int) -> None:
        snap = self._snapshot()
        # Run the standard MortalityByCDR — handles S/E/I/R decrements
        self.core.step(tick)

        # Patch up per-serotype: find agents that were E or I before, now DECEASED
        post_state = self.model.people.state
        died_mask = snap["alive_infected"] & (post_state == State.DECEASED.value)
        if not died_mask.any():
            return
        idx = np.where(died_mask)[0]

        pre_state = snap["state"][idx]
        st = snap["current_st"][idx]
        sec = snap["is_sec"][idx]
        nid = snap["nodeid"][idx]

        num_nodes = self.model.nodes.count
        for k in range(NUM_SEROTYPES):
            k_mask = st == k
            if not k_mask.any():
                continue
            k_died_E = k_mask & (pre_state == State.EXPOSED.value)
            k_died_I = k_mask & (pre_state == State.INFECTIOUS.value)
            if k_died_E.any():
                by_node = np.zeros(num_nodes, dtype=np.int32)
                np.add.at(by_node, nid[k_died_E], 1)
                getattr(self.model.nodes, f"E{k}")[tick + 1] -= by_node
            if k_died_I.any():
                by_node = np.zeros(num_nodes, dtype=np.int32)
                np.add.at(by_node, nid[k_died_I], 1)
                getattr(self.model.nodes, f"I{k}")[tick + 1] -= by_node
                # Primary/secondary split
                prim_mask = k_died_I & (sec == 0)
                sec_mask = k_died_I & (sec == 1)
                if prim_mask.any():
                    by_prim = np.zeros(num_nodes, dtype=np.int32)
                    np.add.at(by_prim, nid[prim_mask], 1)
                    getattr(self.model.nodes, f"IPrim{k}")[tick + 1] -= by_prim
                if sec_mask.any():
                    by_sec = np.zeros(num_nodes, dtype=np.int32)
                    np.add.at(by_sec, nid[sec_mask], 1)
                    getattr(self.model.nodes, f"ISec{k}")[tick + 1] -= by_sec


class DengueSerologyInit:
    """Age-stratified initial dengue exposure history for endemic-country runs.

    Real endemic populations (Laos, Cambodia, Thailand) don't start naive —
    a substantial fraction of adults have prior exposure to 1–4 serotypes.
    Starting from an all-naive population creates an unrealistic ~3-year
    "burn-in wave" that dominates dynamics before endemic equilibrium.

    Sources (age-stratified prior distribution):
        - Simmerman et al 2005 (Vientiane serosurvey; DENV IgG by age)
        - Sirisena & Noordeen 2014 (dengue endemicity review)
        - Aguiar et al 2020 (Greater Mekong Subregion review)

    Distribution across the 5 possible states (# distinct serotypes previously
    experienced) is age-stratified. Values below are literature-based, not
    calibrated. Adjust per country as data improves.

    Behavior:
        - Agents with 0 prior serotypes stay in state S with history=0
        - Agents with 1–3 prior serotypes stay in state S with the appropriate
          history bits set (they can be re-infected only by unseen serotypes)
        - Agents with all 4 (superimmune) go directly to state R permanently
          (matches DengueWaning's history==0b1111 → stay-in-R rule)

    Requires: BirthsByCBR must be created with track=True so people.dob is set
    from the age pyramid at model init.
    """

    # Age bands (years): [lo, hi)
    _AGE_BANDS = [
        (0, 5),
        (5, 10),
        (10, 15),
        (15, 25),
        (25, 50),
        (50, 120),
    ]

    # Multinomial distribution over n_serotypes_had ∈ {0,1,2,3,4} per age band.
    # Each row sums to 1. Loosely calibrated so adult (25+) superimmune rate
    # is ~15-25% and overall #-of-serotypes-had-mean climbs with age.
    _DIST = np.array(
        [
            # naive, 1st, 2nd, 3rd, all-4
            [0.95, 0.05, 0.00, 0.00, 0.00],  #  0–4
            [0.60, 0.30, 0.10, 0.00, 0.00],  #  5–9
            [0.30, 0.30, 0.25, 0.10, 0.05],  # 10–14
            [0.10, 0.20, 0.30, 0.25, 0.15],  # 15–24
            [0.05, 0.10, 0.20, 0.35, 0.30],  # 25–49
            [0.05, 0.10, 0.15, 0.30, 0.40],  # 50+
        ],
        dtype=np.float64,
    )

    def __init__(self, model, cross_immunity_scale_days: float = 200.0):
        self.model = model
        self.cross_scale = float(cross_immunity_scale_days)

        if not hasattr(self.model.people, "dob"):
            raise RuntimeError(
                "DengueSerologyInit needs model.people.dob. Enable it by passing "
                "track=True to BirthsByCBR (and put BirthsByCBR BEFORE this component "
                "in the component list — its __init__ populates dob from the pyramid)."
            )

        self._apply()

    def _apply(self):
        p = self.model.people
        state = p.state
        history = p.history
        rtimer = p.rtimer
        nodeid = p.nodeid
        dob = p.dob

        # Only touch agents still in S (skip seeds set by SerotypeImportation, etc.)
        s_idx = np.where(state == State.SUSCEPTIBLE.value)[0]
        if len(s_idx) == 0:
            return

        age_days = -dob[s_idx].astype(np.int64)  # dob is negative days at t=0
        age_years = age_days / 365.0

        # Assign an age-band index per agent
        band_of = np.zeros(len(s_idx), dtype=np.int8)
        for bi, (lo, hi) in enumerate(self._AGE_BANDS):
            band_of[(age_years >= lo) & (age_years < hi)] = bi

        # Sample n_serotypes_had ∈ {0..4} per agent from the band's distribution
        n_had = np.zeros(len(s_idx), dtype=np.int8)
        for bi in range(len(self._AGE_BANDS)):
            mask = band_of == bi
            n_in = int(mask.sum())
            if n_in == 0:
                continue
            n_had[mask] = np.random.choice(5, size=n_in, p=self._DIST[bi])

        # For each n ∈ {1,2,3,4}, choose which n serotypes the agent has experienced.
        # Uniform random pick over C(4,n) combinations, encoded as an 8-bit mask.
        hist_bits = np.zeros(len(s_idx), dtype=np.uint8)
        for n in (1, 2, 3, 4):
            has_n = np.where(n_had == n)[0]
            if len(has_n) == 0:
                continue
            # Vectorized: sample n distinct serotypes (0..3) per agent → OR bits
            picks = np.array(
                [np.random.choice(4, size=n, replace=False) for _ in range(len(has_n))],
                dtype=np.int8,
            )
            masks = np.zeros(len(has_n), dtype=np.uint8)
            for col in range(n):
                masks |= np.uint8(1) << picks[:, col].astype(np.uint8)
            hist_bits[has_n] = masks

        # Commit history to the LaserFrame
        history[s_idx] = hist_bits

        # Agents with all 4 bits → permanent R (superimmune)
        super_idx = s_idx[hist_bits == np.uint8(0b1111)]
        if len(super_idx) > 0:
            state[super_idx] = State.RECOVERED.value
            rtimer[super_idx] = 0  # rtimer=0 + history=0b1111 → locked in R by DengueWaning

            # Update initial node counts (tick=0): S -= n, R += n
            by_node = np.zeros(self.model.nodes.count, dtype=np.int32)
            np.add.at(by_node, nodeid[super_idx], 1)
            self.model.nodes.S[0] -= by_node
            self.model.nodes.R[0] += by_node

        # Report
        n_naive = int((n_had == 0).sum())
        n_super = int((n_had == 4).sum())
        n_1 = int((n_had == 1).sum())
        n_2 = int((n_had == 2).sum())
        n_3 = int((n_had == 3).sum())
        print(f"[DengueSerologyInit] initial history distribution across {len(s_idx):,} S agents:")
        print(f"  naive : {n_naive:>9,}  ({100 * n_naive / len(s_idx):>5.1f}%)")
        print(f"  1-sero: {n_1:>9,}  ({100 * n_1 / len(s_idx):>5.1f}%)")
        print(f"  2-sero: {n_2:>9,}  ({100 * n_2 / len(s_idx):>5.1f}%)")
        print(f"  3-sero: {n_3:>9,}  ({100 * n_3 / len(s_idx):>5.1f}%)")
        print(f"  all-4 : {n_super:>9,}  ({100 * n_super / len(s_idx):>5.1f}%)  [placed in R]")

    def step(self, tick: int) -> None:
        # One-shot init; nothing to do at runtime.
        return


class DengueEULACompressor:
    """Compress superimmune agents (history == 0b1111 AND state == R) into a
    per-node counter and physically remove them from the LaserFrame.

    Why: in a multi-serotype dengue sim, agents that have experienced all 4
    serotypes are locked in R forever — they can't be re-exposed to any
    serotype (see DengueWaning's `history != all_four_mask` check). At
    Laos scale (7-10M agents, 20 yr sim) ~40% of agents end up in this state
    and every tick every kernel iterates over them just to `continue`. Removing
    them physically shrinks `people.count` and cuts iteration cost across
    ALL kernels simultaneously.

    Trade-offs & caveats:
      - Compartment count in `nodes.R` is NOT decremented on removal, so the
        R value stays accurate (the "physical" agent is gone but the count
        includes them). This means `_sum_pop` in DengueTransmission still
        includes them in N correctly.
      - Mortality of EULA agents is currently ignored — over 20 yr at CDR~7/1000
        we drift R upward by ~5% max. Acceptable for this benchmark; real work
        would want a small `_eula_mortality` step here.
      - Squash leaves stale data at [new_count, old_count). We reset those
        slots to per-agent defaults so BirthsByCBR (which reuses positions
        starting at people.count) gets clean newborns and not stale EULA data.
    """

    def __init__(self, model, compression_interval_days: int = 30):
        self.model = model
        self.interval = int(compression_interval_days)
        # Per-node running total of compressed EULA agents (for reporting).
        # `model.nodes` is a LaserFrame indexed by node, so a scalar property
        # here means "one value per node."
        if not hasattr(self.model.nodes, "eula_count"):
            self.model.nodes.add_scalar_property("eula_count", dtype=np.int32, default=0)

    def _reset_vacated(self, new_count: int, old_count: int) -> None:
        """Reset per-agent props in the vacated region [new_count, old_count)
        so future births reuse those slots with clean defaults, not stale
        EULA data."""
        if new_count >= old_count:
            return
        sl = slice(new_count, old_count)
        p = self.model.people
        p.state[sl] = State.SUSCEPTIBLE.value
        p.history[sl] = 0
        p.current_st[sl] = -1
        p.etimer[sl] = 0
        p.itimer[sl] = 0
        p.rtimer[sl] = 0
        p.is_secondary[sl] = 0

    def step(self, tick: int) -> None:
        # Compress on schedule (every N ticks). Every-tick would be wasteful
        # because per-tick EULA additions are small (~few thousand).
        if (tick + 1) % self.interval != 0:
            return

        state = self.model.people.state
        history = self.model.people.history
        nodeid = self.model.people.nodeid

        # Superimmune = R state + all 4 serotypes in history
        eula_mask = (state == State.RECOVERED.value) & (history == np.uint8(0b1111))
        n_eula = int(eula_mask.sum())
        if n_eula == 0:
            return

        # Bump per-node running total
        np.add.at(self.model.nodes.eula_count, nodeid[eula_mask], 1)

        # Physically remove: squash keeps only non-EULA agents.
        old_count = int(self.model.people.count)
        keep_mask = ~eula_mask
        self.model.people.squash(keep_mask)
        new_count = int(self.model.people.count)

        # Wipe stale data from vacated positions so BirthsByCBR reuses clean slots
        self._reset_vacated(new_count, old_count)


class SerotypeImportation:
    """Introduce serotypes both from a fixed schedule and via continuous
    background importation.

    - `schedule` maps tick → (serotype_idx, count). Fixed events.
    - `background_period` (days) and `background_count` (per event): every
      `background_period` ticks, we import `background_count` cases of a
      randomly-chosen serotype. Simulates travelers / neighboring endemicity
      keeping all 4 serotypes alive.
    - `background_serotypes` (default all four) restricts which serotypes get
      background imports.
    """

    def __init__(
        self,
        model,
        schedule: dict[int, tuple[int, int]] | None = None,
        background_period: int | None = None,
        background_count: int = 2,
        background_serotypes: tuple[int, ...] | None = None,
    ):
        self.model = model
        self.schedule = schedule or {}
        self.background_period = background_period
        self.background_count = int(background_count)
        self.background_serotypes = (
            background_serotypes
            if background_serotypes is not None
            else tuple(range(NUM_SEROTYPES))
        )

    def step(self, tick: int) -> None:
        events = []
        if tick in self.schedule:
            events.append(self.schedule[tick])
        if self.background_period is not None and tick > 0 and (tick % self.background_period) == 0:
            k = int(np.random.choice(self.background_serotypes))
            events.append((k, self.background_count))
        for k, count in events:
            self._seed(tick, k, count)

    def _seed(self, tick: int, k: int, count: int) -> None:
        bit = np.uint8(1 << k)
        state = self.model.people.state
        history = self.model.people.history
        # Candidate = susceptible in S (not currently E/I/R) and never had DENV-k
        cand = np.where((state == State.SUSCEPTIBLE.value) & ((history & bit) == 0))[0]
        if len(cand) == 0:
            return
        n_seed = min(count, len(cand))
        picked = np.random.choice(cand, size=n_seed, replace=False)

        # Send directly to I with that serotype
        state[picked] = State.INFECTIOUS.value
        self.model.people.current_st[picked] = np.int8(k)
        inf_mean = float(getattr(self.model.params, "inf_mean", 5.0))
        self.model.people.itimer[picked] = np.maximum(
            1, np.round(np.random.exponential(inf_mean, size=n_seed))
        ).astype(np.uint16)
        # These are primary (since we drew from history==0-in-that-bit,
        # but some may have prior other-serotype history — mark secondary if so)
        secondary = (history[picked] != 0).astype(np.uint8)
        self.model.people.is_secondary[picked] = secondary

        # Update node aggregates
        nodeid = self.model.people.nodeid
        by_node = np.zeros(self.model.nodes.count, dtype=np.int32)
        np.add.at(by_node, nodeid[picked], 1)
        self.model.nodes.S[tick + 1] -= by_node
        self.model.nodes.I[tick + 1] += by_node
        getattr(self.model.nodes, f"I{k}")[tick + 1] += by_node
        prim_mask = secondary == 0
        sec_mask = secondary == 1
        if prim_mask.any():
            by_prim = np.zeros(self.model.nodes.count, dtype=np.int32)
            np.add.at(by_prim, nodeid[picked][prim_mask], 1)
            getattr(self.model.nodes, f"IPrim{k}")[tick + 1] += by_prim
        if sec_mask.any():
            by_sec = np.zeros(self.model.nodes.count, dtype=np.int32)
            np.add.at(by_sec, nodeid[picked][sec_mask], 1)
            getattr(self.model.nodes, f"ISec{k}")[tick + 1] += by_sec
