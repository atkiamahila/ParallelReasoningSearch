"""PRM-only wait gates and the legacy controller-aware gates.

The PRM-only gates share a new-child comparator, including during discovery.
The legacy controller-aware exact test fails closed before the first candidate;
afterwards it handles the top-M shortlist, adaptive depth/locality, pending
candidate anchors, and candidate-count stopping. No ranking knobs are changed.
Certificates concern their stated comparator, not whole-search equivalence.
Rule 2 is explicitly an estimated risk, not a probability bound.
"""
import copy
import heapq
import math
from types import SimpleNamespace


class NullLog:
    def write(self, text): pass
    def flush(self): pass


def snapshot(state):
    z = copy.copy(state)
    z.nodes = {k: copy.copy(v) for k, v in state.nodes.items()}
    z.frontier = list(state.frontier)
    z.cand_ids = list(state.cand_ids)
    z.recent_candidate_ids = list(state.recent_candidate_ids)
    z.log_f = NullLog()
    return z


def preview(state, groups):
    """Apply ready receipts in the same order used by controller PHASE 3.

    groups: [(physical request key, parent_id, receipts)]. Expansion counts have
    already been reserved at submission. Empty groups requeue their parents.
    Returns a private state and stable identity keys for new children.
    """
    z = snapshot(state)
    identities = {nid: ('node', getattr(n, 'rng_key', '') or nid) for nid,n in z.nodes.items()}
    for _, pid, receipts in groups:
        parent = z.nodes[pid]
        records = []
        for r in receipts:
            if r.get('prm_score') is None:
                continue  # empty/punctuation child
            nid = f'n{z.next_id}'
            z.next_id += 1
            score = float(r['prm_score'])
            node = SimpleNamespace(node_id=nid, parent_id=pid, depth=parent.depth+1,
                prm_score=score, effective_score=score, times_expanded=0,
                is_terminal_candidate=bool(z._candidate_trigger(r['text'])),
                created_at_iter=z.iter, prompt='', completion=r['text'],
                prm_agg=score, rng_key=r.get('rng_key',''))
            z.nodes[nid] = node
            identities[nid] = (('node', r['rng_key']) if r.get('rng_key') else ('child', *r['source_key']))
            records.append(node)
            if node.is_terminal_candidate:
                z.cand_ids.append(nid)
                z.latest_candidate_id = nid
                z.recent_candidate_ids.append(nid)
                z.recent_candidate_ids = z.recent_candidate_ids[-z.locality_penalty_recent_k:]
                z.pending_escape_from_candidate = True
                z.escape_candidate_id = nid
                if not z.candidate_found_yet:
                    z._online_reserved_parent_ids = set()
                    z.candidate_found_yet = True
                    z.candidate_first_found_iter = z.iter
                    z.candidate_first_found_depth = node.depth
                    old = list(z.frontier)
                    z.push_seq = 0
                    fresh, seen = [], set()
                    for item in old:
                        old_id = item[3]
                        if old_id in seen: continue
                        seen.add(old_id)
                        n = z.nodes[old_id]
                        if (not n.is_terminal_candidate and n.depth < z.tree_depth
                                and n.times_expanded < z.max_expansions_per_node):
                            heapq.heappush(fresh, z.frontier_item_for_node(n))
                    z.frontier = fresh
        for node in records:
            if not node.is_terminal_candidate:
                heapq.heappush(z.frontier, z.frontier_item_for_node(node))
        if (not parent.is_terminal_candidate and parent.depth < z.tree_depth
                and parent.times_expanded < z.max_expansions_per_node
                and not any(x[3] == pid for x in z.frontier)):
            heapq.heappush(z.frontier, z.frontier_item_for_node(parent))
    return z, identities


def selected_keys(z, identities, width=None, update_adaptive=True):
    p = snapshot(z)
    reserved = getattr(p, '_online_reserved_parent_ids', set())
    p.frontier = [item for item in p.frontier if item[3] not in reserved]
    target = int(p.cfg['dpts_config'].get('candidate_count_target', 0))
    if target and len(p.cand_ids) >= target:
        return []  # Full wait would stop, rather than select another parent.
    return [identities[n.node_id] for n in p.get_parents_to_expand(
        max_parents=width, update_adaptive=update_adaptive)]


def eligible(z, node):
    return (not node.is_terminal_candidate and node.depth < z.tree_depth
            and node.times_expanded < z.max_expansions_per_node)


def prm_certificate(known, pending_ceilings, width):
    """Shared PRM-only gate, independent of any search-policy ranking.

    known: (stable_key, aggregate_PRM, observed_order) tuples for newly ready,
    expandable, nonterminal children. The pool excludes the old frontier.
    Pending ties lose to already observed children. This certifies only this
    PRM comparator; a caller's actual controller may choose different parents.
    """
    if width < 1:raise ValueError('width must be positive')
    ordered=sorted(enumerate(known),key=lambda x:(-x[1][1],x[1][2],x[0]))
    if len(ordered)<width:
        return dict(close=False,reason='wait',guard='prm_pool_underfilled',
                    risk=None,prm_pool_size=len(known),pending=len(pending_ceilings))
    selected=[v for _,v in ordered[:width]]
    bar=selected[-1][1]
    live=sum(c>bar for c in pending_ceilings)
    return dict(close=live==0,reason='rule1_prm_only' if live==0 else 'wait',
        risk=None,prm_bar=bar,prm_live_pending=live,prm_pool_size=len(known),
        pending=len(pending_ceilings),prm_chosen_keys=[v[0] for v in selected],
        prm_tie_policy='observed_before_pending')


def prm_known(state,groups):
    result=[]
    for _,pid,receipts in groups:
        if state.nodes[pid].depth+1>=state.tree_depth:continue
        for r in receipts:
            if r.get('prm_score') is None or state._candidate_trigger(r['text']):continue
            result.append((('child',*r['source_key']),float(r['prm_score']),
                           r.get('observed_order',r.get('ready_monotonic',0))))
    return result


PRM_MIN_STEP_SAMPLES = 5


def prm_wait_decision(known, pending_ceilings, width, steps=(), *,
                      rule1=True, rule2=False, delta=0.0):
    """Same new-child top-q comparator for the exact and empirical gates.

    Rule 2 estimates an expected count of pending boundary crossers, not a
    calibrated probability or a guarantee about the native controller. Its
    history contains only new-step scores observed so far in this problem.
    Delta zero disables the heuristic, including an empirical zero-tail stop.
    """
    if not math.isfinite(delta) or delta < 0:
        raise ValueError('delta must be finite and nonnegative')
    out=prm_certificate(known,pending_ceilings,width)
    exact=out['close']
    out.update(prm_certificate_exact=exact,prm_step_samples=len(steps))
    if exact and rule1:return out
    out.update(close=False,reason='wait')
    if not rule2 or delta == 0 or 'prm_bar' not in out:return out
    if len(steps) < PRM_MIN_STEP_SAMPLES:
        return dict(out,guard='insufficient_step_history')
    hits=sum(s > out['prm_bar'] for s in steps)
    tail=hits/len(steps)
    risk=out['prm_live_pending']*tail
    out.update(risk=risk,prm_tail_probability=tail,prm_tail_hits=hits,
               risk_kind='estimated_boundary_crossers')
    if risk <= delta:out.update(close=True,reason='rule2_prm_estimated')
    return out


def assess_prm_only(state,groups,pending,steps=(),*,rule1=True,rule2=False,delta=0.0):
    ceilings=[]
    for p in pending:
        parent=state.nodes[p['parent_id']]
        if parent.depth+1>=state.tree_depth:continue
        if p.get('text') is not None and state._candidate_trigger(p['text']):continue
        ceilings.append(min(1.0,float(parent.prm_agg)))
    return prm_wait_decision(prm_known(state,groups),ceilings,state.current_expand_width(),
                             steps,rule1=rule1,rule2=rule2,delta=delta)


def assess(state, groups, pending, steps, outcomes_seen, candidates_seen,
           rule1=True, rule2=False, delta=0.0):
    """pending entries carry parent_id, unique source_key and optional text.

    A missing text is an unfinished generation and may still become a candidate.
    All bounds are conservative; comparisons at equality are treated as threats.
    """
    result = dict(close=False, reason='wait', risk=None, pending=len(pending))
    # Discovery uses a frontier-dependent depth bonus and possible policy
    # switches. This legacy controller-specific proof still fails closed there;
    # the shared PRM-only gate is separately usable during discovery.
    if not state.candidate_found_yet:
        return dict(result, guard='before_first_candidate')
    if (state.depth_bonus_mode != 'until_first_candidate'
            or float(state.cfg['dpts_config'].get('nll_lambda', 0)) != 0
            or state.adaptive_branching_enabled):
        return dict(result, guard='unsupported_ranking')
    z, ids = preview(state, groups)
    chosen = snapshot(z).get_parents_to_expand()
    width = z.current_expand_width()
    if len(chosen) != width:
        return dict(result, guard='underfilled_selection')
    chosen_ids = {n.node_id for n in chosen}
    chosen_keys = [ids[n.node_id] for n in chosen]
    items = sorted(z.frontier)
    if len({x[3] for x in items}) != len(items):
        return dict(result, guard='duplicate_heap_entries')
    # Post-candidate heap keys must actually equal raw PRM; refuse silent drift.
    if any(not math.isclose(-x[0], z.nodes[x[3]].prm_score, abs_tol=1e-10)
           for x in items if math.isfinite(z.nodes[x[3]].prm_score)):
        return dict(result, guard='non_prm_heap_key')
    top_m = max(1, z.adaptive_locality_top_m)
    shortlist = [z.nodes[x[3]] for x in items[:top_m] if eligible(z, z.nodes[x[3]])]
    ranks = {x[3]: i+1 for i, x in enumerate(items)}
    may_candidate = [p for p in pending if p.get('text') is None or z._candidate_trigger(p['text'])]
    target = int(z.cfg['dpts_config'].get('candidate_count_target', 0))
    target_guard = bool(target and len(z.cand_ids)+len(may_candidate) >= target)
    upper = []
    for p in pending:
        parent = z.nodes[p['parent_id']]
        cap = min(1.0, float(parent.prm_agg))
        if not math.isfinite(cap): cap = 1.0
        upper.append((p, parent, cap))
    # Guarantee that no selected known node can be pushed out of raw top-M.
    shortlist_exact = True
    crowd_risk = 0.0

    def tail(bar):
        return 1.0 if len(steps) < 5 else sum(s > bar for s in steps)/len(steps)

    for node in chosen:
        required = top_m-ranks[node.node_id]+1
        possible = sum(cap >= node.prm_score for _, _, cap in upper)
        if possible >= required: shortlist_exact = False
        expected = sum(tail(node.prm_score) for _, _, cap in upper if cap >= node.prm_score)
        crowd_risk += min(1.0, expected/max(1, required))
    anchors = [z.latest_candidate_id]
    # Over-approximate all anchors, including a pending child's structural path.
    for i, p in enumerate(may_candidate):
        nid = f'__pending_anchor_{i}'
        parent = z.nodes[p['parent_id']]
        z.nodes[nid] = SimpleNamespace(node_id=nid,parent_id=parent.node_id,depth=parent.depth+1)
        anchors.append(nid)
    exact = shortlist_exact and not target_guard
    known_invariant = True
    direct_risk = 0.0
    base_anchor = z.latest_candidate_id
    for anchor in anchors:
        z.latest_candidate_id = anchor
        scores = {n.node_id:z._selection_score_with_adaptive_controls(n)[0] for n in shortlist}
        bar = min(scores[n.node_id] for n in chosen)
        other = max((v for k,v in scores.items() if k not in chosen_ids), default=-math.inf)
        if other >= bar:
            exact = False
            known_invariant = False
        local_risk = 0.0
        for p, parent, cap in upper:
            depth = parent.depth+1
            # An ineligible node still consumes a shortlist slot, handled above.
            if depth >= z.tree_depth: continue
            probe = SimpleNamespace(depth=depth)
            depth_term = z._adaptive_depth_term(probe)
            structural = z.adaptive_depth_mu_t*depth_term if z.adaptive_depth_enabled else 0.0
            # Zero is a valid lower bound for nonnegative locality penalty.
            structural += max(0.0, -z.adaptive_locality_lambda_t) if z.adaptive_locality_enabled else 0.0
            if cap+structural >= bar:
                exact = False
                local_risk += tail(bar-structural)
        direct_risk = max(direct_risk, local_risk)
    z.latest_candidate_id = base_anchor
    # Candidate/stop components are empirical safeguards, not exact bounds.
    terminal_p = (candidates_seen+1)/(outcomes_seen+2)
    terminal_expected = len(may_candidate)*terminal_p
    anchor_risk = min(1.0,terminal_expected) if not known_invariant else 0.0
    stop_risk = min(1.0,terminal_expected/max(1,target-len(z.cand_ids))) if target else 0.0
    risk = direct_risk+crowd_risk+anchor_risk+stop_risk
    result.update(risk=risk, history_n=len(steps), chosen_keys=chosen_keys,
        exact=exact, shortlist_exact=shortlist_exact, target_guard=target_guard,
        direct_risk=direct_risk,crowd_risk=crowd_risk,anchor_risk=anchor_risk,stop_risk=stop_risk)
    if rule1 and exact:
        result.update(close=True,reason='rule1_exact')
    elif rule2 and delta > 0 and risk <= delta:
        result.update(close=True,reason='rule2_estimated')
    return result
