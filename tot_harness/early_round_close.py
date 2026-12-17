"""Persistent immediate-PRM executor with carry-over and online rule checks.

No requests are canceled at an early round boundary. Expansion reservations are
taken at submission, and each child is delivered once. Cancellation is only for
problem termination/error/cleanup. The same executor is used by the full-wait
comparison, so all arms share reservation and candidate-publication semantics.
"""
import asyncio
import concurrent.futures
import copy
import json
import math
import queue
import threading
import time
from types import SimpleNamespace

from tot_harness.online_wait_rules import assess, assess_prm_only, prm_known, prm_certificate, prm_wait_decision, preview, selected_keys, snapshot


def missing_score_fields(score, rec, text):
    return dict(prm_score=score, prm_step_score=(rec or {}).get('step_score'),
                child_completion=text)


class EarlyRoundExecutor:
    def __init__(self, backend, scorer, token_counter, incremental_scorer, bad_child,
                 fraction, log_f, *, rule1=False, rule2=False, delta=0.0, rule1_mode='controller',
                 resource_cap=0, refill_mode='round'):
        self.backend, self.scorer = backend, scorer
        self.counter, self.incr, self.bad = token_counter, incremental_scorer, bad_child
        self.fraction, self.log = fraction, log_f
        self.rule1, self.rule2, self.delta = rule1, rule2, delta
        if rule1_mode not in ('controller','prm'):raise ValueError('Invalid Rule-1 mode')
        if not math.isfinite(delta) or delta < 0:raise ValueError('delta must be finite and nonnegative')
        self.rule1_mode=rule1_mode
        if resource_cap < 0:raise ValueError('resource_cap must be nonnegative')
        if refill_mode not in ('round','incremental'):raise ValueError('Invalid refill mode')
        if refill_mode == 'incremental' and (rule1 or rule2) and rule1_mode != 'prm':
            raise ValueError('Incremental refill requires PRM-only mode')
        self.resource_cap = int(resource_cap)
        self.refill_mode = refill_mode
        self.incremental = refill_mode == 'incremental' and (rule1 or rule2)
        self.grants, self.proxy_pool, self.spent_proxy = {}, {}, set()
        self.selection_batches, self.logical_widths = {}, {}
        self.logical_phases, self.last_full_wait = {}, {}
        self.grant_reasons, self.grant_witnesses = {}, {}
        self.completed_selections = {}
        self.receipt_order=0
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.events = queue.Queue()
        self.contexts, self.outcomes, self.histories, self.counts = {}, {}, {}, {}
        self.shadows = []
        self.error = None
        self.closed = False

    def emit(self, event, **kw):
        self.log.write(json.dumps(dict(event=event, **kw), allow_nan=False)+'\n')
        self.log.flush()

    async def _source(self, ctx, prompts, mapping, sampling):
        from tot_harness.pipeline import run_round
        ctx['task'] = asyncio.current_task()
        try:
            result = await run_round(self.backend, self.scorer, self.counter,
                prompts, mapping, sampling, ctx['id'], self.bad,
                prm_mode='incremental', incremental_scorer=self.incr,
                prm_dispatch_mode='immediate',
                child_ready_callback=lambda r:self.events.put(('ready',ctx['id'],r)),
                child_generated_callback=lambda r:self.events.put(('generated',ctx['id'],r)))
            self.events.put(('done',ctx['id'],result[-1]))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self.events.put(('error',ctx['id'],exc))
            raise

    def _submit(self, prompts, request_map, sampling, round_id):
        if not request_map: return
        sid = str(request_map[0][0].id)
        if any(str(s.id)!=sid for s,_ in request_map):
            raise ValueError('Online rules require one active problem')
        ctx = dict(id=round_id, sid=sid, state=request_map[0][0],
            parents=[p.node_id for _,p in request_map], n=int(sampling['n']),
            ready={}, generated={}, delivered=set(), announced=set(),
            gen_credited={}, start=time.monotonic(), done=False, canceled=False)
        if round_id in self.contexts: raise RuntimeError('Duplicate source round ID')
        self.contexts[round_id] = ctx
        state = request_map[0][0]
        cap = self.cap(state)
        before = self.inflight(state)-len(ctx['parents'])*ctx['n']
        submitted = len(request_map)*ctx['n']
        if before + submitted > cap:
            del self.contexts[round_id]
            raise RuntimeError(f'Resource cap exceeded: {before}+{submitted}>{cap}')
        immutable=[]
        for s,p in request_map:
            if p.times_expanded >= s.max_expansions_per_node:
                raise RuntimeError('Expansion reservation exceeds configured limit')
            p.times_expanded += 1
            reserved = copy.copy(p)
            reserved.reserved_expansion_ordinal = p.times_expanded
            immutable.append((s,reserved))
            # An actually expanded child is no longer an unused readiness witness.
            from tot_harness.search_identity import parent_key
            for key, (_, receipt) in self.proxy_pool.get(sid, {}).items():
                if receipt.get('rng_key') == parent_key(p):self.spent_proxy.add(key)
        self.histories.setdefault(sid,[])
        self.counts.setdefault(sid,dict(seen=0,candidates=0,generated=0,submitted=0))
        self.counts[sid]['submitted'] += len(request_map)*ctx['n']
        ctx['future'] = asyncio.run_coroutine_threadsafe(
            self._source(ctx,list(prompts),immutable,dict(sampling)),self.loop)
        from tot_harness.search_identity import parent_key, request_tag
        from tot_harness.backend_vllm_async import derive_seed
        self.emit('online_source_submit',problem_id=sid,source_round_id=round_id,
            parents=ctx['parents'],children=len(request_map)*ctx['n'],
            choices_per_request=ctx['n'],submit_monotonic=ctx['start'],
            reservation_ordinals=[p.times_expanded for _,p in immutable],
            parent_rng_keys=[parent_key(p) for _,p in immutable],
            seed_tags=[request_tag(s.id,p) for s,p in immutable],
            request_seeds=[derive_seed(getattr(self.backend,'base_seed',42),request_tag(s.id,p)) for s,p in immutable],
            resource_cap=cap,inflight_before=before,inflight_after=before+submitted,
            capacity_scope='submitted_until_prm_ready',
            admission_reason=self.grant_reasons.get(sid,'startup'))

    def _consume(self, event):
        kind,cid,value = event
        ctx = self.contexts.get(cid)
        if ctx is None or ctx['canceled']: return
        if kind=='error':
            self.error=value
            return
        if kind=='generated':
            key=tuple(value['key'])
            if key in ctx['generated']: raise RuntimeError('Duplicate generation receipt')
            ctx['generated'][key]=value
            self.counts[ctx['sid']]['generated'] += 1
            self.emit('online_child_generated',problem_id=ctx['sid'],source_round_id=cid,
                source_req_idx=key[0],source_child_idx=key[1],
                arrival_monotonic=value['arrival_monotonic'],generated_tokens=value['generated_tokens'])
        elif kind=='ready':
            key=tuple(value['key'])
            if key in ctx['ready']: raise RuntimeError('Duplicate scored receipt')
            self.receipt_order+=1
            value=dict(value,source_key=(cid,*key),observed_order=self.receipt_order)
            ctx['ready'][key]=value
            self.outcomes[value['source_key']]=value
            self.emit('online_child_ready',problem_id=ctx['sid'],source_round_id=cid,
                source_req_idx=key[0],source_child_idx=key[1],
                ready_monotonic=value['ready_monotonic'],prm_score=value['prm_score'],
                prm_step_score=(value.get('incr_rec') or {}).get('step_score'),
                rng_key=value.get('rng_key'),request_seed=value.get('request_seed'))
            self.proxy_pool.setdefault(ctx['sid'], {})[value['source_key']] = (ctx['parents'][key[0]], value)
            self.emit('online_capacity',problem_id=ctx['sid'],resource_cap=self.cap(ctx['state']),
                inflight=self.inflight(ctx['state']),free_slots=self.free_slots(ctx['state']),
                release_stage='prm_ready',source_key=list(value['source_key']))
            if value['prm_score'] is not None:
                if not math.isfinite(float(value['prm_score'])):
                    raise RuntimeError('Nonfinite PRM receipt')
                step=float(value['incr_rec']['step_score'])
                if not math.isfinite(step) or not 0 <= step <= 1:
                    raise RuntimeError('Online ceiling requires step probabilities in [0,1]')
                self.histories[ctx['sid']].append(step)
                self.counts[ctx['sid']]['seen'] += 1
                self.counts[ctx['sid']]['candidates'] += int(ctx['state']._candidate_trigger(value['text']))
        elif kind=='done':
            ctx['done']=True
            expected=len(ctx['parents'])*ctx['n']
            if len(ctx['ready'])!=expected or len(ctx['generated'])!=expected:
                self.error=RuntimeError(f"Incomplete source {cid}: {len(ctx['ready'])}/{expected}")
                return
            self.emit('online_source_complete',problem_id=ctx['sid'],source_round_id=cid,
                source_wall_s=value['round_wall_s'],children=expected,
                prm_busy_s=value['prm_busy_s'],prm_tail_s=value['prm_tail_s'],
                prm_request_sum_s=value['prm_request_sum_s'],
                generated_tokens=sum(r['generated_tokens'] for r in ctx['generated'].values()))
        self._audit_shadows()

    def drain(self):
        while True:
            try:self._consume(self.events.get_nowait())
            except queue.Empty:break
        self.raise_failed()

    def raise_failed(self):
        if self.error is not None: raise RuntimeError('Online pipeline failed') from self.error

    def _active(self, sid=None):
        return [c for c in self.contexts.values() if not c['canceled']
            and (sid is None or c['sid']==sid)]

    def has_pending(self, state=None):
        self.drain()
        sid=str(state.id) if state is not None else None
        return any(len(c['delivered'])<len(c['parents'])*c['n'] for c in self._active(sid))

    def parent_pending(self, state, nid):
        return any(nid==p and any((i,j) not in c['delivered'] for j in range(c['n']))
            for c in self._active(str(state.id)) for i,p in enumerate(c['parents']))

    def _view(self, sid):
        groups,pending=[],[]
        for c in sorted(self._active(sid),key=lambda c:c['id']):
            for i,pid in enumerate(c['parents']):
                receipts=[r for (ri,j),r in sorted(c['ready'].items())
                    if ri==i and (ri,j) not in c['delivered']]
                if receipts or i not in c['announced']:
                    groups.append(((c['id'],i),pid,receipts))
                for j in range(c['n']):
                    key=(i,j)
                    if key not in c['ready']:
                        pending.append(dict(parent_id=pid,source_key=(c['id'],i,j),
                            text=c['generated'].get(key,{}).get('text')))
        return groups,pending

    def cap(self, state):
        cap = self.resource_cap or max(state.discover_width * state.discover_branching,
                                      state.diversify_width * state.diversify_branching)
        if cap < max(state.discover_width * state.discover_branching,
                     state.diversify_width * state.diversify_branching):
            raise ValueError('Resource cap must admit a full native W*B wave for the matched baseline')
        return cap

    def inflight(self, state):
        return sum(len(c['parents'])*c['n']-len(c['ready'])
                   for c in self._active(str(state.id)))

    def free_slots(self, state):
        return self.cap(state)-self.inflight(state)

    def selection_limit(self, state):
        self.drain()
        sid = str(state.id)
        self._ensure_cohort(state)
        capacity = self.free_slots(state)//state.current_branching()
        width = state.current_expand_width()
        if self.incremental:
            batch = self.selection_batches.get(sid, [])
            remaining = self.logical_widths.get(sid, width)-len(batch)
            return min(width, remaining, capacity, self.grants.get(sid, width))
        return width if capacity >= width else 0

    def record_selection(self, state, parents):
        sid = str(state.id)
        self.grants[sid] = 0
        if self.incremental:
            witnesses=self.grant_witnesses.pop(sid,[])
            self.spent_proxy.update(tuple(k[1:]) for k in witnesses[:len(parents)])
        if not self.incremental or not parents:return
        batch = self.selection_batches.setdefault(sid, [])
        if not batch:self.logical_widths[sid] = state.current_expand_width()
        remaining = self.logical_widths[sid]-len(batch)
        batch.extend(parents)
        # An underfilled full-wait selection (including startup) is a complete
        # native decision. A partial early selection waits for its remaining slots.
        if (len(batch) == self.logical_widths[sid]
                or (self.last_full_wait.get(sid, True) and len(parents) < remaining)):
            state.update_selection_controls(batch)
            self.completed_selections[sid]=self.completed_selections.get(sid,0)+1
            self.emit('online_logical_selection',problem_id=sid,
                parents=[p.node_id for p in batch],parent_slots=len(batch),
                adaptive_update=True)
            self.selection_batches[sid] = []
            self._expire_committed_proxy(sid)
        state._online_reserved_parent_ids={p.node_id for p in self.selection_batches.get(sid,[])}

    def _ensure_cohort(self, state):
        sid=str(state.id);phase=bool(state.candidate_found_yet)
        if sid in self.logical_phases and self.logical_phases[sid]!=phase:
            # Do not mix discovery selections into the post-candidate signal.
            if self.selection_batches.get(sid):
                self.completed_selections[sid]=self.completed_selections.get(sid,0)+1
                self.emit('online_logical_selection',problem_id=sid,
                    parents=[p.node_id for p in self.selection_batches[sid]],
                    parent_slots=len(self.selection_batches[sid]),
                    adaptive_update=False,phase_switch=True)
            self.selection_batches[sid]=[]
            self.logical_widths[sid]=state.current_expand_width()
            self._expire_committed_proxy(sid)
        self.logical_phases[sid]=phase
        state._online_reserved_parent_ids={p.node_id for p in self.selection_batches.get(sid,[])}

    def _expire_committed_proxy(self, sid):
        # A completed logical selection makes already committed leftovers old
        # frontier nodes. They must not become perpetual no-wait witnesses.
        pool=self.proxy_pool.get(sid,{})
        expired={key for key in pool if key[0] in self.contexts
                 and key[1:] in self.contexts[key[0]]['delivered']}
        for key in expired:del pool[key]
        self.spent_proxy.difference_update(expired)

    def _proxy_known(self, state):
        """Unused newly returned children, retained across partial delivery slices.

        Each certificate witness can authorize only one parent slot, regardless
        of which parent the native controller actually selects.
        """
        sid=str(state.id)
        by_rng={getattr(n,'rng_key',''):n for n in state.nodes.values() if getattr(n,'rng_key','')}
        out=[]
        for key,(pid,r) in self.proxy_pool.get(sid,{}).items():
            if key in self.spent_proxy or r['prm_score'] is None or state._candidate_trigger(r['text']):continue
            if state.nodes[pid].depth+1 >= state.tree_depth:continue
            node=by_rng.get(r.get('rng_key'))
            if node is not None and (node.times_expanded >= state.max_expansions_per_node
                                     or node.is_terminal_candidate):continue
            out.append((('child',*key),float(r['prm_score']),r['observed_order']))
        return out

    def _refill_decision(self, state, pending):
        width=state.current_expand_width()
        sid=str(state.id)
        remaining=self.logical_widths.get(sid,width)-len(self.selection_batches.get(sid,[]))
        slots=min(width,remaining,self.free_slots(state)//state.current_branching())
        result=dict(close=False,reason='wait',risk=None,refill_slots=0)
        if not slots:return dict(result,guard='resource_capacity')
        known=self._proxy_known(state)
        ceilings=[]
        for p in pending:
            parent=state.nodes[p['parent_id']]
            if parent.depth+1>=state.tree_depth:continue
            if p.get('text') is not None and state._candidate_trigger(p['text']):continue
            ceilings.append(min(1.,float(parent.prm_agg)))
        # Prefer any exact prefix before spending empirical risk on a larger one.
        # Each pass takes the largest passing prefix fitting free B-child slots.
        passes=([False] if self.rule1 else [])+([True] if self.rule2 else [])
        for empirical in passes:
            for q in range(min(slots,len(known)),0,-1):
                out=prm_wait_decision(known,ceilings,q,self.histories.get(sid,()),
                    rule1=not empirical,rule2=empirical,delta=self.delta)
                if out['close']:
                    return dict(out,refill_slots=q,prm_known_at_decision=known)
        return dict(result,guard='no_certified_prefix',prm_pool_size=len(known))

    def _shadow(self, state, groups, pending, decision, round_id):
        # Snapshot-local counterfactual, never a claim about the future path.
        width=decision.get('refill_slots',state.current_expand_width())
        z,ids=preview(state,groups)
        expected=selected_keys(z,ids,width,update_adaptive=not self.incremental)
        scope=[];headers=[]
        for g,pid,receipts in groups:
            headers.append((g,pid))
            scope.extend(r['source_key'] for r in receipts)
        for p in pending:
            g=p['source_key'][:2]
            if (g,p['parent_id']) not in headers:headers.append((g,p['parent_id']))
            scope.append(p['source_key'])
        self.shadows.append(dict(state=snapshot(state),sid=str(state.id),
            scope=set(scope),headers=headers,expected=set(expected),
            reason=decision['reason'],round_id=round_id,width=width,
            early_candidates=len(z.cand_ids),
            pending_keys={p['source_key'] for p in pending},
            prm_known=decision.get('prm_known_at_decision',prm_known(state,groups)),
            prm_bar=decision.get('prm_bar'),estimated_risk=decision.get('risk'),
            prm_tail_probability=decision.get('prm_tail_probability'),
            prm_step_samples=decision.get('prm_step_samples'),
            prm_expected=set(decision.get('prm_chosen_keys',[]))))

    def _audit_shadows(self):
        keep=[]
        for a in self.shadows:
            if not a['scope'].issubset(self.outcomes):
                keep.append(a);continue
            groups=[]
            for g,pid in sorted(a['headers']):
                receipts=[self.outcomes[k] for k in sorted(a['scope']) if k[:2]==g]
                groups.append((g,pid,receipts))
            z,ids=preview(a['state'],groups)
            ref=set(selected_keys(z,ids,a['width'],update_adaptive=not self.incremental));got=a['expected']
            agree=len(ref&got)/len(ref) if ref else float(not got)
            exact=ref==got
            extra=dict(controller_early_keys=sorted(got),controller_full_wait_keys=sorted(ref),
                       parent_slots=a['width'],
                       early_would_stop=bool(z.cfg['dpts_config'].get('candidate_count_target',0)
                           and a['early_candidates']>=z.cfg['dpts_config']['candidate_count_target']),
                       full_wait_would_stop=bool(z.cfg['dpts_config'].get('candidate_count_target',0)
                           and len(z.cand_ids)>=z.cfg['dpts_config']['candidate_count_target']))
            extra['stop_disagreement']=extra['early_would_stop']!=extra['full_wait_would_stop']
            if a['reason'] in ('rule1_prm_only','rule2_prm_estimated'):
                known=list(a['prm_known'])
                crossed=0
                for key in a['pending_keys']:
                    r=self.outcomes[key]
                    parent=a['state'].nodes[self.contexts[key[0]]['parents'][key[1]]]
                    if (r['prm_score'] is not None and not a['state']._candidate_trigger(r['text'])
                            and parent.depth+1<a['state'].tree_depth):
                        known.append((('child',*key),float(r['prm_score']),r['observed_order']))
                        crossed+=r['prm_score']>a['prm_bar']
                pr=prm_certificate(known,[],a['width'])
                pref=set(pr.get('prm_chosen_keys',[]));pok=pref==a['prm_expected']
                extra.update(prm_exact_set=pok,prm_reference_count=len(pref),
                    prm_agreement=len(pref&a['prm_expected'])/len(pref) if pref else float(not a['prm_expected']),
                    prm_early_keys=sorted(a['prm_expected']),prm_full_wait_keys=sorted(pref))
                extra.update(prm_bar=a['prm_bar'],estimated_risk=a['estimated_risk'],
                    prm_tail_probability=a['prm_tail_probability'],prm_step_samples=a['prm_step_samples'],
                    prm_realized_crossers=crossed)
                if not pok and a['reason']=='rule1_prm_only':
                    self.error=RuntimeError('PRM-only Rule 1 comparator violation')
            self.emit('online_rule_shadow',problem_id=a['sid'],batch_id=a['round_id'],
                reason=a['reason'],agreement=agree,exact_set=exact,reference_count=len(ref),**extra)
            if a['reason']=='rule1_exact' and not exact:
                self.error=RuntimeError('Rule 1 shadow certificate violation')
        self.shadows=keep

    def run(self, prompts, request_map, sampling, round_id, deadline=math.inf):
        self.drain()
        self._submit(prompts,request_map,sampling,round_id)
        contexts=self._active()
        if not contexts: raise RuntimeError('Online executor called without work')
        sid=contexts[-1]['sid'];state=contexts[-1]['state'];t0=time.monotonic()
        decision=dict(reason='full_wait',close=False,risk=None)
        while True:
            self.drain()
            groups,pending=self._view(sid)
            available=sum(len(rs) for _,_,rs in groups)
            # A shared candidate-publication stop applies equally to all arms.
            target=int(state.cfg['dpts_config'].get('candidate_count_target',0))
            new_cands=sum(state._candidate_trigger(r['text']) for _,_,rs in groups
                          for r in rs if r['prm_score'] is not None)
            if available and target and len(state.cand_ids)+new_cands>=target and (self.rule1 or self.rule2 or self.fraction or not pending):
                decision=dict(reason='candidate_target_ready',close=True,risk=None)
                break
            if not pending:
                # With no hidden competitors, retain the native underfilled / old
                # frontier fallback instead of requiring a new-child proxy pool.
                decision=dict(reason='full_wait',close=False,risk=None,
                    refill_slots=min(state.current_expand_width(),
                    self.free_slots(state)//state.current_branching()))
                break
            if available or self.incremental:
                if self.incremental:
                    decision=self._refill_decision(state,pending)
                elif self.fraction:
                    total=sum(c['n']*len(c['parents']) for c in self._active(sid))
                    received=sum(len(c['ready']) for c in self._active(sid))
                    decision=dict(reason='scored_fraction',close=received>=self.fraction*total,risk=None)
                elif self.rule1 or self.rule2:
                    if self.rule1_mode=='prm':
                        decision=assess_prm_only(state,groups,pending,self.histories[sid],
                            rule1=self.rule1,rule2=self.rule2,delta=self.delta)
                    else:
                        counts=self.counts[sid]
                        decision=assess(state,groups,pending,self.histories[sid],
                            counts['seen'],counts['candidates'],self.rule1,self.rule2,self.delta)
                if decision['close']:
                    if (not self.incremental and self.free_slots(state) <
                            state.current_expand_width()*state.current_branching()):
                        decision=dict(reason='wait',close=False,risk=None,guard='whole_wave_capacity')
                    else:break
            if time.time()>=deadline:
                raise TimeoutError('Online problem deadline reached with unfinished work')
            timeout=min(.1,max(.001,deadline-time.time())) if math.isfinite(deadline) else .1
            try:self._consume(self.events.get(timeout=timeout))
            except queue.Empty:pass
        self.emit('online_rule_close',problem_id=sid,batch_id=round_id,
            rule1=self.rule1,rule2=self.rule2,delta=self.delta,rule1_mode=self.rule1_mode,
            available_children=available,pending_children=len(pending),
            resource_cap=self.cap(state),free_slots=self.free_slots(state),refill_mode=self.refill_mode,
            wait_s=time.monotonic()-t0,**{k:v for k,v in decision.items() if k not in ('chosen_keys','prm_chosen_keys','prm_known_at_decision')})
        if decision['close'] and decision['reason'] in ('rule1_exact','rule2_estimated','rule1_prm_only','rule2_prm_estimated'):
            self._shadow(state,groups,pending,decision,round_id)
        self.grants[sid]=decision.get('refill_slots',state.current_expand_width())
        self.last_full_wait[sid]=not pending
        self.grant_reasons[sid]=decision['reason']
        self.grant_witnesses[sid]=decision.get('prm_chosen_keys',[])
        return self._deliver(sid,groups,t0)

    def _deliver(self,sid,groups,t0):
        mapping=[];results=[];toks={};scores={};incr={};chars={};times={};calls=[]
        for i,(g,pid,receipts) in enumerate(groups):
            c=self.contexts[g[0]];ri=g[1];state=c['state'];parent=state.nodes[pid]
            mapping.append((state,parent));meta=[]
            for j,r in enumerate(receipts):
                key=(i,j);source=r['source_key'];c['delivered'].add(source[1:])
                toks[key]=r['generated_tokens']
                if r['prm_score'] is not None:
                    scores[key]=r['prm_score'];incr[key]=r['incr_rec'];chars[key]=r['chars'];times[key]=r['prm_http_s']
                    calls.append(dict(key=list(key),n_items=1,problem_ids=[sid],wall_s=r['prm_http_s']))
                meta.append(dict(source_round_id=source[0],source_req_idx=source[1],source_child_idx=source[2],
                    source_round_start_monotonic=r['source_round_start_monotonic'],
                    score_ready_monotonic=r['ready_monotonic'],arrival_monotonic=r['arrival_monotonic'],
                    rng_key=r.get('rng_key'),expansion_ordinal=r.get('expansion_ordinal'),
                    seed_tag=r.get('seed_tag'),request_seed=r.get('request_seed')))
            c['announced'].add(ri)
            gen_total=max((r['arrival_monotonic']-r['send_monotonic'] for r in receipts),default=0.0)
            gen_delta=max(0.0,gen_total-c['gen_credited'].get(ri,0.0))
            c['gen_credited'][ri]=max(gen_total,c['gen_credited'].get(ri,0.0))
            results.append(SimpleNamespace(texts=[r['text'] for r in receipts],
                token_logprobs=[r['token_logprobs'] for r in receipts],tokens=[r['tokens'] for r in receipts],
                time_llm_forward_s=gen_delta,source_children=meta,count_parent_expansion=False))
        wall=time.monotonic()-t0
        stats=dict(round_wall_s=wall,num_requests=len(mapping),stream_children=True,
            prm_dispatch_mode='immediate',prm_busy_s=0.0,prm_tail_s=0.0,
            prm_calls=calls,online_slice=True,
            timing_scope='delivery_slice; physical PRM timing is in online_source_complete',
            pending_children=sum(len(c['parents'])*c['n']-len(c['delivered']) for c in self._active(sid)))
        return mapping,results,toks,scores,incr,chars,times,stats

    def cancel_state(self,state):
        self.drain()
        sid=str(state.id)
        pending=sum(len(c['parents'])*c['n']-len(c['delivered']) for c in self._active(sid))
        contexts=self._active(sid)
        inflight=self.inflight(state)
        ready_uncommitted=pending-inflight
        for c in contexts:c['canceled']=True
        async def cancel_sources():
            tasks=[]
            for c in contexts:
                task=c.get('task')
                if task is not None:
                    if not task.done():task.cancel()
                    tasks.append(task)
                else:c['future'].cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
        asyncio.run_coroutine_threadsafe(cancel_sources(),self.loop).result(timeout=15)
        incomplete=sum(a['sid']==sid for a in self.shadows)
        self.shadows=[a for a in self.shadows if a['sid']!=sid]
        self.emit('online_problem_end',problem_id=sid,pending_children_at_stop=pending,
            incomplete_shadow_audits=incomplete,end_monotonic=time.monotonic(),
            inflight_at_stop=inflight,ready_uncommitted_at_stop=ready_uncommitted,
            resource_cap=self.cap(state),**self.counts.get(sid,{}))
        cids={c['id'] for c in contexts}
        self.outcomes={k:v for k,v in self.outcomes.items() if k[0] not in cids}
        self.contexts={k:v for k,v in self.contexts.items() if k not in cids}
        self.histories.pop(sid,None)
        self.proxy_pool.pop(sid,None)
        self.spent_proxy={k for k in self.spent_proxy if k[0] not in cids}
        self.selection_batches.pop(sid,None)
        self.logical_widths.pop(sid,None)
        self.grants.pop(sid,None)
        self.logical_phases.pop(sid,None)
        self.last_full_wait.pop(sid,None)
        self.grant_reasons.pop(sid,None)
        self.grant_witnesses.pop(sid,None)
        self.completed_selections.pop(sid,None)

    def close(self):
        if self.closed:return
        self.closed=True
        async def cleanup():
            tasks=[c['task'] for c in self.contexts.values() if c.get('task') is not None]
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            await self.backend.close()
        try:asyncio.run_coroutine_threadsafe(cleanup(),self.loop).result(timeout=15)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
            if not self.thread.is_alive():self.loop.close()
