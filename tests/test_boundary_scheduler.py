"""Independent enumeration and boundary semantics for candidate-model scheduling."""
from dataclasses import replace
from itertools import combinations
from time import perf_counter
import unittest

import numpy as np

from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_scheduler import (
    boundary_local_schedule, build_boundary, conditional_value, marginal_greedy,
    solve_boundary,
)
from rrmbg.config import ScenarioConfig
from rrmbg.graph import ConflictModel, build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.synthetic import Candidate, UserState, PUCCH_SU, PUSCH_SU, PUSCH_MU2


def setup(condition="higher_order"):
    config = ScenarioConfig("check", 5, 4, 2, 1, condition=condition,
                            soft_interference_lambda=.4, higher_order_lambda=.7,
                            higher_order_threshold=1)
    def cand(i, users, channel, start, length, weight):
        return Candidate(100+i, 0, users, channel, start, length, weight,
                         tuple(.5 for _ in users))
    candidates = [cand(0, (0,), PUSCH_SU, 0, 2, 1.1),
                  cand(1, (1,), PUSCH_SU, 1, 2, 1.2),
                  cand(2, (0,), PUCCH_SU, 3, 1, .9),
                  cand(3, (2,3), PUSCH_MU2, 0, 2, 1.8),
                  cand(4, (4,), PUSCH_SU, 2, 2, .8),
                  cand(5, (2,), PUSCH_SU, 1, 1, .7)]
    state = UserState(np.zeros((5,1)), np.ones(5), np.ones(5),
                      .6*np.ones((5,5))+.4*np.eye(5))
    return candidates, build_conflict_model(candidates, config, state), config


def exhaustive(candidates, model, config, outside, region):
    outside_value = evaluate_solution(candidates, list(outside), model, config)["objective"]
    best = -np.inf
    for mask in range(1 << len(region)):
        local = [region[j] for j in range(len(region)) if mask & (1 << j)]
        whole = sorted([*outside, *local])
        metrics = evaluate_solution(candidates, whole, model, config)
        if metrics["conflict_count"] == 0:
            best = max(best, metrics["objective"]-outside_value)
    return float(best)


def improvement_toy():
    config = ScenarioConfig("exchange", 3, 2, 1, 1)
    candidates = [Candidate(20,0,(0,),PUSCH_SU,0,2,3.,(3.,)),
                  Candidate(21,0,(1,),PUSCH_SU,0,1,2.,(2.,)),
                  Candidate(22,0,(2,),PUSCH_SU,1,1,2.,(2.,))]
    state = UserState(np.zeros((3,1)),np.ones(3),np.ones(3),np.eye(3))
    return candidates, build_conflict_model(candidates,config,state), config


class BoundarySchedulerTests(unittest.TestCase):
    def test_conditional_objective_and_search_against_full_evaluator(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            candidates, model, config = setup(condition)
            selected = greedy_wdr(candidates, model).selected
            for region in ((), (0,), (0,1,2), (1,3,4,5), tuple(range(6))):
                problem = build_boundary(candidates, model, config, selected, region)
                outside_value = evaluate_solution(candidates,list(problem.outside),model,config)["objective"]
                for mask in range(1 << len(region)):
                    local = [region[j] for j in range(len(region)) if mask & (1 << j)]
                    full = evaluate_solution(candidates, sorted([*problem.outside,*local]),model,config)
                    if full["conflict_count"]:
                        with self.assertRaises(ValueError):
                            conditional_value(problem,local)
                    else:
                        self.assertAlmostEqual(conditional_value(problem,local),full["objective"]-outside_value)
                result = solve_boundary(problem,node_limit=100000)
                optimum = exhaustive(candidates,model,config,problem.outside,region)
                self.assertTrue(result.complete)
                self.assertAlmostEqual(result.conditional_value,optimum)
                self.assertAlmostEqual(result.upper_bound,optimum)
                self.assertAlmostEqual(result.gap,0)
                self.assertGreaterEqual(result.conditional_value,result.old_value-1e-10)

    def test_cutoff_preserves_incumbent_and_frontier_bound(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            candidates,model,config=setup(condition)
            problem=build_boundary(candidates,model,config,greedy_wdr(candidates,model).selected,range(6))
            optimum=exhaustive(candidates,model,config,(),tuple(range(6)))
            for budget in range(7):
                result=solve_boundary(problem,node_limit=budget)
                self.assertLessEqual(result.nodes,budget)
                self.assertGreaterEqual(result.conditional_value,result.old_value-1e-10)
                self.assertGreaterEqual(result.upper_bound,optimum-1e-10)
                self.assertLessEqual(result.conditional_value,optimum+1e-10)
                self.assertAlmostEqual(result.gap,result.upper_bound-result.conditional_value)
                if result.complete:
                    self.assertAlmostEqual(result.conditional_value,optimum)
            interrupted=solve_boundary(problem,deadline=perf_counter()-1)
            self.assertEqual(interrupted.nodes,0)
            self.assertGreaterEqual(interrupted.upper_bound,optimum-1e-10)

    def test_mu2_counts_once_and_pucch_has_no_aggregate_load(self):
        config=ScenarioConfig("loads",5,2,1,1,condition="higher_order",
                              soft_interference_lambda=0,higher_order_lambda=2,higher_order_threshold=1)
        candidates=[Candidate(9,0,(0,1),PUSCH_MU2,0,2,3,(1,1)),
                    Candidate(10,0,(2,),PUCCH_SU,0,1,1,(0,)),
                    Candidate(11,0,(3,),PUSCH_SU,0,1,2,(1,)),
                    Candidate(12,0,(4,),PUCCH_SU,0,1,1,(0,))]
        state=UserState(np.zeros((5,1)),np.ones(5),np.ones(5),np.eye(5))
        model=build_conflict_model(candidates,config,state)
        problem=build_boundary(candidates,model,config,[0,1],[2,3])
        np.testing.assert_array_equal(problem.outside_load,[1])
        np.testing.assert_array_equal(problem.incidence,[[1],[0]])
        self.assertEqual(conditional_value(problem,[2]),0)
        self.assertEqual(conditional_value(problem,[3]),1)
        self.assertEqual(conditional_value(problem,[2,3]),1)
        self.assertEqual(problem.payload["hypothetical_bytes"],34)
        self.assertEqual(problem.payload["interacting_outside_count"],1)
        self.assertEqual(problem.payload["actual_network_bytes"],0)

    def test_exact_positive_improvement_and_shared_policy_kernel(self):
        candidates,model,config=improvement_toy()
        self.assertEqual(greedy_wdr(candidates,model).selected,[0])
        results=[]
        for policy in ("guided","random","cyclic"):
            result=boundary_local_schedule(candidates,model,config,policy=policy,
                                          max_regions=1,max_region_size=3,node_limit=100,seed=7)
            self.assertEqual(result.selected,[1,2])
            self.assertEqual(result.objective,4)
            self.assertEqual(result.accepted_steps,1)
            self.assertEqual(result.events[0].kind,"initial_wdr")
            self.assertEqual(result.events[0].objective,3)
            self.assertEqual(result.events[-1].objective,4)
            self.assertEqual(result.region_records[0].region,(0,1,2))
            self.assertEqual(result.region_records[0].before_selected,(0,))
            self.assertEqual(result.region_records[0].after_selected,(1,2))
            self.assertEqual(result.changed_candidates,3)
            self.assertEqual(result.actual_network_bytes,0)
            self.assertGreater(result.runtime_ms,0)
            self.assertTrue(result.region_records[0].complete)
            results.append(result)
        self.assertEqual(len({r.nodes for r in results}),1)

    def test_schedule_cutoffs_deadlines_and_event_replay(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            candidates,model,config=setup(condition)
            initial=evaluate_solution(candidates,greedy_wdr(candidates,model).selected,model,config)["objective"]
            for policy in ("guided","random","cyclic"):
                for limit in (0,1,4):
                    result=boundary_local_schedule(candidates,model,config,policy=policy,
                                                  max_regions=5,max_region_size=4,node_limit=limit)
                    self.assertGreaterEqual(result.objective,initial-1e-10)
                    self.assertLessEqual(result.nodes,limit*result.regions_attempted)
                    values=[e.objective for e in result.events]
                    self.assertEqual(values,sorted(values))
                    times=[e.elapsed_ms for e in result.events]
                    self.assertEqual(times,sorted(times))
                    for event in result.events:
                        metrics=evaluate_solution(candidates,list(event.selected),model,config)
                        self.assertEqual(metrics["conflict_count"],0)
                        self.assertAlmostEqual(metrics["objective"],event.objective)
                    self.assertEqual(result.boundary_payload_bytes,
                                     sum(r.boundary_payload_bytes for r in result.region_records))
            for budget in (0.,.001,5.):
                result=boundary_local_schedule(candidates,model,config,time_budget_ms=budget,
                                              max_regions=50,max_region_size=6)
                self.assertTrue(np.isfinite(result.runtime_ms))
                self.assertGreaterEqual(result.objective,initial-1e-10)
                for event in result.events[1:]:
                    self.assertLessEqual(event.elapsed_ms,budget)
                if budget==0:
                    self.assertEqual(result.regions_attempted,0)
                    self.assertEqual(result.stop_reason,"time_budget")
                    self.assertGreater(result.events[0].elapsed_ms,0)

    def test_marginal_greedy_matches_direct_gain_selection(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            candidates,model,config=setup(condition)
            selected=[]
            while True:
                current=evaluate_solution(candidates,selected,model,config)["objective"]
                best_gain,best=0.,None
                for i in range(len(candidates)):
                    if i in selected:
                        continue
                    metrics=evaluate_solution(candidates,[*selected,i],model,config)
                    if not metrics["conflict_count"] and metrics["objective"]-current>best_gain:
                        best_gain,best=metrics["objective"]-current,i
                if best is None:
                    break
                selected.append(best)
            result=marginal_greedy(candidates,model,config)
            self.assertEqual(result.selected,sorted(selected))
            for seed in range(5):
                randomized=marginal_greedy(candidates,model,config,priority_noise=.25,seed=seed)
                self.assertGreaterEqual(randomized.objective,0)
                self.assertEqual(evaluate_solution(candidates,randomized.selected,model,config)["conflict_count"],0)
                values=[e.objective for e in randomized.events]
                self.assertEqual(values,sorted(values))

    def test_region_masks_use_python_integers_above_64_candidates(self):
        config=ScenarioConfig("wide-mask",1,1,1,1)
        candidates=[Candidate(100+i,0,(0,),PUSCH_SU,0,1,float(i+1),(1.,)) for i in range(70)]
        state=UserState(np.zeros((1,1)),np.ones(1),np.ones(1),np.ones((1,1)))
        model=build_conflict_model(candidates,config,state)
        problem=build_boundary(candidates,model,config,[],range(70))
        result=solve_boundary(problem,node_limit=1)
        self.assertEqual(result.selected,(69,))
        self.assertEqual(result.conditional_value,70)
        self.assertGreaterEqual(result.upper_bound,70)
        self.assertEqual(result.nodes,1)

    def test_inputs_require_consistent_single_slot_nonnegative_model(self):
        candidates,model,config=setup()
        for selected,region in (([0,0],[1]),([0],[1,1]),([10],[0])):
            with self.assertRaises(ValueError):
                build_boundary(candidates,model,config,selected,region)
        changed=list(candidates)
        changed[1]=replace(changed[1],slot=1)
        with self.assertRaises(ValueError):
            build_boundary(changed,model,config,[],[0])
        with self.assertRaises(ValueError):
            build_boundary(candidates,model,replace(config,condition="hard_binary"),[],[0])
        for bad in (-1,np.inf,np.nan):
            with self.assertRaises(ValueError):
                build_boundary(candidates,model,replace(config,higher_order_lambda=bad),[],[0])
        bad_soft=model.soft_penalty.copy()
        bad_soft[0,1]=bad_soft[1,0]=-.1
        bad_model=ConflictModel(model.adjacency,model.adjacency.astype(float)+bad_soft,bad_soft,model.condition)
        with self.assertRaises(ValueError):
            build_boundary(candidates,bad_model,config,[],[0])
        bad_h=model.adjacency.copy()
        bad_h[0,2]=bad_h[2,0]=False
        with self.assertRaises(ValueError):
            build_boundary(candidates,ConflictModel(bad_h,bad_h.astype(float)+model.soft_penalty,
                           model.soft_penalty,model.condition),config,[],[0])
        for kwargs in ({"max_regions":-1},{"node_limit":-1},{"max_region_size":0},
                       {"policy":"unknown"},{"time_budget_ms":np.inf}):
            with self.assertRaises(ValueError):
                boundary_local_schedule(candidates,model,config,**kwargs)


if __name__ == '__main__':
    unittest.main()
