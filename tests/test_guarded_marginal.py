"""Safety and original-objective checks for the WDR/marginal portfolio."""
from dataclasses import replace
import importlib
import unittest
from unittest.mock import patch

import numpy as np

from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_scheduler import marginal_greedy
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState, make_user_state, generate_slot_candidates

module = importlib.import_module("rrmbg.guarded_marginal")
guarded_marginal = module.guarded_marginal


def star(center, leaves):
    config = ScenarioConfig("guarded-star",len(leaves)+1,len(leaves),1,1)
    candidates = [Candidate(100,0,(0,),PUSCH_SU,0,len(leaves),center,(center,))]
    candidates += [Candidate(101+i,0,(i+1,),PUSCH_SU,i,1,w,(w,)) for i,w in enumerate(leaves)]
    state = UserState(np.zeros((config.num_users,1)),np.ones(config.num_users),
                      np.ones(config.num_users),np.eye(config.num_users))
    return candidates,build_conflict_model(candidates,config,state),config


class GuardedMarginalTests(unittest.TestCase):
    def test_actual_wdr_win_is_retained(self):
        candidates,model,config=star(3.,[2.1,2.1])
        wdr=greedy_wdr(candidates,model)
        marginal=marginal_greedy(candidates,model,config)
        result=guarded_marginal(candidates,model,config)
        self.assertGreater(result.objective,marginal.objective)
        self.assertAlmostEqual(result.objective,4.2)
        self.assertEqual(result.selected,sorted(wdr.selected))
        self.assertEqual(result.accepted_steps,0)
        self.assertEqual(result.stop_reason,"wdr_retained")
        self.assertEqual(len(result.events),1)

    def test_actual_marginal_win_is_accepted(self):
        candidates,model,config=star(4.,[2.1,.1,.1])
        result=guarded_marginal(candidates,model,config)
        self.assertAlmostEqual(result.events[0].objective,2.3)
        self.assertEqual(result.objective,4.)
        self.assertEqual(result.selected,[0])
        self.assertEqual(result.accepted_steps,1)
        self.assertEqual(result.changed_candidates,4)
        self.assertEqual(result.stop_reason,"marginal_improved")
        self.assertEqual(result.events[-1].selected,(0,))
        self.assertGreaterEqual(result.events[-1].elapsed_ms,result.events[0].elapsed_ms)
        self.assertGreaterEqual(result.runtime_ms,result.events[-1].elapsed_ms)

    def test_equal_values_retain_the_original_wdr_set(self):
        candidates,model,config=star(3.,[2.,.5,.5])
        wdr=greedy_wdr(candidates,model)
        marginal=marginal_greedy(candidates,model,config)
        self.assertNotEqual(sorted(wdr.selected),marginal.selected)
        self.assertEqual(marginal.objective,3.)
        result=guarded_marginal(candidates,model,config)
        self.assertEqual(result.selected,sorted(wdr.selected))
        self.assertEqual(result.accepted_steps,0)

    def test_all_three_objectives_and_inputs_remain_unchanged(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            config=ScenarioConfig("guarded-seeded",6,16,1,1,condition=condition)
            for seed in range(4):
                rng=np.random.default_rng(seed)
                state=make_user_state(config,rng)
                candidates=generate_slot_candidates(config,state,0,rng)
                model=build_conflict_model(candidates,config,state)
                originals=(list(candidates),model.adjacency.copy(),model.soft_penalty.copy(),model.pressure.copy())
                wdr=greedy_wdr(candidates,model)
                wdr_value=evaluate_solution(candidates,wdr.selected,model,config)["objective"]
                marginal=marginal_greedy(candidates,model,config)
                result=guarded_marginal(candidates,model,config)
                self.assertGreaterEqual(result.objective,wdr_value-1e-10)
                self.assertAlmostEqual(result.objective,max(wdr_value,marginal.objective))
                metrics=evaluate_solution(candidates,result.selected,model,config)
                self.assertEqual(metrics["conflict_count"],0)
                self.assertEqual(result.objective,metrics["objective"])
                self.assertEqual(candidates,originals[0])
                for after,before in zip((model.adjacency,model.soft_penalty,model.pressure),originals[1:]):
                    np.testing.assert_array_equal(after,before)

    def test_deadline_does_not_backdate_late_improvements(self):
        candidates,model,config=star(4.,[2.1,.1,.1])
        with patch.object(module,"marginal_greedy") as proposed:
            result=guarded_marginal(candidates,model,config,time_budget_ms=0)
            proposed.assert_not_called()
            self.assertEqual(result.stop_reason,"time_budget")
            self.assertEqual(len(result.events),1)
        clock=[0.]
        def late_marginal(*args):
            result=marginal_greedy(*args)
            clock[0]=.010
            return result
        with patch.object(module,"perf_counter",side_effect=lambda:clock[0]), \
             patch.object(module,"marginal_greedy",side_effect=late_marginal):
            result=guarded_marginal(candidates,model,config,time_budget_ms=1.)
        self.assertAlmostEqual(result.objective,2.3)
        self.assertEqual(result.accepted_steps,0)
        self.assertEqual(result.stop_reason,"time_budget")
        self.assertEqual(result.deadline_overshoot_ms,9.)
        self.assertEqual(len(result.events),1)

    def test_empty_invalid_inputs_and_independent_feasibility_guard(self):
        config=ScenarioConfig("empty",1,1,1,1)
        state=UserState(np.zeros((1,1)),np.ones(1),np.ones(1),np.ones((1,1)))
        model=build_conflict_model([],config,state)
        result=guarded_marginal([],model,config)
        self.assertEqual(result.selected,[])
        self.assertEqual(result.objective,0)
        candidates,model,config=star(4.,[2.1,.1,.1])
        with self.assertRaises(ValueError):
            guarded_marginal(candidates,model,replace(config,condition="higher_order"))
        with self.assertRaises(ValueError):
            guarded_marginal(candidates,model,config,time_budget_ms=-1)
        malformed=marginal_greedy(candidates,model,config)
        malformed=replace(malformed,selected=[0,1])
        with patch.object(module,"marginal_greedy",return_value=malformed):
            with self.assertRaises(ValueError):
                guarded_marginal(candidates,model,config)


if __name__ == '__main__':
    unittest.main()
