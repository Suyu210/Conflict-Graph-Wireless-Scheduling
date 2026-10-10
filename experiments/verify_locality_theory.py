"""Check the explicit locality constructions using exact rational arithmetic.

This finite verifier complements the general proofs; it does not prove them by
testing. It uses only the standard library and does not import the numerical
research implementation.
"""
from fractions import Fraction as F
from itertools import product
import json


def matrix(rows):
    return [[F(str(x)) for x in row] for row in rows]


def maxplus(left, right):
    return [[max(left[i][k]+right[k][j] for k in range(len(right)))
             for j in range(len(right[0]))] for i in range(len(left))]


def diameter(values):
    return max(values[i][j]-values[k][j]-values[i][l]+values[k][l]
               for i in range(len(values)) for k in range(len(values))
               for j in range(len(values[0])) for l in range(len(values[0])))


def main():
    eta, lam = F(9,50), F(4,5)
    weights = matrix([[.4,.9,.1],[.9,.4,.1]])
    def phi(k):
        return eta*k*(k-1)/2 + lam*max(0,k-2)**2
    assignments = []
    for choices in product(range(4), repeat=2):
        left = sum(c in (1,3) for c in choices)
        right = sum(c in (2,3) for c in choices)
        reward = sum((weights[u][c-1] if c else F(0))
                     for u,c in enumerate(choices))
        assignments.append((left,right,reward))
    table = [[max(w for l,r,w in assignments if l==a and r==b)
              for b in range(3)] for a in range(3)]
    assert table == matrix([[0,.9,1.3],[.9,1.8,1],[1.3,1,.2]])
    edge = [[-phi(a+b) for b in range(3)] for a in range(3)]
    transfer = maxplus(edge, table)
    single = maxplus(transfer, edge)
    joint = maxplus(transfer, single)
    assert edge == matrix([[0,0,-.18],[0,-.18,-1.34],[-.18,-1.34,-4.28]])
    assert transfer == matrix([[1.12,1.8,1.3],[.72,1.62,1.3],[-.18,.72,1.12]])
    assert single == matrix([[1.8,1.62,.94],[1.62,1.44,.54],[.94,.54,-.36]])
    assert joint == matrix([[3.42,3.24,2.34],[3.24,3.06,2.16],[2.34,2.16,1.26]])
    assert diameter(single) == F(11,25) and diameter(joint) == 0
    margin = None
    for a,b in product(range(3), repeat=2):
        by_cut = []
        for cut in range(3):
            scores = [w0+w1-phi(a+l0)-phi(r0+l1)-phi(r1+b)
                      for l0,r0,w0 in assignments for l1,r1,w1 in assignments
                      if r0 == cut]
            by_cut.append(max(scores))
        assert max(by_cut) == joint[a][b]
        gap = by_cut[1]-max(by_cut[0],by_cut[2])
        margin = gap if margin is None else min(margin,gap)
    assert margin == F(7,25)
    eps = F(3,100)
    assert margin-8*eps == F(1,25)
    assert diameter(single)-8*eps == F(1,5)

    coupling, delta = F(1,5), F(1,20)
    def binary_optimum(rewards, root, selected):
        scores = {0:F(0)}
        for b,w in enumerate(rewards):
            choices = [int(selected)] if b==root else [0,1]
            scores = {y:max(v+w*y-coupling*x*y for x,v in scores.items())
                      for y in choices}
        return max(scores.values())

    pair_checks = 0
    for radius in (0,1,2,4,8,16,32,64,127):
        root = radius+1
        for sign in (-1,1):
            rewards = [coupling]*(2*radius+3)
            rewards[0], rewards[-1] = coupling/2+sign*delta, coupling/2
            advantage = (binary_optimum(rewards,root,True)
                         - binary_optimum(rewards,root,False))
            assert advantage == (-1)**(radius+1)*sign*delta
            pair_checks += 1
    print(json.dumps({
        "status":"PASS",
        "arithmetic":"exact fractions, independent of NumPy implementation",
        "block_assignments":len(assignments),
        "two_block_assignments_per_boundary":len(assignments)**2,
        "boundary_pairs":9,
        "single_diameter":str(diameter(single)),
        "joint_diameter":str(diameter(joint)),
        "cut_margin":str(margin),
        "perturbed_margin_lower_bound":str(margin-8*eps),
        "perturbed_single_diameter_lower_bound":str(diameter(single)-8*eps),
        "uniform_box_probability":str((2*eps)**12),
        "nonlocal_conditional_value_checks":pair_checks,
        "maximum_nonlocal_blocks":257,
        "scope":"Finite exact example checks; general proofs are in docs/10."
    },indent=2))


if __name__ == "__main__":
    main()
