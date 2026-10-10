import unittest
import numpy as np
from rrmbg.mu_orthogonality import certify_mu_group, zero_forcing_combiner


class MUOrthogonalityTests(unittest.TestCase):
    def test_pair_age_and_noise_bound(self):
        h = np.array([[1.,0.],[.1,np.sqrt(.99)]])
        cert = certify_mu_group(h, (0,1), .01)
        self.assertAlmostEqual(cert.max_age_ms, 20.)
        self.assertTrue(cert.valid_at(19.99))
        self.assertFalse(cert.valid_at(20.01))
        self.assertAlmostEqual(cert.eigenvalue_lower_bound(20), .5)
        receiver = zero_forcing_combiner(h)
        np.testing.assert_allclose(receiver @ h.T, np.eye(2), atol=1e-12)
        self.assertLessEqual(float(np.linalg.norm(receiver)**2), 2/(1-cert.coupling)+1e-12)

    def test_complex_groups_and_bounded_drift(self):
        rng = np.random.default_rng(17)
        for k in (2,3,4):
            for _ in range(30):
                q,_ = np.linalg.qr(rng.normal(size=(6,k))+1j*rng.normal(size=(6,k)))
                h = q.T
                speeds = rng.uniform(.001,.004,k)
                cert = certify_mu_group(h, range(k), speeds)
                age = min(12., .9*cert.max_age_ms)
                tangent = rng.normal(size=h.shape)+1j*rng.normal(size=h.shape)
                tangent -= np.sum(h.conj()*tangent,axis=1)[:,None]*h
                tangent /= np.linalg.norm(tangent,axis=1)[:,None]
                current = np.cos(speeds*age)[:,None]*h + np.sin(speeds*age)[:,None]*tangent
                self.assertTrue(np.all(np.linalg.norm(current-h,axis=1) <= speeds*age+1e-12))
                gram = current.conj() @ current.T
                off = np.abs(gram);np.fill_diagonal(off,0.)
                self.assertLessEqual(float(off.sum(axis=1).max()), cert.coupling_bound(age)+1e-12)
                self.assertGreaterEqual(float(np.linalg.eigvalsh(gram)[0]), cert.eigenvalue_lower_bound(age)-1e-12)
                receiver = zero_forcing_combiner(current)
                np.testing.assert_allclose(receiver @ current.T,np.eye(k),atol=1e-12)
                self.assertLessEqual(float(np.linalg.norm(receiver)**2), k/cert.eigenvalue_lower_bound(age)+1e-10)

    def test_certificate_does_not_authorize_a_stale_receiver(self):
        initial=np.eye(2); angle=.05
        current=np.array([[np.cos(angle),np.sin(angle)],[0.,1.]])
        cert=certify_mu_group(initial,(0,1),.01)
        self.assertTrue(cert.valid_at(5.))
        self.assertGreater(np.linalg.norm(zero_forcing_combiner(initial)@current.T-np.eye(2)),.01)
        np.testing.assert_allclose(zero_forcing_combiner(current)@current.T,np.eye(2),atol=1e-12)

    def test_zero_drift_and_failed_initial_margin(self):
        good=certify_mu_group(np.eye(2),(0,1),0)
        self.assertIsNone(good.max_age_ms); self.assertTrue(good.valid_at(10000))
        bad=certify_mu_group(np.array([[1.,0.],[.8,.6]]),(0,1),0)
        self.assertFalse(bad.initially_admissible);self.assertFalse(bad.valid_at(0))
        self.assertEqual(bad.max_age_ms,0.)

    def test_streams_and_input_validation(self):
        for users,speed in [((0,0),.01),((0,2),.01),((),.01),((0,1),-.01),((0,1),float('nan'))]:
            with self.assertRaises(ValueError):certify_mu_group(np.eye(2),users,speed)
        with self.assertRaises(ValueError):certify_mu_group(np.ones((3,1)),(0,1),.01)
        with self.assertRaises(ValueError):certify_mu_group(2*np.eye(2),(0,1),.01)
        with self.assertRaises(ValueError):zero_forcing_combiner(np.array([[1.,0.],[1.,0.]]))
        cert=certify_mu_group(np.eye(2),(0,1),.01)
        for age in (-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):cert.coupling_bound(age)

if __name__ == '__main__':
    unittest.main()
