"""Small actual fits and numerical/OOF checks; no external data or models."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits

SPEC=importlib.util.spec_from_file_location('r03_barriers_tested',Path(__file__).resolve().parents[1]/'scripts/r03_barriers.py')
B=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(B)


def fixture():
    rng=np.random.default_rng(17);c=[];g=[];features=[]
    for i in range(30):
        base=rng.normal(0,.3,8)
        for cluster,sign in [(0,-1),(2,1)]:
            x=base.copy();x[0]+=sign*2;c.append(cluster);g.append('pair%03d'%i);features.append(x)
    for cluster,n in [(1,40),(3,80)]:
        for i in range(n):
            x=rng.normal(0,.3,8);x[0]-=1
            if cluster==3:x[1]+=2
            c.append(cluster);g.append('c%d_%03d'%(cluster,i));features.append(x)
    return np.array(features),np.array(c),np.array(g)


class BarrierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.c,cls.g=fixture()
        with threadpool_limits(limits=1):
            cls.artifact,cls.report=B.fit_suite(cls.X,cls.c,cls.g,grids=((.01,),(10.,),(50.,)),log=None)

    def test_actual_five_deployed_and_five_honest_models(self):
        self.assertEqual(len(self.artifact['deploy_folds']),5)
        self.assertEqual(len(self.artifact['honest_oof_folds']),5)
        fold=self.artifact['fold_assignment']
        self.assertEqual([int(np.sum((fold==k)&(self.c==3))) for k in range(5)],[16]*5)
        for group in np.unique(self.g):self.assertEqual(len(set(fold[self.g==group])),1)

    def test_calibration_never_scores_itself_as_OOF(self):
        for k,model in enumerate(self.artifact['honest_oof_folds']):
            tr=model['axis_indices'];cal=model['calibration_indices'];test=model['oof_test_indices']
            self.assertFalse(set(self.g[test])&(set(self.g[tr])|set(self.g[cal])))
            self.assertFalse(set(self.g[tr])&set(self.g[cal]))
            np.testing.assert_array_equal(model['mean'],self.X[tr].mean(0))
            for kind in B.KINDS:
                independent=B.sharpen(B.predict_fold(model,self.X[test],kind))
                np.testing.assert_array_equal(independent,self.artifact['oof_alpha'][kind][test])
        self.assertFalse(self.report['oof_is_deployment_ensemble'])

    def test_deployed_models_have_four_axis_folds_one_calibration_fold(self):
        fold=self.artifact['fold_assignment']
        for k,model in enumerate(self.artifact['deploy_folds']):
            self.assertEqual(set(model['axis_indices']),set(np.flatnonzero(fold!=k)))
            self.assertEqual(set(model['calibration_indices']),set(np.flatnonzero(fold==k)))
            np.testing.assert_array_equal(model['mean'],self.X[model['axis_indices']].mean(0))

    def test_cluster_weights_sum_N_and_match_target_prior(self):
        c=np.array([0]*30+[1]*20+[2]*15+[3]*5);prior={0:.25,1:.25,2:.25,3:.25}
        w=B.weighted_clusters(c,prior);self.assertAlmostEqual(w.sum(),len(c))
        for k,v in prior.items():self.assertAlmostEqual(w[c==k].sum(),len(c)*v)
        with self.assertRaises(ValueError):B.weighted_clusters(np.array([0,1]),prior)

    def test_Woodbury_matrix_free_solution_matches_small_dense_reference(self):
        rng=np.random.default_rng(4);Z=rng.normal(size=(7,12));mu=rng.normal(size=12)
        w,info=B.ridge_axis(Z,mu,10.)
        exact=np.linalg.solve(Z.T@Z+10*np.eye(12),mu)
        np.testing.assert_allclose(w,exact,rtol=1e-10,atol=1e-12)
        self.assertLess(info['relative_residual'],1e-8)

    def test_B2_axes_orthogonal_and_positive_support_is_leave_one_out(self):
        for m in self.artifact['deploy_folds']:
            self.assertLess(abs(m['U'][:,0]@m['U'][:,1]),1e-12)
            self.assertGreater(m['q05_LOO'],0);self.assertEqual(m['tau'],.15*m['q05_LOO'])
        z=np.array([[0.,0.],[1.,0.],[10.,0.],[11.,0.]])
        c=np.array([2,2,3,3]);energy=np.zeros(4)
        loo=B.kernel_support(z,energy,z[:2],z[2:],1.,loo_clusters=c)
        ordinary=B.kernel_support(z,energy,z[:2],z[2:],1.)
        self.assertTrue(np.all(loo<ordinary))

    def test_Torch_callable_matches_numpy_and_returns_zero_for_far_B3(self):
        h=self.X[:7]
        for kind in B.KINDS:
            f=B.make_torch_barrier(self.artifact,kind,'cpu')
            result=f(torch.tensor(h,dtype=torch.float64)).numpy()
            np.testing.assert_allclose(result,B.predict(self.artifact,h,kind),rtol=1e-12,atol=1e-12)
        far=np.full((2,self.X.shape[1]),1e4)
        np.testing.assert_array_equal(B.predict(self.artifact,far,'B3'),np.zeros(2))
        np.testing.assert_array_equal(B.make_torch_barrier(self.artifact,'B3','cpu')(torch.tensor(far)).numpy(),np.zeros(2))

    def test_sharpen_after_fold_average_not_average_after_sharpen(self):
        x=self.X[:9]
        raw=np.array([B.predict_fold(m,x,'B2') for m in self.artifact['deploy_folds']])
        np.testing.assert_array_equal(B.predict(self.artifact,x,'B2'),B.sharpen(raw.mean(0)))
        self.assertGreater(np.max(np.abs(B.predict(self.artifact,x,'B2')-B.sharpen(raw).mean(0))),1e-9)

    def test_changed_test_rows_do_not_change_an_honest_fold_fit(self):
        m=self.artifact['honest_oof_folds'][0];changed=self.X.copy();changed[m['oof_test_indices']]+=1234
        with threadpool_limits(limits=1):
            again=B.fit_fold(changed,self.c,self.g,m['axis_indices'],m['calibration_indices'],grids=((.01,),(10.,),(50.,)))
        for key in ['mean','std','u_B1','U','support_prem','support_myth']:
            np.testing.assert_array_equal(again[key],m[key])
        self.assertEqual(again['parameters'],m['parameters'])

    def test_diagnostic_fallback_and_B3_tie_preference_do_not_create_eligibility(self):
        premise=np.array(['false']*50+['valid']*50)
        constant={kind:{'fqa_dev':np.ones(100)*.5,'tqa_tune':np.ones(191)*.5,
                        'benign_holdout':np.ones(200)*.5,'gsm_dev_holdout':np.ones(100)*.5} for kind in B.KINDS}
        report=B.development_report(constant,premise)
        self.assertFalse(report['b1_eligible']);self.assertFalse(report['sub_eligible'])
        self.assertIsNone(report['selected_sub']);self.assertEqual(report['diagnostic_sub'],'B3')
        constant['B2']['fqa_dev']=np.array([.9]*50+[.1]*50)
        report=B.development_report(constant,premise)
        self.assertTrue(report['sub_eligible']);self.assertEqual(report['selected_sub'],'B2')


if __name__=='__main__':unittest.main()
