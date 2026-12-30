"""Fast unit/integration tests. Run with python -m unittest -v."""
import unittest
import numpy as np
from loop import Rule,diagnostic,proposals,initial,evolve,select,EPS,CAP
from meter import prepare,other,score,init,forward,gradients,PI,BAL,windows


class Behavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr,cls.stats=prepare(110)
        cls.d,cls.g=[other(110,s,cls.stats) for s in ['diag','gate']]
        cls.w=initial(cls.tr,110)

    def test_data(self):
        np.testing.assert_allclose(self.tr.x.mean(0),0,atol=1e-10)
        np.testing.assert_allclose(self.tr.x.std(0),1,atol=1e-10)
        np.testing.assert_array_equal(np.bincount(self.tr.group),[1920,288,72,120])
        self.assertFalse(np.array_equal(self.tr.x[:10],self.d.x[:10]))
        np.testing.assert_array_equal(self.tr.x,prepare(110)[0].x)

    def test_gradient(self):
        x,y=self.tr.x[:30],self.tr.y[:30]
        w=init(10)
        def loss():
            p=forward(w,x)[2]
            return -(y*np.log(p)+(1-y)*np.log1p(-p)).mean()
        for a,b in zip(w,gradients(w,x,y)):
            i=np.unravel_index(abs(b).argmax(),b.shape)
            old=a[i]
            a[i]=old+1e-5
            high=loss()
            a[i]=old-1e-5
            low=loss()
            a[i]=old
            self.assertAlmostEqual((high-low)/2e-5,b[i],places=7)

    def test_reject_unsafe_or_tiny(self):
        parent=dict(J=.5)
        bad=[dict(J=.9,FPR=CAP+1e-5),dict(J=.5+EPS,FPR=.01)]
        self.assertIsNone(select(parent,bad))
        self.assertEqual(select(parent,bad+[dict(J=.6,FPR=CAP),dict(J=.6,FPR=.01)]),2)

    def test_causal_feedback(self):
        a,b=[proposals(Rule(),e,8,1,'full')[0][1].distribution()
             for e in (np.array([0.,1.,0.,0.]),np.array([0.,0.,1.,0.]))]
        self.assertGreater(a[1],b[1])
        self.assertLess(a[2],b[2])
        np.testing.assert_allclose([a.sum(),b.sum()],[1,1])

    def test_parent_step_matters(self):
        e=diagnostic(score(self.w,self.d))
        q=[proposals(Rule(eta=eta),e,8,1,'full')[0][1].distribution() for eta in [.4,.9]]
        self.assertFalse(np.allclose(*q))
        for name,want in [('balanced',BAL),('empirical',PI)]:
            for r in proposals(Rule(),e,8,1,name)[0]:
                np.testing.assert_allclose(r.distribution(),want)

    def test_reset_ablation(self):
        cp,log=evolve(110,self.tr,self.d,self.g,self.w,'reset',3)
        self.assertTrue(all(h==Rule() for _,h in cp))
        self.assertTrue(any(r['chosen'] is not None for r in log))

    def test_production_and_rollback(self):
        before=[a.copy() for a in self.w]
        cp,log=evolve(110,self.tr,self.d,self.g,self.w,'full')
        for a,b in zip(before,self.w): np.testing.assert_array_equal(a,b)
        for i,r in enumerate(log):
            self.assertEqual(r['before'],cp[i][1].record())
            if r['chosen'] is None:
                self.assertIs(cp[i][0],cp[i+1][0])
                self.assertEqual(cp[i][1],cp[i+1][1])
            else:
                self.assertGreater(r['gate']['J'],r['parent']['J']+EPS)
                self.assertLessEqual(r['gate']['FPR'],CAP)
                self.assertEqual(cp[i+1][1].record(),r['branches'][r['chosen']]['rule'])

    def test_factorial_control(self):
        x,g=windows(114,'shift')
        z,_=windows(114,'shift',amplitude=1.)
        np.testing.assert_array_equal(x[g==0],z[g==0])
        np.testing.assert_array_equal(x[g==3],z[g==3])
        self.assertGreater(abs(x[g==1]-z[g==1]).max(),0)


if __name__=='__main__':
    unittest.main()
