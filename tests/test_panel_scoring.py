import tempfile,unittest,copy
from pathlib import Path
import numpy as np
from bsfm.sampler.panel_scoring import ScoreAccumulator,score_endpoint
from bsfm.sampler.covariance_scoring import rademacher_probes,probe_recovery
from bsfm.sampler.functional_diagnostics import diagnose


class PanelScoringTests(unittest.TestCase):
    def test_input_contract_has_no_competing_chain_seed_or_phase_schedule(self):
        from bsfm.sampler.panel_run import validate_inputs
        inp=dict(schema='bsfm.panel-inputs.v1',backend='cpu',model='flat',factor_ids=['f1'],files={},dataset_recipe={},gpu_runtime=None,
                 flat_range_prior=dict(median=.18,log_sd=.25,initial=.14))
        validate_inputs(inp)
        with self.assertRaises(ValueError):validate_inputs(dict(inp,seed=491))
        with self.assertRaises(ValueError):validate_inputs(dict(inp,phases=[]))
        bad=dict(inp);bad.pop('flat_range_prior')
        with self.assertRaises(ValueError):validate_inputs(bad)

    def test_centering_can_annihilate_individual_probes(self):
        actions=np.ones((2,2,3));actions[:,:,0]=0.
        out=probe_recovery(actions,actions)
        self.assertEqual(out['relative_frobenius'],0.)
        self.assertEqual(out['probe_jackknife_status'],'computed')
        out=probe_recovery(actions[:,:,:2],actions[:,:,:2])
        self.assertEqual(out['probe_jackknife_status'],'undefined_degenerate_leave_one_out')
        self.assertIsNone(out['probe_jackknife_se']['rb_pc_cov'])

    def test_restart_and_duplicate_receipts_preserve_mean_covariance(self):
        bank=dict(truth_actions=np.ones((2,2,4)),truth_values=np.array([1.,2.]))
        ident=dict(panel='fixture');a=ScoreAccumulator(ident,bank)
        record=lambda i:dict(sequence=i,receipt_sha256=str(i)*64,epoch=0,sweep=i,scope='test')
        a.add(record(1),bank['truth_actions']*.5,np.array([.5,1.]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'score.npz';a.save(path);b=ScoreAccumulator.load(path,ident,bank)
            with self.assertRaises(ValueError):b.add(record(1),bank['truth_actions'],bank['truth_values'])
            with self.assertRaises(ValueError):ScoreAccumulator.load(path,dict(panel='other'),bank)
            for acc in (a,b):acc.add(record(2),bank['truth_actions']*1.5,np.array([1.5,3.]))
            np.testing.assert_array_equal(a.sum_actions,b.sum_actions)
            self.assertEqual(b.summary()['covariance']['relative_frobenius'],0.)
            self.assertEqual(b.summary()['covariance']['rb_pc_cov'],1.)
            self.assertEqual(b.summary()['intervals'][0]['coverage'],1.)

    def test_endpoint_bridge_matches_independent_dense_covariance(self):
        from test_flat_range import setup
        from test_meeting_extensions import setup as deep_setup
        from bsfm.sampler.run_initialization import initialize
        for model in ('flat','deep'):
            with tempfile.TemporaryDirectory() as tmp:
                c=setup(Path(tmp)) if model=='flat' else deep_setup(Path(tmp),model)
                # Use a multi-cell type: singleton-type centering would make this oracle vacuous.
                from bsfm.sampler.contracts import ModelInput,input_identity
                from bsfm.sampler.flat_control import FlatTarget
                from bsfm.sampler.field_target import DirectWTarget
                old=c.target;raw={k:v.copy() for k,v in old.inputs.arrays.items()}
                raw['cell_id'][:]=0;raw['cell_type_names']=raw['cell_type_names'][:1]
                inp=ModelInput.authenticate(raw,input_identity(raw,section='synthetic',response_sha256='a'*64,coordinate_system='october26_glial_min_max_span'))
                kw=dict(factor_ids=old.factor_ids)
                if model=='flat':kw['range_prior']=old.range_prior
                c.target=(FlatTarget if model=='flat' else DirectWTarget)(inp,old.geometry,old.rule,**kw)
                c.loading=c.loading[:1]
                ep,_=initialize(c.target,c.loading,c.eta,seed=491)
                cid=c.target.inputs.arrays['cell_id'];N=len(cid);C,G,K=ep.state.loading.shape
                shape=(N,G);Z=rademacher_probes(shape,72,range(4));dim=N*G
                cov=np.zeros((dim,dim));B=ep.state.loading*ep.state.alpha[None,None,:]
                for k,p in enumerate(ep.positions):
                    phi=np.asarray(c.target.features(p)[2]);ker=ep.state.zeta[k]*(phi@phi.T)+(1-ep.state.zeta[k])*np.eye(N)
                    b=B[cid,:,k];cov+=np.einsum('ij,ig,jh->igjh',ker,b,b).reshape(dim,dim)
                P=np.eye(N)
                for ctype in range(C):
                    ix=np.flatnonzero(cid==ctype);P[np.ix_(ix,ix)]-=1/len(ix)
                P=np.kron(P,np.eye(G));cov=P@cov@P
                self.assertGreater(np.linalg.norm(cov),1e-8)
                entries=np.array([[0,0,N-1,G-1],[0,0,0,0]],int)
                blocks=np.array([(c,0,0) for c in range(C)],int)
                bank=dict(shape=np.array(shape),probe_seed=np.array(72),probe_ids=np.arange(4),entries=entries,
                          block_indices=blocks,quadratic_count=np.array(2),truth_values=np.empty(2+C+2))
                actions,values=score_endpoint(c.target,ep,bank)
                np.testing.assert_allclose(actions.reshape(dim,4),cov@Z.reshape(dim,4),atol=1e-11)
                expected=[cov[0,(N-1)*G+G-1],cov[0,0]]
                expected += [np.mean([cov[i*G,i*G] for i in np.flatnonzero(cid==c)]) for c in range(C)]
                expected += list(np.sum(Z.reshape(dim,4)[:,:2]*(cov@Z.reshape(dim,4)[:,:2]),axis=0)/dim)
                np.testing.assert_allclose(values,expected,atol=1e-11)

    def test_complete_checkpoint_reader_scores_only_new_draws(self):
        import json
        from unittest.mock import patch
        from test_flat_range import setup
        from test_panel_backend import recipe,panel
        from bsfm.sampler.run_initialization import initialize
        from bsfm.sampler.panel_backend import PanelBackend
        from bsfm.sampler.experiment_sessions import initialize_panel,TaskStore,run_session
        from bsfm.sampler.panel_scoring import score_task
        from bsfm.sampler.contracts import logical_hash
        from bsfm.sampler.checkpoint_contract import digest
        from bsfm.sampler.run_storage import file_record
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=setup(root/'fixture');t=c.target;ep,_=initialize(t,c.loading,c.eta,seed=491)
            N=len(t.inputs.arrays['cell_id']);G=len(t.inputs.arrays['gene_names'])
            bank=dict(shape=np.array([N,G]),probe_seed=np.array(72),probe_ids=np.arange(4),
                entries=np.array([[0,0,0,0]]),block_indices=np.array([[0,0,0]]),quadratic_count=np.array(2),
                truth_values=np.empty(4),cell_names=t.inputs.arrays['cell_names'],gene_names=t.inputs.arrays['gene_names'],cell_type=t.inputs.arrays['cell_id'])
            bank['truth_actions'],bank['truth_values']=score_endpoint(t,ep,bank)
            bp=root/'bank.npz';np.savez_compressed(bp,**bank)
            sr=dict(bank=dict(path=str(bp),**file_record(bp)),array_hashes={k:logical_hash(v) for k,v in bank.items()})
            sp=root/'score.json';sp.write_text(json.dumps(sr),encoding='utf-8')
            ip=root/'input.json';ip.write_text(json.dumps(dict(files={},factor_ids=list(t.factor_ids),dataset_recipe={},model='flat',flat_range_prior=t.range_prior)),encoding='utf-8')
            program=recipe();program['phases']=[dict(phase='provisional_adaptation',length=20),dict(phase='evaluation',length=2)]
            spec=panel(program);spec['identity'].update(scoring_sha256=digest(sr),input_recipe=dict(path=str(ip),**file_record(ip)))
            panelpath=root/'panel';initialize_panel(panelpath,spec)
            backend=PanelBackend(t,c.loading,c.eta,program,authenticate=lambda *_:None)
            result=run_session(TaskStore(panelpath,'method-chain1'),backend,seconds=300,reserve_seconds=1)
            self.assertEqual(result['status'],'complete')
            with patch('bsfm.sampler.run_inputs.load_inputs',return_value=(t,c.loading,c.eta,{})):
                a=score_task(panelpath,'method-chain1',root/'scores',scoring_recipe=sp,max_draws=1)
                b=score_task(panelpath,'method-chain1',root/'scores',scoring_recipe=sp)
                d=score_task(panelpath,'method-chain1',root/'scores',scoring_recipe=sp)
            self.assertEqual([a['draws'],b['draws'],d['draws']],[1,2,2])
            self.assertEqual(b['covariance'],d['covariance'])

    def test_diagnostics_refuse_adaptive_pooling_and_detect_separated_chains(self):
        rng=np.random.default_rng(73);x=rng.normal(size=(4,256,2));ep=np.zeros((4,256),int)
        self.assertEqual(diagnose(x,frozen=False,epochs=ep)['status'],'not_stationary_assessment')
        changed=ep.copy();changed[0,50:]=1
        self.assertEqual(diagnose(x,frozen=True,epochs=changed)['status'],'not_stationary_assessment')
        good=diagnose(x,frozen=True,epochs=ep)
        self.assertTrue(np.all(good['rhat']<1.05));self.assertTrue(np.all(good['bulk_ess']>300))
        bad=x.copy();bad[0]+=8
        self.assertTrue(np.all(diagnose(bad,frozen=True,epochs=ep)['rhat']>1.2))
        const=diagnose(np.ones_like(x),frozen=True,epochs=ep)
        self.assertEqual(list(const['unresolved_constant_functionals']),[0,1])

if __name__=='__main__':unittest.main()
