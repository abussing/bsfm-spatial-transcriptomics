import copy,json,shutil,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_array_equal,assert_allclose
from sampler_layer3_support import system
from bsfm.sampler.contracts import input_identity,logical_hash,ModelInput
from bsfm.sampler.warp import mesh_identity,WarpGeometry
from bsfm.sampler.field_target import DirectWTarget
from bsfm.sampler.run_inputs import load_inputs
from bsfm.sampler.run_storage import file_record
from bsfm.sampler.run_initialization import initialize
from bsfm.sampler.run_chart import restore_geometry
ROOT=Path(__file__).resolve().parents[1]

class BenchmarkInputsTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.old,state,_=system()
        self.data={k:v.copy() for k,v in self.old.inputs.arrays.items()}
        self.geo={k:v.copy() for k,v in self.old.geometry.arrays.items()}
        seeds=dict(Lam_seed=state.loading,eta_seed=state.eta)
        for name,arrays in [('prepared',self.data),('mesh',self.geo),('gpinit',seeds)]:np.savez(self.root/(name+'.npz'),**arrays)
        shutil.copyfile(ROOT/'docs/sampler/s10-subset-smoke-20261103/L4_ell14_smoke.json',self.root/'rule.json')
        self.files={k:dict(path=str(self.root/n),**file_record(self.root/n)) for k,n in dict(prepared='prepared.npz',mesh='mesh.npz',gpinit='gpinit.npz',rule='rule.json').items()}
        self.recipe=dict(schema='bsfm.imported-benchmark-inputs.v1',sample='synthetic',coordinate_system='supplied_normalized',quadrature_order=4)
        self.reg=dict(schema='bsfm.imported-benchmark-registration.v1',status='authenticated_import_not_regenerated',dataset_recipe=self.recipe,
            factor_ids=list(self.old.factor_ids),seed_role='loading_eta_only_current_initializer',response='final_centered_Y',
            coordinate_policy='preserve_supplied_normalized_no_transform',artifacts={k:{x:v[x] for x in ('bytes','sha256')} for k,v in self.files.items()},
            upstream=dict(source=dict(path='synthetic',bytes=0,sha256='0'*64)),
            input_identity=input_identity(self.data,section='synthetic',response_sha256=self.files['prepared']['sha256'],coordinate_system='supplied_normalized'),
            geometry_identity=mesh_identity(self.geo,section='synthetic',mesh_sha256=self.files['mesh']['sha256'],coordinate_system='supplied_normalized'),
            seed_logical_hashes={k:logical_hash(v) for k,v in seeds.items()},validation=dict(status='pass',scope='arrays_geometry_and_seed_binding'))
        self.publish()
    def publish(self):
        path=self.root/'registration.json';path.write_text(json.dumps(self.reg),encoding='utf-8')
        self.files['registration']=dict(path=str(path),**file_record(path))
    def load(self):return load_inputs(self.files,self.old.factor_ids,dataset_recipe=self.recipe)
    def test_import_and_chart_preserve_numerics_and_restart(self):
        target,lam,eta,binding=self.load()
        for k,v in self.data.items():assert_array_equal(v,target.inputs.arrays[k])
        self.assertEqual(json.loads(target.inputs.identity_json)['axis_order'],['x1','x2'])
        self.assertTrue(binding['imported_benchmark'])
        self.assertFalse(binding['primary_holdout_scoring_eligible'])
        old=DirectWTarget(self.old.inputs,self.old.geometry,target.rule,factor_ids=self.old.factor_ids)
        newep,_=initialize(target,lam,eta,seed=23);oldep,_=initialize(old,lam,eta,seed=23)
        for a,b in zip(newep.positions,oldep.positions):assert_array_equal(a.values,b.values)
        nv,ng,_=target.value_grad(newep.positions[0],newep.state,state_factor_ids=target.factor_ids)
        ov,og,_=old.value_grad(oldep.positions[0],oldep.state,state_factor_ids=old.factor_ids)
        assert_allclose(nv,ov,rtol=0,atol=0);assert_array_equal(ng,og)
        g=target.geometry
        restored=restore_geometry(g.arrays,json.loads(g.identity_json),g.spectral,g.spectral_identity)
        self.assertEqual(restored.identity_json,g.identity_json)
        # Legacy default identities keep their exact names/axes.
        self.assertEqual(json.loads(self.old.geometry.identity_json)['axis_order'],['center_y','center_x'])
    def test_refuse_changed_arrays_or_unbound_receipts(self):
        p=Path(self.files['gpinit']['path']);p.write_bytes(p.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'Input file changed'):self.load()
        self.files['gpinit'].update(file_record(p))
        with self.assertRaisesRegex(ValueError,'registered file mismatch'):self.load()
    def test_refuse_changed_scientific_choices_and_order(self):
        original=copy.deepcopy(self.reg)
        for field,value in [('seed_role','historical_tuning'),('factor_ids',['different']),('status','regenerated')]:
            self.reg=copy.deepcopy(original);self.reg[field]=value;self.publish()
            with self.assertRaisesRegex(ValueError,'registration/model'):self.load()
        self.reg=original;self.publish()
        for change in [dict(quadrature_order=14),dict(coordinate_system='source_native')]:
            with self.assertRaises(ValueError):load_inputs(self.files,self.old.factor_ids,dataset_recipe=dict(self.recipe,**change))
        bad=dict(self.geo);bad['cell_ids']=bad['cell_ids'][::-1]
        p=Path(self.files['mesh']['path']);np.savez(p,**bad);self.files['mesh'].update(file_record(p))
        self.reg['artifacts']['mesh']={k:self.files['mesh'][k] for k in ('bytes','sha256')};self.publish()
        with self.assertRaisesRegex(ValueError,'mesh population/order'):self.load()

if __name__=='__main__':unittest.main()
