import json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from bsfm.sampler import panel_dispatch as d

class DispatchTests(unittest.TestCase):
 def fixture(self,root):
  tasks=[{'task_id':'A','panel':str(root/'panel')},{'task_id':'B','panel':str(root/'panel')}]
  plan=dict(tasks=tasks,max_allocations=3,max_allocations_per_task=2,account='test',partition='interactive',cpus=4,memory_gib=16,job_prefix='test-',batch_script='job.sh',poll_seconds=60,max_controller_days=1,max_checkpoint_bytes=1000000,data_root=str(root))
  state=dict(plan_sha256='hash',reserved_allocations=0,infrastructure_errors=0,tasks={t['task_id']:dict(status='ready',allocations=0) for t in tasks},active=None,history=[])
  (root/'logs').mkdir();(root/'receipts').mkdir()
  return plan,state
 def test_selection_budget_and_task_cap(self):
  with tempfile.TemporaryDirectory() as tmp:
   p,s=self.fixture(Path(tmp));self.assertEqual(d.select_task(p,s)['task_id'],'A')
   s['tasks']['A']['allocations']=2;self.assertEqual(d.select_task(p,s)['task_id'],'B')
   s['reserved_allocations']=3;self.assertIsNone(d.select_task(p,s))
 def test_decisions(self):
  cases=[({'status':'complete'},False,'complete'),({'status':'yielded','starting_sequence':None,'ending_sequence':0},False,'ready'),({'status':'yielded','starting_sequence':3,'ending_sequence':4},False,'ready'),({'status':'yielded','starting_sequence':3,'ending_sequence':3},False,'no_progress'),({'status':'yielded'},False,'no_progress'),({'status':'error'},False,'error'),({'status':'complete'},True,'review_required')]
  for receipt,review,want in cases:
   with self.subTest(want=want):self.assertEqual(d.result_status(receipt,review),want)
 def test_finish_keeps_review_local(self):
  with tempfile.TemporaryDirectory() as tmp:
   p,s=self.fixture(Path(tmp));a={'task_id':'A','job_id':7};s['active']=a
   d.finish(s,a,{'status':'error'},True)
   self.assertEqual(s['tasks']['A']['status'],'review_required');self.assertEqual(s['infrastructure_errors'],0)
   self.assertEqual(d.select_task(p,s)['task_id'],'B');self.assertIsNone(s['active'])
 def test_submit_reserves_before_scheduler(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,s=self.fixture(root);snap=[]
   def record():snap.append(json.loads(json.dumps(s)))
   def scheduler(args,**kw):
    self.assertEqual(snap[-1]['active']['status'],'submitting');self.assertEqual(snap[-1]['reserved_allocations'],1)
    self.assertIn('--partition=interactive',args)
    return d.subprocess.CompletedProcess(args,0,'123;cluster\n','')
   with patch.object(d.subprocess,'run',side_effect=scheduler):self.assertTrue(d.submit(p,s,root,record))
   self.assertEqual(s['active']['job_id'],123)
 def test_ambiguous_submission_keeps_reservation(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,s=self.fixture(root)
   with patch.object(d.subprocess,'run',return_value=d.subprocess.CompletedProcess([],0,'not-a-job','')):
    with self.assertRaises(RuntimeError):d.submit(p,s,root,lambda:None)
   self.assertEqual(s['reserved_allocations'],1);self.assertEqual(s['active']['status'],'ambiguous_submission')
 def test_failed_submission_keeps_reservation(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,s=self.fixture(root)
   with patch.object(d.subprocess,'run',return_value=d.subprocess.CompletedProcess([],1,'','denied')):
    with self.assertRaises(RuntimeError):d.submit(p,s,root,lambda:None)
   self.assertEqual(s['active']['status'],'submission_failed')
 def test_scheduler_states(self):
  with patch.object(d.subprocess,'run',return_value=d.subprocess.CompletedProcess([],0,'123|CANCELLED by 4|0:0\n','')):
   self.assertEqual(d.job_state(123),'CANCELLED')
 def test_plan_hash_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'plan.json';p.write_text('{}')
   with self.assertRaises(ValueError):d.authenticate(p,'wrong')
 def test_atomic_save(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'state.json';d.save(p,{'a':1});d.save(p,{'a':2});self.assertEqual(d.read(p),{'a':2});self.assertFalse(p.with_suffix('.tmp').exists())
 def test_dispatch_two_real_submission_cycles(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,_=self.fixture(root);p['max_allocations']=2;p['max_allocations_per_task']=2
   n=[100]
   def scheduler(args,**kw):
    n[0]+=1;task=args[-1]
    rec=dict(task=task,status='complete',starting_sequence=1,ending_sequence=2)
    d.save(root/'receipts'/('allocation-'+str(n[0])+'.json'),rec)
    return d.subprocess.CompletedProcess(args,0,str(n[0]),'')
   f=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None)
   with patch.dict('sys.modules',{'fcntl':f}),patch.object(d,'authenticate',return_value=p),patch.object(d,'job_state',return_value='COMPLETED'),patch.object(d.time,'sleep'),patch.object(d.subprocess,'run',side_effect=scheduler):
    d.dispatch(root/'plan.json','hash')
   state=d.read(root/'state.json');self.assertEqual(state['reserved_allocations'],2)
   self.assertEqual([h['task_id'] for h in state['history']],['A','B'])
   self.assertTrue(all(t['status']=='complete' for t in state['tasks'].values()))
 def test_dispatch_adopts_existing_then_budget_stops(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,_=self.fixture(root);p['max_allocations']=0
   p['adopt_active']=dict(task_id='A',job_id=10,receipt_pattern=str(root/'old-{job}.json'))
   d.save(root/'old-10.json',dict(task='A',status='yielded',starting_sequence=10,ending_sequence=20))
   f=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None)
   with patch.dict('sys.modules',{'fcntl':f}),patch.object(d,'authenticate',return_value=p),patch.object(d,'job_state',return_value='COMPLETED'),patch.object(d.subprocess,'run') as run:
    d.dispatch(root/'plan.json','hash');run.assert_not_called()
   state=d.read(root/'state.json');self.assertEqual(state['status'],'budget_exhausted');self.assertEqual(state['reserved_allocations'],0)
 def test_restart_ambiguous_submission_never_retries(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p,s=self.fixture(root);s.update(started=d.time.time(),active=dict(task_id='A',job_id=None,status='submitting'));d.save(root/'state.json',s)
   f=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None)
   with patch.dict('sys.modules',{'fcntl':f}),patch.object(d,'authenticate',return_value=p),patch.object(d.subprocess,'run') as run:
    d.dispatch(root/'plan.json','hash');run.assert_not_called()
   self.assertEqual(d.read(root/'state.json')['status'],'submission_needs_review')
if __name__=='__main__':unittest.main()
