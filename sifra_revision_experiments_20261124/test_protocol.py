from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import json

import torch

import sifra_primitives as fp
from protocol import HammingIndex, binomial_tail, make_jobs, rank_slots, write_new
import protocol
from run_sifra_revision import transform_targets
import run_sifra_revision as runner


class ProtocolTests(unittest.TestCase):
    def test_fixed_plan_and_disjoint_null_seeds(self):
        jobs=make_jobs()
        self.assertEqual(len(jobs),36)
        self.assertEqual(sum(j['family']=='encoded' for j in jobs),9)
        self.assertEqual(sum(j['family']=='adaptive' for j in jobs),9)
        nulls=[j for j in jobs if j['family'] in ('unencoded','outside_user','clean_supervised')]
        self.assertEqual(len({j['seed'] for j in nulls}),18)
        cal={j['seed'] for j in nulls if j['role']=='calibration'}
        test={j['seed'] for j in nulls if j['role']=='test'}
        self.assertFalse(cal & test)
        self.assertTrue(all(j['user'].startswith('outside-') for j in nulls if j['user']))

    def test_hamming_index_matches_exhaustive_search(self):
        rng=random.Random(19)
        values=[rng.getrandbits(64) for _ in range(200)]
        tree=HammingIndex()
        for value in values: tree.add(value)
        queries=values[:20]+[v^7 for v in values[:20]]+[rng.getrandbits(64) for _ in range(30)]
        for query in queries:
            for radius in (0,2,4,8):
                self.assertEqual(tree.near(query,radius),any(bin(query^v).count('1')<=radius for v in values))

    def test_python39_popcount_fallback(self):
        with patch.object(protocol,'_popcount',lambda value:bin(value).count('1')):
            tree=HammingIndex()
            tree.add(0);tree.add(255);tree.add(2**63)
            self.assertTrue(tree.near(7,3))
            self.assertTrue(tree.near(2**63,0))
            self.assertFalse(tree.near(0xFFFF,4))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'record.json'
            write_new(p,{'a':1})
            with self.assertRaises(FileExistsError): write_new(p,{'a':2})

    def test_original_verifier_equivalence(self):
        torch.manual_seed(4)
        p=torch.softmax(torch.randn(300,10),1)
        users=[f'user-{i:04d}' for i in range(50)]
        book=fp.FingerprintCodebook('test-only-secret-for-unit-tests',40)
        slots,pairs=fp.class_conditional_layout(p,40,book.secret,bits_per_class=4)
        encoded=fp.PosteriorFingerprintEncoder(.2).encode(p,book.codeword(users[17]),slots,
                                                           carrier_pair_indices=pairs)
        rows=torch.arange(len(p))[:,None]
        evidence=(encoded[rows,pairs[...,0]]-encoded[rows,pairs[...,1]])/(
            encoded[rows,pairs[...,0]]+encoded[rows,pairs[...,1]]+1e-12)
        sums=torch.zeros(40,dtype=torch.float64);counts=sums.clone()
        sums.scatter_add_(0,slots.reshape(-1),evidence.double().reshape(-1))
        counts.scatter_add_(0,slots.reshape(-1),torch.ones(evidence.numel(),dtype=torch.float64))
        result=rank_slots((sums/counts.clamp_min(1)).tolist(),counts.tolist(),
                          [book.codeword(u).tolist() for u in users],users)
        original=fp.FingerprintVerifier(book).attribute(encoded,slots,users,carrier_pair_indices=pairs)
        self.assertEqual(result['accepted'],original.accepted)
        self.assertEqual(result['user'],original.user_id)
        self.assertAlmostEqual(result['score_gap'],original.score_gap,places=6)
        self.assertEqual(result['rank_order'][0],users[17])

    def test_transform_validity_including_zero_rounding(self):
        p=torch.tensor([[.1001,.1,.1,.1,.1,.1,.1,.1,.1,.0999],
                        [.001,.001,.001,.001,.001,.001,.001,.001,.001,.991]])
        for mode in ('identity','round2','topk3','temperature2'):
            y=transform_targets(p,mode,torch)
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue((y>=0).all())
            self.assertTrue(torch.allclose(y.sum(1),torch.ones(len(y)),atol=1e-6))
        self.assertTrue((transform_targets(p,'topk3',torch)>0).sum(1).eq(3).all())
        uniform=torch.full((2,1000),.001)
        y=transform_targets(uniform,'round2',torch)
        self.assertTrue(torch.allclose(y.sum(1),torch.ones(2)))

    def test_same_seed_same_training_endpoint(self):
        endpoints=[]
        for _ in range(2):
            torch.manual_seed(7)
            model=torch.nn.Linear(4,3)
            x=torch.randn(12,4);y=torch.softmax(torch.randn(12,3),1)
            opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.5)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss=-(y*model(x).log_softmax(1)).sum(1).mean()
                loss.backward();opt.step()
            endpoints.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
        self.assertTrue(torch.equal(*endpoints))

    def test_binomial_and_empty_slot_rejection(self):
        self.assertAlmostEqual(binomial_tail(40,40),2**-40)
        self.assertAlmostEqual(binomial_tail(34,40),4.182292286714073e-6)
        r=rank_slots([0.]*40,[0]*40,[[1]*40,[-1]*40],['a','b'])
        self.assertFalse(r['accepted'])
        self.assertEqual(r['trials'],0)

    def test_complete_training_path_records_negative_results(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            frozen=root/'frozen';frozen.mkdir()
            torch.manual_seed(9)
            x=torch.randn(32,3,4,4)
            probabilities=torch.softmax(torch.randn(32,10),1)
            torch.save(dict(inputs=x,raw_probs=probabilities),frozen/'transfer.pt')
            for source in ('calibration',*runner.TEST_SOURCES):
                torch.save(dict(inputs=x,raw_reference=probabilities),frozen/(source+'.pt'))
            (frozen/'manifest.json').write_text('{}')
            (root/'key').write_bytes(b'unit-test-only-secret-not-for-server')
            write_new(root/'smoke.json',dict(passed=True,config_hash='fixture'))
            c=dict(output=str(root),secret_file=str(root/'key'),payload_bits=40,
                   bits_per_class=4,mix_strength=.2,candidate_count=1000,
                   alpha=.001,minimum_trials=30,minimum_score_gap=.03,
                   epochs=2,batch_size=16,lr=.01,momentum=.5,lr_step=10,
                   lr_gamma=.5,weight_decay=0.)
            datasets=SimpleNamespace(
                modelfamily_to_transforms={'cifar':{'test':None}},
                CIFAR10=lambda **kw:torch.utils.data.TensorDataset(x,torch.arange(32)%10))
            zoo=SimpleNamespace(get_net=lambda *a,**kw:torch.nn.Sequential(
                torch.nn.Flatten(),torch.nn.Linear(48,10)))
            manifest=dict(jobs=make_jobs(),config_hash='fixture')
            with patch.object(runner,'packages',return_value=(np,torch,None,datasets,zoo,fp)), \
                 patch.object(runner,'require_gpu',return_value=torch.device('cpu')), \
                 patch.object(runner,'frozen',return_value=(frozen,manifest)), \
                 patch.multiple(torch.cuda,synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
                                max_memory_allocated=lambda:0,max_memory_reserved=lambda:0,
                                get_device_name=lambda index:'CPU unit fixture'):
                runner.train(c,0)
                runner.train(c,0)
                runner.train(c,18)
            positive=root/'runs'/manifest['jobs'][0]['id']/'report.json'
            r=json.loads(positive.read_text())
            self.assertEqual(len(r['epochs']),2)
            self.assertEqual(set(r['verification']),set(runner.TEST_SOURCES))
            self.assertTrue((positive.parent/'final.pt').is_file())
            calibration=root/'runs'/manifest['jobs'][18]['id']/'report.json'
            r=json.loads(calibration.read_text())
            self.assertEqual(set(r['verification']),{'calibration'})
            self.assertIsNone(r['verification']['calibration']['expected_rank'])

    def test_summary_does_not_double_count_shared_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);frozen=root/'frozen';frozen.mkdir()
            (frozen/'manifest.json').write_text('{}')
            c=dict(output=str(root))
            manifest=dict(jobs=make_jobs(),config_hash='fixture')
            for job in manifest['jobs']:
                directory=root/'runs'/job['id'];directory.mkdir(parents=True)
                (directory/'final.pt').write_bytes(b'unit-fixture-not-a-real-model')
                sources=('calibration',) if job['role']=='calibration' else runner.TEST_SOURCES
                is_positive=job['family'] in ('encoded','adaptive')
                outcomes={s:dict(accepted=is_positive,strict_correct=is_positive,
                                 false_accept=False,wrong_attribution=False,
                                 expected_rank=1 if is_positive else None) for s in sources}
                report=dict(job=job,config_hash='fixture',task_accuracy=.8,
                            initial_weights_sha256='same-seed-paired-fixture',
                            frozen_manifest_sha256=runner.digest(frozen/'manifest.json'),
                            final_sha256=runner.digest(directory/'final.pt'),verification=outcomes)
                write_new(directory/'report.json',report)
                write_new(directory/'completed.json',dict(report_sha256=runner.digest(directory/'report.json')))
            with patch.object(runner,'frozen',return_value=(frozen,manifest)),patch('builtins.print'):
                runner.summary(c)
            report=json.loads((root/'summary.json').read_text())
            self.assertEqual(report['endpoints'],36)
            self.assertEqual(report['calibration']['negative_models'],9)
            self.assertEqual(len(report['endpoint_results']),36)
            self.assertEqual(sum(g['models'] for g in report['groups'].values()),63)
            self.assertEqual(report['groups']['unencoded|test|identity|unused_train_test']['models'],3)


if __name__=='__main__':
    unittest.main()
