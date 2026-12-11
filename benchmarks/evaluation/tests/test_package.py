from __future__ import annotations
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from ct2eval import core
from ct2eval.manifest import run as build_manifest
from ct2eval.preflight import check
from ct2eval.split import run as split
from ct2eval.merge import run as merge
from ct2eval.convert import run as convert
from ct2eval.report import run as report


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_genetic_code_validation(self):
        self.assertEqual(core.CODE['TGA'],'*')
        self.assertEqual(core.CODE['ATG'],'M')
        self.assertEqual(core.checked_native('MA*','ATGGCTTAA'),('MA','ATGGCTTAA'))
        self.assertEqual(core.checked_native('MA','TTGGCTTAA'),('MA','TTGGCTTAA'))
        self.assertEqual(core.checked_prediction('MA','ATGGCTTAA'),('MA','ATGGCTTAA'))
        self.assertEqual(core.length_group(509),'short')
        self.assertEqual(core.length_group(510),'medium')
        self.assertEqual(core.length_group(1021),'medium')
        self.assertEqual(core.length_group(1022),'long')
        self.assertEqual(core.length_group(2046),'over_context')
        with self.assertRaisesRegex(ValueError,'over_context'):
            core.checked_native('M'*2046,'ATG'*2046+'TAA')
        with self.assertRaisesRegex(ValueError,'internal_stop'):
            core.checked_native('MA','ATGTGATAA')
        with self.assertRaisesRegex(ValueError,'native_translation_mismatch'):
            core.checked_native('MA','ATGCGTTAA')
        with self.assertRaisesRegex(ValueError,'predicted_dna_length'):
            core.checked_prediction('MA','ATGGCT')
        with self.assertRaisesRegex(ValueError,'predicted_translation'):
            core.checked_prediction('MA','ATGCGTTAA')

    def test_manifest_split_merge_conversion_and_preflight(self):
        mapping={f'Species_{i}':i for i in range(26678)}
        map_path=self.root/'mapping.json';map_path.write_text(json.dumps(mapping))
        test_dir=self.root/'genomes';test_dir.mkdir()
        genes=[('p0','MA','ATGGCTTAA'),('p1','ME','ATGGAATAG'),('p2','MK','ATGAAATGA')]
        genes2=[('q0','MS','ATGTCTTAA'),('q1','MR','ATGCGTTAG'),('q2','MQ','ATGCAATGA')]
        for idx,arr in enumerate((genes,genes2)):
            doc=dict(genome_id=f'G{idx}',species=f'Species_{idx}',test_gene_count=len(arr),
                     genes=[dict(protein_id=k,protein_sequence=p,dna_sequence=d) for k,p,d in arr])
            (test_dir/f'G{idx}.json').write_text(json.dumps(doc))
        output=self.root/'benchmark'
        build_manifest(Namespace(test_dir=str(test_dir),species_mapping=str(map_path),output=str(output),
            panel=None,dev_species=1,report_species=1,per_species_per_bucket=2,seed=11,max_files=None))
        audit=json.loads((output/'audit.json').read_text())
        self.assertEqual(audit['all_declared_and_actual_genes'],6)
        self.assertEqual(audit['species_with_test_genes'],2)
        self.assertEqual(audit['files'],2)
        dev_rows=[r for _,r in core.iter_jsonl(output/'dev.jsonl')]
        report_rows=[r for _,r in core.iter_jsonl(output/'report.jsonl')]
        self.assertEqual(len(dev_rows),2)
        self.assertEqual(len(report_rows),2)
        self.assertNotEqual({r['species'] for r in dev_rows},{r['species'] for r in report_rows})
        self.assertEqual(check(output/'report.jsonl',map_path)['invalid_count'],0)
        chunks=output/'chunks'/'report'
        split(output/'report.jsonl',chunks,1)
        gen=self.root/'generated';gen.mkdir()
        for c in json.loads((chunks/'chunk_index.json').read_text())['chunks']:
            path=chunks/c['name'];target=gen/c['name']
            originals=[r for _,r in core.iter_jsonl(path)]
            with target.open('w') as f:
                for r in originals:
                    f.write(json.dumps({**r,'species_id':mapping[r['species']],
                        'predicted_dna':r['dna_sequence'],'translation_matches':True})+'\n')
            core.dump_json(Path(str(target)+'.meta.json'),dict(input_sha256=c['sha256'],records=c['rows'],
                all_translation_checks_passed=True,checkpoint_sha256='synthetic-test-hash'))
        merged=self.root/'merged.jsonl'
        merge(chunks,gen,merged)
        dest=self.root/'benchmark.csv'
        convert(merged,dest,'CT2_TEST')
        lines=dest.read_text().splitlines()
        self.assertEqual(len(lines),3)
        qc=json.loads(Path(str(dest)+'.qc.json').read_text())
        self.assertEqual(qc['records'],2)
        self.assertTrue(qc['translation_checks_passed'])
        with self.assertRaises(FileExistsError):convert(merged,dest,'CT2_TEST')

    def test_panel_species_excluded_from_both_frozen_cohorts(self):
        mapping={f'Species_{i}':i for i in range(26678)}
        map_path=self.root/'mapping.json';map_path.write_text(json.dumps(mapping))
        test_dir=self.root/'genomes';test_dir.mkdir()
        dna=['ATGGCTTAA','ATGGAATAG','ATGAAATGA']
        protein=['MA','ME','MK']
        for i in range(3):
            gene=dict(protein_id=f'g{i}',protein_sequence=protein[i],dna_sequence=dna[i])
            (test_dir/f'G{i}.json').write_text(json.dumps(dict(genome_id=f'G{i}',
                species=f'Species_{i}',test_gene_count=1,genes=[gene])))
        panel=self.root/'existing_panel.jsonl'
        panel.write_text(json.dumps(dict(eval_key='known_0',species='Species_0',
            dna_sequence=dna[0],protein_sequence=protein[0]))+'\n')
        output=self.root/'prepared'
        build_manifest(Namespace(test_dir=str(test_dir),species_mapping=str(map_path),
            output=str(output),panel=str(panel),dev_species=1,report_species=1,
            per_species_per_bucket=1,seed=11,max_files=None))
        dev=[r for _,r in core.iter_jsonl(output/'dev.jsonl')]
        report=[r for _,r in core.iter_jsonl(output/'report.jsonl')]
        self.assertTrue(all(r['species']!='Species_0' for r in dev+report))
        self.assertNotEqual(dev[0]['species'], report[0]['species'])
        audit=json.loads((output/'audit.json').read_text())
        self.assertEqual(audit['species_with_test_genes'],3)
        self.assertEqual(audit['candidate_species_after_panel_exclusion'],2)
        self.assertTrue(audit['dev_excludes_all_diagnostic_species'])
        self.assertTrue(audit['report_excludes_all_diagnostic_species'])

    def test_original_nested_evaluation_schema_from_uploaded_bundle(self):
        fixture=Path(__file__).parent/'fixtures/evaluation_schema_sample.json'
        original=json.loads(fixture.read_text())
        self.assertEqual(original['continuation_step'],40000)
        self.assertEqual(set(original['panels']),{'512','1024','2048'})
        root=self.root/'training'/'fullmask512';root.mkdir(parents=True)
        doc={k:original[k] for k in ('continuation_step','species_embed_scale','panels')}
        doc['tag']='fullmask512'
        (root/'evaluation_040000.json').write_text(json.dumps(doc))
        from ct2eval.report import parse
        conditions,deltas,_,_,_=parse(self.root/'training',None)
        self.assertEqual(len(conditions),42)
        self.assertEqual(len(deltas),36)
        selected=[x for x in conditions if x['length']==512 and x['mode']=='protein_only' and x['condition']=='correct']
        self.assertEqual(len(selected),1)
        self.assertTrue(1.02 < selected[0]['synonymous_loss'] < 1.04)

    def test_species_macro_summary_has_right_delta_sign(self):
        import torch
        from ct2eval.species_analysis import summarize_species
        # One species has many targets, another few: macro and micro must not be confused.
        correct=torch.tensor([[100.,120.,90.,60.,70.],[10.,12.,9.,6.,7.]],dtype=torch.float64)
        wrong=torch.tensor([[100.,150.,120.,40.,50.],[10.,11.,8.,6.,7.]],dtype=torch.float64)
        rows,macro=summarize_species({'correct':correct,'wrong_mean':wrong},[0,1],{0:'A',1:'B'})
        self.assertEqual(len(rows),4)
        self.assertAlmostEqual(macro['wrong_mean']['macro_mean_synonymous_delta'],(.3-.1)/2)
        self.assertAlmostEqual(macro['wrong_mean']['proportion_species_improved_by_correct'],.5)

    def test_report_uses_correct_condition_not_mean_of_ablations(self):
        eval_root=self.root/'training'/'fullmask512';eval_root.mkdir(parents=True)
        for step in (0,1000):
            correct={'targets':100,'raw_accuracy':.6,'synonymous_accuracy':.7+step/100000,
                'raw_loss':1.2,'synonymous_loss':.9}
            wrong={'targets':100,'raw_accuracy':.1,'synonymous_accuracy':.2,
                'raw_loss':2.4,'synonymous_loss':1.9}
            delta={'raw_delta':1.2,'synonymous_delta':1.,
                'raw_95pct_species_bootstrap':[.9,1.3],
                'synonymous_95pct_species_bootstrap':[.7,1.1]}
            mode=dict(conditions={'correct':correct,'wrong_mean':wrong},
                deltas={'wrong_mean':delta},length_strata={'short':dict(records=3,correct=correct,wrong_mean_delta=delta)})
            obj=dict(continuation_step=step,tag='fullmask512',species_embed_scale=.0347,
                panels={'512':dict(records=3,modes={'protein_only':mode,'mlm':mode})},
                generation={'native_host':[dict(metrics={'native_codon_recovery':.5,'gc3_absolute_error':.05})]})
            (eval_root/f'evaluation_{step:06d}.json').write_text(json.dumps(obj))
        logdir=self.root/'logs';logdir.mkdir()
        (logdir/'test.out').write_text('CT2_TRAIN '+json.dumps(dict(stage='fullmask512',continuation_step=1000,
            mlm_loss=1.4,full_mask_loss=1.2,lr=2e-5))+'\n')
        out=self.root/'results'
        report(self.root/'training',logdir,out)
        import csv
        with (out/'latest_stage_summary.csv').open() as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),2)
        self.assertAlmostEqual(float(records[0]['synonymous_loss']),.9)
        self.assertTrue((out/'plots'/'fullmask512_protein_only_synonymous_delta_ablation.png').exists())
        self.assertTrue((out/'REPORT.md').exists())

if __name__=='__main__':unittest.main()
