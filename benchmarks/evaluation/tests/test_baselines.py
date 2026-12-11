"""CPU tests for baseline generation against synthetic species codon frequencies."""
from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from ct2eval.baselines import run, build_choices
from ct2eval.core import CODE, checked_prediction, sha_file

class BaselineTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.src=self.root/'ct2.csv'
        self.table=self.root/'freq.parquet'
        self.table.write_bytes(b'mock-table-for-test')
        self.rows=[
            dict(eval_id='g1',model='ct2_stage0',species='SpA',genome_id='G1',protein_id='P1',
                 bucket='short',protein_len='2',protein_sequence='MA',native_dna='ATGGCTTAA',
                 pred_dna='ATGGCCTAA',native_gc3='0',predicted_gc3='0',abs_gc3_error='0',
                 native_codon_recovery='0',codon_disagreements='1',positions='2'),
            dict(eval_id='g2',model='ct2_stage0',species='SpB',genome_id='G2',protein_id='P2',
                 bucket='short',protein_len='2',protein_sequence='MF',native_dna='ATGTTCTAG',
                 pred_dna='ATGTTTTAG',native_gc3='0',predicted_gc3='0',abs_gc3_error='0',
                 native_codon_recovery='0',codon_disagreements='1',positions='2'),
        ]
        with self.src.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)
        Path(str(self.src)+'.qc.json').write_text(json.dumps(dict(records=len(self.rows),
            csv_sha256=sha_file(self.src),translation_checks_passed=True)))
        self.ref=pd.DataFrame([
            ('SpA','M','ATG',1.),('SpA','A','GCA',.05),('SpA','A','GCC',.2),
            ('SpA','A','GCG',.05),('SpA','A','GCT',.7),
            ('SpB','M','ATG',1.),('SpB','F','TTT',.9),('SpB','F','TTC',.1)
        ],columns=['species','aa','codon','frequency'])

    def test_covered_five_models_and_no_leakage(self):
        out=self.root/'all_models.csv'
        with patch('pandas.read_parquet',return_value=self.ref):
            meta=run(self.src,self.table,out,seed=42)
        self.assertEqual(meta['underlying_genes'],2)
        self.assertEqual(meta['records'],10)
        self.assertEqual(meta['distinct_species'],2)
        self.assertEqual(len(meta['models']),5)
        self.assertTrue(meta['translation_checks_passed'])
        with out.open() as f:
            df=list(csv.DictReader(f))
        self.assertEqual(len(df),10)
        self.assertEqual(len(set(r['eval_id'] for r in df)),10)
        for row in df:
            if row['model']!='NATIVE_REFERENCE':
                checked_prediction(row['protein_sequence'],row['pred_dna'])
        hfc={r['species']:r['pred_dna'] for r in df if r['model']=='baseline_hfc'}
        self.assertEqual(hfc['SpA'],'ATGGCTTAA')
        self.assertEqual(hfc['SpB'],'ATGTTTTAG')
        native=[r for r in df if r['model']=='NATIVE_REFERENCE']
        self.assertEqual({r['pred_dna'] for r in native},{'ATGGCTTAA','ATGTTCTAG'})
        for model in meta['models']:
            self.assertEqual(meta['models'][model],2)
        with patch('pandas.read_parquet',return_value=self.ref):
            with self.assertRaises(FileExistsError):run(self.src,self.table,out)
        out2=self.root/'repeated.csv'
        with patch('pandas.read_parquet',return_value=self.ref):
            run(self.src,self.table,out2,seed=42)
        self.assertEqual(out.read_bytes(),out2.read_bytes())


    def test_baseline_comparison_report(self):
        from ct2eval.baseline_compare import run as report
        csv_path = self.root/'all_models.csv'
        with patch('pandas.read_parquet',return_value=self.ref):
            run(self.src,self.table,csv_path,seed=42)
        bio = self.root/'biological'; bio.mkdir()
        rows=[]
        for model in ('ct2_stage0','NATIVE_REFERENCE','baseline_hfc','baseline_bfc','baseline_uniform'):
            rows.append(dict(model=model,rare_mode='all',n=2,
                formal_csi_own=0.7, formal_csi_wrong_mean=0.5,
                delta_log_formal_csi_own_minus_wrong=0.1))
        pd.DataFrame(rows).to_csv(bio/'csi_summary_by_model.csv',index=False)
        res=self.root/'report'
        x=report(csv_path,bio,res)
        self.assertEqual(x['csi'],5)
        self.assertTrue((res/'generation_baseline_comparison.csv').exists())
        self.assertTrue((res/'csi_baseline_comparison.csv').exists())
        self.assertTrue((res/'plots'/'csi_formal_csi_own_all.png').exists())
        self.assertTrue((res/'REPORT.md').exists())


    def test_across_stage_trajectory(self):
        from ct2eval.baseline_trajectory import run as trajectories
        runs = self.root/'runs'
        base = runs/'stage_040000'/'report'
        bio = base/'biological_with_baselines'
        bio.mkdir(parents=True)
        source_model='ct2_stage0'
        table=[]
        for model in ('NATIVE_REFERENCE','baseline_hfc','baseline_bfc','baseline_uniform',source_model):
            table.append(dict(model=model,rare_mode='all',n=2,
                              formal_csi_own=0.8,formal_csi_wrong_mean=0.6,
                              delta_log_formal_csi_own_minus_wrong=0.2))
        pd.DataFrame(table).to_csv(bio/'csi_summary_by_model.csv',index=False)
        (base/'baselines').mkdir()
        with patch('pandas.read_parquet',return_value=self.ref):
            run(self.src,self.table,base/'baselines'/'all_models.csv',seed=42)
        (base/'predictions.jsonl.meta.json').write_text(json.dumps(dict(
            source_sha256='same-genes-hash',checkpoint_record=dict(stage=0,
                continuation_step=40000))))
        x,y=trajectories(runs,self.root/'trajectory')
        self.assertEqual(len(x),15)
        self.assertEqual(len(y),10)
        self.assertTrue((self.root/'trajectory'/'biological_baseline_trajectories.csv').is_file())
        self.assertTrue((self.root/'trajectory'/'plots'/'csi_formal_csi_own_all.png').is_file())

    def test_missing_reference_amino_acid_fails(self):
        with patch('pandas.read_parquet',return_value=self.ref[self.ref.aa!='A'].copy()):
            with self.assertRaisesRegex(ValueError,'No positive reference codon frequencies'):
                run(self.src,self.table,self.root/'invalid.csv')
        self.assertFalse((self.root/'invalid.csv').exists())

    def test_missing_individual_codon_is_recorded(self):
        reduced=self.ref[self.ref.codon!='GCA'].copy()
        with patch('pandas.read_parquet',return_value=reduced):
            meta=run(self.src,self.table,self.root/'reduced.csv')
        self.assertGreater(meta['missing_reference_codon_cells_used'],0)

    def test_illegal_reference_entry_fails(self):
        bad=self.ref.copy()
        bad.loc[0,'frequency']=-1
        with patch('pandas.read_parquet',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Nonfinite/negative'):
                run(self.src,self.table,self.root/'negative.csv')

if __name__=='__main__':unittest.main()
