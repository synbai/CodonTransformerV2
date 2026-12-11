import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ct2eval.core import dump_json, sha_file
from ct2eval_v2.prepare import run as prepare_run, balanced_select, get_exposure
from ct2eval_v2.checkpoint import adapt_config, branch_seal
from ct2eval_v2.csi import CODON_INDEX,codon_counts,frequency_matrices,wrong_indices,score_batch
from ct2eval_v2.predict import FIELDS,result_paths,verify_existing
from ct2eval_v2.summarize import run as summary_run,delta_ci
from ct2eval_v2.export_full import run as export_full_run


class Args:
    def __init__(self,**kw):self.__dict__.update(kw)


class V2Tests(unittest.TestCase):
    def test_sampling_selection_and_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);test=root/'per_genome';test.mkdir()
            mapping={f'species_{i}':i for i in range(10)}
            (root/'species.json').write_text(json.dumps(mapping))
            for i in range(10):
                genes=[]
                for b in (60,510,1100):
                    protein='M'+'E'*(b-1)
                    dna='ATG'+'GAA'*(b-1)+'TAA'
                    for j in range(3):genes.append({'protein_id':f'prot_{i}_{b}_{j}',
                        'protein_sequence':protein,'dna_sequence':dna})
                (test/f'genome_{i}.json').write_text(json.dumps(dict(genome_id=f'g_{i}',
                    species=f'species_{i}',test_gene_count=len(genes),genes=genes)))
            rankdata=[]
            for rank in range(8):
                d={str(i):i+1 for i in range(10)}
                rankdata.append({'rank':rank,'per_species':d,'counts':{'accepted':sum(d.values())}})
            exposure=root/'audit_training.json';exposure.write_text(json.dumps({'ranks':rankdata,'continuation_step':40000}))
            for name,i in (('panel',0),('v1_dev',1),('v1_report',2)):
                (root/f'{name}.jsonl').write_text(json.dumps({'species':f'species_{i}'})+'\n')
            out=root/'out'
            prepare_run(Args(test_dir=str(test),species_mapping=str(root/'species.json'),
                exposure_audit=str(exposure),panel=str(root/'panel.jsonl'),
                v1_dev=str(root/'v1_dev.jsonl'),v1_report=str(root/'v1_report.jsonl'),
                output=str(out),seed=14,final_fraction=.2,max_files=10,test_small_mapping=True))
            audit=json.loads((out/'audit.json').read_text())
            self.assertEqual(audit['gene_count_declared_and_actual'],90)
            self.assertEqual(audit['valid_full_length_standard_code_genes'],90)
            self.assertEqual(audit['valid_by_length'],{'short':30,'medium':30,'long':30})
            monitor=set()
            with (out/'monitor_predictive.jsonl').open() as f:
                rows=[json.loads(t) for t in f]
            for row in rows:
                monitor.add(row['species'])
                self.assertNotIn(row['species'],{'species_0','species_1','species_2'})
            final=set(json.loads((out/'reserved_final_species.json').read_text())['species'])
            self.assertFalse(monitor&final)
            self.assertEqual(len(rows),audit['monitor_panels']['monitor_predictive']['records'])
            self.assertLessEqual(len(rows),len(monitor)*6)
            self.assertTrue({r['bucket'] for r in rows}=={'short','medium','long'})
            self.assertIn('training_draw_audit_sha256',audit)
            with self.assertRaises(FileExistsError):
                prepare_run(Args(test_dir=str(test),species_mapping=str(root/'species.json'),
                    exposure_audit=str(exposure),panel=str(root/'panel.jsonl'),
                    v1_dev=str(root/'v1_dev.jsonl'),v1_report=str(root/'v1_report.jsonl'),
                    output=str(out),seed=14,final_fraction=.2,max_files=10,test_small_mapping=True))

    def test_ckpt_adapter_rejects_bad_branch(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);prod=root/'production';prod.mkdir()
            cp={'ct2_format':1,'mode':'full','world_size':8,'mapping_sha256':'M',
                'fingerprint':'ORIGINAL'}
            cfg={'fingerprint':'ORIGINAL','mapping_sha256':'M','_source_root':str(prod)}
            self.assertEqual(adapt_config(cfg,cp)['fingerprint'],'ORIGINAL')
            cp.update(fingerprint='BRANCH',stage=1,stage_step=12,continuation_step=40012,
                species_embed_scale=.0347,branch={'fingerprint':'BRANCH','origin_checkpoint_sha256':'P',
                    'intervention':{'species_embed_scale':.0347}})
            with self.assertRaises(ValueError):adapt_config(cfg,cp)
            manifest={'schema':1,'parent_fingerprint':'ORIGINAL','production_root':str(prod),
                      'stage':1,'stage_start':40000,'stage_updates':60000,'parent_checkpoint_sha256':'P',
                      'intervention':{'species_embed_scale':.0347},'package':str(root),'program_hashes':{}}
            manifest['fingerprint']=branch_seal(manifest)
            cp['fingerprint']=manifest['fingerprint'];cp['branch']['fingerprint']=manifest['fingerprint']
            file=root/'branch.json';file.write_text(json.dumps(manifest))
            self.assertEqual(adapt_config(cfg,cp,file)['fingerprint'],manifest['fingerprint'])
            cp['branch']['origin_checkpoint_sha256']='NO'
            with self.assertRaises(ValueError):adapt_config(cfg,cp,file)

    def test_csi_mathematics_and_wrong_sampling(self):
        import pandas as pd
        table=pd.DataFrame([dict(species=s,aa='E',codon=c,frequency=v,
            rare_lt_0_001=False,rare_lt_0_01=False)
            for s,vals in (('A',(0.2,0.8)),('B',(0.8,0.2)))
            for c,v in zip(('GAA','GAG'),vals)])
        logw,mask=frequency_matrices(table,['A','B'],None)
        counts=codon_counts('GAAGAA',2)[None,:]
        wrong=[[1]]
        own,wr=score_batch([],counts,[0],wrong,logw,mask)
        self.assertAlmostEqual(own[0],.25)
        self.assertAlmostEqual(wr[0],1.0)
        self.assertEqual(wrong_indices(0,25,10,42,'example'),wrong_indices(0,25,10,42,'example'))
        self.assertEqual(len(set(wrong_indices(0,25,10,42,'example'))),10)
        self.assertNotIn(0,wrong_indices(0,25,10,42,'example'))

    def test_strict_stream_summarization(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);chunks=root/'chunks';chunks.mkdir();results=root/'results'
            content=''.join(json.dumps({'eval_id':e})+'\n' for e in ('one','two'))
            name='chunk_00000.jsonl';(chunks/name).write_text(content)
            index=dict(records=2,chunks=[dict(name=name,rows=2,sha256=sha_file(chunks/name))])
            dump_json(chunks/'chunk_index.json',index)
            path,meta=result_paths(results,512,'protein_only',name)
            path.parent.mkdir(parents=True)
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
                for e,s,exp in [('one','A','Q1_very_low'),('two','B','Q5_very_high')]:
                    for cond,loss in [('correct',1.0),('wrong_1',1.3)]:
                        w.writerow(dict(eval_id=e,species=s,species_id=0,protein_len=80,
                            length_bucket='short',native_gc3=.5,training_draws=10,
                            training_exposure_bin=exp,context_tokens=512,mode='protein_only',
                            condition=cond,targets=10,raw_nll_sum=10*loss,
                            synonymous_nll_sum=10*loss,raw_correct_count=5,
                            synonymous_correct_count=5))
            dump_json(meta,dict(schema=2,checkpoint_sha256='C',chunk_index_sha256=sha_file(chunks/'chunk_index.json'),
                input_sha256=index['chunks'][0]['sha256'],records=2,context_tokens=512,mode='protein_only',
                conditions=['correct','wrong_1'],mapping_sha256='M',effective_checkpoint_fingerprint='F',
                output_sha256=sha_file(path),result_rows=4))
            output=root/'output'
            summary_run(Args(chunks=str(chunks),results=str(results),output=str(output),bootstrap=150,lengths='512',modes='protein_only'))
            with (output/'paired_species_deltas.csv').open() as f:
                row=next(csv.DictReader(f))
            self.assertAlmostEqual(float(row['synonymous_delta']),.3)
            self.assertEqual(int(row['species_helped_by_correct']),2)
            self.assertTrue((output/'by_training_exposure.csv').exists())
            with self.assertRaises(FileExistsError):
                summary_run(Args(chunks=str(chunks),results=str(results),output=str(output),bootstrap=150,lengths='512',modes='protein_only'))


    def test_full_export_checks_source_hash_and_final_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);genes=root/'original';genes.mkdir()
            a={'genome_id':'gA','species':'A','test_gene_count':1,
               'genes':[{'protein_id':'p','protein_sequence':'ME','dna_sequence':'ATGGAATAA'}]}
            (genes/'one.json').write_text(json.dumps(a))
            prepared=root/'prepared';prepared.mkdir()
            dump_json(prepared/'audit.json',{'source':str(genes),'source_files':1,
                'valid_full_length_standard_code_genes':1})
            dump_json(prepared/'reserved_final_species.json',{'species':['A']})
            with (prepared/'training_exposure.csv').open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=['species','training_draws','exposure_bin','cohort'])
                wr.writeheader();wr.writerow(dict(species='A',training_draws=4,
                                               exposure_bin='Q2_low',cohort='reserved_final'))
            (prepared/'source_file_sha256.jsonl').write_text(json.dumps(dict(
                file='one.json',sha256=sha_file(genes/'one.json'))) + '\n')
            with self.assertRaises(ValueError):
                export_full_run(Args(prepared=str(prepared),cohort='final',
                    output=str(root/'export'),chunk_size=1,unlock_final=False))
            export_full_run(Args(prepared=str(prepared),cohort='final',
                output=str(root/'export'),chunk_size=1,unlock_final=True))
            meta=json.loads((root/'export'/'chunk_index.json').read_text())
            self.assertEqual(meta['records'],1)
            self.assertEqual(len(meta['chunks']),1)
            self.assertEqual(meta['chunks'][0]['sha256'],sha_file(root/'export'/'chunk_00000.jsonl'))
            a['genes'][0]['protein_id']='tampered';(genes/'one.json').write_text(json.dumps(a))
            with self.assertRaises(ValueError):
                export_full_run(Args(prepared=str(prepared),cohort='all',
                    output=str(root/'tampered'),chunk_size=1,unlock_final=True))


if __name__=='__main__':unittest.main()
