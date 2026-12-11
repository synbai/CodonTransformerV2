"""Independent analytic checks for the matched, species-balanced comparison."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import score


class TestScore(unittest.TestCase):
    def test_pooled_table_and_known_native_nll(self):
        host = score.HOSTS[0]
        train = [dict(species=host,native_dna="TTTTTCTTT",protein_sequence="FFF")]
        table = score.table_logits(train)
        ids = [score.CODON_INDEX[c] for c in ("TTT","TTC")]
        self.assertTrue(np.allclose(np.exp(table[0,ids]), [2.5,1.5]))
        self.assertTrue(np.allclose(table[0],table[-1]))
        arrays = dict(codon_ids=np.array([ids]),target=np.array([0]))
        rows = score.score_rows(dict(species=host,gene="g"),"full",arrays,"tables",11,table)
        self.assertAlmostEqual(rows[0]["nll_sum"],-np.log(2.5/4))
        self.assertAlmostEqual(rows[1]["nll_sum"],np.log(2))

    def test_common_gene_bootstrap_and_seed_pairing(self):
        arms = ["ordinary","host","contrastive"]
        seeds = [11,22]
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            score.save(run/"config.json",dict(arms=arms,seeds=seeds))
            score.save(run/"pin.json",dict(sha256="base"))
            score.save(run/"panel/manifest.json",dict(checkpoint_sha256="base"))
            panelhash=score.sha(run/"panel/manifest.json")
            test=[dict(gene=h[:2]+str(i),species=h) for h in score.HOSTS for i in range(3)]
            for arm in ["frozen",*arms,"tables"]:
                for seed in seeds if arm in arms else seeds[:1]:
                    rows=[]
                    for record in test:
                        h,g=record["species"],record["gene"]
                        for mode in ("full","partial"):
                            for condition in [*score.HOSTS,score.UNKNOWN]:
                                n=1+int(g[-1]); joint=.85 if arm=="host" and seed==11 else .95 if arm=="host" else 1.
                                unknown_gap=.125+.03*(int(g[-1])-4/3)
                                if arm=="host":
                                    unknown_gap+=(.08 if seed==11 else .04)*(1 if mode=="full" else -1)
                                ce=joint + (unknown_gap if condition==score.UNKNOWN else .25 if condition!=h else 0.)
                                rows.append(dict(gene=g,host=h,mode=mode,condition=condition,n_tokens=n,
                                    nll_sum=n*ce,full_vocab_nll_sum=n*ce+.5 if arm!="tables" else "",
                                    arm=arm,seed=seed if arm in arms else ""))
                    if arm in arms:
                        score.save(run/f"branches/{arm}_s{seed}/complete.json",dict(seed=seed,arm=arm,
                                   source_sha256="base",best_sha256=f"{arm}/{seed}",panel_sha256=panelhash))
                    folder=score.score_folder(run,arm,seed)
                    score.write_csv(folder/"genes.csv",rows)
                    score.save(folder/"complete.json", dict(score.identity(run,arm,seed),
                           genes_sha256=score.sha(folder/"genes.csv")))
            fake=types.ModuleType("panel")
            fake.load_split=lambda *args:test
            with patch.dict(sys.modules,{"panel":fake}):
                result=score.summarize(run,100)
                row=next(r for r in result["paired_comparisons"] if (r["mode"],r["reference"],r["candidate"])
                         == ("full","ordinary","host"))
                self.assertAlmostEqual(row["own_ce_improvement_nats"],.10)
                self.assertAlmostEqual(row["ci_low"],.10)
                self.assertAlmostEqual(row["ci_high"],.10)
                self.assertAlmostEqual(row["paired_seed_sd"],np.std([.15,.05],ddof=1))
                for mode,effect in (("full",.06),("partial",-.06)):
                    row=next(r for r in result["paired_comparisons"] if (r["mode"],r["reference"],r["candidate"])
                             == (mode,"ordinary","host"))
                    for key in ("conditioning_gain_improvement_nats","conditioning_gain_ci_low","conditioning_gain_ci_high"):
                        self.assertAlmostEqual(row[key],effect)
                    self.assertAlmostEqual(row["conditioning_gain_seed_sd"],np.std([.08,.04],ddof=1))
                seed_effects=[r["conditioning_gain_improvement_nats"] for r in result["paired_by_seed"]
                              if (r["mode"],r["reference"],r["candidate"])==("full","ordinary","host")]
                np.testing.assert_allclose(seed_effects,[.08,.04])
                gain=next(r for r in result["conditioning_gain"] if r["arm"]=="frozen")
                self.assertAlmostEqual(gain["unknown_minus_own"],.125)
                self.assertLess(gain["ci_low"],.125)
                self.assertGreater(gain["ci_high"],.125)
                scorefile=score.score_folder(run,"host",11)/"genes.csv"
                with scorefile.open("a") as stream:
                    stream.write("\n")
                with self.assertRaisesRegex(ValueError,"mismatched evaluation"):
                    score.summarize(run,100)


if __name__=="__main__":
    unittest.main()
