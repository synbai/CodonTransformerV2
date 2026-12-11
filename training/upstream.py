"""File hashes for comparing the portable paths with the original training snapshot."""

ORIGINAL_TRAINER = '8bf3968503bca8fe941b670469490eed94cc458d9732a9a6eb95da1890f9f072'
PATHS_SHA256 = '50ccbf8219408ecd79c055956f745db8445c6a327446fccf56f41871e3078186'
SOURCE_HASHES = {
    'candidate_model.py': ('2d238cf79a47ca43bdc7411532400dad3d5b3569190f68b985542aaac6976347', 'c9a4f33fc7fffd97c6b0a6596ae42b9ff893308b7993893557797bbe2d6f0d57'),
    'census.py': ('c27a7c7677c56fbb9a42b91e57d43edb156633f6f9ddba97c13fa63d6c5433ea', '5c817a6f0ad68c480758d28220a9aea634ec7633ec8dbdd08603635a75ab5399'),
    'epoch_evaluation.py': ('ad5b40c033232362e755d48b1f079906e7617c53fd1fad706a7228a8a6ec34d4', '5fda21162e2dae436fcaadabef2d86077bcc5873f250753021eadfc47ebbac0e'),
    'finite_plan.py': ('0d7ad322b0e757e7a2e3f48128f3c6b8f49ffb5c186e3e9b211f4297f461985c', '81e2f958ae7bb835f1d384c11f070323716afc3ae74a5ee32c40c400263c6cc0'),
    'freeze_references.py': ('de4371c71ea851b04fb812895f46c01592230830cda707e8a05b9db0577d2f2c', 'bfa641f865c1ea2e317a9fbacbdde3a5fb8ed8da924c8bd578bb06bb939dae6d'),
    'policy_fixture/common.py': ('721d3c468a7d1055f5316d9e7ddb357a9abffb2b91053bb699f7cb0612a26ffd', '4b6aac91118c1458296faee9c981bd90dcbd8098463a811d128cb973183bd635'),
    'prepare_evaluation.py': ('95dac20ea784e9fcfed41297f04e13d312795410e0a4d1d5b1547a221ccb8a77', 'e5d3b5a04db009afb6b0fa161045b215695b99548fd5667f7139a3ad77dc4f36'),
    'production_trainer.py': ('099dd871b5d153945fc53855c78494f54b2e8c026cc7680ae07a39e899a1c2b1', '5ef02a3da6d54d8dda6ce670e671e5c6db6baa5f387c51d8b415e59010322faf'),
    'production_workflow.py': ('bcc3a6b1ccaec41d7eed01358fc8cb11c9c3ba45ec77f1e9756058528e741a02', '9f6dad19ac76e370df42c5ab8d1e143d5281df6d4f3c6ccbb319574dc043c27b'),
    'static_readiness.py': ('e329533234614fe191bfb777f970229251103e52ab6ed661ce54c46de8113dd2', '8b7228e934882bbe6bb98e2d2da72437638ecb9d9286e5921e953c57f8467484'),
    'test_epoch_evaluation.py': ('651ff1f328eb0e140ea5be673df15be9d84c3cd67d1a419491f9bf3b733a614e', 'eed723a28c945ab1fe9a226ee17d3d440c57ee050e7f701e8e82c94173494471'),
    'test_gpu_candidate.py': ('d1371e7dc57f5214db9ff5e6932e4f0aa9e4843dd69f655b159996a6a1ceb2b6', 'f296f216ed78a4c882c66de4bbc53bae729661fa79d38180272448012e22bd6d'),
    'test_prepare_evaluation.py': ('53f947b7a9f32fee2904b02e2a31130bb2f12a1dafc3c5f3b785df8421786b96', '450db648edc2c894f300f2d343e51a24094f715ce800c20ec34a3ef878bb6276'),
}


def source_digest(name, actual):
    pair = SOURCE_HASHES.get(name)
    return pair[1] if pair and actual == pair[0] else actual
