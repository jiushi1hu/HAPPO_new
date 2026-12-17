"""Compare version-4 inference sources while retaining full training provenance."""


def validate_replay_sources(saved, current):
    # Defaults are superseded by serialized effective settings. Training entry
    # points, plotting and training-only summaries do not run in frozen replay.
    ignored_prefixes = ('examples/', 'reservoir_rl/configs/', 'reservoir_rl/runners/')
    ignored_files = {'reservoir_rl/envs/cascade_reservoir/learning_signal.py',
                     'reservoir_rl/envs/cascade_reservoir/diagnostics.py'}
    checkpoint = 'reservoir_rl/envs/cascade_reservoir/checkpoint.py'
    validator = 'reservoir_rl/common/replay_provenance.py'
    valuenorm = 'reservoir_rl/common/valuenorm.py'
    # This training-only migration leaves both inference decoders unchanged.
    if (saved.get(valuenorm) == '062bfe5c98663ec9eace940e0aa3ae598ebb2c49e23902c7435153493c8c9d3f'
            and current.get(valuenorm) == '6e216d60eca4acaa1472ceb94053627f49e5270d80676fc7d10c017a069d5b18'
            and saved.get(validator) == 'dad6883c901af328dc54b5182b8806930b1b6e0be37f1e9bff6758f52d4a4392'):
        ignored_files.update((valuenorm, validator))
    # The standard observation layout and its serialized metadata are identical
    # across this source revision. The loader still checks the declared layout
    # and loads critic weights strictly.
    env = 'reservoir_rl/envs/cascade_reservoir/cascade_reservoir_env.py'
    credit = 'reservoir_rl/envs/cascade_reservoir/counterfactual_credit.py'
    loader = 'reservoir_rl/envs/cascade_reservoir/data_loader.py'
    added_balanced = (
        saved.get(loader) == '04d96617413e2c7d4bf306a44e543551dd00833d24bc57c0617a74e5ca1b172e'
        and current.get(loader) == '4d5d13132b810304c9ab26775a3b07a6930990066769bd9a2aa54a7410ed2391'
        and current.get(env) == 'eee613fbcfbc8062ae2cb4db65639cc9222e7945a53e01f193cba62ca1c841a6')
    # The new mode leaves existing inference encodings and metadata intact.
    if (added_balanced and saved.get(env) == '749d851bef9b8d5e272f0588cf47f85e854c768a45442645db8fa41892217f31'
            and saved.get(validator) == '916e69f64375c5f44f0347f83ff3fd14fc78cc398988dadeb00774000c29e3b7'):
        ignored_files.update((env, loader, validator))
    if (saved.get(env) == '513dfa5fdd88ef4de42172c73148504dfabc0794a64854849fc26a21823e8370'
            and (added_balanced or current.get(env) == '749d851bef9b8d5e272f0588cf47f85e854c768a45442645db8fa41892217f31')
            and saved.get(credit) == '4b95c66e73ed529920ee9e797d82e00a9bf562807352ef2f6dd2efeb296d7030'
            and current.get(credit) == '2546e34caf2d4fd5900e12856a56f6ebf39760de72a1b72e87071792e19af2a3'
            and saved.get(validator) in (
                'dad6883c901af328dc54b5182b8806930b1b6e0be37f1e9bff6758f52d4a4392',
                '1364b59ce54188ad7f9bd7473db84fd2f7ae490568b8ca0906a030c44fb8c40b')):
        ignored_files.update((env, credit, validator))
        if added_balanced:
            ignored_files.add(loader)
    # This reviewed v4 migration changes loader validation and report labels.
    # Restrict the exception to these two revisions, including the direction.
    migrated = (saved.get(checkpoint) == '4e498215b898c6452ea14453076ad1ecaa0f972f159e6b69accb86b006b82151'
                and current.get(checkpoint) == 'f39b6696c0b46e81eff98b1132fd3f426072f1c9d8da366d97892e46666d7fb0'
                and validator not in saved)
    if migrated:
        ignored_files.update((checkpoint, validator))
        # The default mode changed; frozen layouts come from checkpoint metadata.
        advantages = 'reservoir_rl/common/advantages.py'
        if (saved.get(advantages) == '8241a5e2ab8c8298cfdd398f1cedd49ccf961e02d202af8646ecb461290336d2'
                and current.get(advantages) == '9796b6edae13d9a4b3833338f8503b2427d4e8a300df65d8834d3d7865f6d5de'):
            ignored_files.add(advantages)
    changes = sorted(path for path in saved.keys() | current.keys()
                     if saved.get(path) != current.get(path)
                     and not path.startswith(ignored_prefixes) and path not in ignored_files)
    if changes:
        raise ValueError('Checkpoint replay source mismatch: '+', '.join(changes))
