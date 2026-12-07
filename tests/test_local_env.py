from volrisk.server import load_local_env


def test_local_env_sets_only_model_settings_and_never_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setenv('OPENAI_MODEL', 'already-set')
    env = tmp_path / '.env'
    env.write_text('# local only\nexport OPENAI_API_KEY="test-not-a-key"\nOPENAI_MODEL=gpt-4.1\nOTHER=ignored\n')
    assert load_local_env(env) == ['OPENAI_API_KEY']
    import os
    assert os.environ['OPENAI_API_KEY'] == 'test-not-a-key'
    assert os.environ['OPENAI_MODEL'] == 'already-set'
    assert 'OTHER' not in os.environ
    assert load_local_env(tmp_path / 'missing.env') == []
