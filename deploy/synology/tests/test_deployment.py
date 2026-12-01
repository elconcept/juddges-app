import base64
import hashlib
import hmac
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlsplit, unquote

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
import credentials
import preflight
import render_migrations


class DeploymentTest(unittest.TestCase):
    def test_distinct_login_and_signed_supabase_keys(self):
        config = credentials.generate()
        for role, variable, password in [
            ('supabase_auth_admin', 'AUTH_DB_URL', 'AUTH_DB_PASSWORD'),
            ('authenticator', 'PGRST_DB_URL', 'PGRST_DB_PASSWORD'),
            ('juddges_runtime', 'RUNTIME_DB_URL', 'RUNTIME_DB_PASSWORD'),
        ]:
            uri = urlsplit(config[variable])
            self.assertEqual(uri.username, role)
            self.assertEqual(unquote(uri.password), config[password])
        for variable, role in [('SUPABASE_ANON_KEY', 'anon'), ('SUPABASE_SERVICE_ROLE_KEY', 'service_role')]:
            header, payload, sig = config[variable].split('.')
            self.assertEqual(json.loads(base64.urlsafe_b64decode(payload + '==='))['role'], role)
            digest = hmac.digest(config['JWT_SECRET'].encode(), (header + '.' + payload).encode(), 'sha256')
            self.assertEqual(base64.urlsafe_b64decode(sig + '==='), digest)

    def test_uri_encodes_reserved_password_characters(self):
        raw = "pw:%$/?#@' and ü"
        self.assertEqual(unquote(urlsplit(credentials.db_url('login', raw)).password), raw)

    def test_preflight_rejects_existing_directories_before_creating_any(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'used').mkdir()
            (root / 'used' / 'data').write_text('keep')
            with self.assertRaises(ValueError):
                preflight.prepare([root / 'new', root / 'used'], 1, 1)
            self.assertFalse((root / 'new').exists())
            self.assertEqual((root / 'used' / 'data').read_text(), 'keep')

    def test_failed_nocow_check_cleans_up_only_its_still_empty_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp)/'first', Path(tmp)/'second'

            def output(args, **kwargs):
                if args[0] == 'stat':
                    return 'btrfs'
                if args[-1] == str(first):
                    return '----C---- first'
                (first/'keep').write_text('other writer')
                return '--------- second'

            with mock.patch('preflight.shutil.which', return_value='/bin/attr'), \
                    mock.patch('preflight.subprocess.run'), \
                    mock.patch('preflight.subprocess.check_output', side_effect=output):
                with self.assertRaisesRegex(RuntimeError, 'NoCoW'):
                    preflight.prepare([first, second], 1, 1)
            self.assertEqual((first/'keep').read_text(), 'other writer')
            self.assertFalse(second.exists())

    def test_ext4_succeeds_without_attr_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf = Path(tmp)/'ext4'
            with mock.patch('preflight.subprocess.check_output', return_value='ext4'), \
                    mock.patch('preflight.subprocess.run') as chattr:
                preflight.prepare([leaf], 1, 1)
            self.assertTrue(leaf.is_dir())
            chattr.assert_not_called()

    def test_preflight_rejects_aliased_and_symlinked_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / 'real'
            real.mkdir()
            (root / 'link').symlink_to(real, target_is_directory=True)
            for paths in [[real / 'new', real / 'new'], [root / 'link' / 'new']]:
                with self.assertRaises(ValueError):
                    preflight.prepare(paths, 1, 1)
                self.assertFalse((real / 'new').exists())

    def test_migrations_reject_ambiguous_or_non_atomic_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / '20261130000001_one.sql'
            p.write_text('BEGIN;\nSELECT 1;\nCOMMIT;\nSELECT 2;')
            with self.assertRaises(ValueError):
                render_migrations.render([p])
            p.write_text('SELECT 1;')
            q = Path(tmp) / '20261130000001_two.sql'
            q.write_text('SELECT 2;')
            with self.assertRaises(ValueError):
                render_migrations.render([p, q])

    def test_migration_flushes_a_final_statement_without_semicolon_before_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / '20260719000001_upstream.sql'
            p.write_text('CREATE FUNCTION one() RETURNS int LANGUAGE sql AS $fn$ SELECT 1 $fn$')
            self.assertRegex(render_migrations.render([p]), r'\$fn\$\s*;\s*INSERT INTO juddges_deploy')

    def test_migrations_keep_dollar_quote_and_psql_command_and_atomically_wrap_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / '20261130000001_one.sql'
            f.write_text("BEGIN;\n\\echo test\nDO $$ BEGIN RAISE NOTICE 'test;'; END; $$;\nCOMMIT;\n")
            script = render_migrations.render([f])
            self.assertIn(hashlib.sha256(f.read_bytes()).hexdigest(), script)
            self.assertEqual(script.count('\nBEGIN;\n'), 1)
            self.assertIn("DO $$ BEGIN RAISE NOTICE 'test;'; END; $$;", script)
            self.assertLess(script.index('\\echo test'), script.index('INSERT INTO juddges_deploy.migrations'))
            self.assertLess(script.index('INSERT INTO juddges_deploy.migrations'), script.rindex('COMMIT;'))
