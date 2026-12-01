from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import portainer


class StackTargetTest(unittest.TestCase):
    def setUp(self):
        self.current = {'Id': 19, 'Name': 'juddges', 'EndpointId': 7, 'Type': 2,
                        'Env': [{'name': 'POSTGRES_PASSWORD', 'value': 'keep'}]}
        self.update = {'IMAGE_REVISION': 'b'*40}

    def target(self, action, stacks, ident=19):
        return portainer.plan(action, stacks, 7, ident, 'juddges', {'X':'init'}, self.update, 'services: {}')

    def test_update_binds_both_identifiers_and_preserves_stack_env(self):
        method, route, body = self.target('update', [self.current])
        self.assertEqual((method, route), ('PUT', '/api/stacks/19?endpointId=7'))
        self.assertEqual({x['name']:x['value'] for x in body['Env']}, {'POSTGRES_PASSWORD':'keep', **self.update})
        self.assertFalse(body['Prune'])

    def test_wrong_stack_name_endpoint_or_type_and_existing_name_at_create_are_rejected(self):
        for change in ({'Name':'mail'},{'EndpointId':1},{'Type':1},{'GitConfig':{'URL':'elsewhere'}}):
            with self.assertRaises(ValueError):
                self.target('update', [{**self.current, **change}])
        with self.assertRaises(ValueError):
            self.target('create', [self.current], None)

    def test_tunnel_names_reserved_by_running_or_stopped_neighbors(self):
        claimed = {'juddges-gateway', 'juddges-nas-pg', 'juddges-private-auth'}
        network = 'home-tunnel'
        def net_container(name, stack, aliases):
            return {'Names': ['/' + name], 'Labels': {'com.docker.compose.project': stack},
                    'NetworkSettings': {'Networks': {network: {'Aliases': aliases}}}}

        containers = [
            net_container('this-project-db', 'juddges', ['juddges-nas-pg']),
            net_container('family-service', 'other', ['postgres']),
        ]
        portainer.check_aliases(containers, network, claimed, own_project='juddges')
        for foreign in [net_container('juddges-gateway','other',[]),
                        net_container('sleeping','other',['juddges-private-auth'])]:
            with self.assertRaisesRegex(ValueError, 'already uses'):
                portainer.check_aliases(containers + [foreign], network, claimed, own_project='juddges')
        with self.assertRaisesRegex(ValueError, 'already uses'):
            portainer.check_aliases(containers, network, claimed, own_project=None)

    def test_create_only_on_explicit_empty_target_and_approved_endpoint(self):
        method, route, body = self.target('create', [], None)
        self.assertEqual((method, route), ('POST','/api/stacks/create/standalone/string?endpointId=7'))
        self.assertEqual(body['Name'], 'juddges')
        self.assertEqual({x['name']:x['value'] for x in body['Env']}, {'X':'init', **self.update})
