import json
import os
import socket
import unittest
from unittest.mock import patch
import httpx
from roborouter.playground.bench import Bench
from roborouter.poke import PokeSession


class PlaygroundTests(unittest.TestCase):
    def test_offline_and_direct_provider(self):
        calls = []
        request_id = 'a' * 32
        def handle(request):
            self.assertEqual(request.url.host, 'api.pokebot.com')
            self.assertEqual(request.headers['authorization'], 'Bearer fixture')
            path = request.url.path.removeprefix('/v1/')
            calls.append(path)
            if path == 'models':
                data = {'data':[{'id':'poke-test'}]}
            elif path == 'models/poke-test/schema':
                data = {'inputs':{'properties':{'state':{'minItems':8,'maxItems':8}}},
                        'session':{'supported':True,'output':{'columns':8}},'image':{'mode':'RGB','formats':['JPEG']}}
            elif path == 'sessions':
                data = {'id':'sim-test','messages':[]}
            elif path == 'chat/completions':
                body = json.loads(request.content)
                turn = int(body['metadata']['turn'])
                if turn == 2:
                    self.assertEqual(json.loads(body['messages'][1]['content'])['executed_steps'], 3)
                content = body['messages'][-1]['content']
                self.assertTrue(content[1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
                pose = json.loads(content[0]['text'])['state']
                pose[0] += .01
                message = {'role':'assistant','content':None,'tool_calls':[{'id':'call_'+request_id,
                    'type':'function','function':{'name':'execute_actions','arguments':json.dumps({'output':[pose]*3})}}]}
                data = {'choices':[{'message':message,'finish_reason':'tool_calls'}],
                        'metadata':{'session_id':'sim-test','turn':str(turn),'next_turn':str(turn+1),'action_shape':'[3,8]'}}
            else:
                self.assertEqual(path, 'sessions/sim-test/close')
                self.assertEqual(json.loads(json.loads(request.content)['messages'][-1]['content'])['executed_steps'],3)
                data = {'id':'sim-test','status':'closed','messages':[]}
            return httpx.Response(200,json=data,headers={'X-Request-ID':request_id})

        def factory(key, model):
            return PokeSession(key, model, transport=httpx.MockTransport(handle))
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network access')), patch.dict(os.environ, {'PLATFORM_API_KEY':'fixture','PLATFORM_MODEL':'poke-test'}):
            b = Bench(factory)
            try:
                first = b.frame['checkpoint']
                b.step('script','demo')
                self.assertFalse(calls)
                self.assertNotEqual(b.frame['checkpoint'], first)
                b.reset(0)
                self.assertEqual(b.frame['checkpoint'], first)
                b.reset(6)
                self.assertNotEqual(b.frame['checkpoint'], first)
                for _ in range(2):
                    b.step('poke','Move the gripper.')
                self.assertTrue(b.frame['frames'])
                b.stop()
                self.assertEqual(calls,['models','models/poke-test/schema','sessions',
                                        'chat/completions','chat/completions','sessions/sim-test/close'])
            finally:
                b.close()
